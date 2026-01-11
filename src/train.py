from tqdm import tqdm
import torch
from src.utils import AverageMeter
from pathlib import Path
import os
import torch.nn.functional as F
from src.loss_and_metrics import compute_map3


def get_lr(optimizer):
    return optimizer.param_groups[0]["lr"] * 1e6

def _to_float(x):
    # torch.Tensor / numpy スカラー / Python float すべてを float に
    try:
        return float(x)
    except Exception:
        return float(getattr(x, "item", lambda: x)())

def train_epochs(model, tokenizer, train_dl, val_dl, val_df, optimizer, scheduler, accelerator, 
                 num_update_steps_per_epoch, num_epochs, max_grad_norm, output_model_dir, use_wandb, save_model=True):
    # ------- training setup --------------------------------------------------------------#
    current_iteration = 0

    # ------- training  --------------------------------------------------------------------#
    accelerator.print(f"training setup: {num_update_steps_per_epoch} steps per epoch, {num_epochs} epochs")
    accelerator.print(f"max_grad_norm: {max_grad_norm}")
    accelerator.print(f"output_model_dir: {output_model_dir}")

    accelerator.wait_for_everyone()
    train_progress_bar = None
    val_progress_bar = None

    for epoch in range(num_epochs):
        # 既存バーがあれば閉じる（初回は None なので安全）
        if epoch != 0 and train_progress_bar is not None:
            train_progress_bar.close()
        if val_progress_bar is not None:
            val_progress_bar.close()

        train_progress_bar = tqdm(range(num_update_steps_per_epoch), disable=not accelerator.is_local_main_process, desc="Training...")
        loss_meter = AverageMeter()

        # Training ------
        model.train()

        for step, batch in enumerate(train_dl):
            with accelerator.accumulate(model):
                outputs = model(batch)
                loss = outputs["loss"]
                accelerator.backward(loss)
                gathered_loss = accelerator.gather(loss.detach())
                global_loss = gathered_loss.mean().item()

                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)

                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                loss_meter.update(global_loss)  # tracks loss in each batch, no accumulation

            if accelerator.sync_gradients:
                train_progress_bar.set_description(f"STEP: {current_iteration+1:5}/{num_update_steps_per_epoch * num_epochs:5}. " f"LR: {get_lr(optimizer):.4f}. " f"Loss: {loss_meter.avg:.4f}. ")
                train_progress_bar.update(1)
                current_iteration += 1

                if use_wandb:
                    accelerator.log({"train_loss": round(loss_meter.avg, 5)}, step=current_iteration)  # only on main process
                    accelerator.log({"lr": get_lr(optimizer)}, step=current_iteration)
                    accelerator.log({"total_grad_l2_norm": round(_to_float(grad_norm), 5)}, step=current_iteration)
                    if "na_logit_mean" in outputs:
                        accelerator.log({"na_logit_mean": round(_to_float(outputs["na_logit_mean"]), 5)}, step=current_iteration)
                        accelerator.log({"target_logit_mean":  round(_to_float(outputs["target_logit_mean"]),  5)}, step=current_iteration)
        train_progress_bar.close()


        # ------- validation ------------------------------------------------------------------#
        if val_dl is not None:
            model.eval()
            accelerator.wait_for_everyone()
            
            # ---validation
            val_progress_bar = tqdm(range(len(val_dl)), disable=not accelerator.is_local_main_process, desc="Validating...")
            all_preds, all_logits, all_labels, loss_list = [], [], [], []

            for step, batch in enumerate(val_dl):
                with torch.no_grad():
                    outputs = model(batch)
                    loss = outputs["loss"]
                    loss_list.append(loss.detach())
                    logits = outputs["all_logits"]
                    probs = F.softmax(logits, dim=1)

                    gp = accelerator.gather_for_metrics(probs.detach().to(torch.float16))
                    gl = accelerator.gather_for_metrics(batch["labels"].detach())
                    glogits = accelerator.gather_for_metrics(logits.detach())
                    all_preds.append(gp.cpu())
                    all_labels.append(gl.cpu())
                    all_logits.append(glogits.cpu())
                
                val_progress_bar.set_description(f"STEP: {step+1:5}/{len(val_dl):5}. Loss: {loss.item():.4f}. ")
                val_progress_bar.update(1)

            val_loss = torch.stack(loss_list).mean().item()
            val_preds = torch.cat(all_preds).numpy()
            val_labels = torch.cat(all_labels).numpy()
            val_logits = torch.cat(all_logits).numpy()
            map3 = compute_map3(val_preds, val_labels)

            accelerator.print(f"epoch: {epoch}, val_loss: {val_loss:.6f}, val_map3: {map3['map@3']:.6f}")

            if use_wandb:
                accelerator.log({"val_loss": round(val_loss, 5)}, step=current_iteration)
                accelerator.log({"val_map3": round(map3['map@3'], 5)}, step=current_iteration)
            
            # -- post eval
            model.train()
            torch.cuda.empty_cache()
        
    
        if val_dl is not None:
            output_dir = Path(output_model_dir) / f"epoch_{epoch}-val_loss_{val_loss:.4f}-val_map3_{map3['map@3']:.4f}"
        else:
            output_dir = Path(output_model_dir) / f"epoch_{epoch}"

        os.makedirs(output_dir, exist_ok=True)
        if val_df is not None:
            val_df["val_logits"] = val_logits.tolist()
            val_df.to_csv(output_dir / "val_logits.csv", index=False)
        if save_model:
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                unwrapped = accelerator.unwrap_model(model)
                unwrapped.save_model(output_dir)
                tokenizer.save_pretrained(output_dir)
                
    accelerator.end_training()



def valid(model, tokenizer, val_dl, accelerator) -> torch.Tensor:
    # ------- training setup --------------------------------------------------------------#
    model.eval()
    accelerator.wait_for_everyone()
    
    # ---validation
    val_progress_bar = tqdm(range(len(val_dl)), disable=not accelerator.is_local_main_process, desc="Validating...")
    all_logits = []

    for step, batch in enumerate(val_dl):
        with torch.no_grad():
            outputs = model.predict(batch)
            logits = outputs["all_logits"]
            gp = accelerator.gather_for_metrics(logits.detach().to(torch.float16))
            all_logits.append(gp.cpu())
        
        val_progress_bar.set_description(f"STEP: {step+1:5}/{len(val_dl):5}. ")
        val_progress_bar.update(1)

    val_logits = torch.cat(all_logits)
    return val_logits