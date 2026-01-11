from transformers import AutoModelForCausalLM
from torch import optim
import bitsandbytes as bnb
from transformers import get_cosine_schedule_with_warmup
import torch


def _create_param_groups(param_dict: dict) -> dict:
    """パラメータをグループ化する補助関数"""
    # 重み減衰の有無でグループ化
    no_decay = {name: p for name, p in param_dict.items() if len(p.shape) == 1}
    decay = {name: p for name, p in param_dict.items() if len(p.shape) != 1}

    # 特殊なパラメータグループの作成
    groups = {
        'lora_a': {name: p for name, p in decay.items() if "lora_A" in name},
        'lora_b': {name: p for name, p in decay.items() if "lora_B" in name},
        'embed_tokens': {name: p for name, p in decay.items() if "embed_tokens" in name},
        'remaining': {name: p for name, p in decay.items() 
                     if not any(x in name for x in ["lora_A", "lora_B", "embed_tokens"])}
    }
    groups['no_decay'] = no_decay
    return groups


def _print_group_info(group_dict: dict, group_name: str, print_fn: callable):
    """パラメータグループの情報を出力する補助関数"""
    n_params = round(sum(p.numel() for p in group_dict.values()) / 1e6, 2)
    print_fn(f"Optimizer ({group_name}): # params: {n_params}M | Sample keys: {list(group_dict.keys())[:2]}")


def get_optimizer_grouped_parameters(model,
                                     classifier=None,
                                     weight_decay=1e-3,
                                     lr=1.0e-6,
                                     lr_lora_a=1.0e-5,
                                     lr_lora_b=5.0e-5,
                                     lr_embed_tokens=1.0e-6,
                                     print_fn=print,
                                     ):
    # modelとclassifierのパラメータを結合して抽出
    param_dict = {name: param for name, param in model.named_parameters() if param.requires_grad}
    if classifier is not None:
        classifier_param_dict = {f"classifier.{name}": param 
                               for name, param in classifier.named_parameters() 
                               if param.requires_grad}
        param_dict.update(classifier_param_dict)
    
    # パラメータグループの作成
    param_groups = _create_param_groups(param_dict)
    
    # 各グループの情報を出力
    for name, group in param_groups.items():
        _print_group_info(group, name, print_fn)

    # オプティマイザーグループの設定
    wd = weight_decay
    optim_groups = [
        {"params": list(param_groups['no_decay'].values()), "lr": lr, "weight_decay": 0.0},
        {"params": list(param_groups['lora_a'].values()), "lr": lr_lora_a, "weight_decay": wd},
        {"params": list(param_groups['lora_b'].values()), "lr": lr_lora_b, "weight_decay": wd},
        {"params": list(param_groups['embed_tokens'].values()), "lr": lr_embed_tokens, "weight_decay": wd},
        {"params": list(param_groups['remaining'].values()), "lr": lr, "weight_decay": wd},
    ]

    return [group for group in optim_groups if len(group["params"]) > 0]


def get_optimizer(optimizer_params,
                  model,
                  classifier=None,
                  lr_params=None,
                  print_fn=print):
    _optimizers = {
        "Adam": optim.Adam,
        "AdamW": optim.AdamW,
        "AdamW8bit": bnb.optim.Adam8bit,
        "PagedAdamW8bit": bnb.optim.PagedAdamW8bit
    }
    assert optimizer_params["name"] in _optimizers, f"Optimizer {optimizer_params['name']} not supported"

    # classifierを含めてパラメータグループを取得
    optim_groups = get_optimizer_grouped_parameters(model, classifier, optimizer_params["weight_decay"],
                                                    lr_params["lr"], lr_params["lr_lora_a"], lr_params["lr_lora_b"], lr_params["lr_embed_tokens"], 
                                                    print_fn)
    
    optimizer = _optimizers[optimizer_params["name"]](
        optim_groups,
        lr=lr_params["lr"],
        weight_decay=optimizer_params["weight_decay"],
        betas=(optimizer_params["adam_beta_1"], optimizer_params["adam_beta_2"]),
        eps=optimizer_params["adam_epsilon"],
    )

    return optimizer


def get_cosine_scheduler(optimizer, total_steps, num_warmup_ratio=0.05):
  # スケジューラ
  scheduler = get_cosine_schedule_with_warmup(
      optimizer,
      num_training_steps=total_steps,
      num_warmup_steps=int(total_steps * num_warmup_ratio),
  )
  return scheduler


def enable_cuda_optimizations():
    torch.backends.cudnn.benchmark = True  # Enable cudnn autotuner
    torch.backends.cuda.matmul.allow_tf32 = True  # Allow TF32 on Ampere
    torch.backends.cudnn.allow_tf32 = True
