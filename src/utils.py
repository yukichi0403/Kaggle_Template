from transformers import AutoTokenizer
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from omegaconf import OmegaConf
import logging

from src.optimizer import enable_cuda_optimizations


logger = get_logger(__name__)


def get_tokenizer(backbone_path: str):
    tokenizer = AutoTokenizer.from_pretrained(
        backbone_path,
        add_eos_token=False,
        truncation_side="left",
    )
    tokenizer.padding_side = "left"  # use left padding
    if tokenizer.pad_token is None:
        if tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token
            tokenizer.pad_token_id = tokenizer.unk_token_id
        elif hasattr(tokenizer, 'eod_id') and tokenizer.eod_id is not None:
            # ChatGLMなどのトークナイザー用
            tokenizer.pad_token = tokenizer.eod
            tokenizer.pad_token_id = tokenizer.eod_id
            tokenizer.bos_token = tokenizer.im_start
            tokenizer.bos_token_id = tokenizer.im_start_id
            tokenizer.eos_token = tokenizer.im_end
            tokenizer.eos_token_id = tokenizer.im_end_id
        else:
            # Llamaなどのトークナイザー用
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

    return tokenizer


def setup_training_run(cfg, WANDB_PROJECT_NAME, expname, 
                       gradient_accumulation_steps, use_wandb, seed, precision):
    """set up training run

    Args:
        cfg: config for the training run
    """

    if use_wandb:
        accelerator = Accelerator(
            gradient_accumulation_steps=gradient_accumulation_steps,
            mixed_precision=precision,
            log_with="wandb",
        )

        accelerator.init_trackers(
            WANDB_PROJECT_NAME,
            config=OmegaConf.to_container(cfg, resolve=True),
            init_kwargs={"wandb": {"name": expname}},
        )

    else:
        accelerator = Accelerator(
            gradient_accumulation_steps=gradient_accumulation_steps,
            mixed_precision=precision,
        )
    accelerator.print(f"using wandb: {use_wandb}")
    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )

    accelerator.print(f"setting seed: {seed}")
    set_seed(seed)

    enable_cuda_optimizations()
    return accelerator



class AverageMeter(object):
    """Computes and stores the average and current value using exponential smoothing.
    Maintains similar structure to the original version with additional smoothing functionality.
    """

    def __init__(self, alpha=0.1):
        self.alpha = alpha  # Smoothing factor, adjustable according to the desired responsiveness
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0  # Initialized as 0; assumes first update sets to first value directly if required
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        if self.count == n:  # First update
            self.avg = val
        else:
            self.avg = self.alpha * val + (1 - self.alpha) * self.avg  # Apply exponential smoothing


def show_batch(batch, tokenizer, n_examples=4, print_fn=print):
    bs = batch["input_ids"].size(0)
    print_fn(f"batch size: {bs}")
    print("--" * 80)
    for idx in range(n_examples):
        print_fn(f"[Row id]:\n{batch['row_ids'][idx]}")
        print_fn("--" * 20)
        print_fn(f"[Prompt]:\n{tokenizer.decode(batch['input_ids'][idx], skip_special_tokens=False)}")
        print_fn("~~" * 80)
        print_fn(f"[Label]:\n{batch['labels'][idx]}")
        print_fn("--" * 20)

        if "teacher_logits" in batch.keys():
            try:
                print_fn(f"[Teacher logits]:\n{batch['teacher_logits'][idx]}")
            except:
                print("No teacher logits")
            print_fn("--" * 20)
        
        if "ce_mask" in batch.keys():
            print_fn(f"[CE mask]:\n{batch['ce_mask'][idx]}")
            print_fn("--" * 20)