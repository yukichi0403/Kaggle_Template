import torch
import torch.nn as nn
from peft import get_peft_model, LoraConfig
from transformers import BitsAndBytesConfig, AutoModelForCausalLM, AutoModel, PreTrainedTokenizerBase, PreTrainedTokenizer
from torch import Tensor
import os
from peft import LoraConfig, PeftModel
from omegaconf import OmegaConf, ListConfig, DictConfig
from transformers import AddedToken

# FlashAttention imports
try:
    from flash_attn import flash_attn_func
    FLASH_ATTENTION_AVAILABLE = True
except ImportError:
    FLASH_ATTENTION_AVAILABLE = False
    print("Warning: FlashAttention not available. Install with: pip install flash-attn")


def to_plain(x):
    # Hydra の型ならプレーンな Python へ
    if isinstance(x, (ListConfig, DictConfig)):
        return OmegaConf.to_container(x, resolve=True)
    return x


def get_lora_config(lora_r, lora_alpha, lora_dropout, lora_bias, task_type, target_modules):
    # 例：Hydra の設定から取り出した値をそのまま渡さない
    target_modules = to_plain(target_modules)   # ListConfig -> list
    # LoRAの設定
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias=lora_bias,
        task_type=task_type,
        target_modules=target_modules,
    )
    return lora_config


class CustomModel(nn.Module):
    def __init__(self, model_name_or_path, ModelClass, lora_config, pretrained_path="None", 
                 use_bnb=True, use_flash_attention=False, dtype=torch.bfloat16):
        super(CustomModel, self).__init__()

        self.use_flash_attention = use_flash_attention and FLASH_ATTENTION_AVAILABLE
        if use_flash_attention and not FLASH_ATTENTION_AVAILABLE:
            print("Warning: FlashAttention requested but not available. Using standard attention.")

        # FlashAttention設定
        attn_implementation = "flash_attention_2" if self.use_flash_attention else None
        
        if use_bnb:
            # 量子化の設定
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,  # 必要に応じて False に設定してテスト
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type='nf4',
                bnb_4bit_compute_dtype=dtype,
            )
            # クエリエンコーダー（CausalLMを使用）
            self.model = ModelClass.from_pretrained(
                model_name_or_path,
                quantization_config=bnb_config if use_bnb else None,
                trust_remote_code=True,
                attn_implementation=attn_implementation,
                low_cpu_mem_usage=True,
            )
        else:
            self.model = ModelClass.from_pretrained(
                model_name_or_path,
                trust_remote_code=True,
                dtype=dtype,
                attn_implementation=attn_implementation,
                low_cpu_mem_usage=True,
            )

        if lora_config is not None:
            if pretrained_path != "None":
                print(f"Lora weight loaded from {pretrained_path}")
                self.model = PeftModel.from_pretrained(self.model, pretrained_path, is_trainable=True)
                self.model.print_trainable_parameters()
        else:
            self.model = get_peft_model(self.model, lora_config)
            self.model.print_trainable_parameters()

        # FlashAttention使用状況を表示
        if self.use_flash_attention:
            print("✅ FlashAttention 2.0 enabled")
        else:
            print("ℹ️  Using standard attention mechanism")


    def gradient_checkpointing_enable(self, **kwargs):
        self.model.config.use_cache = False
        self.model.enable_input_require_grads()  # GC時に必要
        self.model.gradient_checkpointing_enable(**kwargs)

    def forward(self, features):
        outputs = self.model(
            input_ids=features['input_ids'],
            attention_mask=features['attention_mask'],
            output_hidden_states=False
        )  

        return outputs

    def save_model(self, output_dir):
        self.model.save_pretrained(output_dir)

