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


class MAP_Model_UsingLogits(nn.Module):
    def __init__(self, model_name_or_path, lora_config, tokenizer, pretrained_path="None", 
                 use_bnb=True, label2symbol_dict=None, use_flash_attention=False, dtype=torch.bfloat16, 
                 temperature=1.0, distillation_weight_toone_for_ce_mask_zero=False, label_smoothing=0.0):
        super(MAP_Model_UsingLogits, self).__init__()

        self.use_flash_attention = use_flash_attention and FLASH_ATTENTION_AVAILABLE
        self.temperature = temperature
        self.distillation_weight_toone_for_ce_mask_zero = distillation_weight_toone_for_ce_mask_zero
        self.label_smoothing = label_smoothing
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
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name_or_path,
                quantization_config=bnb_config if use_bnb else None,
                trust_remote_code=True,
                attn_implementation=attn_implementation,
                low_cpu_mem_usage=True,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name_or_path,
                trust_remote_code=True,
                dtype=dtype,
                attn_implementation=attn_implementation,
                low_cpu_mem_usage=True,
            )

        if pretrained_path != "None":
            print(f"Lora weight loaded from {pretrained_path}")
            self.model = PeftModel.from_pretrained(self.model, pretrained_path, is_trainable=True)
        else:
            self.model = get_peft_model(self.model, lora_config)

        # FlashAttention使用状況を表示
        if self.use_flash_attention:
            print("✅ FlashAttention 2.0 enabled")
        else:
            print("ℹ️  Using standard attention mechanism")

        self.model.print_trainable_parameters()

        # すでにWrong_fractionがのぞかれている前提
        self.target_tokens = list(label2symbol_dict.values())
        self.target_tokens_loc = {token: tokenizer(token, add_special_tokens=False)["input_ids"][0] for token in self.target_tokens}
        self.target_token_ids = torch.tensor([self.target_tokens_loc[token] for token in self.target_tokens], dtype=torch.long)
        print(f"target_token_ids(total count: {len(self.target_token_ids)}): ", self.target_token_ids)

    # when target_tokens is not set in tokenizer, refresh the target_token_ids（すでにターゲットのトークンが含まれる場合は、同じトークンに異なるIDが割り当てられるので、このメソッドは使わない方が良さそう)
    def refresh_vocab(self, tokenizer):
        assert self.model.get_input_embeddings().weight.size(0) == len(tokenizer), \
        f"Vocab mismatch: model={self.model.get_input_embeddings().weight.size(0)} tokenizer={len(tokenizer)}"

        ids = []
        for t in self.target_tokens:
            tid = tokenizer.convert_tokens_to_ids(t)
            assert tid != tokenizer.unk_token_id
            assert tokenizer.encode(t, add_special_tokens=False) == [tid]
            ids.append(tid)
        self.target_token_ids = torch.tensor(ids, dtype=torch.long)
        print("refreshed target_token_ids: ", self.target_token_ids)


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

        all_logits = outputs.logits[:, -1, self.target_token_ids.to(outputs.logits.device)]

        na_logit_mean = all_logits[:, 0].abs().mean()
        target_logit_mean = all_logits[:, 1:].abs().mean()

        labels = features['labels'].long()
        loss_fn = nn.CrossEntropyLoss(reduction='none', label_smoothing=self.label_smoothing)
        loss = loss_fn(all_logits, labels)

        ce_mask = features['ce_mask'].to(all_logits.device).reshape(-1)
        ce_loss = (loss_fn(all_logits, labels) * ce_mask).mean()

        if features['teacher_logits'] is not None:
            teacher_targets = features['teacher_logits'].to(all_logits.device)
            teacher_targets = torch.softmax(teacher_targets.detach() / self.temperature, dim=-1)
            individual_distillation_loss = -torch.sum(torch.log_softmax(all_logits, dim=-1) * teacher_targets, dim=-1)
            distillation_loss = torch.mean(individual_distillation_loss)
            
            # 基本のloss（ce_mask=1のサンプル用）
            base_loss = 0.5 * ce_loss + 0.5 * distillation_loss
            
            # ce_maskが0のサンプルに対するdistillation_lossの重みを調整
            if self.distillation_weight_toone_for_ce_mask_zero:          
                # ce_maskが0のサンプル（追加の0.5重みのdistillation loss）
                ce_mask_zero_distillation_loss = torch.mean(individual_distillation_loss * (1 - ce_mask)) * 0.5
                loss = base_loss + ce_mask_zero_distillation_loss
            else:
                loss = base_loss
        else:
            loss = ce_loss

        return {"loss": loss, 
                "na_logit_mean": na_logit_mean, 
                "target_logit_mean": target_logit_mean,
                "all_logits": all_logits}
    
    def predict(self, features):
        outputs = self.model(
            input_ids=features['input_ids'],
            attention_mask=features['attention_mask'],
            output_hidden_states=False
        )

        all_logits = outputs.logits[:, -1, self.target_token_ids.to(outputs.logits.device)]

        return {"all_logits": all_logits}

    def save_model(self, output_dir):
        self.model.save_pretrained(output_dir)


def add_compeltion_token(
        model: AutoModelForCausalLM,
        tokenizer: PreTrainedTokenizer,
        label2symbol_dict: dict[str, str]
    ) -> PreTrainedTokenizer:

    completions = [AddedToken(str(t), normalized=False) for t in label2symbol_dict.values()]
    tokenizer.add_special_tokens({"additional_special_tokens": completions})
    print(f"Added {len(completions)} special tokens.")

    model.resize_token_embeddings(len(tokenizer))
    print(f"Resized model embeddings to {len(tokenizer)} tokens.")

    return model, tokenizer



class MAP_Model_FeatExtract(nn.Module):
    def __init__(self,  model_name_or_path, lora_config, pretrained_path="None", 
                 use_bnb=True, use_flash_attention=False):
        super(MAP_Model_FeatExtract, self).__init__()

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
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            # クエリエンコーダー（CausalLMを使用）
            self.model = AutoModel.from_pretrained(
                model_name_or_path,
                quantization_config=bnb_config if use_bnb else None,
                trust_remote_code=True,
                attn_implementation=attn_implementation,
            )
        else:
            self.model = AutoModel.from_pretrained(
                model_name_or_path,
                trust_remote_code=True,
                dtype=torch.bfloat16,
                attn_implementation=attn_implementation,
            )

        # FlashAttention使用状況を表示
        if self.use_flash_attention:
            print("✅ FlashAttention 2.0 enabled")
        else:
            print("ℹ️  Using standard attention mechanism")

        if pretrained_path != "None":
            print(f"Lora weight loaded from {pretrained_path}")
            self.model = PeftModel.from_pretrained(self.model, pretrained_path, is_trainable=True)
        else:
            self.model = get_peft_model(self.model, lora_config)

        self.model.print_trainable_parameters()
        
    def forward(self, features):
        outputs = self.model(
            input_ids=features['input_ids'],
            attention_mask=features['attention_mask'],
        )
        last_hidden_state = outputs.last_hidden_state
        cls_output = last_hidden_state[:, -1, :]
        
        return cls_output

    def save_model(self, output_dir):
        self.model.save_pretrained(output_dir)



class Classifier(nn.Module):
    def __init__(self, hidden_size, head_dropout, num_labels, cls_head_pretrained_path=None):
        super().__init__()

        self.dtype = torch.bfloat16
        
        self.classifier = nn.Sequential(
            nn.Dropout(head_dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Dropout(head_dropout),
            nn.GELU(),
            nn.Linear(hidden_size // 2, num_labels),
        ).to(self.dtype)

        if cls_head_pretrained_path is not None:
            cls_path = os.path.join(cls_head_pretrained_path, "classifier.pth")
            if os.path.exists(cls_path):
                state_dict = torch.load(cls_path)
                self.classifier.load_state_dict(state_dict)
                print(f"Loaded pretrained classifier from {cls_path}")
        
    def forward(self, cls_output):
        return self.classifier(cls_output)
    
    def save_model(self, output_dir: str):
        torch.save(self.classifier.state_dict(), os.path.join(output_dir, "classifier.pth"))
        print(f"Saved classifier to {output_dir}")



class MAP_Classifier(nn.Module):
    def __init__(self, model_name_or_path, lora_config, pretrained_path="None", 
                 use_bnb=True, num_labels=37, head_dropout=0.1, use_flash_attention=False, label_smoothing=0.0,
                 temperature=1.0, distillation_weight_toone_for_ce_mask_zero=False):
        super().__init__()

        self.feature_extractor = MAP_Model_FeatExtract(model_name_or_path, lora_config, pretrained_path, use_bnb, use_flash_attention)
        self.label_smoothing = label_smoothing
        self.temperature = temperature
        self.distillation_weight_toone_for_ce_mask_zero = distillation_weight_toone_for_ce_mask_zero
        hidden_size = self.feature_extractor.model.config.hidden_size
        if pretrained_path != "None":
            cls_head_pretrained_path = os.path.join(pretrained_path, "classifier.pth")
        else:
            cls_head_pretrained_path = None
        self.classifier = Classifier(hidden_size, head_dropout, num_labels, cls_head_pretrained_path)
    
    def gradient_checkpointing_enable(self, **kwargs):
        self.feature_extractor.model.config.use_cache = False
        self.feature_extractor.model.enable_input_require_grads()  # GC時に必要
        self.feature_extractor.model.gradient_checkpointing_enable(**kwargs)

    def forward(self, features):
        cls_output = self.feature_extractor(features)
        labels = features['labels'].long()
        all_logits = self.classifier(cls_output)
        loss_fn = nn.CrossEntropyLoss(reduction='none', label_smoothing=self.label_smoothing)

        ce_mask = features['ce_mask'].to(all_logits.device).reshape(-1)
        ce_loss = (loss_fn(all_logits, labels) * ce_mask).mean()

        if features['teacher_logits'] is not None:
            teacher_targets = features['teacher_logits'].to(all_logits.device)
            teacher_targets = torch.softmax(teacher_targets.detach() / self.temperature, dim=-1)
            individual_distillation_loss = -torch.sum(torch.log_softmax(all_logits, dim=-1) * teacher_targets, dim=-1)
            distillation_loss = torch.mean(individual_distillation_loss)
            
            # 基本のloss（ce_mask=1のサンプル用）
            base_loss = 0.5 * ce_loss + 0.5 * distillation_loss
            
            # ce_maskが0のサンプルに対するdistillation_lossの重みを調整
            if self.distillation_weight_toone_for_ce_mask_zero:          
                # ce_maskが0のサンプル（追加の0.5重みのdistillation loss）
                ce_mask_zero_distillation_loss = torch.mean(individual_distillation_loss * (1 - ce_mask)) * 0.5
                loss = base_loss + ce_mask_zero_distillation_loss
            else:
                loss = base_loss
        else:
            loss = ce_loss

        return {"loss": loss, 
                "all_logits": all_logits}
    
    def save_model(self, output_dir):
        self.feature_extractor.save_model(output_dir)
        self.classifier.save_model(output_dir)