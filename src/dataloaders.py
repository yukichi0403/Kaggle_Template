from typing import Union, List, Dict, Any
import os
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizerBase
import pandas as pd
import numpy as np
import ast


##---Binary Classification---##

class CustomDataset(Dataset):
    def __init__(self,
                idx_col: str,
                input_col: str,
                df: pd.DataFrame,
                 ):
        self.idx_col = idx_col
        self.df = df
        self.input_col = input_col

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: Union[int, List[int], np.ndarray]) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        idx = self.df.iloc[idx][self.idx_col]
        input = self.df.iloc[idx][self.input_col]
        return input


class Custom_Collator:
    def __init__(self, 
                 tokenizer: PreTrainedTokenizerBase, 
                 max_length: int = 128,
                 input_col: str = "input"
                 ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.input_col = input_col

    def __call__(self, batch: List[Dict[str, any]]) -> Dict[str, torch.Tensor]:
        inputs = [item[self.input_col] for item in batch]
        
        # トークナイズ
        tokenized = self.tokenizer(
            inputs,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt',
        )
  
        result = {
            'input_ids': tokenized['input_ids'],
            'attention_mask': tokenized['attention_mask'],
        }
        return result
    

def get_train_loader(train_df: pd.DataFrame, 
                    val_df: pd.DataFrame, 
                    tokenizer: PreTrainedTokenizerBase,
                    max_length: int = 128,
                    train_batch_size: int = 32,
                    val_batch_size: int = 64,
                    num_workers: int = 1,
                    seed: int = 43):
    
    # 入力チェック
    if train_df is None or tokenizer is None:
        raise ValueError("train_df and tokenizer must not be None")
    
    # DataLoaderの設定を追加
    generator = torch.Generator()
    generator.manual_seed(seed)
        
    # num_workersの適切な設定
    num_workers = max(os.cpu_count() or 1, 1)  # None or 0 の場合は1を使用
    
    collator = Custom_Collator(tokenizer, max_length=max_length, input_col=input_col)
    train_dataset = CustomDataset(train_df, input_col=input_col)
    if val_df is not None:
        val_dataset = CustomDataset(val_df, input_col=input_col)
        
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        collate_fn=collator,
        generator=generator,
        num_workers=num_workers,
        pin_memory=True
    )
    
    if val_df is not None:
        val_dataloader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        collate_fn=collator,
        generator=generator,    
        num_workers=num_workers,
        pin_memory=True
        )
    else:
        val_dataloader = None
    return train_dataloader, val_dataloader