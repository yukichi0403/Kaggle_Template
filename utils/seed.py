import random
import os
import numpy as np
import torch


def set_seed(seed=42, np_random=True):
    """再現性のために乱数シードを設定"""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    if np_random:
        np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True