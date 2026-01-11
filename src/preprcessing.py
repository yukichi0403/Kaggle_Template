from sklearn.model_selection import StratifiedKFold
import pandas as pd
from transformers import PreTrainedTokenizerBase
import os
from pathlib import Path
import glob
from tqdm import tqdm


# create some function for preprocessing

def preprocess_input(input: str) -> str:
    return input