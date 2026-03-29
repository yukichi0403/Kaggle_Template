import os
from dataclasses import dataclass


def is_running_in_kaggle():
    """Google Colabで実行されているかを判定する関数"""
    if 'KAGGLE_DATA_PROXY_TOKEN' in os.environ.keys():
        return True
    else:
        return False
    
def is_running_in_runpod():
    """Runpodで実行されているかを判定する関数"""
    if 'RUNPOD_POD_ID' in os.environ.keys():
        return True
    else:
        return False


@dataclass
class EnvConfig:
    if is_running_in_runpod():
        input_dir: str = "/workspace/input"
        exp_output_dir: str = "/workspace/output/experiments"
    elif is_running_in_kaggle():
        input_dir: str = "/kaggle/input/map-charting-student-math-misunderstandings/"
        exp_output_dir: str = "/kaggle/working/output/experiments"
    else:
        input_dir: str = "/content/drive/MyDrive/25_9_MAP/input"
        exp_output_dir: str = "/content/drive/MyDrive/25_9_MAP/output/experiments"