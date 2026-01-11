import os
import sys
from dataclasses import dataclass, field
import pandas as pd
import torch
import hydra
from hydra.core.config_store import ConfigStore
from hydra.core.hydra_config import HydraConfig
from pathlib import Path
import gc

from utils.env import EnvConfig

from src.preprocessing import *
from src.models import *
from src.dataloaders import *
from src.utils import *
from src.optimizer import *
from src.train import *

WANDB_PROJECT_NAME = ""


####################
# Config 設定
####################
@dataclass
class ExpConfig:
    model_path: str = ""


class Config:
    env: EnvConfig = EnvConfig()
    exp: ExpConfig = ExpConfig()


# hydra用にdefaultを設定
cs = ConfigStore.instance()
cs.store(name="default", group="env", node=EnvConfig)
cs.store(name="default", group="exp", node=ExpConfig)


# --main
@hydra.main(version_base=None, config_path=".", config_name="config")
def main(cfg: Config):
    print(cfg)


if __name__ == "__main__":
    main()
