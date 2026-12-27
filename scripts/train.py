import argparse
from remus.training.trainer import train
p=argparse.ArgumentParser(); p.add_argument("--config",default="configs/tiny.yaml"); p.add_argument("--data",default="data/train.txt"); p.add_argument("--tokenizer",default="artifacts/tokenizer.json"); a=p.parse_args(); train(a.config,a.data,a.tokenizer)
