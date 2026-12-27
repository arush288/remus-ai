import argparse
from remus.data.prepare import collect_text
p=argparse.ArgumentParser(); p.add_argument("--input",default="data/raw"); p.add_argument("--output",default="data/train.txt"); a=p.parse_args(); print(collect_text(a.input,a.output))
