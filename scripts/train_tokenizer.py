import argparse
from pathlib import Path
from remus.tokenizer import BPETokenizer
p=argparse.ArgumentParser(); p.add_argument("--input",required=True); p.add_argument("--output",default="artifacts/tokenizer.json"); p.add_argument("--vocab-size",type=int,default=2000); a=p.parse_args(); tok=BPETokenizer.train([Path(a.input).read_text(encoding="utf8")],a.vocab_size); Path(a.output).parent.mkdir(parents=True,exist_ok=True); tok.save(a.output); print("Tokenizer vocab:",tok.vocab_size)
