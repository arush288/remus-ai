import argparse
from remus.inference.generate import load,generate
p=argparse.ArgumentParser(); p.add_argument("--checkpoint",default="checkpoints/latest.pt"); p.add_argument("--tokenizer",default="artifacts/tokenizer.json"); a=p.parse_args(); model,tok,dev=load(a.checkpoint,a.tokenizer); print("REMUS local generation — /exit to quit")
while True:
 try: q=input("\nYou: ")
 except (EOFError,KeyboardInterrupt): break
 if q.strip()=="/exit": break
 print("REMUS:",generate(model,tok,dev,q))
