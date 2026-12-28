"""Local REMUS chat with explicit, user-approved learning."""
import argparse
import subprocess
import sys
from pathlib import Path

from remus.inference.generate import load, generate
from remus.knowledge import search_knowledge

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--checkpoint", default="checkpoints/latest.pt")
p.add_argument("--tokenizer", default="artifacts/tokenizer.json")
a = p.parse_args()
model, tok, dev = load(a.checkpoint, a.tokenizer)

HELP = """
Commands:
  /teach   Add a question and your approved ideal answer to REMUS's learning queue.
  /train   Rebuild the tiny model from all local training text and approved examples.
  /help    Show these commands.
  /exit    Quit.
Learning is opt-in: ordinary chats are not saved.
"""
print("REMUS local chat. Type /help for commands.")
while True:
    try:
        q = input("\nYou: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nREMUS session ended.")
        break
    if not q:
        continue
    if q == "/exit":
        break
    if q == "/help":
        print(HELP)
        continue
    if q == "/teach":
        question = input("Example question: ").strip()
        answer = input("Your ideal REMUS answer: ").strip()
        if question and answer:
            subprocess.check_call([
                sys.executable, "scripts/add_knowledge.py",
                "--question", question, "--answer", answer
            ], cwd=ROOT)
            print("Saved to the local approved-learning queue. It is not trained yet; run /train.")
        else:
            print("Skipped: both fields are required.")
        continue
    if q == "/train":
        confirm = input("Retrain the tiny model from local text? This replaces its current checkpoint. Type TRAIN to confirm: ")
        if confirm != "TRAIN":
            print("Training cancelled.")
            continue
        subprocess.check_call([sys.executable, "scripts/prepare_data.py"], cwd=ROOT)
        subprocess.check_call([
            sys.executable, "scripts/train_tokenizer.py",
            "--input", "data/train.txt", "--output", "artifacts/tokenizer.json",
            "--vocab-size", "600"
        ], cwd=ROOT)
        subprocess.check_call([
            sys.executable, "scripts/train.py",
            "--config", "configs/tiny.yaml", "--data", "data/train.txt"
        ], cwd=ROOT)
        model, tok, dev = load(a.checkpoint, a.tokenizer)
        print("Retraining finished. REMUS reloaded its new local checkpoint.")
        continue
    notes = search_knowledge(q, limit=2)
    if notes:
        refs = "\\n".join("[Local source: " + n["source"] + "] " + n["text"] for n in notes)
        prompt = "Reference notes (use only if relevant):\\n" + refs + "\\nQuestion: " + q + "\\nAnswer:"
    else:
        prompt = q
    print("REMUS:", generate(model, tok, dev, prompt))
