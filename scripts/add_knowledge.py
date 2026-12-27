"""Append user-approved prompt/answer examples to the local training corpus."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "data" / "raw" / "approved_conversations.txt"

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--question", required=True)
parser.add_argument("--answer", required=True)
args = parser.parse_args()

question = args.question.strip()
answer = args.answer.strip()
if not question or not answer:
    raise SystemExit("Question and answer must both contain text.")
if len(question) > 4000 or len(answer) > 8000:
    raise SystemExit("Example is too long (limits: 4,000 question / 8,000 answer characters).")
TARGET.parent.mkdir(parents=True, exist_ok=True)
with TARGET.open("a", encoding="utf-8") as f:
    f.write(f"\n\nUser: {question}\nREMUS: {answer}\n")
print(f"Approved example saved locally: {TARGET.relative_to(ROOT)}")
