"""One-click Windows bootstrap. Uses no pretrained model or hosted AI API."""
import os, subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PY=ROOT/".venv"/"Scripts"/"python.exe"
def run(args):
    subprocess.check_call([str(PY),*args],cwd=ROOT)
def main():
    if not PY.exists():
        raise SystemExit("Run REMUS using RUN_REMUS.bat from the project folder.")
    marker=ROOT/".venv"/".remus_deps_ready"
    if not marker.exists():
        print("\n[REMUS] Installing its runtime automatically (first launch only)...")
        run(["-m","pip","install","--upgrade","pip"])
        run(["-m","pip","install","-r","requirements.txt"])
        marker.write_text("ready",encoding="utf8")
    checkpoint=ROOT/"checkpoints"/"latest.pt"
    tokenizer=ROOT/"artifacts"/"tokenizer.json"
    corpus=ROOT/"data"/"train.txt"
    if not checkpoint.exists() or not tokenizer.exists():
        print("\n[REMUS] No trained local checkpoint found.")
        print("[REMUS] Preparing a tiny from-scratch demonstration model.")
        print("[REMUS] This is a learning demo, not a capable general assistant.")
        run(["scripts/prepare_data.py"])
        if not corpus.exists() or corpus.stat().st_size < 500:
            raise SystemExit("Training text is missing. Add UTF-8 .txt files in data/raw/.")
        run(["scripts/train_tokenizer.py","--input","data/train.txt","--output","artifacts/tokenizer.json","--vocab-size","600"])
        run(["scripts/train.py","--config","configs/tiny.yaml","--data","data/train.txt"])
    print("\n[REMUS] Starting local text generation. Type /exit to close.")
    run(["scripts/chat.py"])
if __name__=="__main__":
    try: main()
    except subprocess.CalledProcessError as e:
        print(f"\n[REMUS] A setup or training command failed (exit {e.returncode}).")
        raise
