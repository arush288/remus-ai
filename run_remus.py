"""One-click Windows bootstrap. No pretrained model or hosted AI API."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = ROOT / ".venv" / "Scripts" / "python.exe"
WHEELHOUSE = ROOT / ".packages" / "wheels"
SETTINGS = ROOT / "settings.json"


def fast_download_enabled():
    """Fast mode can be switched off in settings.json."""
    import json
    if not SETTINGS.exists():
        return True
    try:
        return bool(json.loads(SETTINGS.read_text(encoding="utf-8")).get("fast_download", True))
    except (OSError, ValueError):
        print("[REMUS] Could not read settings.json; using fast download defaults.")
        return True


def run(args):
    # Make the repository package importable even when a file inside scripts/
    # is executed directly (Python otherwise puts scripts/ first on sys.path).
    env = os.environ.copy()
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + existing if existing else "")
    # Execute project scripts through a bootstrap that explicitly adds the
    # repository root to sys.path before the target script imports remus.
    # This also works on Windows when a downloaded ZIP is launched directly.
    if args and args[0].endswith(".py") and not args[0].startswith("-"):
        script = (ROOT / args[0]).resolve()
        bootstrap = (
            "import runpy,sys; "
            "sys.path.insert(0, " + repr(str(ROOT)) + "); "
            "sys.argv = " + repr(args) + "; "
            "runpy.run_path(" + repr(str(script)) + ", run_name='__main__')"
        )
        subprocess.check_call([str(PY), "-c", bootstrap], cwd=ROOT, env=env)
    else:
        subprocess.check_call([str(PY), *args], cwd=ROOT, env=env)


def main():
    if not PY.exists():
        raise SystemExit("Run REMUS using RUN_REMUS.bat from the project folder.")

    # Check the actual environment every launch. Do not upgrade pip or reinstall
    # packages that are already present.
    check = subprocess.run(
        [str(PY), "-c", "import torch, yaml"],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if check.returncode != 0:
        WHEELHOUSE.mkdir(parents=True, exist_ok=True)
        wheels = list(WHEELHOUSE.glob("*.whl"))
        if not wheels:
            print("\n[REMUS] Preparing its local package cache (first run only).")
            print("[REMUS] PyTorch is about 124 MB; it will be kept in .packages/wheels.")
            # pip downloads the large wheel with streaming enabled. Fast mode uses
            # a longer connection timeout, fewer retries, and visible progress.
            # Actual throughput still depends on the network and PyPI mirror.
            download_args = ["-m", "pip", "--disable-pip-version-check", "download", "--only-binary=:all:", "--dest", str(WHEELHOUSE), "--progress-bar", "on"]
            if fast_download_enabled():
                print("[REMUS] Fast download mode: ON")
                download_args += ["--timeout", "45", "--retries", "2"]
            else:
                print("[REMUS] Fast download mode: OFF")
                download_args += ["--timeout", "15", "--retries", "5"]
            run(download_args + ["-r", "requirements.txt"])
        else:
            print("\n[REMUS] Reusing the downloaded package cache.")
        print("[REMUS] Installing from the local cache; no second download is needed.")
        run(["-m", "pip", "install", "--no-index", "--find-links", str(WHEELHOUSE), "-r", "requirements.txt"])
    else:
        print("[REMUS] Runtime dependencies already installed; skipping downloads.")

    checkpoint = ROOT / "checkpoints" / "latest.pt"
    tokenizer = ROOT / "artifacts" / "tokenizer.json"
    corpus = ROOT / "data" / "train.txt"
    if not checkpoint.exists() or not tokenizer.exists():
        print("\n[REMUS] No trained local checkpoint found.")
        print("[REMUS] Preparing a tiny from-scratch demonstration model.")
        print("[REMUS] This is a learning demo, not a capable general assistant.")
        run(["scripts/prepare_data.py"])
        if not corpus.exists() or corpus.stat().st_size < 500:
            raise SystemExit("Training text is missing. Add UTF-8 .txt files in data/raw/.")
        run([
            "scripts/train_tokenizer.py", "--input", "data/train.txt",
            "--output", "artifacts/tokenizer.json", "--vocab-size", "600"
        ])
        run(["scripts/train.py", "--config", "configs/tiny.yaml", "--data", "data/train.txt"])

    print("\n[REMUS] Starting local text generation. Type /exit to close.")
    run(["scripts/chat.py"])


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        print(f"\n[REMUS] A setup or training command failed (exit {e.returncode}).")
        print("[REMUS] Fix the message immediately above, then run RUN_REMUS.bat again.")
        input("Press Enter to close...")
    except Exception as e:
        print(f"\n[REMUS] Startup error: {e}")
        input("Press Enter to close...")
