"""Memory-conscious CPU training with resumable, atomic checkpoints."""
import math
import random
import shutil
from pathlib import Path

import torch
import yaml

from remus.config import ModelConfig
from remus.model import RemusTransformer
from remus.tokenizer import BPETokenizer


def train(config_path="configs/tiny.yaml", data_path="data/train.txt",
          tokenizer_path="artifacts/tokenizer.json"):
    with open(config_path, encoding="utf8") as handle:
        c = yaml.safe_load(handle)
    # Refuse research-scale configs before allocating model tensors.
    if not c.get("training_enabled", True):
        raise SystemExit("This architecture is a research specification, not a laptop training recipe. Training is disabled for the current 8 GB RAM CPU setup.")
    random.seed(c["seed"])
    torch.manual_seed(c["seed"])

    # Keep this laptop-friendly configuration on CPU unless explicitly changed.
    dev = torch.device("cpu") if c.get("safe_cpu", True) else torch.device(
        "cuda" if c["device"] == "auto" and torch.cuda.is_available()
        else "cpu" if c["device"] == "auto" else c["device"]
    )
    tok = BPETokenizer.load(tokenizer_path)
    mc = ModelConfig(vocab_size=tok.vocab_size, **c["model"])
    model = RemusTransformer(mc).to(dev)

    ids = torch.tensor(tok.encode(Path(data_path).read_text(encoding="utf8")),
                       dtype=torch.long)
    split = int(len(ids) * c["data"]["train_split"])
    tr, va = ids[:split], ids[split:]
    if len(ids) < mc.block_size + 3:
        raise ValueError("Corpus too short; add more approved text or reduce block_size.")
    if len(va) < mc.block_size + 2:
        va = tr

    def batch(src):
        starts = torch.randint(
            len(src) - mc.block_size - 1,
            (c["data"]["batch_size"],)
        )
        x = torch.stack([src[i:i + mc.block_size] for i in starts]).to(dev)
        y = torch.stack([src[i + 1:i + mc.block_size + 1] for i in starts]).to(dev)
        return x, y

    t = c["training"]
    save_dir = Path(t["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = save_dir / "latest.pt"
    backup = save_dir / "latest.before-resume.pt"

    # Resume only when tokenizer/model dimensions match. Never overwrite the
    # previous checkpoint until its one-time backup has been made.
    start_step = 0
    resumed = False
    state = None
    if checkpoint.exists():
        try:
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if state.get("config") == mc.__dict__:
                model.load_state_dict(state["model"])
                start_step = int(state.get("step", -1)) + 1
                resumed = True
                print(f"[train] Resuming existing REMUS weights from step {start_step}.")
                if not backup.exists():
                    shutil.copy2(checkpoint, backup)
            else:
                print("[train] Existing checkpoint has a different model shape; starting a fresh run.")
        except Exception as exc:
            print(f"[train] Could not resume checkpoint ({exc}); starting a fresh run.")

    opt = torch.optim.AdamW(
        model.parameters(), lr=t["learning_rate"],
        weight_decay=t["weight_decay"]
    )
    if resumed and isinstance(state, dict) and "optimizer" in state:
        try:
            opt.load_state_dict(state["optimizer"])
        except (KeyError, ValueError):
            pass

    def save(step):
        tmp = checkpoint.with_suffix(".pt.tmp")
        torch.save({
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "config": mc.__dict__,
            "step": step,
        }, tmp)
        tmp.replace(checkpoint)

    model.train()
    end_step = start_step + int(t["max_steps"])
    print(f"[train] CPU-safe run: {t['max_steps']} additional steps; Ctrl+C stops safely.")
    last_step = start_step - 1
    try:
        for step in range(start_step, end_step):
            if step % t["eval_interval"] == 0:
                model.eval()
                with torch.no_grad():
                    loss = sum(model(*batch(va))[1].item()
                               for _ in range(t["eval_batches"])) / t["eval_batches"]
                model.train()
                print(f"step {step} validation_loss={loss:.4f}")
                save(step)

            warm = t["warmup_steps"]
            progress = max(0, step - start_step)
            lr = t["learning_rate"] * min(1.0, (progress + 1) / max(1, warm))
            for group in opt.param_groups:
                group["lr"] = max(t["min_learning_rate"], lr)

            x, y = batch(tr)
            _, loss = model(x, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            last_step = step
            if (step + 1) % t["eval_interval"] == 0:
                save(step)
    except KeyboardInterrupt:
        print("\n[train] Stop requested; saving the latest safe checkpoint.")
    finally:
        if last_step >= start_step:
            save(last_step)
    print(f"[train] Checkpoint saved: {checkpoint}")
    print("[train] Training run finished. This improves next-token pattern learning, not guaranteed general answering.")
