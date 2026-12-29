# REMUS AI

REMUS is an independent language-model research project. It uses a custom byte-level BPE tokenizer and a randomly initialized decoder-only Transformer. It does not load pretrained model weights or call external AI APIs.

## One-click start (Windows)

1. Download or clone this repository.
2. Double-click **RUN_REMUS.bat**.
3. On the first launch, REMUS creates its own Python environment and installs its runtime automatically. It then trains a tiny demonstration model from the included starter text and opens the local chat.

Python 3.14 x64 is supported by the pinned PyTorch runtime. Python must be available through the Windows `py` launcher. The first launch downloads PyTorch (about 124 MB) and its small dependencies into `.packages/wheels/`, then installs from that local cache. Later launches reuse the cache and environment; the wheel is not downloaded again. The cache is intentionally excluded from Git.

## Important hardware and training facts

- The included tiny model is only a software demonstration. Its first-run training does not create a capable general assistant.
- The `configs/1b.yaml` file describes an approximately 1B-parameter architecture target; `configs/3b.yaml` describes the older 3B target. Both are specifications, **not trained weights**. The trainer deliberately refuses research-scale configs on the current laptop to prevent accidental memory exhaustion.
- A 1B model also cannot realistically be trained from scratch on a Ryzen 5 / Vega 8 / 8 GB RAM laptop. Training at that scale needs high-memory accelerators, substantial storage, and a large legally sourced dataset.
- REMUS has not been trained to GPT/Claude/Codex capability. The current release does not yet implement general-purpose laptop control.

## Manual developer commands

The one-click launcher handles environment setup. For development, its equivalent commands are:
```powershell
python scripts/prepare_data.py
python scripts/train_tokenizer.py --input data/train.txt
python scripts/train.py
python scripts/chat.py
```

Add your own or properly licensed UTF-8 `.txt` files and text-based `.pdf` files to `data/raw/`. REMUS extracts selectable PDF text into `data/extracted_pdf/`, includes it in `data/train.txt` during `/train`, and adds it to local retrieval. Scanned/image-only PDFs are not OCR-processed yet. Run tests with `python -m pytest`.


## Approved conversation learning

REMUS cannot access ChatGPT's private model weights, hidden reasoning, or your account history. It also does not send your chats to an external AI service. To transfer useful examples, add only text you have permission to use to `data/raw/`, or use the local chat commands:

- `/teach` asks you for a sample question and the ideal answer. Only this explicitly approved example is saved.
- `/train` rebuilds the small model and tokenizer using local text plus approved examples. You must confirm before the existing tiny checkpoint is replaced.
- Normal conversations are not automatically recorded. This avoids silently collecting private information or training on incorrect model outputs.
- PDF learning uses selectable text extracted locally with `pypdf`; scanned PDFs without an embedded text layer need OCR and are currently skipped with a clear message.

This is a simple from-scratch next-token training loop, not instant learning or a ChatGPT connection. Re-training starts a new tiny model from random initialization; it is not incremental fine-tuning yet, and the tiny demo can still produce poor answers. Keep a backup of any checkpoint you want to preserve. The 3B config remains a research target, not a laptop training option.

## Next engineering stages

1. Add checkpoint-resume training so new data can improve an existing model rather than restarting it.
2. Add evaluation on a held-out set to check whether learning actually helps.
3. Add a permission-based local workspace agent with explicit approval for file edits and commands.
4. Scale model size only when suitable accelerator hardware and a large, licensed corpus are available.


## Download settings

`settings.json` controls first-run package downloading. Set `fast_download` to `true` for visible pip progress and a longer connection timeout with fewer retries, or `false` for more patient retries on unstable connections. This does not increase your internet connection speed; PyTorch is still one large package and the actual rate depends on your network and package mirror. Once downloaded, the wheel is reused from `.packages/wheels/`.
