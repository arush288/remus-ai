# REMUS AI

REMUS is an independent language-model research project. It uses a custom byte-level BPE tokenizer and a randomly initialized decoder-only Transformer. It does not load pretrained model weights or call external AI APIs.

## One-click start (Windows)

1. Download or clone this repository.
2. Double-click **RUN_REMUS.bat**.
3. On the first launch, REMUS creates its own Python environment and installs its runtime automatically. It then trains a tiny demonstration model from the included starter text and opens the local chat.

Python 3.10+ must be installed and available through the Windows `py` launcher. Internet access is needed only for the first-time runtime installation. Later launches reuse the environment and checkpoint.

## Important hardware and training facts

- The included tiny model is only a software demonstration. Its first-run training does not create a capable general assistant.
- The `configs/3b.yaml` file describes an approximately 3B-parameter architecture target. It is a specification, **not trained weights**. Do not run it on an 8 GB RAM laptop.
- A 3B model cannot realistically be trained on a Ryzen 5 / Vega 8 / 8 GB RAM laptop. Training at that scale needs high-memory accelerators, substantial storage, and a large legally sourced dataset.
- REMUS has not been trained to GPT/Claude/Codex capability. The current release does not yet implement general-purpose laptop control.

## Manual developer commands

The one-click launcher handles environment setup. For development, its equivalent commands are:
```powershell
python scripts/prepare_data.py
python scripts/train_tokenizer.py --input data/train.txt
python scripts/train.py
python scripts/chat.py
```

Add your own or properly licensed UTF-8 text files to `data/raw/`. Run tests with `python -m pytest`.
