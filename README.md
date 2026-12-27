# REMUS AI

An independent language-model research project built from scratch: custom byte-level BPE tokenizer, randomly initialized decoder-only Transformer, training loop, checkpoints, and local generation. No pretrained weights and no hosted AI APIs.

> The first model is a tiny research baseline, not a GPT-class assistant. An 8 GB RAM laptop can run tests and small CPU experiments; serious large-scale training requires substantial GPU compute and a large, legally sourced corpus.

## Windows setup
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Add licensed UTF-8 .txt files to `data/raw/`, then:
```powershell
python scripts\prepare_data.py
python scripts\train_tokenizer.py --input data\train.txt --output artifacts\tokenizer.json --vocab-size 2000
python scripts\train.py
python scripts\chat.py
```
PyTorch is used as a tensor/autograd framework, not as a pretrained model. Run tests with `python -m pytest`.
