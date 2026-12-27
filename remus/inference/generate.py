import torch
from remus.config import ModelConfig
from remus.model import RemusTransformer
from remus.tokenizer import BPETokenizer
def load(checkpoint,tokenizer_path):
 dev=torch.device("cuda" if torch.cuda.is_available() else "cpu"); tok=BPETokenizer.load(tokenizer_path); data=torch.load(checkpoint,map_location=dev,weights_only=False); cfg=ModelConfig(**data["config"]); model=RemusTransformer(cfg).to(dev); model.load_state_dict(data["model"]); model.eval(); return model,tok,dev
def generate(model,tok,dev,prompt,n=100):
 x=torch.tensor([tok.encode(prompt)],dtype=torch.long,device=dev); return tok.decode(model.generate(x,n)[0].tolist())
