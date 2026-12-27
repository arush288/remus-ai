import math,random
from pathlib import Path
import torch,yaml
from remus.config import ModelConfig
from remus.model import RemusTransformer
from remus.tokenizer import BPETokenizer
def train(config_path="configs/tiny.yaml",data_path="data/train.txt",tokenizer_path="artifacts/tokenizer.json"):
 c=yaml.safe_load(open(config_path,encoding="utf8")); random.seed(c["seed"]); torch.manual_seed(c["seed"])
 dev=torch.device("cuda" if c["device"]=="auto" and torch.cuda.is_available() else "cpu" if c["device"]=="auto" else c["device"])
 tok=BPETokenizer.load(tokenizer_path); mc=ModelConfig(vocab_size=tok.vocab_size,**c["model"]); model=RemusTransformer(mc).to(dev)
 ids=torch.tensor(tok.encode(Path(data_path).read_text(encoding="utf8")),dtype=torch.long); split=int(len(ids)*c["data"]["train_split"]); tr,va=ids[:split],ids[split:]
 if len(ids)<mc.block_size+3: raise ValueError("Corpus too short; add more text or reduce block_size")
 if len(va)<mc.block_size+2: va=tr
 def batch(src):
  starts=torch.randint(len(src)-mc.block_size-1,(c["data"]["batch_size"],)); x=torch.stack([src[i:i+mc.block_size] for i in starts]).to(dev); y=torch.stack([src[i+1:i+mc.block_size+1] for i in starts]).to(dev); return x,y
 t=c["training"]; opt=torch.optim.AdamW(model.parameters(),lr=t["learning_rate"],weight_decay=t["weight_decay"]); Path(t["save_dir"]).mkdir(parents=True,exist_ok=True)
 for step in range(t["max_steps"]):
  if step%t["eval_interval"]==0 or step==t["max_steps"]-1:
   model.eval()
   with torch.no_grad(): loss=sum(model(*batch(va))[1].item() for _ in range(t["eval_batches"]))/t["eval_batches"]
   model.train(); print(f"step {step} validation_loss={loss:.4f}")
   torch.save({"model":model.state_dict(),"config":mc.__dict__,"step":step},Path(t["save_dir"])/"latest.pt")
  warm=t["warmup_steps"]; lr=t["learning_rate"]*(step+1)/max(1,warm) if step<warm else t["min_learning_rate"]+(t["learning_rate"]-t["min_learning_rate"])*.5*(1+math.cos(math.pi*(step-warm)/max(1,t["max_steps"]-warm)))
  for g in opt.param_groups:g["lr"]=lr
  x,y=batch(tr); _,loss=model(x,y); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),t["grad_clip"]); opt.step()
 print("Training complete; checkpoint saved.")
