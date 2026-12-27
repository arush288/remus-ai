import torch
from torch import nn
from torch.nn import functional as F
from remus.config import ModelConfig
class Attention(nn.Module):
    def __init__(self,c):
        super().__init__(); self.h=c.n_head; self.d=c.n_embd//c.n_head
        self.qkv=nn.Linear(c.n_embd,3*c.n_embd); self.proj=nn.Linear(c.n_embd,c.n_embd); self.drop=nn.Dropout(c.dropout)
        self.register_buffer("mask",torch.tril(torch.ones(c.block_size,c.block_size))[None,None],persistent=False)
    def forward(self,x):
        b,t,n=x.shape; q,k,v=self.qkv(x).split(n,dim=-1)
        shape=(b,t,self.h,self.d); q=q.view(shape).transpose(1,2); k=k.view(shape).transpose(1,2); v=v.view(shape).transpose(1,2)
        a=(q@k.transpose(-2,-1))*self.d**-0.5; a=a.masked_fill(self.mask[:,:,:t,:t]==0,float("-inf"))
        return self.drop(self.proj((self.drop(a.softmax(-1))@v).transpose(1,2).contiguous().view(b,t,n)))
class Block(nn.Module):
    def __init__(self,c):
        super().__init__(); self.n1=nn.LayerNorm(c.n_embd); self.n2=nn.LayerNorm(c.n_embd); self.attn=Attention(c)
        self.mlp=nn.Sequential(nn.Linear(c.n_embd,4*c.n_embd),nn.GELU(),nn.Linear(4*c.n_embd,c.n_embd),nn.Dropout(c.dropout))
    def forward(self,x): x=x+self.attn(self.n1(x)); return x+self.mlp(self.n2(x))
class RemusTransformer(nn.Module):
    def __init__(self,c:ModelConfig):
        super().__init__(); c.validate(); self.cfg=c
        self.token=nn.Embedding(c.vocab_size,c.n_embd); self.pos=nn.Embedding(c.block_size,c.n_embd); self.drop=nn.Dropout(c.dropout)
        self.blocks=nn.Sequential(*[Block(c) for _ in range(c.n_layer)]); self.norm=nn.LayerNorm(c.n_embd); self.head=nn.Linear(c.n_embd,c.vocab_size,bias=False); self.head.weight=self.token.weight
        self.apply(self.init_weights)
    def init_weights(self,m):
        if isinstance(m,(nn.Linear,nn.Embedding)): nn.init.normal_(m.weight,0,0.02)
        if isinstance(m,nn.Linear) and m.bias is not None: nn.init.zeros_(m.bias)
    def forward(self,idx,targets=None):
        b,t=idx.shape
        if t>self.cfg.block_size: raise ValueError("Input exceeds context length")
        p=torch.arange(t,device=idx.device); logits=self.head(self.norm(self.blocks(self.drop(self.token(idx)+self.pos(p)))))
        loss=F.cross_entropy(logits.reshape(-1,logits.size(-1)),targets.reshape(-1)) if targets is not None else None
        return logits,loss
    @torch.no_grad()
    def generate(self,idx,max_new_tokens=100,temperature=0.8,top_k=40):
        self.eval()
        for _ in range(max_new_tokens):
            logits,_=self(idx[:,-self.cfg.block_size:]); logits=logits[:,-1,:]/max(temperature,1e-5)
            if top_k:
                vals,_=torch.topk(logits,min(top_k,logits.size(-1))); logits[logits<vals[:,-1,None]]=-float("inf")
            idx=torch.cat((idx,torch.multinomial(logits.softmax(-1),1)),dim=1)
        return idx
