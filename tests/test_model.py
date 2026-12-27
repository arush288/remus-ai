import torch
from remus.config import ModelConfig
from remus.model import RemusTransformer
def test_forward():
 m=RemusTransformer(ModelConfig(300,16,1,1,16,0)); x=torch.randint(0,300,(2,16)); y,l=m(x,x); assert y.shape==(2,16,300) and torch.isfinite(l)
