from dataclasses import dataclass
@dataclass
class ModelConfig:
    vocab_size:int
    block_size:int=64
    n_layer:int=2
    n_head:int=2
    n_embd:int=64
    dropout:float=0.1
    def validate(self):
        if self.vocab_size<260 or self.n_embd%self.n_head: raise ValueError("Invalid model dimensions or vocabulary")
