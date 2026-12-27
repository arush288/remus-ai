import json
from collections import Counter
class BPETokenizer:
    def __init__(self,merges=None):
        self.merges=list(merges or []); self._build()
    def _build(self):
        self.ranks={p:i for i,p in enumerate(self.merges)}
        self.vocab={bytes([i]):i+4 for i in range(256)}
        for i,(a,b) in enumerate(self.merges): self.vocab[a+b]=260+i
        self.inverse={v:k for k,v in self.vocab.items()}
    @property
    def vocab_size(self): return 260+len(self.merges)
    def _merge(self,s):
        while len(s)>1:
            choices=[(self.ranks.get((s[i],s[i+1]),10**12),i) for i in range(len(s)-1)]
            rank,i=min(choices)
            if rank==10**12: break
            s=s[:i]+[s[i]+s[i+1]]+s[i+2:]
        return s
    def encode(self,text): return [self.vocab[x] for x in self._merge([bytes([b]) for b in text.encode("utf-8")])]
    def decode(self,ids): return b"".join(self.inverse[int(i)] for i in ids if int(i) in self.inverse).decode("utf-8",errors="replace")
    @classmethod
    def train(cls,texts,vocab_size=1000,min_frequency=2):
        obj=cls(); seqs=[[bytes([b]) for b in t.encode("utf-8")] for t in texts]
        for _ in range(max(0,vocab_size-260)):
            counts=Counter(pair for s in seqs for pair in zip(s,s[1:]))
            if not counts: break
            pair,n=counts.most_common(1)[0]
            if n<min_frequency: break
            obj.merges.append(pair); new=[]
            for s in seqs:
                out=[]; i=0
                while i<len(s):
                    if i+1<len(s) and (s[i],s[i+1])==pair: out.append(s[i]+s[i+1]); i+=2
                    else: out.append(s[i]); i+=1
                new.append(out)
            seqs=new
        obj._build(); return obj
    def save(self,path):
        with open(path,"w",encoding="utf8") as f: json.dump([[a.hex(),b.hex()] for a,b in self.merges],f)
    @classmethod
    def load(cls,path):
        with open(path,encoding="utf8") as f: return cls([(bytes.fromhex(a),bytes.fromhex(b)) for a,b in json.load(f)])
