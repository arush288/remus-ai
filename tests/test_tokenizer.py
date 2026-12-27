from remus.tokenizer import BPETokenizer
def test_utf8_roundtrip():
 s="REMUS नमस्ते 世界"; t=BPETokenizer.train([s*4],300); assert t.decode(t.encode(s))==s
