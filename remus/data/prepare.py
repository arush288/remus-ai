from pathlib import Path
def collect_text(folder,out):
    files=sorted(Path(folder).rglob("*.txt")); texts=[p.read_text(encoding="utf8",errors="replace").strip() for p in files]
    texts=[t for t in texts if t]; Path(out).parent.mkdir(parents=True,exist_ok=True); Path(out).write_text("\n\n".join(texts),encoding="utf8")
    return len(texts),sum(map(len,texts))
