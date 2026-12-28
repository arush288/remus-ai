"""Dependency-free retrieval over user-provided local knowledge files."""
from pathlib import Path
import re, json
ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_DIR = ROOT / "data" / "knowledge"
INDEX_PATH = ROOT / "artifacts" / "knowledge_index.jsonl"
def tokens(text): return re.findall(r"[a-z0-9_]+", text.lower())
def rebuild_index():
    KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True); INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(KNOWLEDGE_DIR.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".txt", ".md"}: continue
        try: raw = path.read_text(encoding="utf-8")
        except (UnicodeError, OSError): continue
        for paragraph in re.split(r"\n\s*\n", raw):
            words = paragraph.strip().split()
            for start in range(0, len(words), 180):
                chunk = " ".join(words[start:start+220]).strip()
                if len(chunk) >= 80: rows.append({"source": str(path.relative_to(ROOT)), "text": chunk})
    with INDEX_PATH.open("w", encoding="utf-8") as f:
        for row in rows: f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)
def search_knowledge(query, limit=3):
    if not INDEX_PATH.exists(): return []
    terms = set(tokens(query)); scored = []
    if not terms: return []
    with INDEX_PATH.open(encoding="utf-8") as f:
        for line in f:
            try: row = json.loads(line)
            except json.JSONDecodeError: continue
            words = tokens(row.get("text", ""))
            score = sum(min(words.count(t), 3) for t in terms) / max(1, len(words) ** 0.5)
            if score: scored.append((score, row))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [row for _, row in scored[:limit]]
