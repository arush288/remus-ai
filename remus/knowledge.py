"""Dependency-free retrieval over approved local training and knowledge text."""
from pathlib import Path
import re, json

ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_DIRS = (ROOT / "data" / "knowledge", ROOT / "data" / "raw")
INDEX_PATH = ROOT / "artifacts" / "knowledge_index.jsonl"

def tokens(text):
    return re.findall(r"[a-z0-9_]+", text.lower())

def rebuild_index():
    rows = []
    seen = set()
    for directory in KNOWLEDGE_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".txt", ".md"}:
                continue
            try:
                raw = path.read_text(encoding="utf-8")
            except (UnicodeError, OSError):
                continue
            words = raw.split()
            # Overlapping windows preserve useful context without making huge prompts.
            for start in range(0, len(words), 120):
                chunk = " ".join(words[start:start + 160]).strip()
                if len(chunk) < 60:
                    continue
                key = re.sub(r"\s+", " ", chunk).lower()
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"source": str(path.relative_to(ROOT)), "text": chunk})
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with INDEX_PATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)

def search_qa(query, limit=1):
    """Return concise answers from explicit Q:/A: training examples."""
    query_terms = set(tokens(query))
    stop = {"what", "why", "how", "can", "could", "would", "the", "and", "for", "you", "are", "is", "a", "an", "to", "of", "in", "on", "me", "tell", "explain"}
    query_terms -= stop
    if not query_terms:
        return []
    matches = []
    for directory in KNOWLEDGE_DIRS:
        if not directory.exists():
            continue
        for path in directory.rglob("*.txt"):
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeError):
                continue
            question = None
            for line in lines:
                stripped = line.strip()
                if stripped.startswith("Q:"):
                    question = stripped[2:].strip()
                elif stripped.startswith("A:") and question:
                    answer = stripped[2:].strip()
                    q_terms = set(tokens(question)) - stop
                    overlap = len(query_terms & q_terms)
                    # Score by coverage of the user's meaningful terms and the stored question.
                    score = overlap / max(1, len(query_terms | q_terms))
                    coverage = overlap / max(1, len(query_terms))
                    if overlap and (score >= 0.20 or coverage >= 0.60):
                        matches.append((coverage + score, answer, question, str(path.relative_to(ROOT))))
                    question = None
    matches.sort(key=lambda item: item[0], reverse=True)
    if not matches:
        return []
    best = matches[0]
    # Avoid confidently returning an unrelated answer for a weak lexical match.
    if best[0] < 0.65:
        return []
    return [{"answer": best[1], "question": best[2], "source": best[3]}]


def search_knowledge(query, limit=3):
    if not INDEX_PATH.exists():
        return []
    terms = set(tokens(query))
    stop = {"what", "why", "how", "can", "could", "would", "the", "and", "for", "you", "are", "is", "a", "an", "to", "of", "in", "on", "me", "tell", "explain"}
    terms -= stop
    if not terms:
        return []
    scored = []
    with INDEX_PATH.open(encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            words = tokens(row.get("text", ""))
            counts = {term: words.count(term) for term in terms}
            score = sum(min(count, 3) for count in counts.values()) / max(1, len(terms))
            if score:
                scored.append((score, row))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [row for score, row in scored[:limit] if score >= 0.25]
