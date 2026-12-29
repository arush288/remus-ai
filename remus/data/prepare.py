"""Prepare REMUS training text from plain-text and PDF source files."""
from pathlib import Path


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "PDF support needs pypdf. Start REMUS once with internet access so it can install pypdf."
        ) from exc

    reader = PdfReader(str(path))
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(f"[{path.name} — page {number}]\n{text}")
    if not pages:
        raise ValueError(
            f"No selectable text found in {path.name}. Scanned/image-only PDFs need OCR, which REMUS does not currently include."
        )
    return "\n\n".join(pages)


def collect_text(folder="data/raw", out="data/train.txt"):
    root = Path(folder)
    output = Path(out)
    extracted_root = Path("data/extracted_pdf")
    texts = []
    processed = 0
    pdf_count = 0
    errors = []

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        try:
            if suffix == ".txt":
                content = path.read_text(encoding="utf-8", errors="replace").strip()
            elif suffix == ".pdf":
                content = _read_pdf(path).strip()
                relative = path.relative_to(root).with_suffix(".txt")
                extracted_path = extracted_root / relative
                extracted_path.parent.mkdir(parents=True, exist_ok=True)
                extracted_path.write_text(content, encoding="utf-8")
                pdf_count += 1
            else:
                continue
            if content:
                texts.append(f"\n\n===== SOURCE: {path.name} =====\n\n{content}")
                processed += 1
        except Exception as exc:
            errors.append(f"{path}: {exc}")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n\n".join(texts), encoding="utf-8")
    print(f"[data] Read {processed} source files, including {pdf_count} PDFs.")
    if errors:
        for error in errors:
            print(f"[data] Skipped: {error}")
    return processed, sum(map(len, texts))
