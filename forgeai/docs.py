"""Document loading, folder inspection and section-aware chunking."""
from __future__ import annotations

import csv
import json
import re
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

SUPPORTED = {".txt", ".md", ".pdf", ".csv", ".json", ".docx"}


@dataclass
class Document:
    doc_id: str
    path: str
    kind: str
    text: str
    sections: list = field(default_factory=list)  # [(heading, body)]
    rows: list = field(default_factory=list)  # CSV rows as dicts
    columns: list = field(default_factory=list)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    heading: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("pypdf is required for PDF files: pip install pypdf") from exc
    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _read_docx(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf-8", errors="ignore")
    xml = re.sub(r"</w:p>", "\n", xml)
    return re.sub(r"<[^>]+>", "", xml)


_HEADING_RE = re.compile(r"^(#{1,6}\s+.+|(\d+(\.\d+)*\.?|[IVX]+\.)\s+[A-Z][^.!?]{2,80}|[A-Z][A-Z0-9 &/,\-()]{3,80})$")


def _is_heading(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 90 or s.endswith((".", ",", ";", ":")) and not s.startswith("#"):
        return False
    return bool(_HEADING_RE.match(s))


def _sections(text: str, default: str) -> list:
    sections, heading, buf = [], default, []
    for line in text.splitlines():
        if _is_heading(line):
            if any(b.strip() for b in buf):
                sections.append((heading, "\n".join(buf).strip()))
            heading, buf = line.strip().lstrip("#").strip(), []
        else:
            buf.append(line)
    if any(b.strip() for b in buf):
        sections.append((heading, "\n".join(buf).strip()))
    return sections or [(default, text.strip())]


def load_folder(folder: str | Path) -> list[Document]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Document folder not found: {folder}")
    docs = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED):
        rel = path.relative_to(folder).as_posix()
        ext = path.suffix.lower()
        title = path.stem.replace("_", " ").replace("-", " ").title()
        if ext == ".csv":
            with open(path, newline="", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                rows = [dict(r) for r in reader]
                cols = reader.fieldnames or []
            text = "\n".join("; ".join(f"{k}: {v}" for k, v in r.items()) for r in rows)
            docs.append(Document(rel, str(path), "csv", text, [(title, text)], rows, list(cols)))
            continue
        if ext == ".pdf":
            text = _read_pdf(path)
        elif ext == ".docx":
            text = _read_docx(path)
        elif ext == ".json":
            text = json.dumps(json.loads(path.read_text(encoding="utf-8")), indent=1)
        else:
            text = path.read_text(encoding="utf-8", errors="ignore")
        text = re.sub(r"[ \t]+", " ", text)
        docs.append(Document(rel, str(path), ext.lstrip("."), text, _sections(text, title)))
    if not docs:
        raise ValueError(f"No supported documents ({', '.join(sorted(SUPPORTED))}) in {folder}")
    return docs


def inspect_folder(docs: list[Document]) -> dict:
    """Compact, model-friendly summary of what the knowledge folder contains."""
    files = []
    for d in docs:
        entry = {"file": d.doc_id, "type": d.kind, "words": len(d.text.split())}
        if d.kind == "csv":
            entry["columns"] = d.columns
            entry["rows"] = len(d.rows)
            entry["sample_row"] = d.rows[0] if d.rows else {}
        else:
            entry["headings"] = [h for h, _ in d.sections][:25]
        files.append(entry)
    return {"file_count": len(docs), "files": files}


def summary_text(summary: dict, max_chars: int = 3500) -> str:
    lines = []
    for f in summary["files"]:
        if f["type"] == "csv":
            lines.append(f"- {f['file']} (CSV table, {f['rows']} rows; columns: {', '.join(f['columns'])})")
        else:
            lines.append(f"- {f['file']} ({f['type']}, {f['words']} words; sections: {'; '.join(f['headings'][:15])})")
    return "\n".join(lines)[:max_chars]


def chunk_documents(docs: list[Document], chunk_size: int = 180, overlap: int = 40) -> list[Chunk]:
    """Section-aware sliding window (in words). CSV rows become one chunk each so a
    product or record is always retrievable as a unit."""
    chunks: list[Chunk] = []
    step = max(20, chunk_size - overlap)
    for d in docs:
        n = 0
        if d.kind == "csv":
            for r in d.rows:
                text = "; ".join(f"{k}: {v}" for k, v in r.items())
                chunks.append(Chunk(f"{d.doc_id}#r{n}", d.doc_id, "row", text))
                n += 1
            continue
        for heading, body in d.sections:
            words = body.split()
            if not words:
                continue
            start = 0
            while True:
                piece = " ".join(words[start:start + chunk_size])
                chunks.append(Chunk(f"{d.doc_id}#c{n}", d.doc_id, heading, f"{heading}: {piece}"))
                n += 1
                if start + chunk_size >= len(words):
                    break
                start += step
    return chunks
