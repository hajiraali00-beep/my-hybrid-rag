"""
DocumentProcessor
Parses PDF, DOCX, and plain-text / Markdown files into
uniform chunk dicts ready for indexing.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

CHUNK_SIZE = 512       # characters per chunk (approximate)
CHUNK_OVERLAP = 64     # overlap between consecutive chunks


# ── Low-level loaders ────────────────────────────────────────────────────────

def _load_pdf(path: str) -> List[Dict[str, Any]]:
    """Return list of {text, page} dicts."""
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise ImportError("Install PyMuPDF: pip install pymupdf") from exc

    doc = fitz.open(path)
    pages = []
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text")
        if text.strip():
            pages.append({"text": text, "page": page_num})
    doc.close()
    return pages


def _load_docx(path: str) -> List[Dict[str, Any]]:
    """Return list of {text, page} dicts (paragraphs grouped)."""
    try:
        from docx import Document
    except ImportError as exc:
        raise ImportError("Install python-docx: pip install python-docx") from exc

    doc = Document(path)
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    # Group into pseudo-pages of ~40 paragraphs
    page_size = 40
    pages = []
    for i in range(0, len(paragraphs), page_size):
        chunk_text = "\n".join(paragraphs[i : i + page_size])
        pages.append({"text": chunk_text, "page": (i // page_size) + 1})
    return pages


def _load_text(path: str) -> List[Dict[str, Any]]:
    """Return a single page for plain text / markdown."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        content = fh.read()
    # Split on blank lines into pseudo-paragraphs, then re-group
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", content) if p.strip()]
    page_size = 30
    pages = []
    for i in range(0, max(len(paragraphs), 1), page_size):
        chunk_text = "\n\n".join(paragraphs[i : i + page_size])
        pages.append({"text": chunk_text, "page": (i // page_size) + 1})
    return pages if pages else [{"text": content, "page": 1}]


# ── Text utilities ────────────────────────────────────────────────────────────

def _clean_text(text: str) -> str:
    """Normalise unicode, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_into_chunks(
    text: str, source: str, page: int, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> List[Dict[str, Any]]:
    """Sliding-window character chunker."""
    text = _clean_text(text)
    chunks: List[Dict[str, Any]] = []
    start = 0
    chunk_idx = 0

    while start < len(text):
        end = start + chunk_size
        snippet = text[start:end]

        # Try to break at sentence boundary
        if end < len(text):
            cut = max(
                snippet.rfind(". "),
                snippet.rfind(".\n"),
                snippet.rfind("? "),
                snippet.rfind("! "),
            )
            if cut > chunk_size // 2:
                snippet = snippet[: cut + 1]
                end = start + cut + 1

        if snippet.strip():
            chunks.append(
                {
                    "content": snippet.strip(),
                    "metadata": {
                        "source": source,
                        "page": page,
                        "chunk_index": chunk_idx,
                    },
                }
            )
            chunk_idx += 1

        start = end - overlap if end < len(text) else len(text)

    return chunks


# ── Public API ────────────────────────────────────────────────────────────────

class DocumentProcessor:
    """Parse a file and return a list of chunk dicts."""

    def process_file(self, file_path: str, display_name: str) -> List[Dict[str, Any]]:
        ext = Path(file_path).suffix.lower()

        if ext == ".pdf":
            pages = _load_pdf(file_path)
        elif ext in {".docx", ".doc"}:
            pages = _load_docx(file_path)
        elif ext in {".txt", ".md", ".markdown"}:
            pages = _load_text(file_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        all_chunks: List[Dict[str, Any]] = []
        for page_data in pages:
            chunks = _split_into_chunks(
                text=page_data["text"],
                source=display_name,
                page=page_data["page"],
            )
            all_chunks.extend(chunks)

        if not all_chunks:
            raise ValueError(f"No extractable text found in {display_name}")

        return all_chunks
