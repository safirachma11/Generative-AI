import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import pdfplumber


@dataclass
class DocumentChunk:
    text: str
    source: str
    page: Optional[int]
    chunk_index: int
    char_start: int
    char_end: int
    doc_id: str = field(init=False)

    def __post_init__(self):
        self.doc_id = hashlib.md5(
            f"{self.source}_{self.chunk_index}".encode()
        ).hexdigest()[:12]


def load_pdf(path: str | Path) -> list[tuple[str, int]]:
    """Extract (text, page_number) tuples from a PDF."""
    pages = []
    with pdfplumber.open(str(path)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            text = text.strip()
            if text:
                pages.append((text, i))
    return pages


def load_text(path: str | Path) -> list[tuple[str, int]]:
    """Load a plain-text or markdown file as a single page."""
    text = Path(path).read_text(encoding="utf-8", errors="ignore").strip()
    return [(text, 1)] if text else []


def chunk_page(
    text: str,
    source: str,
    page: int,
    start_index: int = 0,
    chunk_size: int = 800,
    overlap: int = 100,
) -> list[DocumentChunk]:
    """Split a page's text into overlapping chunks."""
    chunks = []
    idx = start_index

    paragraphs = [p.strip() for p in re.split(r'\n{2,}', text) if p.strip()]
    current = ""
    current_start = 0

    for para in paragraphs:
        candidate = (current + "\n\n" + para).strip() if current else para
        if len(candidate) > chunk_size and current:
            chunks.append(DocumentChunk(
                text=current.strip(),
                source=source,
                page=page,
                chunk_index=idx,
                char_start=current_start,
                char_end=current_start + len(current),
            ))
            idx += 1

            overlap_text = current[-overlap:] if len(current) > overlap else current
            current = (overlap_text + "\n\n" + para).strip()
            current_start += len(current) - len(overlap_text)
        else:
            current = candidate

    if current.strip():
        chunks.append(DocumentChunk(
            text=current.strip(),
            source=source,
            page=page,
            chunk_index=idx,
            char_start=current_start,
            char_end=current_start + len(current),
        ))

    return chunks


def ingest_file(
    path: str | Path,
    chunk_size: int = 800,
    overlap: int = 100,
    source_name: Optional[str] = None,
) -> list[DocumentChunk]:
    """Load and chunk any supported file type."""
    path = Path(path)
    suffix = path.suffix.lower()
    display_source = source_name or path.name

    if suffix == ".pdf":
        pages = load_pdf(path)
    elif suffix in (".txt", ".md"):
        pages = load_text(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}. Use .pdf, .txt, or .md")

    all_chunks: list[DocumentChunk] = []
    for text, page_num in pages:
        new_chunks = chunk_page(
            text=text,
            source=display_source,
            page=page_num,
            start_index=len(all_chunks),
            chunk_size=chunk_size,
            overlap=overlap,
        )
        all_chunks.extend(new_chunks)

    return all_chunks
