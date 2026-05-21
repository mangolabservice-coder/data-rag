"""
chunking.py — advanced document chunking strategies
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Frameworks used
───────────────
  LangChain       langchain-text-splitters
                    · RecursiveCharacterTextSplitter — splits on a priority
                      hierarchy of separators (paragraph → sentence → word)
                      until each chunk fits within CHUNK_SIZE

What's new vs. doc-agent
─────────────────────────
  doc-agent used LlamaIndex's default chunking (fixed size, 512 tokens).
  data-rag offers THREE configurable strategies, each suited to different
  content types:

  ┌───────────────┬────────────────────────────────────────────┬──────────────┐
  │ Strategy      │ How it splits                              │ Best for     │
  ├───────────────┼────────────────────────────────────────────┼──────────────┤
  │ recursive     │ Tries \n\n → \n → ". " → " " in order     │ General docs │
  │               │ until chunk fits size limit                │ (default)    │
  ├───────────────┼────────────────────────────────────────────┼──────────────┤
  │ semantic      │ Splits at blank lines (paragraphs), then   │ Technical    │
  │               │ merges small paragraphs to hit target size │ wikis, APIs  │
  ├───────────────┼────────────────────────────────────────────┼──────────────┤
  │ fixed         │ Simple sliding window of fixed char count  │ Dense prose, │
  │               │ with overlap — predictable chunk sizes     │ legal docs   │
  └───────────────┴────────────────────────────────────────────┴──────────────┘

  Chunking quality directly impacts retrieval recall. A poorly chunked corpus
  will have relevant information split across chunk boundaries, causing the
  retriever to miss answers even when the knowledge exists in the index.

  Rule of thumb:
    - Too small → context is incomplete, hallucination risk
    - Too large → semantic dilution, irrelevant content in context window
    - Overlapping chunks → prevents boundary-split information loss
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class Chunk:
    """A single indexable unit of text from a source document."""
    text:       str
    source:     str    # filename
    chunk_idx:  int    # position within the source document
    strategy:   str    # which chunking strategy produced this chunk
    char_count: int    # length in characters


StrategyName = Literal["recursive", "semantic", "fixed"]


# ── Strategy implementations ──────────────────────────────────────────────────

def _recursive_chunks(text: str, source: str, size: int, overlap: int) -> list[Chunk]:
    """
    LangChain RecursiveCharacterTextSplitter.
    Tries to split on paragraph breaks first, then sentences, then words.
    Preserves semantic units as much as possible within the size limit.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
        length_function=len,
    )
    pieces = splitter.split_text(text)
    return [
        Chunk(text=p, source=source, chunk_idx=i,
              strategy="recursive", char_count=len(p))
        for i, p in enumerate(pieces) if p.strip()
    ]


def _semantic_chunks(text: str, source: str, size: int) -> list[Chunk]:
    """
    Paragraph-aware chunking.
    1. Split on blank lines to get natural paragraphs.
    2. Merge consecutive paragraphs until the combined size exceeds `size`.
    3. Start a new chunk when the limit is hit.

    This preserves paragraph structure, which is valuable for technical docs
    where each paragraph covers one concept.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks:  list[Chunk] = []
    buffer:  list[str]   = []
    buf_len: int         = 0

    for para in paragraphs:
        if buf_len + len(para) > size and buffer:
            chunks.append(Chunk(
                text="\n\n".join(buffer), source=source,
                chunk_idx=len(chunks), strategy="semantic",
                char_count=buf_len,
            ))
            buffer, buf_len = [], 0
        buffer.append(para)
        buf_len += len(para)

    if buffer:
        chunks.append(Chunk(
            text="\n\n".join(buffer), source=source,
            chunk_idx=len(chunks), strategy="semantic",
            char_count=buf_len,
        ))
    return chunks


def _fixed_chunks(text: str, source: str, size: int, overlap: int) -> list[Chunk]:
    """
    Simple sliding-window fixed-size chunks.
    The most predictable strategy — every chunk is approximately `size`
    characters with `overlap` characters of shared context at boundaries.
    Predictability is useful for legal or financial documents where precise
    coverage matters more than semantic coherence.
    """
    chunks: list[Chunk] = []
    step   = max(1, size - overlap)
    idx    = 0
    i      = 0
    while i < len(text):
        piece = text[i : i + size]
        if piece.strip():
            chunks.append(Chunk(
                text=piece, source=source, chunk_idx=idx,
                strategy="fixed", char_count=len(piece),
            ))
        i   += step
        idx += 1
    return chunks


# ── Public API ────────────────────────────────────────────────────────────────

def chunk_text(
    text:     str,
    source:   str,
    strategy: StrategyName = "recursive",
    size:     int = 512,
    overlap:  int = 64,
) -> list[Chunk]:
    """Chunk a single document text using the specified strategy."""
    if strategy == "recursive":
        return _recursive_chunks(text, source, size, overlap)
    if strategy == "semantic":
        return _semantic_chunks(text, source, size)
    if strategy == "fixed":
        return _fixed_chunks(text, source, size, overlap)
    raise ValueError(f"Unknown strategy: {strategy!r}. Choose: recursive | semantic | fixed")


def chunk_file(path: Path, **kwargs) -> list[Chunk]:
    """Load a file and chunk it. Handles .txt, .md, and .pdf."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        text = "\n\n".join(
            page.extract_text() or "" for page in reader.pages
        )
    else:
        text = path.read_text(encoding="utf-8", errors="replace")

    return chunk_text(text, source=path.name, **kwargs)
