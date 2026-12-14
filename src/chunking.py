"""Split extracted pages into retrieval chunks that keep their citation metadata.

Design choices
--------------
* A chunk never crosses a page boundary, so every chunk maps to exactly one PDF
  page and citations stay exact.
* Narrative text is packed paragraph by paragraph (characters, with overlap);
  over-long paragraphs are split on sentence boundaries.
* Financial tables are kept as separate chunks. A table that is too long is split
  by rows and its header rows are repeated in every piece, so a row is never
  separated from its column headings.
* The text sent to the embedding model is prefixed with the document, section and
  page heading ("embed_text"), so e.g. a bare table of numbers still "knows" that it
  is the Consolidated Statement of Profit and Loss.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .document_processing import ExtractedDocument

_MIN_TEXT_CHUNK = 60  # tiny fragments (titles, labels) are merged into a neighbour


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source_file: str
    doc_title: str
    pdf_page: int
    printed_page: int | None
    section: str
    heading: str
    content_type: str       # "text" | "table"
    text: str

    @property
    def embed_text(self) -> str:
        context = " | ".join(part for part in (self.doc_title, self.section, self.heading) if part)
        return f"{context}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Chunk":
        return cls(**data)


# --------------------------------------------------------------------------- #
# Narrative text
# --------------------------------------------------------------------------- #
def _split_long_paragraph(paragraph: str, size: int) -> list[str]:
    if len(paragraph) <= size:
        return [paragraph]
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
        while len(sentence) > size:  # a single very long "sentence": wrap on words
            cut = sentence.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:cut])
            sentence = sentence[cut:].lstrip()
        if current and len(current) + len(sentence) + 1 > size:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def pack_paragraphs(paragraphs: list[str], size: int, overlap: int) -> list[str]:
    """Greedy paragraph packing with a character overlap carried between chunks."""
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for paragraph in paragraphs:
        for piece in _split_long_paragraph(paragraph, size):
            if current and current_len + len(piece) + 2 > size:
                chunks.append("\n\n".join(current))
                carry: list[str] = []
                carried = 0
                for previous in reversed(current):
                    if len(previous) > overlap or carried + len(previous) > overlap:
                        break
                    carry.insert(0, previous)
                    carried += len(previous) + 2
                current, current_len = carry, carried
            current.append(piece)
            current_len += len(piece) + 2
    if current:
        chunks.append("\n\n".join(current))
    return chunks


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def split_table(table_text: str, max_chars: int, header_rows: int = 4) -> list[str]:
    """Keep a table whole when it fits; otherwise split by rows, repeating the header."""
    if len(table_text) <= max_chars:
        return [table_text]
    rows = table_text.split("\n")
    # header = leading rows up to (and including) the row that carries the year labels
    header = rows[: min(header_rows, len(rows))]
    body = rows[len(header):]
    pieces, current = [], list(header)
    for row in body:
        if len("\n".join(current + [row])) > max_chars and len(current) > len(header):
            pieces.append("\n".join(current))
            current = list(header)
        current.append(row)
    if len(current) > len(header):
        pieces.append("\n".join(current))
    return pieces or [table_text]


# --------------------------------------------------------------------------- #
# Document -> chunks
# --------------------------------------------------------------------------- #
def chunk_document(
    document: ExtractedDocument,
    doc_id: str,
    chunk_size: int = 1200,
    chunk_overlap: int = 200,
    table_max_chars: int = 1800,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in document.pages:
        page_chunks: list[tuple[str, str]] = []  # (content_type, text)
        text_run: list[str] = []

        def flush_text() -> None:
            if text_run:
                for piece in pack_paragraphs(text_run, chunk_size, chunk_overlap):
                    page_chunks.append(("text", piece))
                text_run.clear()

        for kind, content in page.parts:
            if kind == "text":
                text_run.extend(p for p in content.split("\n\n") if p.strip())
            else:
                flush_text()
                for piece in split_table(content, table_max_chars):
                    page_chunks.append(("table", piece))
        flush_text()

        # Merge tiny text fragments into a neighbouring chunk instead of dropping them.
        merged: list[tuple[str, str]] = []
        pending_prefix = ""
        for content_type, text in page_chunks:
            if content_type == "text" and len(text) < _MIN_TEXT_CHUNK and len(page_chunks) > 1:
                if merged:
                    merged[-1] = (merged[-1][0], f"{merged[-1][1]}\n{text}")
                else:
                    pending_prefix = f"{pending_prefix}\n{text}".strip()
                continue
            if pending_prefix:
                text, pending_prefix = f"{pending_prefix}\n{text}", ""
            merged.append((content_type, text))
        if pending_prefix and not merged:
            merged.append(("text", pending_prefix))

        for idx, (content_type, text) in enumerate(merged):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}-p{page.pdf_page:03d}-{idx:02d}",
                    doc_id=doc_id,
                    source_file=document.path.name,
                    doc_title=document.title,
                    pdf_page=page.pdf_page,
                    printed_page=page.printed_page,
                    section=page.section,
                    heading=page.heading,
                    content_type=content_type,
                    text=text.strip(),
                )
            )
    return chunks
