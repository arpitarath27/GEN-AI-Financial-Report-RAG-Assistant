"""PDF inspection and page-aware, table-aware text extraction.

What this module takes care of
------------------------------
* PDF page index vs. printed page number (they differ in this report, and the
  front section is laid out as two-page spreads, so printed numbers are only
  reported where they are consistent with the rest of the document).
* The rupee sign, which this report's font encodes as a backtick.
* Financial tables: PyMuPDF's table finder rebuilds rows (label | note | FY26 |
  FY25) that plain text extraction scatters over many lines. Detected tables are
  only accepted when they are numeric enough, and every table is checked against
  the raw page text so scrambled numbers can be flagged.
* Running headers / page-number furniture, which would otherwise pollute chunks.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
from tqdm.auto import tqdm

RUPEE_GLYPH = "`"
SECTION_SEPARATOR = " › "

_NUMERIC_CELL = re.compile(r"^\(?[₹$€£]?-?[\d,]+(?:\.\d+)?\)?%?$|^[–—-]$")
_NUMERIC_LINE = re.compile(r"^\s*\(?[\d,]+(?:\.\d+)?\)?%?\s*$")
_NUMBER_TOKEN = re.compile(r"\d[\d,]*(?:\.\d+)?")


# --------------------------------------------------------------------------- #
# Data containers
# --------------------------------------------------------------------------- #
@dataclass
class PageContent:
    pdf_page: int                       # 1-based index in the PDF file
    printed_page: int | None            # page number printed on the page (if reliable)
    section: str
    heading: str
    parts: list[tuple[str, str]]        # ("text" | "table", content), in reading order
    n_tables: int = 0
    table_fidelity: float | None = None  # share of table numbers found in raw page text
    notes: list[str] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return sum(len(content) for _, content in self.parts)


@dataclass
class ExtractedDocument:
    path: Path
    title: str
    sha256: str
    n_pages: int
    pages: list[PageContent]
    running_headers: list[str]
    printed_page_offset: int | None     # printed = pdf_page + offset (main body)

    def summary(self) -> dict:
        empty = [p.pdf_page for p in self.pages if p.char_count < 50]
        tables = [p for p in self.pages if p.n_tables]
        low_fidelity = [
            p.pdf_page for p in tables if p.table_fidelity is not None and p.table_fidelity < 0.98
        ]
        return {
            "file": self.path.name,
            "title": self.title,
            "pages": self.n_pages,
            "characters": sum(p.char_count for p in self.pages),
            "pages_without_text": empty,
            "pages_with_extracted_tables": len(tables),
            "tables_total": sum(p.n_tables for p in tables),
            "table_pages_with_fidelity_below_98pct": low_fidelity,
            "printed_page_offset_main_body": self.printed_page_offset,
            "pages_with_reliable_printed_number": sum(p.printed_page is not None for p in self.pages),
            "running_headers_removed": self.running_headers,
        }


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace(RUPEE_GLYPH, "₹").replace("\xad", "")
    return re.sub(r"[ \t]+", " ", text)


def _clean_block(raw: str, headers: set[str] | None = None, printed_page: int | None = None) -> str:
    """Tidy one PDF text block: drop running header / page number, join wrapped prose lines."""
    lines = [ln.strip() for ln in _normalise(raw).split("\n") if ln.strip()]
    if headers:
        had_header = any(ln in headers for ln in lines)
        lines = [ln for ln in lines if ln not in headers]
        if printed_page is not None and (had_header or len(lines) == 1):
            lines = [ln for ln in lines if not (ln.isdigit() and int(ln) == printed_page)]
    if not lines:
        return ""
    if sum(len(ln) for ln in lines) / len(lines) < 45:
        return "\n".join(lines)
    joined = lines[0]
    for ln in lines[1:]:
        if joined.endswith("-") and ln[:1].islower():
            joined = joined[:-1] + ln
        else:
            joined += " " + ln
    return joined


def _page_lines(raw_text: str) -> list[str]:
    return [ln.strip() for ln in raw_text.splitlines() if ln.strip()]


# --------------------------------------------------------------------------- #
# PDF inspection (used by the notebook's verification section)
# --------------------------------------------------------------------------- #
def inspect_pdf(path: Path) -> dict:
    """Quick health check: identity, page count, text-layer coverage."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Annual report not found at {path}. Place the PDF there or set REPORT_PDF_PATH."
        )
    with pymupdf.open(path) as doc:
        chars = [len(page.get_text("text").strip()) for page in doc]
        return {
            "file": path.name,
            "size_mb": round(path.stat().st_size / 1e6, 2),
            "title": doc.metadata.get("title"),
            "author": doc.metadata.get("author"),
            "pages": len(doc),
            "encrypted": doc.is_encrypted,
            "total_characters": sum(chars),
            "median_characters_per_page": sorted(chars)[len(chars) // 2],
            "pages_with_almost_no_text": [i + 1 for i, c in enumerate(chars) if c < 50],
            "bookmarks": len(doc.get_toc()),
        }


# --------------------------------------------------------------------------- #
# Running headers and printed page numbers
# --------------------------------------------------------------------------- #
def detect_running_headers(page_texts: list[str], sample: int = 80, min_share: float = 0.3) -> list[str]:
    """Lines repeated at the top/bottom of many pages (e.g. the report title)."""
    step = max(1, len(page_texts) // sample)
    sampled = page_texts[::step]
    counts: Counter[str] = Counter()
    for text in sampled:
        lines = _page_lines(text)
        for line in set(lines[:3] + lines[-3:]):
            if len(line) < 80 and not line.isdigit():
                counts[line] += 1
    return [line for line, n in counts.items() if n >= min_share * len(sampled)]


def _number_beside_header(lines: list[str], headers: set[str]) -> int | None:
    for first, second in zip(lines, lines[1:]):
        if first in headers and second.isdigit():
            return int(second)
        if second in headers and first.isdigit():
            return int(first)
    return None


def detect_printed_pages(page_texts: list[str], headers: list[str]) -> tuple[dict[int, int], int | None]:
    """Map PDF page -> printed page number, keeping only offset-consistent pages.

    Front-matter spreads and the separately numbered AGM notice do not follow the
    main body's constant offset, so their printed numbers are not reported.
    """
    header_set = set(headers)
    raw: dict[int, int] = {}
    for pdf_page, text in enumerate(page_texts, start=1):
        lines = _page_lines(text)
        number = _number_beside_header(lines[:4], header_set) or _number_beside_header(lines[-4:], header_set)
        if number is not None:
            raw[pdf_page] = number
    if not raw:
        return {}, None
    offset, support = Counter(n - p for p, n in raw.items()).most_common(1)[0]
    if support < 20:
        return {}, None
    return {p: n for p, n in raw.items() if n - p == offset}, offset


# --------------------------------------------------------------------------- #
# Sections and headings
# --------------------------------------------------------------------------- #
def build_section_map(toc: list[list], n_pages: int, extra_sections: dict[int, str] | None = None) -> dict[int, str]:
    """PDF page -> 'Level-1 › Level-2' name from the PDF bookmarks."""
    extra = sorted((extra_sections or {}).items())
    toc_sorted = sorted(((page, level, title) for level, title, page in toc), key=lambda e: e[0])
    section_by_page: dict[int, str] = {}
    level1 = level2 = ""
    idx = 0
    for page in range(1, n_pages + 1):
        while idx < len(toc_sorted) and toc_sorted[idx][0] <= page:
            _, level, title = toc_sorted[idx]
            if level == 1:
                level1, level2 = title, ""
            else:
                level2 = title
            idx += 1
        name = SECTION_SEPARATOR.join(part for part in (level1, level2) if part)
        for start, label in extra:
            if page >= start:
                name = label
        section_by_page[page] = name
    return section_by_page


def _page_heading(page: pymupdf.Page, headers: set[str]) -> str:
    """Largest title-sized text on the page ('' when the page has no real title)."""
    candidates: list[tuple[float, str]] = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                text = _normalise(span["text"]).strip()
                letters = sum(ch.isalpha() for ch in text)
                if len(text) < 4 or letters / len(text) < 0.6 or text in headers:
                    continue
                candidates.append((round(span["size"], 1), text))
    if not candidates:
        return ""
    biggest = max(size for size, _ in candidates)
    if biggest < 12:
        return ""
    titles = dict.fromkeys(text for size, text in candidates if size == biggest)
    return " ".join(titles)[:120]


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def _looks_tabular(raw_text: str) -> bool:
    """Cheap pre-filter: only run the (slow) table finder on number-heavy pages."""
    return sum(bool(_NUMERIC_LINE.match(ln)) for ln in raw_text.splitlines()) >= 6


def _merge_header_rows(grid: list[list[str]], max_rows: int = 4) -> list[list[str]]:
    """Join a column header that the table finder split over several rows.

    Example: 'Financial' / 'Services' or 'Energy, Utilities,' / 'Resources and' / 'Services'
    become single header cells. Only applied when the first row is a real header
    (3+ filled cells); stops at the first row with any number (including year rows,
    which are kept separate) or at a single-cell label row in the first column.
    """
    if len(grid) < 3 or sum(bool(c) for c in grid[0]) < 3:
        return grid
    def has_number(row: list[str]) -> bool:  # also catches fused cells such as "2026 2025"
        return any(all(_NUMERIC_CELL.match(tok) for tok in c.split()) for c in row if c)
    if has_number(grid[0]):
        return grid
    end = 1
    while end < min(len(grid), max_rows):
        row = grid[end]
        filled = [j for j, c in enumerate(row) if c]
        if not filled or has_number(row):
            break
        if len(filled) == 1 and filled[0] == 0:   # e.g. "Segmental revenues": a section label
            break
        end += 1
    if end == 1:
        return grid
    merged = [" ".join(grid[r][j] for r in range(end) if grid[r][j]) for j in range(len(grid[0]))]
    return [merged] + grid[end:]


def _clean_table(rows: list[list]) -> list[list[str]]:
    grid = [[_normalise(cell or "").replace("\n", " ").strip() for cell in row] for row in rows]
    grid = [row for row in grid if any(row)]
    if not grid:
        return []
    width = max(len(row) for row in grid)
    grid = [row + [""] * (width - len(row)) for row in grid]
    keep = [j for j in range(width) if any(row[j] for row in grid)]
    grid = [[row[j] for j in keep] for row in grid]
    grid = _merge_header_rows(grid)

    cleaned = []
    for row in grid:
        cells: list[str] = []
        for cell in row:
            tokens = cell.split()
            # The finder sometimes fuses "2026 2025" values into one cell: split them back.
            if len(tokens) > 1 and all(_NUMERIC_CELL.match(tok) for tok in tokens):
                cells.extend(tokens)
            else:
                cells.append(cell)
        while cells and not cells[-1]:
            cells.pop()
        cleaned.append(cells)
    return cleaned


def _strip_furniture_rows(grid: list[list[str]], headers: set[str], printed_page: int | None) -> list[list[str]]:
    """Remove running-header / page-number rows that the table finder swallowed at the edges."""
    def is_furniture(row: list[str]) -> bool:
        filled = [cell for cell in row if cell]
        if len(filled) != 1:
            return False
        cell = filled[0]
        return cell in headers or (printed_page is not None and cell.isdigit() and int(cell) == printed_page)

    edge = set(range(min(3, len(grid)))) | set(range(max(0, len(grid) - 2), len(grid)))
    return [row for idx, row in enumerate(grid) if not (idx in edge and is_furniture(row))]


def _is_financial_table(grid: list[list[str]]) -> bool:
    if len(grid) < 4:
        return False
    cells = [cell for row in grid for cell in row if cell]
    if len(cells) < 8:
        return False
    numeric = sum(bool(_NUMERIC_CELL.match(cell)) for cell in cells)
    return numeric / len(cells) >= 0.30


def _table_to_text(grid: list[list[str]]) -> str:
    lines = []
    for row in grid:
        filled = [cell for cell in row if cell]
        lines.append(filled[0] if len(filled) == 1 else " | ".join(row))
    return "\n".join(lines)


def _table_fidelity(table_text: str, raw_text: str) -> float:
    """Share of numbers in the rebuilt table that also occur in the raw page text."""
    table_numbers = _NUMBER_TOKEN.findall(table_text)
    if not table_numbers:
        return 1.0
    raw_numbers = set(_NUMBER_TOKEN.findall(_normalise(raw_text)))
    return sum(num in raw_numbers for num in table_numbers) / len(table_numbers)


def _table_index(block_rect: pymupdf.Rect, tables: list[tuple[pymupdf.Rect, str]]) -> int | None:
    centre = pymupdf.Point((block_rect.x0 + block_rect.x1) / 2, (block_rect.y0 + block_rect.y1) / 2)
    for idx, (rect, _) in enumerate(tables):
        if (rect + (-3, -3, 3, 3)).contains(centre):
            return idx
    return None


# --------------------------------------------------------------------------- #
# Page and document extraction
# --------------------------------------------------------------------------- #
def _extract_page(
    page: pymupdf.Page,
    pdf_page: int,
    raw_text: str,
    headers: set[str],
    printed_page: int | None,
    section: str,
) -> PageContent:
    notes: list[str] = []
    blocks = [b for b in page.get_text("blocks") if b[6] == 0]  # text blocks, stream order

    tables: list[tuple[pymupdf.Rect, str]] = []
    if _looks_tabular(raw_text):
        try:
            for found in page.find_tables().tables:
                grid = _strip_furniture_rows(_clean_table(found.extract()), headers, printed_page)
                if _is_financial_table(grid):
                    tables.append((pymupdf.Rect(found.bbox), _table_to_text(grid)))
        except Exception as exc:  # table finder failures must never lose the page's text
            notes.append(f"table detection failed ({type(exc).__name__}); plain text used")
            tables = []

    parts: list[tuple[str, str]] = []
    buffer: list[str] = []
    emitted: set[int] = set()

    def flush() -> None:
        if buffer:
            parts.append(("text", "\n\n".join(buffer)))
            buffer.clear()

    def add_table(idx: int) -> None:
        # A short line just above a table is usually its title / unit line: keep it with the table.
        caption = buffer.pop() if buffer and len(buffer[-1]) <= 120 else ""
        flush()
        table_text = tables[idx][1]
        parts.append(("table", f"{caption}\n{table_text}" if caption else table_text))
        emitted.add(idx)

    for block in blocks:
        idx = _table_index(pymupdf.Rect(block[:4]), tables)
        if idx is not None:
            if idx not in emitted:
                add_table(idx)
            continue
        text = _clean_block(block[4], headers, printed_page)
        if text:
            buffer.append(text)
    flush()
    for idx in range(len(tables)):  # tables whose blocks were not found (should be rare)
        if idx not in emitted:
            parts.append(("table", tables[idx][1]))

    fidelity = None
    if tables:
        table_texts = "\n".join(text for kind, text in parts if kind == "table")
        fidelity = round(_table_fidelity(table_texts, raw_text), 4)
        if fidelity < 0.98:
            notes.append(f"table numbers only {fidelity:.0%} traceable to raw page text - verify against the PDF")

    if sum(len(c) for _, c in parts) < 50:
        notes.append("page has almost no extractable text (cover, image or graphic page)")

    return PageContent(
        pdf_page=pdf_page,
        printed_page=printed_page,
        section=section,
        heading=_page_heading(page, headers),
        parts=parts,
        n_tables=len(tables),
        table_fidelity=fidelity,
        notes=notes,
    )


def extract_document(
    pdf_path: Path,
    extra_sections: dict[int, str] | None = None,
    page_range: tuple[int, int] | None = None,
    show_progress: bool = True,
) -> ExtractedDocument:
    """Extract every page (or `page_range`, 1-based inclusive) with its metadata."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Annual report not found at {pdf_path}. Place the PDF there or set REPORT_PDF_PATH."
        )
    with pymupdf.open(pdf_path) as doc:
        n_pages = len(doc)
        raw_texts = [page.get_text("text") for page in doc]
        headers = detect_running_headers(raw_texts)
        printed, offset = detect_printed_pages(raw_texts, headers)
        sections = build_section_map(doc.get_toc(), n_pages, extra_sections)

        first, last = page_range or (1, n_pages)
        pages: list[PageContent] = []
        for pdf_page in tqdm(range(first, last + 1), desc="Extracting pages", disable=not show_progress):
            pages.append(
                _extract_page(
                    doc[pdf_page - 1],
                    pdf_page,
                    raw_texts[pdf_page - 1],
                    set(headers),
                    printed.get(pdf_page),
                    sections[pdf_page],
                )
            )
        title = (doc.metadata.get("title") or pdf_path.stem).strip()

    return ExtractedDocument(
        path=pdf_path,
        title=title,
        sha256=file_sha256(pdf_path),
        n_pages=n_pages,
        pages=pages,
        running_headers=headers,
        printed_page_offset=offset,
    )
