"""Rule-based query analysis (no LLM call, deterministic, cheap).

Two things in an annual report cause most wrong retrievals:

1. Financial *line items* ("total assets", "EPS") live in a few specific statements,
   but their numbers carry almost no semantic signal for an embedding model.
2. The report contains both *consolidated* and *standalone* statements with the same
   line items; an unqualified question means the consolidated one.

`analyse_query` therefore returns (a) an expanded query for the keyword index,
(b) the statement/section headings the question points to, and (c) the
consolidated/standalone preference. These generic accounting concepts are NOT
answers: nothing here knows any figure from the report.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# (trigger regex, extra search words, regex matched against chunk heading/section)
_STATEMENT_HINTS = [
    (r"total\s+(?:\w+\s+)?(?:assets|liabilities|equity)|\bassets\b|cash and cash equivalents|balance sheet|trade receivables|borrowings",
     "balance sheet particulars note as at march 31", r"balance sheet"),
    (r"revenue from operations|profit for the year|\bprofit\b|profit before tax|earnings per share|\beps\b|"
     r"exceptional item|total income|tax expense|total expenses",
     "statement of profit and loss particulars note year ended march 31", r"statement of profit and loss"),
    (r"cash flow", "statement of cash flows", r"cash flows"),
    (r"\bauditor|audit opinion", "independent auditor's report opinion true and fair view", r"auditor"),
]
_SYNONYMS = [
    (r"\beps\b", "earnings per share basic"),
    (r"\bprofit\b(?! before)", "profit for the year"),
    (r"operating margin", "operating profit margin"),
    (r"\bsegments?\b", "segmental revenues business segments"),
    (r"\bboard\b", "board of directors independent directors members"),
    (r"how often|how frequently", "frequency basis quarterly annually half-yearly"),
    (r"\bdividend\b", "dividend per share interim final"),
]
_TABLE_WORDS = r"revenue|profit|assets|liabilit|cash|eps|earnings per share|margin|segment|income|expense|tax|dividend|equity"


@dataclass
class QueryPlan:
    original: str
    expanded: str
    heading_patterns: list[str] = field(default_factory=list)
    wants_standalone: bool = False
    mentions_entity_scope: bool = False   # question explicitly says consolidated / standalone
    wants_table: bool = False


def analyse_query(query: str) -> QueryPlan:
    ql = query.lower()
    extra, headings = [], []
    for pattern, words in _SYNONYMS:
        if re.search(pattern, ql):
            extra.append(words)
    for pattern, words, heading in _STATEMENT_HINTS:
        if re.search(pattern, ql):
            extra.append(words)
            headings.append(heading)
    return QueryPlan(
        original=query,
        expanded=" ".join([query, *extra]),
        heading_patterns=headings,
        wants_standalone="standalone" in ql,
        mentions_entity_scope=("standalone" in ql or "consolidated" in ql),
        wants_table=bool(re.search(_TABLE_WORDS, ql)),
    )
