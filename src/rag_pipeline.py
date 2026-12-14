"""Question -> retrieval -> grounded answer with verifiable citations.

Citation strategy
-----------------
Each retrieved passage is shown to the model as [S1], [S2], ... The model only has to
write those tags. The page references displayed to the user are looked up from the
retrieval metadata, so the application never relies on the model to type a page
number correctly, and tags that do not correspond to a retrieved passage are
detected and reported.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .config import Settings
from .llm import LLMClient
from .retrieval import RetrievedChunk, Retriever

ABSTAIN_MARKER = "NOT_ANSWERABLE"
_ABSTAIN_RE = re.compile(rf"^\W*{ABSTAIN_MARKER}\s*:?\s*", re.IGNORECASE)
_TAG_GROUP_RE = re.compile(r"\[([^\[\]]*\bS\d+\b[^\[\]]*)\]")
_TAG_RE = re.compile(r"\bS(\d+)\b")
_FIGURE_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_WORD_RE = re.compile(r"[a-z]{4,}")

NO_PASSAGES_MESSAGE = (
    "I could not find any passage in the annual report that is relevant enough to answer this question."
)


def build_system_prompt(company: str, doc_title: str) -> str:
    return f"""You are a financial report analysis assistant. You answer questions about {company} using ONLY the numbered context passages taken from its official annual report ("{doc_title}").

Rules:
1. Use only facts stated in the passages. Never use outside knowledge, memory of other filings, or assumptions - even if you believe you know the answer.
2. Read ALL passages before deciding. The best evidence is often not in [S1]. Abstain only if, after reading every passage, the requested fact is genuinely absent.
3. Answer exactly what was asked. If the question has several parts (for example a figure AND its growth, or two years, or a figure AND a reason), answer every part. If one part is missing from the passages, answer the parts that are supported and state clearly which part is not in the report.
4. Related facts are not interchangeable. Match the question's exact subject: how often something is reviewed is not how many times a committee met; an enterprise risk management framework is not an internal financial controls framework; "profit for the year" is not "profit attributable to owners"; a consolidated figure is not a standalone figure. If a passage speaks about a different subject, ignore it.
5. Statements: unless the question says "standalone", use consolidated figures. Passages are labelled with their section / statement heading - check it.
6. Support every factual sentence with the tags of the passages that state it, like [S1] or [S2][S3]. Never invent a tag, never write page numbers (the application adds them), and do not cite a passage that does not state the fact.
7. Quote numbers exactly as written, with units and period (for example "₹1,78,650 crore", "9.6%", "year ended March 31, 2026"). Keep the report's own formatting. Do not convert, round or calculate unless asked.
8. Table passages have one row per line as "label | note | value | value". The column headings are in the first lines. Use them to assign each value to the right year (the first value column is usually the current year, March 31, 2026, and the second the previous year; check the heading). If unsure which column a value belongs to, say so.
9. Be concise: a simple factual question gets one or two sentences; a "what is / how does" question gets a short answer of at most five sentences or bullets. Do not add unrelated figures, other initiatives, background, or interpretation.
10. If the report does not contain the answer - the question concerns another company, a period or forecast the report does not cover, outside knowledge, or asks for investment advice or a price target - reply with exactly "{ABSTAIN_MARKER}:" followed by one short sentence saying what is missing. When abstaining add no figures, no related facts and no citations.
11. Never give investment advice, price targets or buy/sell/hold recommendations."""


CONDENSE_SYSTEM_PROMPT = (
    "Rewrite the user's follow-up question as one standalone question that can be understood "
    "without the earlier conversation. Use conversation history only to resolve references "
    "such as 'that year', 'it', or 'those figures'. Preserve the user's original intent and "
    "requested metric. Do not add comparisons, percentage changes, calculations, or additional "
    "requirements unless the user explicitly asks for them. Do not carry over extra requirements "
    "from the previous question. If the question is already standalone, return it unchanged. "
    "Output only the rewritten question."
)


@dataclass
class Citation:
    tag: str
    document: str
    pdf_page: int
    printed_page: int | None
    section: str
    heading: str
    content_type: str
    score: float
    passage: str
    supported: bool = True        # does this passage contain what the citing sentence states? (automatic check)
    support_note: str = ""

    @property
    def label(self) -> str:
        printed = f"printed p. {self.printed_page}" if self.printed_page else "printed page not reliably identifiable"
        return f"{self.document}, PDF p. {self.pdf_page} ({printed})"


@dataclass
class RAGAnswer:
    question: str
    standalone_question: str
    answer: str                          # model text with the abstention marker removed
    abstained: bool
    citations: list[Citation] = field(default_factory=list)       # only passages the answer cites
    retrieved: list[RetrievedChunk] = field(default_factory=list)  # everything retrieved
    warnings: list[str] = field(default_factory=list)
    raw_answer: str = ""
    unsupported_citations: list[Citation] = field(default_factory=list)  # cited tags whose passage does not back the sentence
    ungrounded_figures: list[str] = field(default_factory=list)          # figures in the answer found in no retrieved passage

    @property
    def cited_pages(self) -> list[int]:
        return sorted({c.pdf_page for c in self.citations})


def format_context(retrieved: list[RetrievedChunk]) -> str:
    blocks = []
    for item in retrieved:
        chunk = item.chunk
        printed = f"printed page {chunk.printed_page}" if chunk.printed_page else "printed page n/a"
        where = " | ".join(p for p in (chunk.section, chunk.heading) if p)
        blocks.append(
            f"[S{item.rank}] PDF page {chunk.pdf_page} ({printed}) | {where} | {chunk.content_type}\n{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


def _make_citation(item: RetrievedChunk) -> Citation:
    chunk = item.chunk
    return Citation(
        tag=f"S{item.rank}",
        document=chunk.doc_title,
        pdf_page=chunk.pdf_page,
        printed_page=chunk.printed_page,
        section=chunk.section,
        heading=chunk.heading,
        content_type=chunk.content_type,
        score=item.score,
        passage=chunk.text,
    )


def extract_cited_tags(text: str) -> list[int]:
    """Source numbers used in the answer, in order of first appearance."""
    seen: list[int] = []
    for group in _TAG_GROUP_RE.findall(text):
        for number in _TAG_RE.findall(group):
            if int(number) not in seen:
                seen.append(int(number))
    return seen


class FinancialReportRAG:
    def __init__(self, retriever: Retriever, llm: LLMClient, settings: Settings):
        self.retriever = retriever
        self.llm = llm
        self.settings = settings
        doc_title = retriever.store.meta.get("doc_title", settings.pdf_path.stem)
        self.system_prompt = build_system_prompt(settings.company_name, doc_title)

    # -- follow-up handling ------------------------------------------------- #
    def _condense(self, question: str, history: list[dict]) -> str:
        turns = []
        for turn in history[-3:]:
            turns.append(f"User: {turn['question']}\nAssistant: {turn['answer'][:600]}")
        prompt = "Conversation so far:\n" + "\n\n".join(turns) + f"\n\nFollow-up question: {question}"
        try:
            rewritten = self.llm.complete(CONDENSE_SYSTEM_PROMPT, prompt, max_tokens=150, temperature=0.0)
        except Exception:  # fall back to the literal question rather than failing the turn
            return question
        return rewritten.strip().strip('"') or question

    # -- main entry point --------------------------------------------------- #
    def ask(self, question: str, history: list[dict] | None = None, top_k: int | None = None) -> RAGAnswer:
        question = question.strip()
        if not question:
            raise ValueError("Question is empty.")
        standalone = self._condense(question, history) if history else question

        retrieved = self.retriever.retrieve(standalone, top_k)
        if not retrieved:
            return RAGAnswer(
                question=question,
                standalone_question=standalone,
                answer=NO_PASSAGES_MESSAGE,
                abstained=True,
                warnings=["No passage reached the minimum relevance score."],
            )

        user_prompt = f"Context passages:\n\n{format_context(retrieved)}\n\nQuestion: {standalone}"
        raw = self.llm.complete(
            self.system_prompt, user_prompt, max_tokens=self.settings.max_answer_tokens, temperature=0.0
        )
        return self._build_answer(question, standalone, raw, retrieved)

    def _build_answer(self, question: str, standalone: str, raw: str, retrieved: list[RetrievedChunk]) -> RAGAnswer:
        abstained = bool(_ABSTAIN_RE.match(raw))
        text = _ABSTAIN_RE.sub("", raw, count=1).strip() if abstained else raw.strip()
        warnings: list[str] = []

        if abstained:  # an abstention carries no evidence: drop any stray tags and show no sources
            text = _TAG_GROUP_RE.sub("", text).strip()
            return RAGAnswer(question=question, standalone_question=standalone, answer=text, abstained=True,
                             retrieved=retrieved, warnings=warnings, raw_answer=raw)

        by_rank = {item.rank: item for item in retrieved}
        used = extract_cited_tags(text)
        unknown = [n for n in used if n not in by_rank]
        if unknown:
            warnings.append(f"The answer cites unknown sources: {', '.join(f'S{n}' for n in unknown)}.")

        # A tag is only a pointer: check that the passage really contains what the citing sentence says.
        support: dict[int, list[bool]] = {n: [] for n in used if n in by_rank}
        for segment in _segments(text):
            for n in extract_cited_tags(segment):
                if n in by_rank:
                    support[n].append(_segment_supported(segment, by_rank[n].chunk.text))
        citations, unsupported = [], []
        for n in used:
            if n not in by_rank:
                continue
            citation = _make_citation(by_rank[n])
            citation.supported = any(support[n]) if support[n] else True
            if not citation.supported:
                citation.support_note = "The passage does not contain the figures / key terms of the sentence that cites it."
                unsupported.append(citation)
            else:
                citations.append(citation)
        if unsupported:
            warnings.append("Not shown as sources (the passage does not back the sentence): "
                            + ", ".join(f"{c.tag} (PDF p. {c.pdf_page})" for c in unsupported))
        if not citations:
            warnings.append("The answer has no citation that backs it - treat it as unverified.")

        retrieved_text = _norm_numbers(" ".join(item.chunk.text for item in retrieved))
        answer_figures = {f for f in _figures(_TAG_GROUP_RE.sub("", text))}
        ungrounded = sorted(f for f in answer_figures if f not in retrieved_text)
        if ungrounded:
            warnings.append("Figures not found in any retrieved passage: " + ", ".join(ungrounded))
        if any(c.content_type == "table" for c in citations):
            warnings.append("Table values are extracted automatically - check them against the cited PDF page.")

        return RAGAnswer(
            question=question, standalone_question=standalone, answer=text, abstained=False,
            citations=citations, retrieved=retrieved, warnings=warnings, raw_answer=raw,
            unsupported_citations=unsupported, ungrounded_figures=ungrounded,
        )


# --------------------------------------------------------------------------- #
# Citation support checks (automatic proxies, not a proof of correctness)
# --------------------------------------------------------------------------- #
def _segments(text: str) -> list[str]:
    """Sentences / bullet lines of the answer, so each tag is judged against its own sentence."""
    parts = re.split(r"(?<=[.!?\]])\s+|\n+", text)
    return [p for p in parts if p.strip()]


def _norm_numbers(text: str) -> str:
    return text.replace("\u20b9", " ").replace(" ", " ")


def _figures(text: str) -> set[str]:
    """Numbers that carry information (not 1-digit list numbers, not bare years)."""
    out = set()
    for token in _FIGURE_RE.findall(text):
        token = token.rstrip(",.")
        digits = token.replace(",", "").replace(".", "")
        if len(digits) <= 1 or (re.fullmatch(r"20\d\d", token)):
            continue
        out.add(token)
    return out


def _segment_supported(segment: str, passage: str) -> bool:
    clean = _TAG_GROUP_RE.sub("", segment)
    figures = _figures(clean)
    if figures:
        passage_numbers = _norm_numbers(passage)
        found = sum(f in passage_numbers for f in figures)
        return found / len(figures) >= 0.5
    words = set(_WORD_RE.findall(clean.lower()))
    if not words:
        return True
    return len(words & set(_WORD_RE.findall(passage.lower()))) / len(words) >= 0.4
