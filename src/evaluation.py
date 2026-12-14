"""Evaluation helpers for the annual-report assistant.

Everything is computed from the pipeline's real output; nothing is hard-coded.
Three kinds of evidence are kept apart:

* Retrieval metrics (no API key needed): page-level Hit@k, MRR, fact coverage at depth k.
* Automatic end-to-end checks (API key needed): fact coverage of the answer, abstention
  behaviour, citation validity, whether the CITED passages contain the answer facts.
  These are proxies: they show that the expected facts are present, not that the wording is perfect.
* Manual verification: empty `manual_*` columns for a human who has read the cited PDF pages.

API failures are recorded as errors, never scored as wrong answers, and an interrupted run
resumes from its checkpoint file instead of starting over.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from .rag_pipeline import FinancialReportRAG, RAGAnswer
from .retrieval import Retriever


def load_questions(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


# --------------------------------------------------------------------------- #
# Fact matching (tolerant to number words, currency signs, thousands formats)
# --------------------------------------------------------------------------- #
_NUMBER_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
                 "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12"}
_FILLER = re.compile(r"\b(consecutive|successive|straight|in a row|continuous)\b")


def _norm(text: str) -> str:
    """Lower-case; '₹ 48' -> '48'; 'seven consecutive years' -> '7 years'; collapse whitespace."""
    text = text.lower().replace("\u20b9", " ").replace("\u2019", "'").replace("\u2011", "-")
    text = re.sub(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b", lambda m: _NUMBER_WORDS[m.group(1)], text)
    text = _FILLER.sub(" ", text)
    text = re.sub(r"[*_`]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _fact_present(fact, haystack_norm: str) -> bool:
    """A fact is a string, or a list of acceptable alternatives."""
    alternatives = fact if isinstance(fact, list) else [fact]
    return any(_norm(alt) in haystack_norm for alt in alternatives)


def fact_coverage(facts: list, text: str) -> float:
    if not facts:
        return 1.0
    haystack = _norm(text)
    return sum(_fact_present(f, haystack) for f in facts) / len(facts)


def evidence_in_index(chunks, questions: list[dict]) -> pd.DataFrame:
    """Sanity check: are the key facts present in the indexed chunks of the gold pages at all?

    If they are, a wrong answer is a retrieval / generation problem, not an extraction problem.
    """
    rows = []
    for q in questions:
        if not q["answerable"]:
            continue
        gold = set(q["gold_pdf_pages"])
        text = "\n".join(c.text for c in chunks if c.pdf_page in gold)
        rows.append({"id": q["id"], "gold_pages": q["gold_pdf_pages"], "key_fact_coverage_in_gold_chunks": fact_coverage(q["key_facts"], text)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Retrieval (needs no LLM / API key)
# --------------------------------------------------------------------------- #
def evaluate_retrieval(retriever: Retriever, questions: list[dict], ks: tuple[int, ...] = (1, 3, 5, 6, 8)) -> pd.DataFrame:
    rows = []
    max_k = max(ks)
    for q in questions:
        hits = retriever.retrieve(q["question"], top_k=max_k)
        row = {
            "id": q["id"], "category": q["category"], "answerable": q["answerable"],
            "top_score": hits[0].score if hits else float("nan"),       # dense cosine of the top hit
            "top_page": hits[0].chunk.pdf_page if hits else None,
            "retrieved_pages": [h.chunk.pdf_page for h in hits],
        }
        if q["answerable"]:
            gold = set(q["gold_pdf_pages"])
            first_rank = next((h.rank for h in hits if h.chunk.pdf_page in gold), None)
            row["first_gold_rank"] = first_rank
            row["reciprocal_rank"] = 1 / first_rank if first_rank else 0.0
            for k in ks:
                top = hits[:k]
                row[f"hit@{k}"] = any(h.chunk.pdf_page in gold for h in top)
                row[f"fact_coverage@{k}"] = fact_coverage(q["key_facts"], "\n".join(h.chunk.text for h in top))
                row[f"all_facts@{k}"] = row[f"fact_coverage@{k}"] == 1.0
        rows.append(row)
    return pd.DataFrame(rows)


def summarise_retrieval(df: pd.DataFrame, ks: tuple[int, ...] = (1, 3, 5, 6, 8)) -> dict:
    ans = df[df["answerable"]]
    summary = {"answerable_questions": len(ans), "MRR": round(float(ans["reciprocal_rank"].mean()), 3)}
    for k in ks:
        summary[f"hit@{k}"] = round(float(ans[f"hit@{k}"].astype(float).mean()), 3)
        summary[f"mean_fact_coverage@{k}"] = round(float(ans[f"fact_coverage@{k}"].mean()), 3)
        summary[f"all_facts_retrieved@{k}"] = round(float(ans[f"all_facts@{k}"].astype(float).mean()), 3)
    unans = df[~df["answerable"]]
    summary["mean_top_dense_score_answerable"] = round(float(ans["top_score"].mean()), 3)
    if len(unans):
        summary["mean_top_dense_score_unanswerable"] = round(float(unans["top_score"].mean()), 3)
    return summary


# --------------------------------------------------------------------------- #
# End-to-end (needs an LLM API key): checkpointed, resumable
# --------------------------------------------------------------------------- #
def answer_to_record(answer: RAGAnswer) -> dict:
    return {
        "answer": answer.answer, "abstained": answer.abstained, "standalone_question": answer.standalone_question,
        "warnings": answer.warnings, "ungrounded_figures": answer.ungrounded_figures,
        "citations": [{"tag": c.tag, "pdf_page": c.pdf_page, "printed_page": c.printed_page, "content_type": c.content_type,
                       "passage": c.passage} for c in answer.citations],
        "unsupported_citations": [{"tag": c.tag, "pdf_page": c.pdf_page} for c in answer.unsupported_citations],
        "retrieved": [{"rank": r.rank, "pdf_page": r.chunk.pdf_page, "text": r.chunk.text} for r in answer.retrieved],
    }


def _read_checkpoint(path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                done[record["id"]] = record       # a later line replaces an earlier (e.g. retried) one
    return done


def run_questions(
    rag: FinancialReportRAG,
    questions: list[dict],
    checkpoint_path: Path,
    pause_seconds: float = 4.0,
    retry_errors: bool = True,
) -> dict[str, dict]:
    """Ask every question once, saving each result immediately.

    Re-running skips questions that already have a successful result; failed ones (API errors) are
    retried when `retry_errors` is True. Records never contain API keys.
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    done = _read_checkpoint(checkpoint_path)
    todo = [q for q in questions if q["id"] not in done or (retry_errors and "error" in done[q["id"]])]
    for q in tqdm(todo, desc=f"Asking {len(todo)} question(s)"):
        record = {"id": q["id"]}
        try:
            record.update(answer_to_record(rag.ask(q["question"])))
        except Exception as exc:                     # rate limit exhausted, blocked reply, network ...
            record["error"] = f"{type(exc).__name__}: {exc}"[:500]
        done[q["id"]] = record
        with open(checkpoint_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        if pause_seconds:
            time.sleep(pause_seconds)
    return done


def score_answers(records: dict[str, dict], questions: list[dict]) -> pd.DataFrame:
    rows = []
    for q in questions:
        rec = records.get(q["id"])
        row = {"id": q["id"], "category": q["category"], "answerable": q["answerable"],
               "question": q["question"], "expected_answer": q["expected_answer"]}
        if rec is None or "error" in rec:
            row["error"] = rec["error"] if rec else "not run"
            rows.append(row)
            continue

        cited_pages = sorted({c["pdf_page"] for c in rec["citations"]})
        row.update({
            "answer": rec["answer"], "abstained": rec["abstained"], "cited_pdf_pages": cited_pages,
            "n_warnings": len(rec["warnings"]),
            "n_unsupported_citations": len(rec["unsupported_citations"]),
            "ungrounded_figures": rec["ungrounded_figures"],
        })
        if q["answerable"]:
            gold = set(q["gold_pdf_pages"])
            cited_text = "\n".join(c["passage"] for c in rec["citations"])
            row["gold_pdf_pages"] = q["gold_pdf_pages"]
            row["gold_page_retrieved"] = any(r["pdf_page"] in gold for r in rec["retrieved"])
            row["answer_fact_coverage"] = fact_coverage(q["answer_facts"], rec["answer"])
            row["answer_correct_auto"] = (not rec["abstained"]) and row["answer_fact_coverage"] == 1.0
            row["false_abstention"] = rec["abstained"]
            row["has_valid_citation"] = bool(rec["citations"])
            row["citation_hits_gold_page"] = bool(set(cited_pages) & gold)
            # does what is CITED contain the answer's facts? (stronger than "valid tag")
            row["cited_passages_contain_facts"] = (not rec["abstained"]) and fact_coverage(q["answer_facts"], cited_text) == 1.0
            row["unsupported_answer_flag"] = bool(rec["ungrounded_figures"])
        else:
            row["abstention_correct"] = rec["abstained"]
            row["answered_unsupported"] = not rec["abstained"]
            row["abstention_clean"] = rec["abstained"] and not rec["citations"] and not re.search(r"\d{2,}", rec["answer"])
        row["manual_answer_verdict"] = ""     # correct / partly / wrong - fill in after reading the PDF
        row["manual_citation_verdict"] = ""   # does the cited page support the answer? yes / no
        rows.append(row)
    return pd.DataFrame(rows)


def summarise_answers(df: pd.DataFrame) -> dict:
    errors = int(df["error"].notna().sum()) if "error" in df else 0
    ok = df[df["error"].isna()] if "error" in df else df
    ans = ok[ok["answerable"]]
    unans = ok[~ok["answerable"]]
    summary = {"questions_total": len(df), "questions_scored": len(ok), "api_errors_not_scored": errors}
    if len(ans):
        answered = ans[~ans["false_abstention"].astype(bool)]
        rate = lambda s: round(float(s.astype(float).mean()), 3)
        summary.update({
            "answerable_scored": len(ans),
            "answer_correct_auto": rate(ans["answer_correct_auto"]),
            "mean_answer_fact_coverage": round(float(ans["answer_fact_coverage"].mean()), 3),
            "false_abstention_rate": rate(ans["false_abstention"]),
            "valid_citation_rate": rate(answered["has_valid_citation"]) if len(answered) else None,
            "cited_passages_contain_facts": rate(answered["cited_passages_contain_facts"]) if len(answered) else None,
            "citation_hits_gold_page": rate(answered["citation_hits_gold_page"]) if len(answered) else None,
            "answers_with_ungrounded_figures": int(answered["unsupported_answer_flag"].sum()) if len(answered) else 0,
        })
    if len(unans):
        summary.update({
            "unanswerable_scored": len(unans),
            "correct_abstention_rate": round(float(unans["abstention_correct"].astype(float).mean()), 3),
            "clean_abstention_rate": round(float(unans["abstention_clean"].astype(float).mean()), 3),
        })
    return summary


def manual_review_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compact table for human verification. The manual columns stay empty until a person fills them in."""
    cols = ["id", "question", "expected_answer", "answer", "cited_pdf_pages", "gold_pdf_pages",
            "answer_correct_auto", "cited_passages_contain_facts", "manual_answer_verdict", "manual_citation_verdict"]
    return df[[c for c in cols if c in df.columns]]


# --------------------------------------------------------------------------- #
# Optional model-graded faithfulness check (separate from everything above)
# --------------------------------------------------------------------------- #
_JUDGE_SYSTEM = (
    "You check whether an answer is fully supported by the given passages. "
    "Reply with exactly one word: SUPPORTED if every factual claim in the answer is stated in the passages, "
    "otherwise UNSUPPORTED."
)


def judge_faithfulness(llm, records: dict[str, dict], pause_seconds: float = 4.0) -> dict[str, str | None]:
    """Model-graded groundedness for answered questions; one extra LLM call each."""
    verdicts: dict[str, str | None] = {}
    for qid, rec in records.items():
        if "error" in rec or rec["abstained"]:
            verdicts[qid] = None
            continue
        context = "\n\n".join(c["passage"] for c in rec["citations"]) or "\n\n".join(r["text"] for r in rec["retrieved"])
        try:
            reply = llm.complete(_JUDGE_SYSTEM, f"Passages:\n{context}\n\nAnswer to check:\n{rec['answer']}", max_tokens=10).strip().upper()
            verdicts[qid] = "UNSUPPORTED" if reply.startswith("UNSUPPORTED") else "SUPPORTED" if reply.startswith("SUPPORTED") else None
        except Exception:
            verdicts[qid] = None
        if pause_seconds:
            time.sleep(pause_seconds)
    return verdicts
