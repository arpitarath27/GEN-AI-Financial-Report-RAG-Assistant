"""Offline tests: no network, no API key, no embedding-model download.

* Retrieval is tested with the saved FAISS index in `lexical` mode (BM25 + priors) and, for the hybrid
  code path only, with a deterministic hashing embedder (it proves the plumbing, NOT retrieval quality).
* The LLM is replaced by a scripted fake. Real Gemini answers and real bge embeddings are tested in Colab.
Run:  python -m pytest -q tests
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import evaluation as ev                                  # noqa: E402
from src.config import load_settings                              # noqa: E402
from src.llm import LLMClient, LLMRequestError, is_retryable      # noqa: E402
from src.query_analysis import analyse_query                      # noqa: E402
from src.rag_pipeline import FinancialReportRAG, extract_cited_tags  # noqa: E402
from src.retrieval import Retriever, VectorStore, rrf, tokenize   # noqa: E402

SETTINGS = load_settings()
HAS_INDEX = VectorStore.exists(SETTINGS.index_dir)
needs_index = pytest.mark.skipif(not HAS_INDEX, reason="saved index not present")
QUESTIONS = json.loads((ROOT / "data" / "evaluation_questions.json").read_text(encoding="utf-8"))
BY_ID = {q["id"]: q for q in QUESTIONS}


@pytest.fixture(scope="module")
def store():
    return VectorStore.load(SETTINGS.index_dir)


class HashEmbedder:
    """Deterministic stand-in with the Embedder interface (word-hash bag of words, 384-d)."""
    model_name = "hash-test"

    def encode_query(self, text):
        v = np.zeros((1, 384), dtype="float32")
        for tok in tokenize(text):
            v[0, hash(tok) % 384] += 1
        return v / (np.linalg.norm(v) or 1)


class FakeLLM(LLMClient):
    def __init__(self, replies):
        super().__init__("fake", "fake")
        self.replies = list(replies)
        self.calls = 0

    def _call(self, system, user, max_tokens, temperature):
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


# ---------------------------------------------------------------- query analysis / tokens
def test_tokenizer_keeps_figures_whole():
    assert "1,78,650" in tokenize("Revenue was 1,78,650 crore")
    assert "71.58" in tokenize("EPS 71.58")


def test_query_analysis_prefers_consolidated_statements():
    plan = analyse_query("What were Infosys's total consolidated assets?")
    assert "balance sheet" in plan.expanded and not plan.wants_standalone
    assert analyse_query("standalone profit for the year").wants_standalone


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [3, 1, 9]])
    assert fused[1] > fused[2] and fused[3] > fused[9]


# ---------------------------------------------------------------- retrieval
@needs_index
def test_index_matches_pdf_and_chunks(store):
    assert store.index.ntotal == len(store.chunks) == store.meta["n_chunks"]


@needs_index
@pytest.mark.parametrize("qid", ["Q03", "Q05", "Q06", "Q07", "Q08"])
def test_financial_statement_questions_reach_consolidated_statements(store, qid):
    r = Retriever(store, None, mode="lexical", top_k=8)
    hits = r.retrieve(BY_ID[qid]["question"])
    assert set(BY_ID[qid]["gold_pdf_pages"]) & {h.chunk.pdf_page for h in hits[:6]}
    assert not any("standalone" in h.chunk.heading.lower() for h in hits[:3])


@needs_index
def test_lexical_retrieval_recall_at_8(store):
    r = Retriever(store, None, mode="lexical", top_k=8)
    answerable = [q for q in QUESTIONS if q["answerable"]]
    hits = sum(bool(set(q["gold_pdf_pages"]) & {h.chunk.pdf_page for h in r.retrieve(q["question"])}) for q in answerable)
    assert hits / len(answerable) >= 0.9


@needs_index
def test_hybrid_code_path_runs(store):
    r = Retriever(store, HashEmbedder(), mode="hybrid", top_k=5)
    hits = r.retrieve("consolidated revenue fiscal 2026")
    assert len(hits) == 5 and [h.rank for h in hits] == [1, 2, 3, 4, 5]
    assert all(h.final_score > 0 for h in hits)


def test_dense_mode_requires_embedder(store):
    with pytest.raises(ValueError):
        Retriever(store, None, mode="hybrid")


# ---------------------------------------------------------------- citations / abstention
@needs_index
def test_citation_mapping_and_support(store):
    r = Retriever(store, None, mode="lexical", top_k=6)
    hits = r.retrieve(BY_ID["Q01"]["question"])
    revenue_rank = next(h.rank for h in hits if "1,78,650" in h.chunk.text)
    other_rank = next(h.rank for h in hits if "1,78,650" not in h.chunk.text)
    reply = (f"Revenue from operations was ₹1,78,650 crore [S{revenue_rank}]. "
             f"It grew 9.6% [S{other_rank}][S99].")
    rag = FinancialReportRAG(r, FakeLLM([reply]), SETTINGS)
    ans = rag.ask(BY_ID["Q01"]["question"])
    shown = {c.tag for c in ans.citations}
    assert f"S{revenue_rank}" in shown                      # page comes from metadata, not from the model
    assert any("unknown sources: S99" in w for w in ans.warnings)
    assert all(c.pdf_page in {h.chunk.pdf_page for h in hits} for c in ans.citations)


@needs_index
def test_abstention_has_no_citations_or_figures(store):
    r = Retriever(store, None, mode="lexical", top_k=4)
    rag = FinancialReportRAG(r, FakeLLM(["NOT_ANSWERABLE: The report has no data for another company [S1]."]), SETTINGS)
    ans = rag.ask("What was Tata Consultancy Services' total revenue in fiscal 2026?")
    assert ans.abstained and ans.citations == [] and "[S1]" not in ans.answer


@needs_index
def test_unsupported_figure_is_flagged(store):
    r = Retriever(store, None, mode="lexical", top_k=4)
    rag = FinancialReportRAG(r, FakeLLM(["Revenue was ₹9,99,999 crore [S1]."]), SETTINGS)
    ans = rag.ask("What was consolidated revenue?")
    assert ans.ungrounded_figures and ans.unsupported_citations


def test_extract_cited_tags():
    assert extract_cited_tags("A [S2][S1]. B [S2, S3].") == [2, 1, 3]


# ---------------------------------------------------------------- evaluation logic
def test_fact_matching_accepts_equivalent_wording():
    q = BY_ID["Q18"]
    text = "Infosys has been carbon neutral for seven consecutive years; India renewables share is 81.8%."
    assert ev.fact_coverage(q["answer_facts"], text) == 1.0
    assert ev.fact_coverage(BY_ID["Q21"]["answer_facts"], "₹ 328,594 employees") == 1.0
    assert ev.fact_coverage(BY_ID["Q05"]["answer_facts"], "EPS was 64.50") == 0.0


@needs_index
def test_evidence_is_present_in_gold_pages(store):
    df = ev.evidence_in_index(store.chunks, QUESTIONS)
    assert (df["key_fact_coverage_in_gold_chunks"] == 1.0).all()


@needs_index
def test_run_questions_resumes_and_does_not_score_errors_as_wrong(store, tmp_path):
    r = Retriever(store, None, mode="lexical", top_k=4)
    qs = [BY_ID["Q02"], BY_ID["U01"]]
    llm = FakeLLM([Exception("403 permission denied"), "NOT_ANSWERABLE: not in the report."])
    rag = FinancialReportRAG(r, llm, SETTINGS)
    path = tmp_path / "ckpt.jsonl"
    rec = ev.run_questions(rag, qs, path, pause_seconds=0)
    assert "error" in rec["Q02"] and rec["U01"]["abstained"]
    df = ev.score_answers(rec, qs)
    summary = ev.summarise_answers(df)
    assert summary["api_errors_not_scored"] == 1 and "answer_correct_auto" not in summary
    llm.replies = ["Constant currency growth was 3.1% [S1]."]
    rec = ev.run_questions(rag, qs, path, pause_seconds=0)       # only Q02 is asked again
    assert llm.calls == 3 and "error" not in rec["Q02"]


# ---------------------------------------------------------------- LLM retry
def test_retry_with_backoff_then_success(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    llm = FakeLLM([Exception("429 RESOURCE_EXHAUSTED"), Exception("503 UNAVAILABLE"), "ok"])
    assert llm.complete("s", "u") == "ok" and llm.calls == 3


def test_fatal_error_is_not_retried():
    llm = FakeLLM([Exception("404 model not found")])
    with pytest.raises(LLMRequestError) as info:
        llm.complete("s", "u")
    assert llm.calls == 1 and not info.value.retryable


def test_retries_are_bounded(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    llm = FakeLLM([Exception("429 rate limit")] * 10)
    llm.max_retries = 2
    with pytest.raises(LLMRequestError):
        llm.complete("s", "u")
    assert llm.calls == 3


def test_retryable_classifier():
    assert is_retryable(Exception("429 quota")) and not is_retryable(Exception("API key not valid"))
