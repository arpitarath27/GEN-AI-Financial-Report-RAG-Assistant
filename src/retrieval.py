"""Embeddings, FAISS vector store (persisted to disk), BM25 keyword index and hybrid retrieval.

The index is built once from the PDF and re-used afterwards. `load_or_build_retriever`
rebuilds it automatically when the PDF, the embedding model or the chunking
parameters change.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .chunking import Chunk, chunk_document
from .config import Settings
from .document_processing import ExtractedDocument, extract_document, file_sha256
from .query_analysis import analyse_query, QueryPlan

# Retrieval models are trained with task prefixes; using them noticeably helps quality.
_QUERY_PREFIXES = {
    "bge-": "Represent this sentence for searching relevant passages: ",
    "e5-": "query: ",
}
_PASSAGE_PREFIXES = {"e5-": "passage: "}


def _prefix_for(model_name: str, table: dict[str, str]) -> str:
    name = model_name.lower()
    if "bge-m3" in name:  # bge-m3 is used without an instruction
        return ""
    for key, prefix in table.items():
        if key in name:
            return prefix
    return ""


class Embedder:
    """Sentence-Transformers wrapper that returns L2-normalised float32 vectors."""

    def __init__(self, model_name: str, device: str | None = None):
        from sentence_transformers import SentenceTransformer  # imported lazily (heavy)

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.query_prefix = _prefix_for(model_name, _QUERY_PREFIXES)
        self.passage_prefix = _prefix_for(model_name, _PASSAGE_PREFIXES)

    @property
    def dimension(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def _encode(self, texts: list[str], batch_size: int, show_progress: bool) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
        return np.ascontiguousarray(vectors, dtype="float32")

    def encode_passages(self, texts: list[str], batch_size: int = 32, show_progress: bool = True) -> np.ndarray:
        return self._encode([self.passage_prefix + t for t in texts], batch_size, show_progress)

    def encode_query(self, query: str) -> np.ndarray:
        return self._encode([self.query_prefix + query], batch_size=1, show_progress=False)


@dataclass
class RetrievedChunk:
    rank: int
    score: float          # dense cosine similarity (0.0 when the dense index was not used)
    chunk: Chunk
    lexical_score: float = 0.0   # BM25 score normalised to 0-1 within the query
    final_score: float = 0.0     # hybrid score used for the ranking


_STOPWORDS = frozenset(
    "a an the of in on for to and or is are was were be by with as at from what which how who did does do has have had "
    "its it this that their there during into than then".split()
)


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s", "ly"):
        if len(word) > 4 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def tokenize(text: str) -> list[str]:
    """Lower-case word/number tokens with a light stemmer. Keeps figures such as 1,78,650 and 71.58 whole."""
    text = text.lower().replace("\u2019", "'")
    words = re.findall(r"[a-z0-9\u20b9%]+(?:[.,'-][a-z0-9]+)*", text)
    return [_stem(w) for w in words if w not in _STOPWORDS]


class LexicalIndex:
    """BM25 keyword index over the chunks (built in memory in about a second, so it is never stale)."""

    def __init__(self, chunks: list[Chunk]):
        from rank_bm25 import BM25Okapi

        # the heading is repeated so that "Consolidated Balance Sheet" counts for more than a passing mention
        self._bm25 = BM25Okapi([tokenize(f"{c.section} {c.heading} {c.heading} {c.text}") for c in chunks])

    def scores(self, query: str) -> np.ndarray:
        raw = np.asarray(self._bm25.get_scores(tokenize(query)), dtype="float64")
        top = raw.max() if raw.size else 0.0
        return raw / top if top > 0 else raw


def rrf(ranked_lists: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal rank fusion: each list contributes 1 / (k + rank)."""
    fused: dict[int, float] = {}
    for ranking in ranked_lists:
        for position, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + position)
    return fused


class VectorStore:
    """FAISS inner-product index + the chunk records (text and metadata) it points to."""

    INDEX_FILE = "faiss.index"
    CHUNKS_FILE = "chunks.jsonl"
    META_FILE = "index_meta.json"

    def __init__(self, index, chunks: list[Chunk], meta: dict):
        self.index = index
        self.chunks = chunks
        self.meta = meta

    @classmethod
    def build(cls, chunks: list[Chunk], vectors: np.ndarray, meta: dict) -> "VectorStore":
        import faiss

        if len(chunks) != len(vectors):
            raise ValueError("Number of chunks and vectors must match.")
        index = faiss.IndexFlatIP(vectors.shape[1])  # exact search; ~1.7k vectors needs no ANN
        index.add(vectors)
        return cls(index, chunks, {**meta, "n_chunks": len(chunks), "dimension": int(vectors.shape[1])})

    def save(self, directory: Path) -> None:
        import faiss

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / self.INDEX_FILE))
        with open(directory / self.CHUNKS_FILE, "w", encoding="utf-8") as handle:
            for chunk in self.chunks:
                handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
        (directory / self.META_FILE).write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        import faiss

        directory = Path(directory)
        index = faiss.read_index(str(directory / cls.INDEX_FILE))
        with open(directory / cls.CHUNKS_FILE, encoding="utf-8") as handle:
            chunks = [Chunk.from_dict(json.loads(line)) for line in handle if line.strip()]
        meta = json.loads((directory / cls.META_FILE).read_text(encoding="utf-8"))
        if index.ntotal != len(chunks):
            raise ValueError("Index and chunk file are out of sync - rebuild the index.")
        return cls(index, chunks, meta)

    @classmethod
    def exists(cls, directory: Path) -> bool:
        directory = Path(directory)
        return all((directory / name).exists() for name in (cls.INDEX_FILE, cls.CHUNKS_FILE, cls.META_FILE))

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        k = min(k, len(self.chunks))
        scores, ids = self.index.search(query_vector, k)
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]


class Retriever:
    """Hybrid retriever: dense (FAISS) + keyword (BM25) fused with RRF, then statement-aware priors.

    mode = "hybrid" (default) | "dense" | "lexical". `dense` reproduces the original behaviour, so the
    notebook can report an ablation. The prior only re-orders candidates that were already retrieved by
    one of the two searches; it never adds evidence by itself.
    """

    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder | None,
        top_k: int = 8,
        min_score: float = 0.0,
        mode: str = "hybrid",
        candidate_k: int = 40,
        rrf_k: int = 60,
        prior_weight: float = 0.002,
    ):
        if mode not in ("hybrid", "dense", "lexical"):
            raise ValueError("mode must be 'hybrid', 'dense' or 'lexical'")
        if mode != "lexical" and embedder is None:
            raise ValueError("An embedder is required for dense / hybrid retrieval.")
        self.store, self.embedder = store, embedder
        self.top_k, self.min_score, self.mode = top_k, min_score, mode
        self.candidate_k, self.rrf_k, self.prior_weight = candidate_k, rrf_k, prior_weight
        self.lexical = LexicalIndex(store.chunks) if mode != "dense" else None
        self._lower_heads = [f"{c.heading} {c.section}".lower() for c in store.chunks]

    # -- priors ----------------------------------------------------------------
    def _prior(self, idx: int, plan: QueryPlan) -> float:
        head_section = self._lower_heads[idx]
        heading = self.store.chunks[idx].heading.lower()
        bonus = 0.0
        if plan.heading_patterns and any(re.search(p, heading) for p in plan.heading_patterns):
            bonus += 1.0          # the question names a line item that lives in this statement
        if not plan.wants_standalone:
            if "consolidated" in head_section:
                bonus += 1.0 if plan.heading_patterns else 0.3
            if "standalone" in head_section:
                bonus -= 1.0      # an unqualified question means the consolidated figures
        return bonus * self.prior_weight   # in RRF units: one full bonus is worth ~ a jump from rank 10 to rank 1

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        k = top_k or self.top_k
        plan = analyse_query(query)
        n = len(self.store.chunks)
        dense_scores: dict[int, float] = {}
        rankings: list[list[int]] = []

        if self.mode in ("hybrid", "dense"):
            vector = self.embedder.encode_query(plan.original)
            scores, ids = self.store.index.search(vector, min(max(self.candidate_k, k), n))
            dense_ids = [int(i) for i in ids[0] if i != -1]
            dense_scores = {int(i): float(s) for s, i in zip(scores[0], ids[0]) if i != -1}
            rankings.append(dense_ids)
        lexical = None
        if self.mode in ("hybrid", "lexical"):
            lexical = self.lexical.scores(plan.expanded)
            rankings.append([int(i) for i in np.argsort(-lexical)[: max(self.candidate_k, k)]])

        if self.mode == "dense":
            final = {i: s for i, s in dense_scores.items()}
        else:
            final = rrf(rankings, self.rrf_k)
            final = {i: s + self._prior(i, plan) for i, s in final.items()}

        order = sorted(final, key=lambda i: -final[i])[:k]
        results = [
            RetrievedChunk(
                rank=pos + 1,
                score=dense_scores.get(i, 0.0),
                chunk=self.store.chunks[i],
                lexical_score=float(lexical[i]) if lexical is not None else 0.0,
                final_score=float(final[i]),
            )
            for pos, i in enumerate(order)
        ]
        if self.min_score > 0 and self.mode == "dense":
            results = [r for r in results if r.score >= self.min_score]
        return results


# --------------------------------------------------------------------------- #
# Build / load
# --------------------------------------------------------------------------- #
def _index_signature(settings: Settings, pdf_sha: str) -> dict:
    return {
        "pdf_sha256": pdf_sha,
        "embedding_model": settings.embedding_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "table_chunk_max_chars": settings.table_chunk_max_chars,
    }


def build_index(
    settings: Settings,
    embedder: Embedder,
    document: ExtractedDocument | None = None,
    show_progress: bool = True,
) -> VectorStore:
    """Extract -> chunk -> embed -> index -> save. Returns the new store."""
    document = document or extract_document(
        settings.pdf_path, extra_sections=settings.extra_sections, show_progress=show_progress
    )
    chunks = chunk_document(
        document,
        doc_id=settings.doc_id,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        table_max_chars=settings.table_chunk_max_chars,
    )
    vectors = embedder.encode_passages([c.embed_text for c in chunks], show_progress=show_progress)
    meta = {
        **_index_signature(settings, document.sha256),
        "doc_id": settings.doc_id,
        "doc_title": document.title,
        "company": settings.company_name,
        "source_file": document.path.name,
        "n_pdf_pages": document.n_pages,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    store = VectorStore.build(chunks, vectors, meta)
    store.save(settings.index_dir)
    return store


def load_or_build_retriever(
    settings: Settings,
    force_rebuild: bool = False,
    embedder: Embedder | None = None,
    show_progress: bool = True,
    document: ExtractedDocument | None = None,
) -> Retriever:
    """Load the saved index if it matches the current PDF and settings, else rebuild it.

    Pass `document` (an already extracted PDF) to avoid extracting the PDF a second time.
    """
    if not settings.pdf_path.exists():
        raise FileNotFoundError(
            f"Annual report not found at {settings.pdf_path}. "
            "Place the PDF there or set REPORT_PDF_PATH in your .env file."
        )
    embedder = embedder or Embedder(settings.embedding_model)
    signature = _index_signature(settings, file_sha256(settings.pdf_path))

    store = None
    if not force_rebuild and VectorStore.exists(settings.index_dir):
        candidate = VectorStore.load(settings.index_dir)
        if all(candidate.meta.get(key) == value for key, value in signature.items()):
            store = candidate
    if store is None:
        store = build_index(settings, embedder, document=document, show_progress=show_progress)
    return Retriever(
        store,
        embedder,
        top_k=settings.top_k,
        min_score=settings.min_relevance_score,
        mode=settings.retrieval_mode,
        candidate_k=settings.candidate_k,
    )
