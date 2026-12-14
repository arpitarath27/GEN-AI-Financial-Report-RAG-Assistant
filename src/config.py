"""Project settings, loaded from environment variables / a local .env file.

Every path is resolved relative to the project root, so the notebook, the
Streamlit app and the modules all work no matter where they are launched from
(local machine or Google Colab).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODELS = {
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",   # change via LLM_MODEL if your key has access to a different model
}

# Pages that fall after the last PDF bookmark but belong to a different part of
# the document (start PDF page -> section name). Specific to the Infosys report;
# set to {} (or edit) when indexing a different report.
DEFAULT_EXTRA_SECTIONS = {
    357: "Notice of the 45th Annual General Meeting",
    382: "Safe harbor statement",
}


def _resolve(path_str: str) -> Path:
    path = Path(path_str).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    company_name: str = "Infosys Limited"
    pdf_path: Path = PROJECT_ROOT / "data" / "infosys-ar-26.pdf"
    index_root: Path = PROJECT_ROOT / "data" / "index"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    chunk_size: int = 1200          # characters
    chunk_overlap: int = 200        # characters
    table_chunk_max_chars: int = 1800
    top_k: int = 8
    retrieval_mode: str = "hybrid"     # hybrid | dense | lexical
    candidate_k: int = 40
    min_relevance_score: float = 0.0   # 0 disables the score gate
    llm_provider: str = "gemini"
    llm_model: str = DEFAULT_MODELS["gemini"]
    max_answer_tokens: int = 1200
    request_delay: float = 4.0       # seconds between LLM calls in evaluation runs (free-tier friendly)
    max_retries: int = 5             # retries for rate-limit / temporary server errors
    extra_sections: dict = field(default_factory=lambda: dict(DEFAULT_EXTRA_SECTIONS))

    @property
    def doc_id(self) -> str:
        return self.pdf_path.stem

    @property
    def index_dir(self) -> Path:
        return self.index_root / self.doc_id


def load_settings() -> Settings:
    """Read settings from the environment (after loading PROJECT_ROOT/.env)."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)

    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if provider not in DEFAULT_MODELS:
        raise ValueError(
            f"LLM_PROVIDER must be one of {sorted(DEFAULT_MODELS)}, got '{provider}'."
        )
    model = os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODELS[provider]

    return Settings(
        company_name=os.getenv("COMPANY_NAME", "Infosys Limited"),
        pdf_path=_resolve(os.getenv("REPORT_PDF_PATH", "data/infosys-ar-26.pdf")),
        index_root=_resolve(os.getenv("INDEX_DIR", "data/index")),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"),
        chunk_size=int(os.getenv("CHUNK_SIZE", "1200")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200")),
        top_k=int(os.getenv("TOP_K", "8")),
        retrieval_mode=os.getenv("RETRIEVAL_MODE", "hybrid").strip().lower(),
        candidate_k=int(os.getenv("CANDIDATE_K", "40")),
        min_relevance_score=float(os.getenv("MIN_RELEVANCE_SCORE", "0.0")),
        llm_provider=provider,
        llm_model=model,
        max_answer_tokens=int(os.getenv("MAX_ANSWER_TOKENS", "1200")),
        request_delay=float(os.getenv("REQUEST_DELAY", "4")),
        max_retries=int(os.getenv("MAX_RETRIES", "5")),
    )
