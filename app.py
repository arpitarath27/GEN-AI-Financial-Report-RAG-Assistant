"""Streamlit front end for the Financial Report Analysis Assistant.

Run from the project folder:   streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from src.config import load_settings
from src.llm import MissingCredentialError, get_llm_client
from src.rag_pipeline import FinancialReportRAG
from src.retrieval import load_or_build_retriever

st.set_page_config(page_title="Financial Report Analysis Assistant", page_icon="📄", layout="wide")

EXAMPLE_QUESTIONS = [
    "What was Infosys's consolidated revenue in fiscal 2026 and how much did it grow?",
    "Which business segment contributed the most revenue in fiscal 2026?",
    "What risk does Infosys identify related to artificial intelligence?",
    "How many times did the Audit Committee meet during the year?",
]


@st.cache_resource(show_spinner="Loading the report index (the first run builds it and can take a few minutes)...")
def get_retriever():
    settings = load_settings()
    return settings, load_or_build_retriever(settings, show_progress=False)


def get_rag() -> FinancialReportRAG:
    settings, retriever = get_retriever()
    return FinancialReportRAG(retriever, get_llm_client(settings), settings)


def show_answer(result: dict) -> None:
    if result["abstained"]:
        st.warning("The report does not provide enough information to answer this.")
    st.markdown(result["answer"])
    for warning in result["warnings"]:
        st.caption(f"⚠️ {warning}")

    if result["citations"]:
        st.markdown("**Sources** (click to read the cited passage)")
        for c in result["citations"]:
            title = f"[{c['tag']}] {c['label']} — {c['section']}" + (f" › {c['heading']}" if c["heading"] else "")
            with st.expander(title):
                st.text(c["passage"])
    with st.expander(f"All retrieved passages ({len(result['retrieved'])})"):
        for item in result["retrieved"]:
            st.markdown(f"**[S{item['rank']}]** PDF p. {item['pdf_page']} · {item['content_type']} · hybrid score {item['final_score']:.4f}")
            st.text(item["text"])
    if result["standalone_question"] != result["question"]:
        st.caption(f"Searched as: {result['standalone_question']}")


def to_display(answer) -> dict:
    return {
        "question": answer.question,
        "standalone_question": answer.standalone_question,
        "answer": answer.answer,
        "abstained": answer.abstained,
        "warnings": answer.warnings,
        "citations": [
            {"tag": c.tag, "label": c.label, "section": c.section, "heading": c.heading,
             "passage": c.passage} for c in answer.citations
        ],
        "retrieved": [
            {"rank": r.rank, "pdf_page": r.chunk.pdf_page, "content_type": r.chunk.content_type,
             "final_score": r.final_score, "text": r.chunk.text}
            for r in answer.retrieved
        ],
    }


# ----------------------------------------------------------------------------- #
# Page
# ----------------------------------------------------------------------------- #
st.title("📄 Financial Report Analysis Assistant")
st.caption(
    "Answers are generated only from the Infosys Integrated Annual Report 2025-26 and cite PDF pages (with the printed page where it can be identified). "
    "This tool explains disclosed information; it is not financial or investment advice."
)

settings = load_settings()
with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Passages retrieved per question", 4, 12, settings.top_k)
    st.markdown(f"**LLM:** {settings.llm_provider} / `{settings.llm_model}`")
    st.markdown(f"**Embeddings:** `{settings.embedding_model}` · retrieval: `{settings.retrieval_mode}`")
    st.markdown(f"**Report:** `{settings.pdf_path.name}`")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.pop("messages", None)
        st.rerun()
    st.divider()
    st.markdown("**Try asking**")
    for example in EXAMPLE_QUESTIONS:
        if st.button(example, key=example, use_container_width=True):
            st.session_state["queued_question"] = example

if not settings.pdf_path.exists():
    st.error(
        f"The annual report was not found at `{settings.pdf_path}`. "
        "Place `infosys-ar-26.pdf` in the `data/` folder (or set REPORT_PDF_PATH in `.env`) and reload."
    )
    st.stop()

messages: list[dict] = st.session_state.setdefault("messages", [])
for message in messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            show_answer(message["content"])

question = st.chat_input("Ask a question about the annual report...") or st.session_state.pop("queued_question", None)
if question:
    with st.chat_message("user"):
        st.markdown(question)
    messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        try:
            rag = get_rag()
            history = [
                {"question": messages[i]["content"], "answer": messages[i + 1]["content"]["answer"]}
                for i in range(0, len(messages) - 1, 2)
                if messages[i]["role"] == "user" and i + 1 < len(messages)
            ]
            with st.spinner("Searching the report and drafting an answer..."):
                result = to_display(rag.ask(question, history=history, top_k=top_k))
            show_answer(result)
            messages.append({"role": "assistant", "content": result})
        except MissingCredentialError as exc:
            messages.pop()  # do not keep the unanswered question in the history
            st.error(str(exc))
        except Exception as exc:
            messages.pop()
            st.error(f"Something went wrong while answering: {type(exc).__name__}: {exc}")
