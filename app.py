from __future__ import annotations

import streamlit as st

from src.config import get_config
from src.ingestion import ingest_documents
from src.rag_chain import answer_question
from src.vectorstore import index_is_stale, read_index_metadata, vectorstore_exists


st.set_page_config(page_title="Simple RAG Chatbot", page_icon="💬", layout="wide")

config = get_config()


def render_sidebar() -> None:
    st.sidebar.title("Knowledge Base")
    st.sidebar.write("Manage the Markdown source and vector index for the chatbot.")

    has_index = vectorstore_exists(config)
    metadata = read_index_metadata(config)
    stale_index = has_index and index_is_stale(config)
    status_label = "Not built"
    if has_index and stale_index:
        status_label = "Ready (outdated)"
    elif has_index:
        status_label = "Ready"

    st.sidebar.metric("Index status", status_label)
    st.sidebar.caption(f"Markdown: `{config.markdown_path.name}`")
    if metadata:
        st.sidebar.caption(f"Last built: `{metadata.get('built_at_utc', 'unknown')}`")
        st.sidebar.caption(f"Chunks: `{metadata.get('chunk_count', 'unknown')}`")

    if stale_index:
        st.sidebar.warning("The current index may be out of sync with the Markdown file or active config.")

    button_label = "Build Index from Markdown" if not has_index else "Reindex from Markdown"
    if st.sidebar.button(button_label, use_container_width=True):
        with st.sidebar:
            with st.spinner("Building vector store from Markdown..."):
                result = ingest_documents(config)
        st.sidebar.success(
            f"Index built successfully. {result['document_count']} document, {result['chunk_count']} chunks."
        )

    st.sidebar.divider()
    st.sidebar.write("Answers are restricted to the document content only.")
    st.sidebar.markdown("**Source document**")
    st.sidebar.caption("Download the PDF used by this chatbot.")

    if config.pdf_path.exists():
        with config.pdf_path.open("rb") as pdf_file:
            st.sidebar.download_button(
                "Download PDF",
                data=pdf_file.read(),
                file_name=config.pdf_path.name,
                mime="application/pdf",
                use_container_width=True,
            )


def render_sources(response: dict) -> None:
    if not response["sources"]:
        return

    st.markdown("### Context Sources")
    for index, source in enumerate(response["sources"], start=1):
        score = source["score"]
        score_text = f"{score:.3f}" if isinstance(score, (int, float)) else "N/A"
        st.write(f"{index}. `{source['source']}` | relevance score: `{score_text}`")


def render_contexts(response: dict) -> None:
    if not response["contexts"]:
        return

    with st.expander("View context snippets"):
        for index, context in enumerate(response["contexts"], start=1):
            st.markdown(f"**Context {index}**")
            st.write(context[:700] + ("..." if len(context) > 700 else ""))


def render_suggestions(response: dict) -> None:
    suggestions = response.get("suggestions", [])
    if not suggestions:
        return

    st.markdown("### Suggested Questions")
    for suggestion in suggestions:
        st.write(f"- {suggestion}")


def main() -> None:
    render_sidebar()

    st.title("Simple RAG Chatbot")
    st.write(
        "This chatbot answers questions about NVIDIA's First Quarter Fiscal 2025 results document."
    )
    st.write(
        "You can ask about financial metrics such as revenue, gross margin, net income, earnings per share, "
        "operating expenses, dividend changes, stock split details, data center performance, and notable statements "
        "about AI platforms, products, and business highlights mentioned in the report."
    )
    st.caption(
        "The bot only answers from the document. If the document does not clearly support the answer, "
        "it will say so instead of guessing."
    )

    if not vectorstore_exists(config):
        st.info("The vector index is not available yet. Build it from the sidebar before asking questions.")
        return

    if index_is_stale(config):
        st.warning(
            "The saved index appears to be out of sync with the current Markdown file or active configuration. "
            "You can still use the chat, but reindexing is recommended."
        )

    question = st.chat_input("Ask a question about the document...")
    if not question:
        return

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the document for an answer..."):
            response = answer_question(question, config)
        st.write(response["answer"])
        render_suggestions(response)
        render_sources(response)
        render_contexts(response)


if __name__ == "__main__":
    main()
