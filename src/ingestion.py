from __future__ import annotations

from src.config import AppConfig
from src.loader import load_markdown
from src.splitter import split_documents
from src.vectorstore import build_index_metadata, build_vectorstore, write_index_metadata


def ingest_documents(config: AppConfig) -> dict:
    documents = load_markdown(config.markdown_path)
    chunks = split_documents(documents, config)
    build_vectorstore(chunks, config)
    metadata = build_index_metadata(config, len(chunks))
    write_index_metadata(config, metadata)

    return {
        "markdown_path": str(config.markdown_path),
        "document_count": len(documents),
        "chunk_count": len(chunks),
        "built_at_utc": metadata["built_at_utc"],
    }
