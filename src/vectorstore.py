from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime

from langchain_core.documents import Document
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from src.config import AppConfig


def get_embeddings(config: AppConfig) -> FastEmbedEmbeddings:
    return FastEmbedEmbeddings(model_name=config.embedding_model)


def _close_client(client: QdrantClient) -> None:
    close_method = getattr(client, "close", None)
    if callable(close_method):
        close_method()


def _calculate_file_sha256(path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_index_metadata(config: AppConfig, chunk_count: int) -> dict:
    return {
        "markdown_path": str(config.markdown_path.relative_to(config.project_root)),
        "markdown_sha256": _calculate_file_sha256(config.markdown_path),
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "embedding_model": config.embedding_model,
        "qdrant_collection": config.qdrant_collection,
        "chunk_count": chunk_count,
        "built_at_utc": datetime.now(UTC).isoformat(),
    }


def write_index_metadata(config: AppConfig, metadata: dict) -> None:
    config.metadata_path.parent.mkdir(parents=True, exist_ok=True)
    config.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def read_index_metadata(config: AppConfig) -> dict | None:
    if not config.metadata_path.exists():
        return None

    return json.loads(config.metadata_path.read_text(encoding="utf-8-sig"))


def index_is_stale(config: AppConfig) -> bool:
    metadata = read_index_metadata(config)
    if metadata is None:
        return True

    if not config.markdown_path.exists():
        return True

    current_signature = {
        "markdown_sha256": _calculate_file_sha256(config.markdown_path),
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "embedding_model": config.embedding_model,
        "qdrant_collection": config.qdrant_collection,
    }

    for key, value in current_signature.items():
        if metadata.get(key) != value:
            return True

    return False


def build_vectorstore(chunks: list[Document], config: AppConfig) -> QdrantVectorStore:
    if not chunks:
        raise ValueError("Cannot build vector store from empty chunks.")

    config.qdrant_path.mkdir(parents=True, exist_ok=True)
    client = QdrantClient(path=str(config.qdrant_path))
    collections = client.get_collections().collections
    if any(item.name == config.qdrant_collection for item in collections):
        client.delete_collection(config.qdrant_collection)
    _close_client(client)

    embeddings = get_embeddings(config)

    return QdrantVectorStore.from_documents(
        chunks,
        embeddings,
        path=str(config.qdrant_path),
        collection_name=config.qdrant_collection,
    )


def vectorstore_exists(config: AppConfig) -> bool:
    if not config.qdrant_path.exists():
        return False

    client = QdrantClient(path=str(config.qdrant_path))
    try:
        collections = client.get_collections().collections
        return any(item.name == config.qdrant_collection for item in collections)
    finally:
        _close_client(client)


def load_vectorstore(config: AppConfig) -> QdrantVectorStore:
    if not vectorstore_exists(config):
        raise FileNotFoundError("Vector store has not been built yet.")

    client = QdrantClient(path=str(config.qdrant_path))
    embeddings = get_embeddings(config)
    return QdrantVectorStore(
        client=client,
        collection_name=config.qdrant_collection,
        embedding=embeddings,
    )
