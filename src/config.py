from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv


@dataclass(frozen=True)
class AppConfig:
    project_root: Path
    pdf_path: Path
    markdown_path: Path
    qdrant_path: Path
    metadata_path: Path
    qdrant_collection: str
    chunk_size: int
    chunk_overlap: int
    retriever_k: int
    rerank_top_n: int
    rerank_min_score: float
    embedding_model: str
    groq_model: str
    groq_temperature: float
    groq_api_key: str | None


def _get_secret(key: str) -> str | None:
    value = os.getenv(key)
    if value not in (None, ""):
        return value

    try:
        secret_value = st.secrets.get(key)
    except Exception:
        secret_value = None

    if secret_value in (None, ""):
        return None

    return str(secret_value)


def _get_str(key: str, default: str) -> str:
    return _get_secret(key) or default


def _get_int(key: str, default: int) -> int:
    value = _get_secret(key)
    if value is None:
        return default
    return int(value)


def _get_float(key: str, default: float) -> float:
    value = _get_secret(key)
    if value is None:
        return default
    return float(value)


def get_config() -> AppConfig:
    load_dotenv()

    project_root = Path(__file__).resolve().parent.parent
    pdf_path = project_root / "data" / "source" / "nvidia-report.pdf"
    markdown_path = project_root / "data" / "parsed" / "parsed_document.md"
    qdrant_path = project_root / "storage" / "qdrant_db"
    metadata_path = project_root / "storage" / "index_metadata.json"

    return AppConfig(
        project_root=project_root,
        pdf_path=pdf_path,
        markdown_path=markdown_path,
        qdrant_path=qdrant_path,
        metadata_path=metadata_path,
        qdrant_collection=_get_str("QDRANT_COLLECTION", "document_embeddings"),
        chunk_size=_get_int("CHUNK_SIZE", 800),
        chunk_overlap=_get_int("CHUNK_OVERLAP", 80),
        retriever_k=_get_int("RETRIEVER_K", 8),
        rerank_top_n=_get_int("RERANK_TOP_N", 3),
        rerank_min_score=_get_float("RERANK_MIN_SCORE", 0.55),
        embedding_model=_get_str("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5"),
        groq_model=_get_str("GROQ_MODEL", "llama-3.1-8b-instant"),
        groq_temperature=_get_float("GROQ_TEMPERATURE", 0.4),
        groq_api_key=_get_secret("GROQ_API_KEY"),
    )
