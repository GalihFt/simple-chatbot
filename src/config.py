from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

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
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "document_embeddings"),
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "80")),
        retriever_k=int(os.getenv("RETRIEVER_K", "8")),
        rerank_top_n=int(os.getenv("RERANK_TOP_N", "3")),
        rerank_min_score=float(os.getenv("RERANK_MIN_SCORE", "0.55")),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5"),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
        groq_temperature=float(os.getenv("GROQ_TEMPERATURE", "0.4")),
        groq_api_key=os.getenv("GROQ_API_KEY"),
    )
