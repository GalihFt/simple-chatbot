from __future__ import annotations

from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_community.document_compressors import FlashrankRerank
from langchain_qdrant import QdrantVectorStore

from src.config import AppConfig


def build_retriever(vectorstore: QdrantVectorStore, config: AppConfig) -> ContextualCompressionRetriever:
    compressor = FlashrankRerank(
        model="ms-marco-MiniLM-L-12-v2",
        top_n=config.rerank_top_n,
    )

    base_retriever = vectorstore.as_retriever(search_kwargs={"k": config.retriever_k})

    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever,
    )
