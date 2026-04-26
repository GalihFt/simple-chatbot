from __future__ import annotations

import re

from langchain_core.documents import Document

from src.config import AppConfig
from src.prompts import FALLBACK_ANSWER, HELP_ANSWER

SUGGESTED_QUESTIONS = [
    "What was NVIDIA's revenue for Q1 FY2025?",
    "What was the gross margin in Q1 FY25?",
    "Did NVIDIA increase its quarterly cash dividend?",
    "What were the major operating expenses in Q1 FY2025?",
    "What did Jensen Huang say about AI factories?",
    "What products or platforms were highlighted in the report?",
]

HELP_PATTERNS = [
    r"\bwhat can you do\b",
    r"\bwhat can u do\b",
    r"\bhelp\b",
    r"\bexample questions\b",
    r"\bhow should i ask\b",
    r"\bhow do i ask\b",
]


def filter_relevant_contexts(documents: list[Document], config: AppConfig) -> list[Document]:
    filtered: list[Document] = []

    for doc in documents:
        content = doc.page_content.strip()
        score = doc.metadata.get("relevance_score")
        if not content:
            continue
        if score is not None and score < config.rerank_min_score:
            continue
        filtered.append(doc)

    return filtered


def should_fallback(documents: list[Document]) -> bool:
    return len(documents) == 0


def build_fallback_response() -> dict:
    return {
        "answer": FALLBACK_ANSWER,
        "sources": [],
        "contexts": [],
        "suggestions": SUGGESTED_QUESTIONS,
    }


def is_help_intent(question: str) -> bool:
    normalized = question.strip().lower()
    return any(re.search(pattern, normalized) for pattern in HELP_PATTERNS)


def build_help_response() -> dict:
    return {
        "answer": HELP_ANSWER,
        "sources": [],
        "contexts": [],
        "suggestions": SUGGESTED_QUESTIONS,
    }
