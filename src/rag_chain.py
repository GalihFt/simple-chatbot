from __future__ import annotations

from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from src.config import AppConfig
from src.guardrails import (
    build_fallback_response,
    build_help_response,
    filter_relevant_contexts,
    is_help_intent,
    should_fallback,
)
from src.prompts import SYSTEM_PROMPT
from src.retriever import build_retriever
from src.vectorstore import load_vectorstore


def _build_llm(config: AppConfig) -> ChatGroq:
    if not config.groq_api_key:
        raise ValueError("GROQ_API_KEY is not set.")

    return ChatGroq(
        temperature=config.groq_temperature,
        model_name=config.groq_model,
        api_key=config.groq_api_key,
    )


def _build_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", "{input}"),
        ]
    )


def answer_question(question: str, config: AppConfig) -> dict:
    if is_help_intent(question):
        return build_help_response()

    vectorstore = load_vectorstore(config)
    retriever = build_retriever(vectorstore, config)
    retrieved_docs = retriever.invoke(question)
    filtered_docs = filter_relevant_contexts(retrieved_docs, config)

    if should_fallback(filtered_docs):
        return build_fallback_response()

    llm = _build_llm(config)
    prompt = _build_prompt()
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    result = question_answer_chain.invoke(
        {
            "context": filtered_docs,
            "input": question,
        }
    )

    return {
        "answer": result,
        "sources": [
            {
                "source": doc.metadata.get("source", "unknown"),
                "score": doc.metadata.get("relevance_score"),
            }
            for doc in filtered_docs
        ],
        "contexts": [doc.page_content for doc in filtered_docs],
    }
