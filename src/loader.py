from __future__ import annotations

from pathlib import Path

from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_core.documents import Document


def load_markdown(md_path: Path) -> list[Document]:
    if not md_path.exists():
        raise FileNotFoundError(f"Markdown file not found: {md_path}")

    loader = UnstructuredMarkdownLoader(str(md_path))
    return loader.load()
