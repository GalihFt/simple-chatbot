# Simple RAG Chatbot for NVIDIA Q1 FY2025

**Live Demo:** https://simple-chatbot-nvidiaq1fy2025.streamlit.app/

This app answers questions about **NVIDIA's First Quarter Fiscal 2025 results document**. It uses a parsed Markdown version of the report as the retrieval source, stores embeddings in a local Qdrant vector database, reranks retrieved chunks, and generates answers with Groq.

This project is a continuation of [rag-practice](https://github.com/GalihFt/rag-practice). It was built as a follow-up project to deepen my understanding of Retrieval-Augmented Generation (RAG) by moving from notebook-based experimentation into a more complete application with a simple user interface.

## What This Project Demonstrates

- Building a small end-to-end RAG application with a clean project structure
- Converting notebook experimentation into a reusable app
- Retrieval with embeddings + vector database + reranking
- Guardrails to reduce hallucinations
- A lightweight Streamlit interface for document-grounded Q&A
- A prebuilt local vector index so the app can run immediately after cloning

## Document Scope

This chatbot is designed for questions about:

- NVIDIA Q1 FY2025 revenue and growth
- GAAP and Non-GAAP metrics
- Gross margin, net income, operating income, and EPS
- Operating expenses
- Data Center revenue and performance highlights
- Dividend increase details
- Stock split details
- Quotes and business commentary from the report
- AI platform and product mentions such as Hopper, Blackwell, Spectrum-X, and NVIDIA NIM

It is **not** intended to answer general NVIDIA questions outside the provided document.

## Tech Stack

- **UI:** Streamlit
- **LLM:** Groq
- **Embeddings:** FastEmbed (`BAAI/bge-base-en-v1.5`)
- **Vector Store:** Local Qdrant
- **Reranking:** Flashrank
- **Document Source:** Parsed Markdown
- **Language Framework:** LangChain components

## Project Structure

```text
chat-bot/
|-- app.py
|-- requirements.txt
|-- .env.example
|-- README.md
|-- data/
|   |-- parsed/
|   |   `-- parsed_document.md
|   `-- source/
|       `-- nvidia-report.pdf
|-- notebooks/
|   `-- RAG_Practice.ipynb
|-- src/
|   |-- __init__.py
|   |-- config.py
|   |-- guardrails.py
|   |-- ingestion.py
|   |-- loader.py
|   |-- prompts.py
|   |-- rag_chain.py
|   |-- retriever.py
|   |-- splitter.py
|   `-- vectorstore.py
`-- storage/
    |-- index_metadata.json
    `-- qdrant_db/
```

## How It Works

1. The source document is stored as Markdown in `data/parsed/parsed_document.md`.
2. The document is split into chunks.
3. Each chunk is embedded with FastEmbed.
4. Embeddings are stored in a local Qdrant collection.
5. User questions are matched against the vector store.
6. Retrieved chunks are reranked with Flashrank.
7. The final context is sent to Groq with a document-grounded prompt.
8. If the answer is not clearly supported, the app returns a safe fallback and suggested questions.

## Features

- Ask questions about the report in a simple chat interface
- Download the original PDF from the sidebar
- Reindex the vector store from the Markdown source
- Detect help-style prompts such as `what can you do`
- Show suggested questions when the answer is not found
- Show supporting context snippets for transparency
- Warn when the saved index may be outdated

## Clone and Run

### 1. Clone the repository

Replace the URL below with your repository URL:

```bash
git clone https://github.com/GalihFt/simple-chatbot
cd simple-chatbot
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Create your local environment file

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

macOS / Linux:

```bash
cp .env.example .env
```

### 5. Add your Groq API key

Edit `.env` and set:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_TEMPERATURE=0.4
QDRANT_COLLECTION=document_embeddings
CHUNK_SIZE=800
CHUNK_OVERLAP=80
RETRIEVER_K=8
RERANK_TOP_N=3
RERANK_MIN_SCORE=0.55
EMBEDDING_MODEL=BAAI/bge-base-en-v1.5
GROQ_MODEL=llama-3.1-8b-instant
```

### 6. Run the Streamlit app

```bash
streamlit run app.py
```

Then open the local URL shown by Streamlit, usually:

```text
http://localhost:8501
```

## Using the App

- If a prebuilt index already exists in `storage/qdrant_db`, the app can be used immediately.
- If the Markdown file changes, click **Reindex from Markdown** in the sidebar.
- Ask focused questions in English for the best retrieval quality.
- If the chatbot cannot answer, it will show fallback guidance and suggested questions.

## Environment Variables

| Variable              | Description                                 |
| --------------------- | ------------------------------------------- |
| `GROQ_API_KEY`      | Your Groq API key                           |
| `GROQ_TEMPERATURE`  | Sampling temperature for the answer model   |
| `QDRANT_COLLECTION` | Local Qdrant collection name                |
| `CHUNK_SIZE`        | Character length for each chunk             |
| `CHUNK_OVERLAP`     | Overlap between chunks                      |
| `RETRIEVER_K`       | Number of chunks retrieved before reranking |
| `RERANK_TOP_N`      | Number of chunks kept after reranking       |
| `RERANK_MIN_SCORE`  | Minimum rerank score before fallback        |
| `EMBEDDING_MODEL`   | Embedding model name                        |
| `GROQ_MODEL`        | Groq model name                             |

## Prebuilt Index

This project keeps a prebuilt local vector index in `storage/qdrant_db/` so the app can work quickly after cloning.

It also stores metadata in `storage/index_metadata.json` to help detect whether the index may be outdated. If the Markdown content or retrieval configuration changes, the app will recommend reindexing.

## Guardrails

This project includes simple guardrails:

- answer only from retrieved document context
- return a fallback if relevant support is missing
- avoid answering unsupported questions
- offer suggested follow-up questions when useful

## Known Limitations

- The chatbot is built for **one document**, not a document collection
- Retrieval works best when the question wording is close to the document language
- It does not support multi-turn memory yet
- It may still answer too briefly for some direct fact questions
- It is best suited for demo, learning, and portfolio use rather than production traffic
