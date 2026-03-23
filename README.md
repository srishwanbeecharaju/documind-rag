# 📄 DocuMind — RAG-Based Document Q&A System

> Ask questions about any document in natural language. Get precise, context-grounded answers powered by Retrieval-Augmented Generation (RAG).

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![LangChain](https://img.shields.io/badge/LangChain-0.1+-green?style=flat-square)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4-412991?style=flat-square&logo=openai)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-teal?style=flat-square&logo=fastapi)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)

---

## 🧠 Overview

**DocuMind** is a production-ready Retrieval-Augmented Generation (RAG) pipeline that enables natural language Q&A over custom document collections. Instead of relying solely on LLM parametric memory, it grounds every answer in retrieved document context — reducing hallucinations and improving factual accuracy.

This project demonstrates:
- End-to-end LLM system design (ingestion → retrieval → generation)
- Embedding-based semantic search using FAISS vector store
- Prompt engineering for context-aware, grounded responses
- FastAPI REST API for low-latency model serving (<300ms)
- Modular architecture ready for production integration

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        DocuMind RAG Pipeline                │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   Documents (PDF/TXT/DOCX)                                  │
│        │                                                    │
│        ▼                                                    │
│   ┌─────────────┐    ┌──────────────┐    ┌───────────────┐ │
│   │  Document   │───▶│  Embedding   │───▶│  FAISS Vector │ │
│   │  Loader &   │    │  Model       │    │  Store        │ │
│   │  Chunker    │    │  (OpenAI /   │    │  (Indexed)    │ │
│   └─────────────┘    │  HuggingFace)│    └───────┬───────┘ │
│                      └──────────────┘            │         │
│                                                  │ Retrieve │
│   User Query ─────────────────────────────────▶ │ Top-k    │
│        │                                         │ Chunks   │
│        ▼                                         ▼         │
│   ┌─────────────┐    ┌──────────────┐    ┌───────────────┐ │
│   │  Query      │───▶│  Prompt      │◀───│  Retrieved    │ │
│   │  Embedding  │    │  Engineering │    │  Context      │ │
│   └─────────────┘    └──────┬───────┘    └───────────────┘ │
│                             │                               │
│                             ▼                               │
│                      ┌──────────────┐                       │
│                      │  GPT-4 /     │                       │
│                      │  LLM Layer   │                       │
│                      └──────┬───────┘                       │
│                             │                               │
│                             ▼                               │
│                      Grounded Answer + Source Citations     │
└─────────────────────────────────────────────────────────────┘
```

---

## ✨ Features

- 📥 **Multi-format ingestion** — supports PDF, TXT, DOCX via LangChain document loaders
- ✂️ **Smart chunking** — recursive character splitting with configurable overlap to preserve context
- 🔍 **Semantic search** — FAISS vector store with OpenAI `text-embedding-ada-002` embeddings
- 🤖 **Grounded generation** — GPT-4 answers strictly from retrieved context with source citations
- ⚡ **Fast serving** — FastAPI REST API with <300ms average response latency
- 💾 **Persistent index** — FAISS index saved to disk, no re-embedding on restart
- 🔄 **Modular design** — swap embedding model or LLM backend with minimal code changes

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Orchestration | LangChain |
| Indexing | LlamaIndex (optional pipeline) |
| Embeddings | OpenAI `text-embedding-ada-002` / HuggingFace `all-MiniLM-L6-v2` |
| Vector Store | FAISS |
| LLM | OpenAI GPT-4 |
| API Server | FastAPI + Uvicorn |
| Document Parsing | PyPDF2, python-docx, LangChain loaders |
| Environment | Python 3.10+, pip |

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/srishwanb/documind-rag.git
cd documind-rag
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set your OpenAI API key

```bash
export OPENAI_API_KEY="your-api-key-here"
```

Or create a `.env` file:

```
OPENAI_API_KEY=your-api-key-here
```

### 4. Ingest your documents

```bash
python ingest.py --docs_path ./documents/
```

This will:
- Load all PDFs, TXTs, and DOCXs from the `documents/` folder
- Split them into chunks (default: 500 tokens, 50 overlap)
- Generate embeddings and save FAISS index to `./faiss_index/`

### 5. Run the API server

```bash
uvicorn app.main:app --reload --port 8000
```

### 6. Query your documents

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the key findings in the document?"}'
```

**Response:**
```json
{
  "answer": "The key findings include...",
  "sources": ["document_1.pdf (page 3)", "document_2.pdf (page 7)"],
  "latency_ms": 284
}
```

---

## 📁 Project Structure

```
documind-rag/
├── app/
│   ├── main.py              # FastAPI app and routes
│   ├── rag_pipeline.py      # Core RAG chain (retrieval + generation)
│   └── models.py            # Pydantic request/response schemas
├── ingest.py                # Document loading, chunking, embedding, indexing
├── config.py                # Centralized config (chunk size, model names, etc.)
├── documents/               # Drop your documents here
├── faiss_index/             # Persisted FAISS vector index (auto-generated)
├── requirements.txt
├── .env.example
└── README.md
```

---

## 📊 Performance

| Metric | Value |
|---|---|
| Average query latency | ~280ms |
| Embedding model | `text-embedding-ada-002` (1536-dim) |
| Retrieval | Top-5 chunks by cosine similarity |
| Chunk size | 500 tokens, 50 overlap |
| Tested document size | Up to 200-page PDFs |

---

## 🔧 Configuration

All key parameters are configurable in `config.py`:

```python
CHUNK_SIZE = 500           # tokens per chunk
CHUNK_OVERLAP = 50         # overlap between chunks
TOP_K_RETRIEVAL = 5        # number of chunks to retrieve
EMBEDDING_MODEL = "text-embedding-ada-002"
LLM_MODEL = "gpt-4"
MAX_TOKENS = 1000          # LLM response limit
TEMPERATURE = 0.0          # deterministic responses
```

---

## 🗺️ Roadmap

- [ ] Streaming responses via WebSockets
- [ ] Multi-document collection support with metadata filtering
- [ ] Local LLM support (LLaMA 3, Mistral) via Ollama
- [ ] Conversational memory for multi-turn Q&A
- [ ] Docker containerization for one-command deployment
- [ ] Evaluation pipeline (RAGAS metrics: faithfulness, relevancy)

---

## 📚 References

- [LangChain RAG Documentation](https://python.langchain.com/docs/use_cases/question_answering/)
- [FAISS by Meta AI](https://github.com/facebookresearch/faiss)
- [OpenAI Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)
- Lewis et al., *"Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"*, NeurIPS 2020

---

## 👤 Author

**Srishwan Beecharaju**
MS Computer and Information Sciences — SUNY Polytechnic Institute
[LinkedIn](https://linkedin.com/in/srishwanb) · [Email](mailto:beecharajusrishwan@gmail.com)

---

## 📄 License

MIT License — feel free to use, modify, and distribute.
