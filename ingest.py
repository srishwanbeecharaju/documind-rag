"""
ingest.py — Document loading, chunking, embedding, and FAISS indexing.

Usage:
    python ingest.py --docs_path ./documents/

Supports: PDF, TXT, DOCX
"""

import os
import argparse
import time
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

import config


def load_documents(docs_path: str) -> list:
    """Load all supported documents from the given directory."""
    docs_path = Path(docs_path)
    if not docs_path.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_path}")

    all_docs = []
    supported = {".pdf": PyPDFLoader, ".txt": TextLoader, ".docx": Docx2txtLoader}
    found = list(docs_path.rglob("*"))

    print(f"\n📂 Scanning: {docs_path.resolve()}")
    print(f"   Found {len(found)} files total\n")

    for file_path in found:
        ext = file_path.suffix.lower()
        if ext not in supported:
            continue
        try:
            loader_cls = supported[ext]
            loader = loader_cls(str(file_path))
            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = file_path.name
            all_docs.extend(docs)
            print(f"   ✅ Loaded: {file_path.name}  ({len(docs)} page/s)")
        except Exception as e:
            print(f"   ⚠️  Skipped {file_path.name}: {e}")

    print(f"\n   Total pages/sections loaded: {len(all_docs)}")
    return all_docs


def chunk_documents(documents: list) -> list:
    """Split documents into overlapping chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"\n✂️  Chunking complete: {len(documents)} pages → {len(chunks)} chunks")
    print(f"   Chunk size: {config.CHUNK_SIZE} tokens | Overlap: {config.CHUNK_OVERLAP}")
    return chunks


def build_faiss_index(chunks: list, index_path: str) -> FAISS:
    """Generate embeddings and build FAISS vector store."""
    if not config.OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not set. Check your .env file.")

    print(f"\n🔢 Generating embeddings using: {config.EMBEDDING_MODEL}")
    print(f"   Embedding {len(chunks)} chunks — this may take a moment...\n")

    embeddings = OpenAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        openai_api_key=config.OPENAI_API_KEY,
    )

    start = time.time()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    elapsed = round(time.time() - start, 2)

    os.makedirs(index_path, exist_ok=True)
    vectorstore.save_local(index_path)

    print(f"   ✅ Embeddings complete in {elapsed}s")
    print(f"   💾 FAISS index saved to: {index_path}/")
    return vectorstore


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into FAISS vector store.")
    parser.add_argument("--docs_path", type=str, default=config.DOCS_PATH, help="Path to documents folder")
    parser.add_argument("--index_path", type=str, default=config.FAISS_INDEX_PATH, help="Path to save FAISS index")
    args = parser.parse_args()

    print("=" * 55)
    print("         DocuMind — Document Ingestion Pipeline")
    print("=" * 55)

    documents = load_documents(args.docs_path)
    if not documents:
        print("\n❌ No supported documents found. Add PDFs, TXTs, or DOCXs to the documents/ folder.")
        return

    chunks = chunk_documents(documents)
    build_faiss_index(chunks, args.index_path)

    print("\n" + "=" * 55)
    print("✅ Ingestion complete! Run the API with:")
    print("   uvicorn app.main:app --reload --port 8000")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
