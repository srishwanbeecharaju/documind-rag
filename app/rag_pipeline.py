"""
rag_pipeline.py — Core RAG chain: retrieval + prompt engineering + generation.

Loads the FAISS index, retrieves top-k relevant chunks for a query,
constructs a grounded prompt, and returns a GPT-4 answer with source citations.
"""

import time
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser

import config


# ── Prompt Template ────────────────────────────────────────────────────────────
# Instructs the LLM to answer ONLY from retrieved context.
# This is the core of responsible, grounded RAG — no hallucination.

RAG_PROMPT_TEMPLATE = """You are a precise, factual assistant that answers questions
strictly based on the provided document context. Do not use any outside knowledge.
If the answer is not found in the context, say "I could not find this information
in the provided documents."

Context:
{context}

Question: {question}

Answer (cite the source document and page where possible):"""

RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template=RAG_PROMPT_TEMPLATE,
)


def format_docs(docs: list) -> str:
    """Format retrieved document chunks into a single context string."""
    formatted = []
    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "")
        page_str = f" (page {page + 1})" if page != "" else ""
        formatted.append(f"[Source {i+1}: {source}{page_str}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


def extract_sources(docs: list) -> list:
    """Extract unique source citations from retrieved documents."""
    sources = []
    seen = set()
    for doc in docs:
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "")
        label = f"{source} (page {page + 1})" if page != "" else source
        if label not in seen:
            sources.append(label)
            seen.add(label)
    return sources


class RAGPipeline:
    """
    End-to-end RAG pipeline.

    Workflow:
        1. Load FAISS index from disk
        2. Embed user query
        3. Retrieve top-k semantically similar chunks
        4. Inject chunks into prompt template
        5. Call GPT-4 for grounded answer
        6. Return answer + source citations + latency
    """

    def __init__(self, index_path: str = config.FAISS_INDEX_PATH):
        print("🔄 Loading RAG pipeline...")

        if not config.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY not set. Check your .env file.")

        # Embeddings — same model used during ingestion
        self.embeddings = OpenAIEmbeddings(
            model=config.EMBEDDING_MODEL,
            openai_api_key=config.OPENAI_API_KEY,
        )

        # Load persisted FAISS index
        try:
            self.vectorstore = FAISS.load_local(
                index_path,
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
            print(f"   ✅ FAISS index loaded from: {index_path}/")
        except Exception as e:
            raise RuntimeError(
                f"Could not load FAISS index from '{index_path}'. "
                f"Run `python ingest.py` first.\n\nOriginal error: {e}"
            )

        # Retriever — top-k similarity search
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": config.TOP_K_RETRIEVAL},
        )

        # LLM — GPT-4 with deterministic output (temp=0)
        self.llm = ChatOpenAI(
            model=config.LLM_MODEL,
            temperature=config.TEMPERATURE,
            max_tokens=config.MAX_TOKENS,
            openai_api_key=config.OPENAI_API_KEY,
        )

        # LangChain LCEL chain: retrieve → format → prompt → LLM → parse
        self.chain = (
            {"context": self.retriever | format_docs, "question": RunnablePassthrough()}
            | RAG_PROMPT
            | self.llm
            | StrOutputParser()
        )

        print(f"   ✅ LLM: {config.LLM_MODEL} | Top-k: {config.TOP_K_RETRIEVAL}")
        print("   ✅ Pipeline ready!\n")

    def query(self, question: str) -> dict:
        """
        Run a query through the RAG pipeline.

        Args:
            question: Natural language question from the user.

        Returns:
            dict with keys: answer, sources, latency_ms
        """
        start = time.time()

        # Retrieve relevant chunks (for source extraction)
        retrieved_docs = self.retriever.invoke(question)
        sources = extract_sources(retrieved_docs)

        # Run full chain
        answer = self.chain.invoke(question)

        latency_ms = round((time.time() - start) * 1000)

        return {
            "answer": answer,
            "sources": sources,
            "latency_ms": latency_ms,
        }
