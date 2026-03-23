import os
from dotenv import load_dotenv

load_dotenv()

# OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Chunking
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Retrieval
TOP_K_RETRIEVAL = 5

# Models
EMBEDDING_MODEL = "text-embedding-ada-002"
LLM_MODEL = "gpt-4"
MAX_TOKENS = 1000
TEMPERATURE = 0.0

# Paths
DOCS_PATH = "./documents"
FAISS_INDEX_PATH = "./faiss_index"
