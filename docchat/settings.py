from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"
CHROMA_DB_PATH = BASE_DIR / "chroma_db"
MAX_TOTAL_SIZE = 100 * 1024 * 1024  # 100 MB
CACHE_EXPIRE_DAYS = 7
VECTOR_SEARCH_K = 6
RELEVANCE_TOP_K = 6
HYBRID_RETRIEVER_WEIGHTS = [0.45, 0.55]
MAX_VERIFICATION_LOOPS = 2
MODEL_RESEARCH = os.getenv("OPENAI_RESEARCH_MODEL", "gpt-4o-mini")
MODEL_VERIFY = os.getenv("OPENAI_VERIFY_MODEL", "gpt-4o-mini")
MODEL_RELEVANCE = os.getenv("OPENAI_RELEVANCE_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
