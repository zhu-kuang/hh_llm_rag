from pathlib import Path
import os

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "index"
CHAT_HISTORY_DIR = DATA_DIR / "chat_history"

# Input files
NAV_RULES_PDF = RAW_DATA_DIR / "navrules.pdf"
INGEST_RECORD_FILE = PROCESSED_DIR / "ingest_records.json"
CHUNK_EXPORT_FILE = PROCESSED_DIR / "navrules_chunks.jsonl"

# Vector DB
COLLECTION_NAME = "nav_rules"

# Models (DashScope compatible mode)
EMBEDDING_MODEL_NAME = "text-embedding-v4"
CHAT_MODEL_NAME = os.getenv("NAV_CHAT_MODEL", "qwen-flash")
OPENAI_BASE_URL = os.getenv(
    "NAV_OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
)
ENABLE_THINKING = os.getenv("NAV_ENABLE_THINKING", "true").lower() in {
    "1",
    "true",
    "yes",
    "on",
}
RAGAS_EVAL_MODEL_NAME = os.getenv("NAV_RAGAS_EVAL_MODEL", CHAT_MODEL_NAME)
RAGAS_EVAL_EMBED_MODEL_NAME = os.getenv("NAV_RAGAS_EVAL_EMBED_MODEL", EMBEDDING_MODEL_NAME)
RAGAS_EVAL_TEMPERATURE = float(os.getenv("NAV_RAGAS_EVAL_TEMPERATURE", "0"))

# Chunking
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150
SEPARATORS = [
    "\n\nRule ",
    "\nRule ",
    "\n\n",
    "\n",
    ". ",
    "。",
    " ",
]

# Retrieval
RECALL_TOP_K = 12
BM25_TOP_K = 12
FUSION_TOP_K = 16
RERANK_TOP_K = 6
RERANK_MODE = os.getenv("NAV_RERANK_MODE", "keyword")  # keyword | cross_encoder | hybrid
RERANK_CE_MODEL_NAME = os.getenv("NAV_RERANK_CE_MODEL", "BAAI/bge-reranker-base")
RERANK_CE_DEVICE = os.getenv("NAV_RERANK_CE_DEVICE", "cpu")
RERANK_CE_BATCH_SIZE = int(os.getenv("NAV_RERANK_CE_BATCH_SIZE", "8"))
SESSION_ID = "captain_demo"


def ensure_dirs() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    CHAT_HISTORY_DIR.mkdir(parents=True, exist_ok=True)
