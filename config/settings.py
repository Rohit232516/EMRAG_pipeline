"""Central configuration for the RAG pipeline."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = PROJECT_ROOT / os.getenv("IMAGES_DIR", "data/images")
CAPTIONS_DIR = PROJECT_ROOT / os.getenv("CAPTIONS_DIR", "data/captions")
CAPTIONS_FILE = CAPTIONS_DIR / "captions.json"
CHROMA_PERSIST_DIR = str(PROJECT_ROOT / os.getenv("CHROMA_PERSIST_DIR", "stores/chroma_db"))
BM25_INDEX_PATH = PROJECT_ROOT / os.getenv("BM25_INDEX_PATH", "stores/bm25_index.pkl")

# ── Models ─────────────────────────────────────────────
VISION_EMBEDDING_MODEL = os.getenv("VISION_EMBEDDING_MODEL", "nomic-embed-vision-v1.5")
TEXT_EMBEDDING_MODEL = os.getenv("TEXT_EMBEDDING_MODEL", "nomic-embed-text-v1.5")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5vl")

# ── Embedding hyper-parameters ─────────────────────────
EMBEDDING_DIM = 768
INFERENCE_MODE = os.getenv("INFERENCE_MODE", "local")  # "local" or "atlas"

# ── Retrieval hyper-parameters ─────────────────────────
DENSE_TOP_N = int(os.getenv("DENSE_TOP_N", 20))
SPARSE_TOP_N = int(os.getenv("SPARSE_TOP_N", 20))
RRF_K = int(os.getenv("RRF_K", 60))
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", 4))

# ── ChromaDB ───────────────────────────────────────────
CHROMA_COLLECTION_NAME = "image_embeddings"

# ── Supported image formats ────────────────────────────
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}

# ── Caption extraction ─────────────────────────────────
CAPTION_PROMPT = (
    "Describe this image in 2-3 detailed sentences. "
    "Focus on the main subjects, objects, colors, actions, and scene. "
    "Be specific and factual."
)
