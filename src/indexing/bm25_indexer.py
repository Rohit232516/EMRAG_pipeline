"""Build and persist a BM25 sparse index from image captions."""

import sys
import pickle
from pathlib import Path

from rank_bm25 import BM25Okapi

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.settings import BM25_INDEX_PATH


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + lowercase tokenizer."""
    return text.lower().split()


def build_bm25_index(captions: dict[str, str]) -> None:
    """
    Build a BM25 index from image captions and persist to disk.

    Args:
        captions: Dict mapping filename → caption text.
    """
    doc_ids = list(captions.keys())
    corpus = [_tokenize(captions[doc_id]) for doc_id in doc_ids]

    bm25 = BM25Okapi(corpus)

    # Bundle the index with doc IDs for retrieval
    index_data = {
        "bm25": bm25,
        "doc_ids": doc_ids,
        "corpus": corpus,
    }

    BM25_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump(index_data, f)

    print(f"✓ BM25 index saved → {BM25_INDEX_PATH} ({len(doc_ids)} documents)")


def load_bm25_index() -> dict:
    """
    Load a persisted BM25 index from disk.

    Returns:
        Dict with keys: 'bm25' (BM25Okapi), 'doc_ids' (list), 'corpus' (list).
    """
    if not BM25_INDEX_PATH.exists():
        raise FileNotFoundError(f"BM25 index not found at {BM25_INDEX_PATH}. Run indexing first.")

    with open(BM25_INDEX_PATH, "rb") as f:
        return pickle.load(f)
