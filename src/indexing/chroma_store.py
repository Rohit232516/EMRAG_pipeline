"""Upsert dense image vectors and metadata into a persistent ChromaDB collection via LangChain."""

import sys
from pathlib import Path

from langchain_chroma import Chroma
from langchain_nomic import NomicEmbeddings

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.settings import (
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION_NAME,
    VISION_EMBEDDING_MODEL,
    EMBEDDING_DIM,
    INFERENCE_MODE,
)


def get_chroma_store() -> Chroma:
    """
    Return a persistent ChromaDB vector store backed by Nomic vision embeddings.

    The same store is used for both indexing (upsert) and retrieval (query).
    """
    embedding_fn = NomicEmbeddings(
        model=VISION_EMBEDDING_MODEL,
        vision_model=VISION_EMBEDDING_MODEL,
        inference_mode=INFERENCE_MODE,
        dimensionality=EMBEDDING_DIM,
    )

    return Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        persist_directory=CHROMA_PERSIST_DIR,
        embedding_function=embedding_fn,
    )


def upsert_image_embeddings(
    image_paths: list[Path],
    embeddings: list[list[float]],
    captions: dict[str, str],
) -> None:
    """
    Store image embeddings + metadata in ChromaDB.

    Args:
        image_paths: Original image file paths (used for IDs + metadata).
        embeddings: Pre-computed 768-d embedding vectors.
        captions: Dict mapping filename → caption text.
    """
    store = get_chroma_store()

    ids = [p.name for p in image_paths]
    metadatas = [
        {
            "filename": p.name,
            "path": str(p),
            "caption": captions.get(p.name, ""),
        }
        for p in image_paths
    ]
    # Use captions as the "document" text for ChromaDB's built-in text search
    texts = [captions.get(p.name, p.name) for p in image_paths]

    store._collection.upsert(
        ids=ids,
        embeddings=embeddings,
        metadatas=metadatas,
        documents=texts,
    )

    print(f"✓ ChromaDB upserted {len(ids)} images → {CHROMA_PERSIST_DIR}")
