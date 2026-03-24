"""Orchestrator: discover images → extract captions → embed → store (Chroma + BM25). Run once per corpus."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.settings import SUPPORTED_EXTENSIONS
from src.indexing.caption_extractor import extract_captions
from src.indexing.embedder import embed_images
from src.indexing.chroma_store import upsert_image_embeddings
from src.indexing.bm25_indexer import build_bm25_index


def discover_images(images_dir: Path) -> list[Path]:
    """Find all supported images in the given directory."""
    images = []
    if images_dir.exists() and images_dir.is_dir():
        for p in images_dir.iterdir():
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                images.append(p)
    return sorted(images)


def run_indexing(images_dir: Path) -> None:
    """
    Run the full indexing pipeline Phase A.

    1. Discover images
    2. Extract captions (LLM)
    3. Generate dense embeddings (Vision model)
    4. Upsert to ChromaDB
    5. Build BM25 sparse index
    """
    print(f"\n🚀 Starting Indexing Pipeline on {images_dir}")

    # 1. Discover
    images = discover_images(images_dir)
    if not images:
        print(f"❌ No valid images found in {images_dir}. Supported: {SUPPORTED_EXTENSIONS}")
        return
    print(f"Found {len(images)} images to process.")

    # 2. Captions (for Sparse Search)
    print("\n[1/4] Extracting captions via Qwen2.5-VL...")
    captions = extract_captions(images)

    # 3. Dense Embeddings
    print("\n[2/4] Generating dense vectors via Nomic Vision...")
    embeddings = embed_images(images)

    # 4. Dense Storage
    print("\n[3/4] Storing into ChromaDB...")
    upsert_image_embeddings(images, embeddings, captions)

    # 5. Sparse Storage
    print("\n[4/4] Building BM25 index...")
    build_bm25_index(captions)

    print("\n✅ Indexing complete! The corpus is ready for Phase B queries.")


if __name__ == "__main__":
    from config.settings import IMAGES_DIR

    run_indexing(IMAGES_DIR)
