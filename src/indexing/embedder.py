"""Load Nomic Embed Vision v1.5 via LangChain and encode images into 768-d dense vectors."""

import sys
from pathlib import Path

from langchain_nomic import NomicEmbeddings
from tqdm import tqdm

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.settings import VISION_EMBEDDING_MODEL, EMBEDDING_DIM, INFERENCE_MODE


def get_embedding_model() -> NomicEmbeddings:
    """Return a configured NomicEmbeddings instance for image embedding."""
    return NomicEmbeddings(
        model=VISION_EMBEDDING_MODEL,
        vision_model=VISION_EMBEDDING_MODEL,
        inference_mode=INFERENCE_MODE,
        dimensionality=EMBEDDING_DIM,
    )


def embed_images(
    image_paths: list[Path],
    embedding_model: NomicEmbeddings | None = None,
    batch_size: int = 8,
) -> list[list[float]]:
    """
    Embed a list of images into 768-d dense vectors.

    Args:
        image_paths: List of absolute paths to image files.
        embedding_model: Optional pre-loaded model (reuse across calls).
        batch_size: Number of images to embed per batch.

    Returns:
        List of embedding vectors (each is a list of 768 floats).
    """
    if embedding_model is None:
        embedding_model = get_embedding_model()

    all_embeddings: list[list[float]] = []
    path_strings = [str(p) for p in image_paths]

    for i in tqdm(range(0, len(path_strings), batch_size), desc="Embedding images"):
        batch = path_strings[i : i + batch_size]
        batch_embeddings = embedding_model.embed_image(batch)
        all_embeddings.extend(batch_embeddings)

    return all_embeddings
