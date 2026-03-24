"""Tests for the image embedder."""

import pytest
from pathlib import Path
from src.indexing.embedder import embed_images

def test_embed_images_batching(mocker, tmp_path):
    """Test that embed_images correctly batches requests."""
    # Create dummy image paths
    images = [tmp_path / f"img_{i}.png" for i in range(5)]
    
    # Mock NomicEmbeddings
    mock_model = mocker.MagicMock()
    # Mock embed_image to return 768-d lists based on batch size
    mock_model.embed_image.side_effect = lambda batch: [[0.1] * 768 for _ in batch]

    # Call with batch size 2
    embeddings = embed_images(images, embedding_model=mock_model, batch_size=2)

    assert len(embeddings) == 5
    assert len(embeddings[0]) == 768
    # 5 images with batch size 2 should result in 3 calls (2, 2, 1)
    assert mock_model.embed_image.call_count == 3
