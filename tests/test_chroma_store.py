"""Tests for ChromaDB store."""

from pathlib import Path
from src.indexing.chroma_store import upsert_image_embeddings

def test_upsert_image_embeddings(mocker):
    """Test metadata and embedding formatting before upserting into ChromaDB."""
    
    mock_store = mocker.MagicMock()
    mocker.patch("src.indexing.chroma_store.get_chroma_store", return_value=mock_store)
    
    images = [Path("data/images/dog.jpg"), Path("data/images/cat.png")]
    embeddings = [[0.1, 0.2], [0.3, 0.4]]
    captions = {"dog.jpg": "A brown dog.", "cat.png": "A white cat."}
    
    upsert_image_embeddings(images, embeddings, captions)
    
    mock_store._collection.upsert.assert_called_once()
    
    kwargs = mock_store._collection.upsert.call_args.kwargs
    assert kwargs["ids"] == ["dog.jpg", "cat.png"]
    assert kwargs["embeddings"] == embeddings
    assert kwargs["documents"] == ["A brown dog.", "A white cat."]
    
    # Check metadata structure
    assert kwargs["metadatas"][0]["filename"] == "dog.jpg"
    assert kwargs["metadatas"][0]["caption"] == "A brown dog."
    assert "data/images/dog.jpg" in kwargs["metadatas"][0]["path"]
