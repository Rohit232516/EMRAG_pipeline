"""Tests for the BM25 indexer and sparse retriever."""

import os
from src.indexing.bm25_indexer import build_bm25_index, load_bm25_index

def test_bm25_build_and_load(mocker):
    """Test building and loading a BM25 index."""
    
    # Mock the save path so we don't write to real stores during testing
    mocker.patch("src.indexing.bm25_indexer.BM25_INDEX_PATH")
    
    # We need a real file mock for pickle
    import tempfile
    from pathlib import Path
    
    with tempfile.TemporaryDirectory() as temp_dir:
        temp_path = Path(temp_dir) / "bm25_index.pkl"
        mocker.patch("src.indexing.bm25_indexer.BM25_INDEX_PATH", temp_path)
        
        captions = {
            "img1.png": "A photo of a fast red car.",
            "img2.jpg": "A cute cat sleeping on a sofa.",
            "img3.webp": "The red car is very fast."
        }
        
        # Build
        build_bm25_index(captions)
        assert temp_path.exists()
        
        # Load
        index_data = load_bm25_index()
        assert "bm25" in index_data
        assert "doc_ids" in index_data
        assert "corpus" in index_data
        
        assert len(index_data["doc_ids"]) == 3
        assert index_data["doc_ids"] == ["img1.png", "img2.jpg", "img3.webp"]
