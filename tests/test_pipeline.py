"""End-to-end pipeline smoke tests."""

from pathlib import Path
from src.indexing.run_indexing import run_indexing, discover_images

def test_discover_images(tmp_path):
    """Verify supported extensions are found and others are ignored."""
    # Create dummy files
    (tmp_path / "valid1.jpg").touch()
    (tmp_path / "valid2.PNG").touch()  # test case insensitivity
    (tmp_path / "invalid.txt").touch()
    
    images = discover_images(tmp_path)
    
    assert len(images) == 2
    paths = [p.name.lower() for p in images]
    assert "valid1.jpg" in paths
    assert "valid2.png" in paths

def test_run_indexing_pipeline(mocker, tmp_path):
    """Test the orchestration flow of run_indexing."""
    # Create dummy image
    (tmp_path / "test.jpg").touch()
    
    # Mock all the heavy sub-components
    mock_captions = mocker.patch("src.indexing.run_indexing.extract_captions", return_value={"test.jpg": "A test"})
    mock_embed = mocker.patch("src.indexing.run_indexing.embed_images", return_value=[[0.1]*768])
    mock_chroma = mocker.patch("src.indexing.run_indexing.upsert_image_embeddings")
    mock_bm25 = mocker.patch("src.indexing.run_indexing.build_bm25_index")
    
    # Run pipeline
    run_indexing(tmp_path)
    
    # Verify the sequence was called
    mock_captions.assert_called_once()
    mock_embed.assert_called_once()
    mock_chroma.assert_called_once()
    mock_bm25.assert_called_once()
