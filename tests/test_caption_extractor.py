"""Tests for the caption extractor."""

from pathlib import Path
from src.indexing.caption_extractor import extract_caption, extract_captions

def test_extract_caption(mocker, tmp_path):
    """Test generating a single caption."""
    
    # Create dummy image
    img_path = tmp_path / "test.jpg"
    img_path.touch()
    
    # Mock ChatOllama Model
    mock_model = mocker.MagicMock()
    mock_response = mocker.MagicMock()
    mock_response.content = "A test caption."
    mock_model.invoke.return_value = mock_response
    
    # Mock base64 conversion so we don't try to read an empty touch file as an image
    mocker.patch("src.indexing.caption_extractor._image_to_base64", return_value="dummy_b64")
    
    caption = extract_caption(img_path, mock_model)
    
    assert caption == "A test caption."
    mock_model.invoke.assert_called_once()

def test_extract_captions_batching_and_skipping(mocker, tmp_path):
    """Test extracting captions for multiple images and caching."""
    
    img1 = tmp_path / "img1.png"
    img2 = tmp_path / "img2.jpg"
    img1.touch()
    img2.touch()
    
    # Mock settings so we write captions.json to our tmp_path
    captions_file = tmp_path / "captions.json"
    mocker.patch("src.indexing.caption_extractor.CAPTIONS_FILE", captions_file)
    mocker.patch("src.indexing.caption_extractor.CAPTIONS_DIR", tmp_path)
    
    # Mock single extraction to just return filename-based string
    mocker.patch("src.indexing.caption_extractor.extract_caption", side_effect=lambda p, m: f"Caption for {p.name}")
    
    mock_model = mocker.MagicMock()
    
    # First run (both are processed)
    captions = extract_captions([img1, img2], mock_model)
    
    assert len(captions) == 2
    assert captions["img1.png"] == "Caption for img1.png"
    assert captions["img2.jpg"] == "Caption for img2.jpg"
    assert captions_file.exists()
    
    # Mock single extraction to raise error to see if it skips
    mock_extract = mocker.patch("src.indexing.caption_extractor.extract_caption", side_effect=Exception("Should not be called"))
    
    # Second run (should load from json and skip processing)
    captions2 = extract_captions([img1, img2], mock_model)
    
    assert len(captions2) == 2
    mock_extract.assert_not_called()
