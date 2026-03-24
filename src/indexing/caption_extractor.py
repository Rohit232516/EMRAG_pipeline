"""Extract text captions from images using Qwen2.5-VL via LangChain + Ollama."""

import sys
import json
import base64
from pathlib import Path

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.settings import OLLAMA_MODEL, CAPTION_PROMPT, CAPTIONS_FILE, CAPTIONS_DIR


def _image_to_base64(image_path: Path) -> str:
    """Read an image file and return its base64 encoding."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _get_mime_type(image_path: Path) -> str:
    """Infer MIME type from file extension."""
    ext = image_path.suffix.lower()
    mime_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
        ".tiff": "image/tiff",
    }
    return mime_map.get(ext, "image/jpeg")


def get_caption_model() -> ChatOllama:
    """Return a configured ChatOllama instance for caption generation."""
    return ChatOllama(
        model=OLLAMA_MODEL,
        temperature=0.2,
        num_predict=256,
    )


def extract_caption(image_path: Path, model: ChatOllama | None = None) -> str:
    """
    Generate a text caption for a single image.

    Args:
        image_path: Absolute path to the image file.
        model: Optional pre-loaded ChatOllama instance.

    Returns:
        A descriptive caption string.
    """
    if model is None:
        model = get_caption_model()

    img_b64 = _image_to_base64(image_path)
    mime = _get_mime_type(image_path)

    message = HumanMessage(
        content=[
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{img_b64}"},
            },
            {"type": "text", "text": CAPTION_PROMPT},
        ]
    )

    response = model.invoke([message])
    return response.content.strip()


def extract_captions(
    image_paths: list[Path],
    model: ChatOllama | None = None,
) -> dict[str, str]:
    """
    Extract captions for a list of images.

    Args:
        image_paths: List of absolute paths to image files.
        model: Optional pre-loaded ChatOllama instance.

    Returns:
        Dict mapping filename → caption.
    """
    if model is None:
        model = get_caption_model()

    captions: dict[str, str] = {}

    # Load existing captions to avoid re-processing
    if CAPTIONS_FILE.exists():
        with open(CAPTIONS_FILE, "r") as f:
            captions = json.load(f)

    for path in tqdm(image_paths, desc="Extracting captions"):
        filename = path.name
        if filename in captions:
            continue  # skip already captioned images

        try:
            caption = extract_caption(path, model)
            captions[filename] = caption
        except Exception as e:
            print(f"⚠ Failed to caption {filename}: {e}")
            captions[filename] = filename  # fallback to filename

    # Persist captions
    CAPTIONS_DIR.mkdir(parents=True, exist_ok=True)
    with open(CAPTIONS_FILE, "w") as f:
        json.dump(captions, f, indent=2)

    return captions
