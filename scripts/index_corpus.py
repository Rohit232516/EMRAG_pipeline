"""CLI entry-point: run Phase A indexing on an image corpus."""

import sys
import click
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.indexing.run_indexing import run_indexing
from config.settings import IMAGES_DIR


@click.command()
@click.option(
    "--images-dir",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
    default=IMAGES_DIR,
    help="Directory containing the images to index.",
)
def cli(images_dir: Path):
    """
    Run the Phase A Indexing Pipeline.
    
    This process will read all supported images, generate text captions using 
    Ollama, generate dense embeddings using Nomic Vision, and persist the 
    indices to disk (ChromaDB + BM25).
    """
    run_indexing(images_dir)


if __name__ == "__main__":
    cli()
