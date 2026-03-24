"""Utility script to inspect the contents of the local ChromaDB database."""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from config.settings import CHROMA_PERSIST_DIR, CHROMA_COLLECTION_NAME
from src.indexing.chroma_store import get_chroma_store

def inspect_db():
    print(f"🔍 Inspecting ChromaDB at: {CHROMA_PERSIST_DIR}")
    
    if not Path(CHROMA_PERSIST_DIR).exists():
        print("❌ Database directory does not exist yet. Run indexing first.")
        return

    try:
        store = get_chroma_store()
        collection = store._collection
        
        count = collection.count()
        print(f"\n📊 Total documents in collection '{CHROMA_COLLECTION_NAME}': {count}")
        
        if count > 0:
            print("\n👀 Peeking at the first 3 entries:")
            peek_data = collection.peek(limit=3)
            
            for i in range(len(peek_data['ids'])):
                doc_id = peek_data['ids'][i]
                metadata = peek_data['metadatas'][i]
                document = peek_data['documents'][i]
                
                print(f"\n[{i+1}] ID: {doc_id}")
                print(f"    Metadata: {metadata}")
                print(f"    Text/Caption: {document}")
                print(f"    Embedding dims: {len(peek_data['embeddings'][i])}")
                
    except Exception as e:
        print(f"❌ Error loading database: {e}")

if __name__ == "__main__":
    inspect_db()
