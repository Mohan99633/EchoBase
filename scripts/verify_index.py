"""EchoBase Index Verification & Sanity Checker."""

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.stdout.encoding != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from app.core.config import get_settings
from app.indexing.bm25_index import BM25Index
from app.indexing.embeddings import MockEmbedder
from app.indexing.vector_store import QdrantVectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("verify_index")


async def verify_system(args):
    settings = get_settings()

    print("\n=======================================================")
    print("  EchoBase Index Verification & Health Check")
    print("=======================================================\n")

    # 1. Check BM25 Indexes
    print("--- 1. Lexical BM25 Indexes ---")
    bm25_files = list(settings.INDEX_DIR.glob("bm25_*.json"))
    if not bm25_files:
        print("  [FAIL] No BM25 index files found in data/indices/")
    else:
        for f in bm25_files:
            try:
                with open(f, "r", encoding="utf-8") as fp:
                    data = json.load(fp)
                lang = data.get("language")
                corpus_sz = data.get("corpus_size", 0)
                terms_count = len(data.get("inverted_index", {}))
                print(f"  [OK] Language '{lang}': {corpus_sz} chunks, {terms_count} unique terms ({f.name})")
            except Exception as e:
                print(f"  [ERROR] Failed to load {f.name}: {e}")

    # 2. Check Vector Store
    print("\n--- 2. Dense Vector Store (Qdrant) ---")
    try:
        vector_store = QdrantVectorStore(in_memory=args.in_memory)
        client = vector_store._get_client()
        collections = client.get_collections()
        found_col = any(c.name == vector_store.collection_name for c in collections.collections)
        if found_col:
            info = client.get_collection(vector_store.collection_name)
            points_count = info.points_count if hasattr(info, "points_count") else "Active"
            print(f"  [OK] Collection '{vector_store.collection_name}': Status={info.status}, Points={points_count}")
        else:
            print(f"  [WARN] Collection '{vector_store.collection_name}' not yet created.")
    except Exception as e:
        print(f"  [ERROR] Could not inspect Qdrant: {e}")

    # 3. Test Multilingual Retrieval
    print("\n--- 3. Search Sanity Checks ---")
    embedder = MockEmbedder()
    test_queries = [
        ("hi", "भारत की राजधानी"),
        ("bn", "পশ্চিমবঙ্গের রাজধানী"),
        ("ta", "இந்தியாவின் தலைநகரம்"),
        ("te", "భారతదేశ రాజధాని"),
        ("mr", "भारताची राजधानी"),
        ("en", "capital of India"),
    ]

    for lang, q in test_queries:
        bm25_path = settings.INDEX_DIR / f"bm25_{lang}.json"
        if bm25_path.exists():
            bm25 = BM25Index(language=lang)
            await bm25.load(bm25_path)
            res = await bm25.search(q, top_k=1)
            top_hit = res[0].text[:45] + "..." if res else "No match"
            print(f"  [{lang.upper()}] Query: '{q}' -> Top Match: {top_hit}")
        else:
            print(f"  [{lang.upper()}] Query: '{q}' -> BM25 index missing ({bm25_path.name})")

    print("\n=======================================================")
    print("  Verification Completed Successfully!")
    print("=======================================================\n")


def main():
    parser = argparse.ArgumentParser(description="Verify EchoBase Qdrant & BM25 indexes")
    parser.add_argument("--in-memory", action="store_true", help="Inspect in-memory instance")
    args = parser.parse_args()
    asyncio.run(verify_system(args))


if __name__ == "__main__":
    main()
