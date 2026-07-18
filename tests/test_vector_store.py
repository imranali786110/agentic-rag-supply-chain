import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.vector_store import VectorStore

KB_DIR = os.path.join(os.path.dirname(__file__), "..", "src", "knowledge_base")


def test_ingest_and_search():
    vs = VectorStore()
    n = vs.ingest_directory(KB_DIR, region="sg")
    assert n == 3
    results = vs.search("returns window damaged item", top_k=1)
    assert len(results) == 1
    assert results[0]["metadata"]["source"] == "returns_policy.md"


def test_region_filter_excludes_non_matching_region():
    vs = VectorStore()
    vs.add_document("d1", "shipment delay policy for Australia region", metadata={"region": "anz"})
    vs.add_document("d2", "shipment delay policy for Singapore region", metadata={"region": "sg"})
    results = vs.search("shipment delay policy", top_k=5, region_filter="sg")
    sources = [r["doc_id"] for r in results]
    assert "d2" in sources
    assert "d1" not in sources


def test_chunking_splits_long_text():
    long_text = " ".join(["word"] * 1000)
    chunks = VectorStore.chunk_text(long_text, chunk_size=400, overlap=50)
    assert len(chunks) > 1


def test_empty_store_search_returns_empty():
    vs = VectorStore()
    assert vs.search("anything") == []


if __name__ == "__main__":
    test_ingest_and_search()
    test_region_filter_excludes_non_matching_region()
    test_chunking_splits_long_text()
    test_empty_store_search_returns_empty()
    print("All vector_store unit tests passed.")
