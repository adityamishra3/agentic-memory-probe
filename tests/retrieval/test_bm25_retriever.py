from src.retrieval.store import MemoryStore
from src.retrieval.bm25_retriever import BM25Retriever

def test_bm25_retrieve_ranks_keyword_match_first():
    store = MemoryStore()
    # Provide dummy embeddings to avoid API calls
    dummy_embedding = [0.0] * 10
    store.add("The quick brown fox jumps over the lazy dog.", embedding=dummy_embedding)
    store.add("Stock prices rose sharply after the earnings report.", embedding=dummy_embedding)
    retriever = BM25Retriever(store)
    results = retriever.retrieve("earnings report stock", top_k=1)
    assert len(results) == 1
    assert "earnings" in results[0]["entry"].content.lower()
