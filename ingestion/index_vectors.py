from functools import lru_cache
import json
from pathlib import Path
import chromadb
from flashrank import Ranker, RerankRequest
from rank_bm25 import BM25Okapi

CHUNKS_PATH = Path("data/processed/chunks.json")
CHROMA_PATH = "data/chroma_db"
COLLECTION_NAME = "sec_filings"


@lru_cache(maxsize=1)
def get_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_collection(name=COLLECTION_NAME)


@lru_cache(maxsize=1)
def get_reranker():
    return Ranker(model_name="ms-marco-MiniLM-L-12-v2")


def build_index():
    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(name=COLLECTION_NAME)

    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        collection.add(
            ids=[c["chunk_id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[
                {
                    "ticker": c["ticker"],
                    "fiscal_year": c["fiscal_year"],
                    "fiscal_quarter": c["fiscal_quarter"],
                    "doc_type": c["doc_type"],
                    "section": c["section"],
                }
                for c in batch
            ],
        )
    get_chroma_collection.cache_clear()
    print(f"Indexed {len(chunks)} chunks into ChromaDB at {CHROMA_PATH}.")


def hybrid_search(query: str, ticker: str, fiscal_year: int | None = None, top_k: int = 5) -> list[dict]:
    collection = get_chroma_collection()

    where_filter = {"ticker": ticker}
    if fiscal_year:
        where_filter = {"$and": [{"ticker": ticker}, {"fiscal_year": fiscal_year}]}

    dense = collection.query(query_texts=[query], n_results=15, where=where_filter)
    candidates = {}
    for cid, doc, meta in zip(dense["ids"][0], dense["documents"][0], dense["metadatas"][0]):
        candidates[cid] = {"chunk_id": cid, "text": doc, **meta}

    all_filtered = collection.get(where=where_filter)
    if all_filtered["documents"]:
        tokenized = [d.lower().split() for d in all_filtered["documents"]]
        bm25 = BM25Okapi(tokenized)
        scores = bm25.get_scores(query.lower().split())
        top_bm25_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:10]
        for idx in top_bm25_idx:
            cid = all_filtered["ids"][idx]
            if cid not in candidates:
                candidates[cid] = {
                    "chunk_id": cid,
                    "text": all_filtered["documents"][idx],
                    **all_filtered["metadatas"][idx],
                }

    if not candidates:
        return []

    ranker = get_reranker()
    passages = [{"id": cid, "text": c["text"], "meta": c} for cid, c in candidates.items()]
    reranked = ranker.rerank(RerankRequest(query=query, passages=passages))

    results = []
    for item in reranked[:top_k]:
        meta = item["meta"]
        meta["score"] = float(item["score"])
        results.append(meta)
    return results


if __name__ == "__main__":
    build_index()
    print("\nTesting hybrid_search for NVDA gross margin drivers...")
    hits = hybrid_search("gross margin drivers and data center demand", ticker="NVDA", top_k=3)
    for h in hits:
        print(f"- [{h['ticker']} FY{h['fiscal_year']} {h['section']}] (score={h['score']:.3f}): {h['text'][:120]}...")