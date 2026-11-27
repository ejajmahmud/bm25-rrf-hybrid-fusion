"""CLI for BM25 + RRF Hybrid Fusion."""
import argparse
import json
from .core import HybridDocument, HybridRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid BM25 + RRF memory search")
    parser.add_argument("--docs", required=True, help="JSON list of {doc_id, text, embedding?, metadata?}")
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    with open(args.docs, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    ret = HybridRetriever()
    for item in raw:
        ret.add_document(HybridDocument(**item))
    for hit in ret.search(args.query, top_k=args.top_k):
        print(f"{hit.doc_id}: rrf={hit.rrf_score} bm25_rank={hit.bm25_rank} dense_rank={hit.dense_rank}")


if __name__ == "__main__":
    main()
