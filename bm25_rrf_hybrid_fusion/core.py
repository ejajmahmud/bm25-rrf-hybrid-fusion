"""Pure-Python BM25 + Dense Cosine retriever combined with Reciprocal Rank Fusion."""
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

WORD_RE = re.compile(r"[A-Za-z0-9_]+")


def tokenize(text: str) -> List[str]:
    return [w.lower() for w in WORD_RE.findall(text)]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} != {len(b)}")
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[str]],
    k: int = 60,
    weights: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """Fuses multiple ordered doc_id lists via weighted Reciprocal Rank Fusion."""
    if k <= 0:
        raise ValueError("RRF constant k must be positive")
    if weights is not None and len(weights) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists length")

    scores: Dict[str, float] = {}
    for idx, rlist in enumerate(ranked_lists):
        w = weights[idx] if weights is not None else 1.0
        for rank, doc_id in enumerate(rlist, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + (w / (k + rank))
    return scores


@dataclass
class HybridDocument:
    doc_id: str
    text: str
    embedding: Optional[List[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class HybridHit:
    doc_id: str
    rrf_score: float
    bm25_rank: Optional[int]
    dense_rank: Optional[int]
    text: str
    metadata: Dict[str, Any]


class HybridRetriever:
    """Combines Okapi BM25 and dense cosine similarity using RRF with metadata filters."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, rrf_k: int = 60):
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k
        self._docs: Dict[str, HybridDocument] = {}
        self._tf: Dict[str, Counter] = {}
        self._doc_len: Dict[str, int] = {}
        self._df: Counter = Counter()

    def add_document(self, doc: HybridDocument) -> None:
        if not doc.doc_id:
            raise ValueError("doc_id must be non-empty")
        if doc.doc_id in self._docs:
            for term in self._tf[doc.doc_id]:
                self._df[term] -= 1
        tokens = tokenize(doc.text)
        tf = Counter(tokens)
        self._docs[doc.doc_id] = doc
        self._tf[doc.doc_id] = tf
        self._doc_len[doc.doc_id] = len(tokens)
        for term in tf:
            self._df[term] += 1

    def _matches_filters(
        self,
        doc: HybridDocument,
        filters: Optional[Dict[str, Any]],
        predicate: Optional[Callable[[HybridDocument], bool]],
    ) -> bool:
        if filters:
            for key, expected in filters.items():
                if doc.metadata.get(key) != expected:
                    return False
        if predicate and not predicate(doc):
            return False
        return True

    def _bm25_score(self, q_tokens: List[str], doc_id: str, total_docs: int, avgdl: float) -> float:
        tf = self._tf[doc_id]
        dl = self._doc_len[doc_id]
        score = 0.0
        for term in q_tokens:
            f = tf.get(term, 0)
            if f == 0:
                continue
            df = self._df.get(term, 0)
            idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
            denom = f + self.k1 * (1.0 - self.b + self.b * (dl / max(1.0, avgdl)))
            score += idf * ((f * (self.k1 + 1.0)) / denom)
        return score

    def search(
        self,
        query: str,
        query_vector: Optional[Sequence[float]] = None,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        predicate: Optional[Callable[[HybridDocument], bool]] = None,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
    ) -> List[HybridHit]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        eligible_ids = [
            did for did, d in self._docs.items() if self._matches_filters(d, filters, predicate)
        ]
        if not eligible_ids:
            return []

        q_tokens = tokenize(query)
        total_docs = len(self._docs)
        avgdl = sum(self._doc_len.values()) / max(1, total_docs)

        bm25_scored: List[Tuple[float, str]] = []
        if q_tokens:
            for did in eligible_ids:
                s = self._bm25_score(q_tokens, did, total_docs, avgdl)
                if s > 0.0:
                    bm25_scored.append((s, did))
        bm25_scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        bm25_ids = [did for _, did in bm25_scored]
        bm25_rank_map = {did: r for r, did in enumerate(bm25_ids, start=1)}

        dense_scored: List[Tuple[float, str]] = []
        if query_vector is not None:
            for did in eligible_ids:
                emb = self._docs[did].embedding
                if emb is not None:
                    dense_scored.append((cosine_similarity(query_vector, emb), did))
        dense_scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        dense_ids = [did for _, did in dense_scored]
        dense_rank_map = {did: r for r, did in enumerate(dense_ids, start=1)}

        fused = reciprocal_rank_fusion(
            [bm25_ids, dense_ids],
            k=self.rrf_k,
            weights=[bm25_weight, dense_weight],
        )
        ordered = sorted(fused.items(), key=lambda kv: (kv[1], kv[0]), reverse=True)[:top_k]
        return [
            HybridHit(
                doc_id=did,
                rrf_score=round(score, 6),
                bm25_rank=bm25_rank_map.get(did),
                dense_rank=dense_rank_map.get(did),
                text=self._docs[did].text,
                metadata=self._docs[did].metadata,
            )
            for did, score in ordered
        ]
