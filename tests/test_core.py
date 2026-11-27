"""Tests for BM25 + RRF Hybrid Fusion."""
import unittest
from bm25_rrf_hybrid_fusion.core import HybridDocument, HybridRetriever, reciprocal_rank_fusion


class TestHybridFusion(unittest.TestCase):
    def test_hybrid_fusion_promotes_consensus_document(self):
        ret = HybridRetriever(rrf_k=10)
        ret.add_document(HybridDocument("lexical_only", "ERR_404_GATEWAY timeout retry later", [0.0, 1.0]))
        ret.add_document(HybridDocument("semantic_only", "gateway unreachable issue", [0.99, 0.1]))
        ret.add_document(HybridDocument("both", "ERR_404_GATEWAY outage", [0.95, 0.1]))

        hits = ret.search("ERR_404_GATEWAY", query_vector=[1.0, 0.0], top_k=3)
        self.assertEqual(hits[0].doc_id, "both")
        self.assertEqual(hits[0].bm25_rank, 1)
        self.assertIsNotNone(hits[0].dense_rank)

    def test_metadata_filters_and_predicate_applied(self):
        ret = HybridRetriever()
        ret.add_document(HybridDocument("d1", "redis timeout", [1.0, 0.0], {"env": "prod", "tier": 1}))
        ret.add_document(HybridDocument("d2", "redis timeout", [1.0, 0.0], {"env": "dev", "tier": 2}))
        hits = ret.search("redis", query_vector=[1.0, 0.0], filters={"env": "prod"}, predicate=lambda d: d.metadata["tier"] == 1)
        self.assertEqual([h.doc_id for h in hits], ["d1"])

    def test_rrf_math_and_error_paths(self):
        scores = reciprocal_rank_fusion([["a", "b"], ["b", "a"]], k=10, weights=[2.0, 1.0])
        self.assertGreater(scores["a"], scores["b"])
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion([["a"]], k=0)
        ret = HybridRetriever()
        ret.add_document(HybridDocument("x", "hello", [1.0, 0.0]))
        with self.assertRaises(ValueError):
            ret.search("hello", query_vector=[1.0, 0.0, 0.0])

    def test_document_update_updates_df_cleanly(self):
        ret = HybridRetriever()
        ret.add_document(HybridDocument("d1", "alpha beta"))
        ret.add_document(HybridDocument("d1", "gamma delta"))
        self.assertEqual(ret.search("alpha"), [])
        self.assertEqual(ret.search("gamma")[0].doc_id, "d1")
