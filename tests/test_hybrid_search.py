"""Tests for hybrid search + reranking. Run: python -m pytest tests/ -q"""

import json
import os

import pytest

from hybrid_search.bm25 import BM25
from hybrid_search.corpus import TOPICS, build_corpus
from hybrid_search.evaluate import HybridSearch, evaluate, load_queries
from hybrid_search.fusion import rrf_fuse
from hybrid_search.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from hybrid_search.reranker import Reranker
from hybrid_search.text import content_tokens, expand_with_synonyms, extract_money, extract_plans, tokenize
from hybrid_search.vector import TFIDFVector

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def docs():
    return build_corpus()


@pytest.fixture(scope="module")
def engine(docs):
    return HybridSearch(docs)


@pytest.fixture(scope="module")
def queries():
    return load_queries(os.path.join(BASE, "data", "eval_queries.json"))


# --- text ---

def test_tokenize_lowercases_and_keeps_hyphens():
    assert tokenize("Single Sign-On costs $29/month!") == [
        "single", "sign-on", "costs", "29", "month",
    ]


def test_content_tokens_drop_stopwords():
    assert "the" not in content_tokens("What is the price of the plan?")
    assert "price" in content_tokens("What is the price of the plan?")


def test_extract_money_and_plans():
    assert extract_money("Starter at $29 and Growth at $79") == [29.0, 79.0]
    assert extract_plans("How much is the Growth plan?") == {"growth"}
    assert extract_plans("What are the API limits?") == set()


def test_synonym_expansion_adds_half_weight_synonyms():
    expanded = dict(expand_with_synonyms(["price"]))
    assert expanded["price"] == 1.0
    assert expanded["cost"] == 0.5
    assert expanded["charge"] == 0.5
    assert "banana" not in expanded


# --- corpus ---

def test_corpus_shape(docs):
    assert len(docs) == 60
    assert len({d["id"] for d in docs}) == 60
    assert len({d["topic"] for d in docs}) == 10
    for topic in TOPICS:
        ids = [d["id"] for d in docs if d["topic"] == topic]
        assert f"{topic}-overview" in ids
        assert len(ids) == 6


def test_corpus_is_deterministic():
    assert build_corpus() == build_corpus()
    assert build_corpus(seed=42) == build_corpus(seed=42)


def test_eval_gold_docs_exist(docs, queries):
    ids = {d["id"] for d in docs}
    assert len(queries) == 40
    for q in queries:
        assert q["gold"], q["id"]
        assert set(q["gold"]) <= ids, q["id"]


# --- bm25 ---

def test_bm25_unique_term_ranks_first(docs):
    idx = BM25(docs)
    top = idx.search("HMAC-SHA256 signing secret", top_k=3)
    assert top[0][0] == "webhooks-signatures"


def test_bm25_empty_and_unknown_query(docs):
    idx = BM25(docs)
    assert idx.search("") == []
    assert idx.search("zzzzqqq") == []


# --- vector ---

def test_vector_identical_doc_cosine_is_one(docs):
    idx = TFIDFVector(docs)
    doc = docs[0]
    assert abs(idx.cosine(idx.doc_vec[doc["id"]], idx.doc_vec[doc["id"]]) - 1.0) < 1e-9
    # A query made of the doc's own text still scores near 1 (expansion adds
    # synonym dimensions, so it is not exactly 1).
    qvec = idx.query_vec(doc["title"] + " " + doc["body"])
    assert idx.cosine(qvec, idx.doc_vec[doc["id"]]) > 0.9


def test_vector_synonym_expansion_fixes_vocabulary_mismatch(engine):
    # "prorated" never appears in the gold doc; only "proration" does.
    # BM25 (pure lexical) ranks it 5th; the synonym-expanded vector ranks it 1st.
    q = "How are plan changes prorated?"
    assert engine.bm25.search(q, top_k=10)[0][0] != "billing-proration"
    assert engine.vector.search(q, top_k=10)[0][0] == "billing-proration"


def test_vector_empty_query(docs):
    assert TFIDFVector(docs).search("") == []


# --- fusion ---

def test_rrf_doc_first_in_both_lists_wins():
    fused = rrf_fuse([[("a", 9.0), ("b", 8.0)], [("a", 0.9), ("c", 0.8)]], k=60, top_k=3)
    assert fused[0][0] == "a"


def test_rrf_respects_top_k_and_missing_docs():
    fused = rrf_fuse([[("a", 1.0)], [("b", 1.0)]], k=60, top_k=1)
    assert len(fused) == 1
    assert fused[0][0] in ("a", "b")


# --- reranker ---

def test_reranker_demotes_wrong_plan(engine):
    # Query names Growth; a Starter doc must score below the Growth doc.
    q = "How much does the Growth plan cost per month?"
    s_growth, _ = engine.reranker.score(q, "pricing-growth")
    s_starter, _ = engine.reranker.score(q, "pricing-starter")
    assert s_growth > s_starter


def test_reranker_cheapest_prefers_lowest_price(engine):
    q = "Which plan is the cheapest?"
    s_starter, _ = engine.reranker.score(q, "pricing-starter")
    s_enterprise, _ = engine.reranker.score(q, "pricing-enterprise")
    assert s_starter > s_enterprise


def test_reranker_features_bounded(engine):
    _s, feats = engine.reranker.score("How much does Growth cost?", "pricing-growth")
    assert set(feats) == {"tfidf_cosine", "term_overlap", "phrase_match", "title_match",
                          "entity_agree", "numeric_intent"}
    assert all(0.0 <= v <= 1.0 for v in feats.values())


def test_rerank_keeps_top_k(engine):
    out = engine.reranker.rerank("API limits", engine.bm25.search("API limits", top_k=10), top_k=5)
    assert len(out) == 5


# --- metrics ---

def test_metrics_perfect_ranking():
    assert ndcg_at_k(["a", "b"], ["a", "b"], 10) == 1.0
    assert mrr_at_k(["x", "a"], ["a"], 10) == 0.5
    assert recall_at_k(["a"], ["a", "b"], 5) == 0.5
    assert recall_at_k(["a", "b"], ["a", "b"], 5) == 1.0
    assert ndcg_at_k([], ["a"], 10) == 0.0


# --- end to end ---

def test_all_methods_return_rankings(engine, queries):
    for q in queries:
        for m in ("bm25", "vector", "rrf", "bm25+rerank", "rrf+rerank"):
            ranked = engine.retrieve(q["question"], m, top_k=10)
            # At most 10, unique, non-empty; fewer than 10 is correct when
            # fewer docs share any query term (e.g. q24 matches only 6).
            assert 1 <= len(ranked) <= 10, (q["id"], m)
            assert len({d for d, _ in ranked}) == len(ranked)


def test_benchmark_is_reproducible(engine, queries):
    s1, _ = evaluate(engine, queries)
    s2, _ = evaluate(engine, queries)
    assert s1 == s2


def test_rerank_beats_bm25_on_ndcg(engine, queries):
    summary, _ = evaluate(engine, queries)
    assert summary["rrf+rerank"]["ndcg@10"] > summary["bm25"]["ndcg@10"]
    assert summary["rrf+rerank"]["recall@5"] >= summary["bm25"]["recall@5"]
