"""Cross-encoder stand-in reranker.

A real cross-encoder scores (query, doc) pairs jointly with a transformer.
This is a transparent, rule-based stand-in: a weighted sum of six
interpretable features, each in [0, 1]. It exists to show what reranking
adds on top of retrieval — and, honestly, where a hand-tuned scorer helps
and where it cannot (it cannot do real semantic entailment; see README).

Features
--------
tfidf_cosine   cosine between query and doc TF-IDF vectors (0.30)
term_overlap   fraction of query content tokens present in the doc (0.20)
phrase_match   fraction of query word-bigrams present in the doc (0.15)
title_match    fraction of query content tokens present in the title (0.10)
entity_agree   1.0 if query and doc name the same plan, 0.0 if they name
               different plans, 0.5 if the query names no plan (0.15)
numeric_intent for "cheapest/lowest" queries prefers the doc with the
               lowest dollar amount; for "highest/most expensive" the
               highest; 0.5 when the query has no numeric intent (0.10)
"""

from .text import bigrams, content_tokens, extract_money, extract_plans, tokenize

WEIGHTS = {
    "tfidf_cosine": 0.30,
    "term_overlap": 0.20,
    "phrase_match": 0.15,
    "title_match": 0.10,
    "entity_agree": 0.15,
    "numeric_intent": 0.10,
}

CHEAP_WORDS = ("cheapest", "lowest", "least", "minimum", "smallest")
PRICEY_WORDS = ("expensive", "highest", "largest", "maximum", "most")


class Reranker:
    def __init__(self, docs, tfidf_index):
        self.docs = {d["id"]: d for d in docs}
        self.tfidf = tfidf_index
        # Corpus-wide money range, for the numeric-intent feature.
        amounts = []
        for d in docs:
            amounts += extract_money(d["body"])
        self.min_amount = min(amounts) if amounts else 0.0
        self.max_amount = max(amounts) if amounts else 0.0

    def _numeric_intent(self, query, doc):
        qtoks = set(tokenize(query))
        amounts = extract_money(doc["body"])
        if not amounts:
            return 0.5
        span = (self.max_amount - self.min_amount) or 1.0
        if qtoks & set(CHEAP_WORDS):
            # cheapest -> doc whose smallest amount is closest to corpus min
            return 1.0 - (min(amounts) - self.min_amount) / span
        if qtoks & set(PRICEY_WORDS):
            return 1.0 - (self.max_amount - max(amounts)) / span
        return 0.5

    def _entity_agree(self, query, doc):
        qplans = extract_plans(query)
        if not qplans:
            return 0.5
        dplans = extract_plans(doc["title"] + " " + doc["body"])
        if qplans & dplans:
            return 1.0
        if dplans:
            return 0.0
        return 0.5

    def features(self, query, doc_id):
        doc = self.docs[doc_id]
        qvec = self.tfidf.query_vec(query)
        q_content = content_tokens(query)
        doc_toks = set(tokenize(doc["body"]))
        title_toks = set(tokenize(doc["title"]))
        q_bigrams = set(bigrams(tokenize(query)))
        d_bigrams = set(bigrams(tokenize(doc["body"])))
        return {
            "tfidf_cosine": self.tfidf.cosine(qvec, self.tfidf.doc_vec[doc_id]),
            "term_overlap": (
                sum(1 for t in q_content if t in doc_toks) / len(q_content) if q_content else 0.0
            ),
            "phrase_match": (
                sum(1 for b in q_bigrams if b in d_bigrams) / len(q_bigrams) if q_bigrams else 0.0
            ),
            "title_match": (
                sum(1 for t in q_content if t in title_toks) / len(q_content) if q_content else 0.0
            ),
            "entity_agree": self._entity_agree(query, doc),
            "numeric_intent": self._numeric_intent(query, doc),
        }

    def score(self, query, doc_id):
        feats = self.features(query, doc_id)
        return sum(WEIGHTS[k] * v for k, v in feats.items()), feats

    def rerank(self, query, candidates, top_k=10):
        """candidates: [(doc_id, retrieval_score), ...]. Returns reranked
        [(doc_id, rerank_score), ...] best-first."""
        scored = []
        for doc_id, _ in candidates:
            s, _ = self.score(query, doc_id)
            scored.append((doc_id, s))
        scored.sort(key=lambda x: (-x[1], x[0]))
        return scored[:top_k]
