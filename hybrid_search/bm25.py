"""BM25 lexical retrieval (stdlib only).

Standard BM25 with k1=1.5, b=0.75. Scores a query against every doc and
returns a ranked list of (doc_id, score).
"""

import math
from collections import Counter

from .text import tokenize

K1 = 1.5
B = 0.75


class BM25:
    def __init__(self, docs):
        """docs: list of dicts with 'id' and 'body' (title is indexed too)."""
        self.docs = docs
        self.doc_tokens = {}
        self.doc_len = {}
        self.df = Counter()
        for d in docs:
            toks = tokenize(d["title"] + " " + d["body"])
            self.doc_tokens[d["id"]] = Counter(toks)
            self.doc_len[d["id"]] = len(toks)
            for t in set(toks):
                self.df[t] += 1
        self.n = len(docs)
        self.avgdl = sum(self.doc_len.values()) / max(self.n, 1)

    def idf(self, term):
        df = self.df.get(term, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def score(self, query, doc_id):
        toks = tokenize(query)
        if not toks:
            return 0.0
        counts = self.doc_tokens[doc_id]
        dl = self.doc_len[doc_id]
        total = 0.0
        for t in set(toks):
            tf = counts.get(t, 0)
            if tf == 0:
                continue
            denom = tf + K1 * (1 - B + B * dl / self.avgdl)
            total += self.idf(t) * tf * (K1 + 1) / denom
        return total

    def search(self, query, top_k=10):
        if not tokenize(query):
            return []
        ranked = [(self.score(query, d["id"]), d["id"]) for d in self.docs]
        ranked.sort(key=lambda x: (-x[0], x[1]))
        return [(doc_id, s) for s, doc_id in ranked[:top_k] if s > 0]
