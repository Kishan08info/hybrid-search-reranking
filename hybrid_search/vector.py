"""TF-IDF vector retrieval (stdlib only) — the "dense" side of the hybrid.

This is a TF-IDF cosine retriever. It stands in for an embedding-based
vector search (the role a real embedding model + FAISS/pgvector would play):
it matches on meaning-adjacent vocabulary rather than exact terms, but it
is lexical under the hood, and the README says so. See project 26 for the
real IVF vector index; this project is about combining the two signals.
"""

import math
from collections import Counter

from .text import expand_with_synonyms, tokenize


class TFIDFVector:
    def __init__(self, docs):
        self.docs = docs
        self.df = Counter()
        doc_tf = {}
        for d in docs:
            toks = tokenize(d["title"] + " " + d["body"])
            tf = Counter(toks)
            doc_tf[d["id"]] = tf
            for t in set(toks):
                self.df[t] += 1
        self.n = len(docs)
        self.idf = {t: math.log(1 + (self.n - df + 0.5) / (df + 0.5)) for t, df in self.df.items()}
        self.doc_vec = {}
        for doc_id, tf in doc_tf.items():
            vec = {}
            for t, c in tf.items():
                vec[t] = (1 + math.log(c)) * self.idf[t]
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.doc_vec[doc_id] = {t: v / norm for t, v in vec.items()}

    def query_vec(self, query):
        toks = tokenize(query)
        if not toks:
            return {}
        # Query-side synonym expansion (weight 0.5): the semantic stand-in.
        # Doc vectors are NOT expanded.
        vec = {}
        for t, w in expand_with_synonyms(toks):
            if t in self.idf:
                vec[t] = vec.get(t, 0.0) + w * self.idf[t]
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    @staticmethod
    def cosine(qvec, dvec):
        if not qvec:
            return 0.0
        return sum(qvec[t] * dvec.get(t, 0.0) for t in qvec)

    def search(self, query, top_k=10):
        qvec = self.query_vec(query)
        if not qvec:
            return []
        ranked = [(self.cosine(qvec, self.doc_vec[d["id"]]), d["id"]) for d in self.docs]
        ranked.sort(key=lambda x: (-x[0], x[1]))
        return [(doc_id, s) for s, doc_id in ranked[:top_k] if s > 0]
