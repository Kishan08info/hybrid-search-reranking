"""Benchmark runner: every method over the whole eval set, plus the RRF k
sweep and per-query detail. Metric fields are deterministic (no wall-clock
in the summary), so a from-scratch re-run reproduces summary.json exactly.
"""

import json
import time

from .bm25 import BM25
from .fusion import rrf_fuse
from .metrics import mrr_at_k, ndcg_at_k, recall_at_k, top1_accuracy
from .reranker import Reranker
from .text import extract_plans
from .vector import TFIDFVector

METHODS = ["bm25", "vector", "rrf", "bm25+rerank", "rrf+rerank"]
RRF_KS = (10, 30, 60, 100)


class HybridSearch:
    """All retrievers + reranker over one corpus, behind one interface."""

    def __init__(self, docs):
        self.docs = docs
        self.bm25 = BM25(docs)
        self.vector = TFIDFVector(docs)
        self.reranker = Reranker(docs, self.vector)

    def retrieve(self, query, method, top_k=10):
        if method == "bm25":
            return self.bm25.search(query, top_k=100)[:top_k]
        if method == "vector":
            return self.vector.search(query, top_k=100)[:top_k]
        if method == "rrf":
            return rrf_fuse(
                [self.bm25.search(query, top_k=100), self.vector.search(query, top_k=100)],
                k=60,
                top_k=top_k,
            )
        if method == "bm25+rerank":
            return self.reranker.rerank(query, self.bm25.search(query, top_k=10), top_k=top_k)
        if method == "rrf+rerank":
            fused = rrf_fuse(
                [self.bm25.search(query, top_k=100), self.vector.search(query, top_k=100)],
                k=60,
                top_k=10,
            )
            return self.reranker.rerank(query, fused, top_k=top_k)
        raise ValueError(f"unknown method: {method}")


def evaluate(engine, queries, top_k=10):
    """queries: [{id, question, gold: [doc_ids]}]. Returns (summary, per_query)."""
    per_method = {m: [] for m in METHODS}
    per_query = []
    for q in queries:
        gold = q["gold"]
        row = {"id": q["id"], "question": q["question"], "gold": gold}
        for m in METHODS:
            ranked = [doc_id for doc_id, _ in engine.retrieve(q["question"], m, top_k=top_k)]
            per_method[m].append(
                {
                    "recall@5": recall_at_k(ranked, gold, 5),
                    "recall@10": recall_at_k(ranked, gold, 10),
                    "mrr@10": mrr_at_k(ranked, gold, 10),
                    "ndcg@10": ndcg_at_k(ranked, gold, 10),
                    "top1": top1_accuracy(ranked, gold),
                }
            )
            row[m] = ranked
        per_query.append(row)

    summary = {}
    for m, rows in per_method.items():
        summary[m] = {
            k: round(sum(r[k] for r in rows) / len(rows), 4) for k in rows[0]
        }
        summary[m]["n_queries"] = len(rows)

    # Wrong-plan top-1: for queries naming a plan, how often is the top-1
    # doc about a *different* plan? The failure mode reranking should fix.
    for m in METHODS:
        wrong = 0
        asked = 0
        for q, row in zip(queries, per_query):
            qplans = extract_plans(q["question"])
            if not qplans or not row[m]:
                continue
            asked += 1
            top_doc = next(d for d in engine.docs if d["id"] == row[m][0])
            dplans = extract_plans(top_doc["title"] + " " + top_doc["body"])
            if dplans and not (qplans & dplans):
                wrong += 1
        summary[m]["wrong_plan_top1"] = wrong
        summary[m]["plan_queries"] = asked

    # RRF k sweep (nDCG@10 only).
    sweep = {}
    for k in RRF_KS:
        vals = []
        for q in queries:
            fused = rrf_fuse(
                [
                    engine.bm25.search(q["question"], top_k=100),
                    engine.vector.search(q["question"], top_k=100),
                ],
                k=k,
                top_k=10,
            )
            vals.append(ndcg_at_k([d for d, _ in fused], q["gold"], 10))
        sweep[str(k)] = round(sum(vals) / len(vals), 4)
    summary["rrf_k_sweep_ndcg@10"] = sweep
    return summary, per_query


def time_methods(engine, queries, repeats=3):
    """Median per-query latency (ms) per method, over `repeats` passes.
    Reported separately from the deterministic summary; VM timing varies."""
    timings = {}
    for m in METHODS:
        runs = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            for q in queries:
                engine.retrieve(q["question"], m, top_k=10)
            runs.append((time.perf_counter() - t0) * 1000 / len(queries))
        runs.sort()
        timings[m] = {
            "median_ms_per_query": round(runs[len(runs) // 2], 3),
            "min_ms_per_query": round(min(runs), 3),
            "max_ms_per_query": round(max(runs), 3),
        }
    return timings


def load_queries(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
