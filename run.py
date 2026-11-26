"""CLI: hybrid search + reranking for RAG retrieval.

Usage:
  python run.py benchmark [--corpus data/corpus.json] [--queries data/eval_queries.json]
  python run.py search "How much does Growth cost?"
  python run.py build-corpus
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hybrid_search.corpus import build_corpus, save_corpus  # noqa: E402
from hybrid_search.evaluate import HybridSearch, evaluate, time_methods  # noqa: E402
from hybrid_search.evaluate import load_queries  # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))


def cmd_build_corpus(args):
    docs = save_corpus(os.path.join(BASE, "data", "corpus.json"))
    print(f"Wrote {len(docs)} docs to data/corpus.json")


def cmd_benchmark(args):
    from hybrid_search.corpus import load_corpus

    docs = load_corpus(args.corpus)
    queries = load_queries(args.queries)
    engine = HybridSearch(docs)
    summary, per_query = evaluate(engine, queries)
    summary["latency_ms"] = time_methods(engine, queries)
    summary["corpus"] = {"n_docs": len(docs), "n_queries": len(queries), "seed": 42}
    out = os.path.join(BASE, "outputs", "summary.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    with open(os.path.join(BASE, "outputs", "per_query.json"), "w", encoding="utf-8") as f:
        json.dump(per_query, f, indent=2, sort_keys=True)
    print(f"{len(docs)} docs, {len(queries)} queries")
    for m in ("bm25", "vector", "rrf", "bm25+rerank", "rrf+rerank"):
        s = summary[m]
        print(
            f"{m:12s} recall@5 {s['recall@5']:.3f}  recall@10 {s['recall@10']:.3f}  "
            f"MRR@10 {s['mrr@10']:.3f}  nDCG@10 {s['ndcg@10']:.3f}  "
            f"top-1 {s['top1']:.3f}  wrong-plan top-1 {s['wrong_plan_top1']}/{s['plan_queries']}"
        )
    print("RRF k sweep (nDCG@10):", summary["rrf_k_sweep_ndcg@10"])
    print(f"Wrote {out}")


def cmd_search(args):
    from hybrid_search.corpus import load_corpus

    docs = load_corpus(args.corpus)
    engine = HybridSearch(docs)
    by_id = {d["id"]: d for d in docs}
    for method in ("bm25", "vector", "rrf", "rrf+rerank"):
        print(f"\n== {method} ==")
        for doc_id, score in engine.retrieve(args.query, method, top_k=5):
            d = by_id[doc_id]
            print(f"  {score:.4f}  {doc_id} — {d['title']}")


def main():
    p = argparse.ArgumentParser(description="Hybrid search + reranking for RAG")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("benchmark")
    pb.add_argument("--corpus", default=os.path.join(BASE, "data", "corpus.json"))
    pb.add_argument("--queries", default=os.path.join(BASE, "data", "eval_queries.json"))
    pb.set_defaults(func=cmd_benchmark)

    ps = sub.add_parser("search")
    ps.add_argument("query")
    ps.add_argument("--corpus", default=os.path.join(BASE, "data", "corpus.json"))
    ps.set_defaults(func=cmd_search)

    pc = sub.add_parser("build-corpus")
    pc.set_defaults(func=cmd_build_corpus)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
