# Hybrid Search & Reranking for RAG

Keyword search (BM25) + vector search (TF-IDF cosine with synonym expansion)
fused with Reciprocal Rank Fusion, plus a cross-encoder stand-in reranker —
benchmarked on a 60-doc support knowledge base with a 40-question gold eval set.

> **All data is SYNTHETIC** (fictional "Northwind Analytics" SaaS support
> knowledge base, seeded with seed 42). This is a portfolio skill demo, not
> work experience. The "vector" retriever is TF-IDF with synonym expansion,
> standing in for embedding search; the reranker is a rule-based stand-in for
> a cross-encoder — see [Honest labelling](#honest-labelling).

## The business question

A RAG assistant is only as good as its retrieval. Pure keyword search misses
paraphrases ("monthly price" vs "costs $199 per month"); pure vector search
misses exact terms and can rank the wrong plan's doc first ("Growth price"
vs "Starter price"). Production RAG systems (Camping World, Verizon, AbbVie,
FedEx all ask for this in current AI Engineer postings) combine both signals
and then rerank the merged list. This project implements that pipeline
end-to-end in stdlib-only Python and measures each stage.

## How it works

```
question
  ├─ BM25 (k1=1.5, b=0.75) ────────────┐
  ├─ TF-IDF cosine, query expanded     ├─ RRF fuse (k=60) ──► rerank ──► top 10
  │   with synonyms (price↔cost, ...) ─┘        (6 features: cosine,
  └─ reranker alone on BM25 top-10 ───────────── overlap, phrase, title,
                                                  plan-entity, numeric)
```

- **BM25** — classic lexical ranking, no expansion.
- **Vector** — TF-IDF cosine, but the *query* is expanded with a curated
  synonym map (price↔cost↔charge, prorated↔proration, verify↔verifying,
  month↔monthly, …). That is the semantic stand-in: a real embedding model
  matches synonyms because the vectors are near each other; TF-IDF cannot,
  so the expansion plays that role. Doc vectors are not expanded.
- **RRF** — reciprocal rank fusion, `score = Σ 1/(k + rank)`, k=60. Needs no
  score normalisation, which is the point when fusing BM25 scores (~0–30)
  with cosines (0–1).
- **Reranker** — weighted sum of six interpretable features (TF-IDF cosine
  0.30, term overlap 0.20, phrase match 0.15, title match 0.10, plan-entity
  agreement 0.15, numeric intent 0.10). "Cheapest" prefers the doc with the
  lowest dollar amount; a query naming Growth demotes Starter docs.

## Results (40 questions, 60 docs — real run, `python run.py benchmark`)

| method | recall@5 | recall@10 | MRR@10 | nDCG@10 | top-1 |
|---|---|---|---|---|---|
| BM25 | 0.975 | 1.000 | 0.814 | 0.856 | 0.700 |
| Vector (synonym-expanded) | 1.000 | 1.000 | 0.845 | 0.882 | 0.750 |
| RRF fusion | 1.000 | 1.000 | 0.817 | 0.862 | 0.700 |
| BM25 + rerank | 1.000 | 1.000 | 0.873 | **0.903** | **0.775** |
| RRF + rerank | 1.000 | 1.000 | 0.873 | **0.903** | **0.775** |

Median latency per query (3 passes, this VM): BM25 0.26 ms, vector 0.13 ms,
RRF 0.42 ms, BM25+rerank 0.98 ms, RRF+rerank 1.17 ms. Metric fields in
`outputs/summary.json` reproduce byte-identically on a from-scratch re-run
(excluding the latency block); 22/22 pytest checks pass.

### What the numbers actually say

- **The reranker is the win.** nDCG@10 0.856 → 0.903 (+0.047), MRR 0.814 →
  0.873, top-1 0.700 → 0.775. It fixes ranking *within* the top 10; it
  cannot rescue a gold doc that retrieval missed (recall@10 is already 1.0).
- **Synonym expansion is what makes the vector side beat BM25** (nDCG 0.882
  vs 0.856). The clearest case is q12, "How are plan changes prorated?":
  the gold doc says "proration", never "prorated" — BM25 ranks it 5th,
  the expanded vector ranks it 1st. q35 ("verify a webhook…") goes 7th →
  3rd the same way (verify↔verifying).
- **RRF fusion lands between its parents** (nDCG 0.862, below vector's
  0.882) — it does not beat the better single retriever here. It does buy
  robustness: recall@5 1.000 vs BM25's 0.975. The RRF k sweep is flat
  (nDCG 0.8623 at k = 10, 30, 60, 100), so k=60 is a safe default, not a
  tuned one. Fusion helps most when the two rankers disagree; here they
  usually agree, so the gain is small. That is a real finding, not a failure
  to report.
- **General questions are the hard slice** (nDCG@10: BM25 0.693 → rerank
  0.828), because an overview doc shares vocabulary with every specific doc
  in its topic. Specific questions are easy (0.918 → 0.925). Paraphrases sit
  in between (0.896 → 0.926).
- **Synonym expansion can hurt, and the reranker repairs it.** On the two
  numeric questions ("cheapest?", "highest API limit?") the vector side
  drops to nDCG 0.785 — "highest" expands to "high"/"premium" and adds
  noise — while reranking lifts the same slice to 0.960 via the numeric
  intent feature.
- **No wrong-plan top-1s on this corpus** (0/4 plan-named queries for every
  method): plan names are discriminative here, so the entity-agreement
  feature never had to fire. It is a guard for messier corpora, not a
  demonstrated save — and the reranker's gain comes from the phrase, title,
  and overlap features instead.
- **Known miss:** q12's reranked top-1 is the billing *overview*, not the
  proration doc — the overview sentence "Plan changes are prorated" matches
  the query's exact bigram. The overview genuinely answers the question at a
  high level, so this is a granularity judgement call, not a bug.

## Run it

```bash
python run.py build-corpus     # regenerate data/corpus.json (seed 42)
python run.py benchmark        # full eval -> outputs/summary.json, outputs/per_query.json
python run.py search "How much does the Growth plan cost per month?"
python -m pytest tests/ -q     # 22 checks
```

## Files

| path | what it is |
|---|---|
| `hybrid_search/text.py` | tokenisation, stopwords, money/plan extraction, synonym map |
| `hybrid_search/corpus.py` | seeded 60-doc corpus generator (10 topics x 6 docs) |
| `hybrid_search/bm25.py` | BM25 retriever |
| `hybrid_search/vector.py` | TF-IDF cosine retriever with query-side synonym expansion |
| `hybrid_search/fusion.py` | reciprocal rank fusion |
| `hybrid_search/reranker.py` | 6-feature cross-encoder stand-in reranker |
| `hybrid_search/metrics.py` | recall@k, MRR@k, nDCG@k |
| `hybrid_search/evaluate.py` | benchmark runner, RRF k sweep, latency timing |
| `data/corpus.json` | generated corpus (60 docs) |
| `data/eval_queries.json` | 40 questions with gold doc ids (10 general, 18 specific, 10 paraphrase, 2 numeric) |
| `outputs/summary.json` | benchmark results |
| `outputs/per_query.json` | per-query rankings for every method |
| `tests/test_hybrid_search.py` | 22 pytest checks |

## Honest labelling

- Synthetic data throughout (fictional "Northwind Analytics", seed 42).
  Nothing here is production experience.
- The "vector" retriever is TF-IDF + a hand-written synonym map, not an
  embedding model. It demonstrates *why* hybrid search works (lexical +
  semantic signals disagree usefully) without claiming a real vector index.
  Project 26 (`vector-search-index`) is the real IVF index; this project is
  the layer above it.
- The reranker is a hand-tuned linear scorer, not a trained cross-encoder.
  It cannot do real semantic entailment — e.g. it cannot catch attribution
  swaps ("Meridian did X" vs "Beta did X"), the same limitation noted in
  projects 18 and 19. A trained cross-encoder (or LLM judge) is the next step.
- Latency is measured on a small shared-CPU VM and only to show relative
  cost (reranking ~4x BM25); absolute numbers would not transfer.
- RRF k is insensitive on this corpus (flat sweep), so no claim is made
  that k=60 is optimal in general.
