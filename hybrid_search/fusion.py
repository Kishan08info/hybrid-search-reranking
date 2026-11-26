"""Reciprocal Rank Fusion (RRF) — combine ranked lists without score scales.

RRF (Cormack et al., 2009): score(d) = sum over lists of 1 / (k + rank(d)).
It needs no score normalisation, which is exactly the problem when fusing
BM25 scores (unbounded, ~0-30) with cosine similarities (0-1). Default
k=60 is the standard value; the benchmark sweeps k to check sensitivity.
"""


def rrf_fuse(ranked_lists, k=60, top_k=10):
    """ranked_lists: list of [(doc_id, score), ...] ranked best-first.

    Returns [(doc_id, rrf_score), ...] sorted best-first, top_k entries.
    A doc absent from a list contributes nothing from that list.
    """
    fused = {}
    for ranked in ranked_lists:
        for rank, (doc_id, _score) in enumerate(ranked, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))
    return ordered[:top_k]
