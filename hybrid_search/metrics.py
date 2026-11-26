"""Retrieval metrics: recall@k, MRR@k, nDCG@k (binary relevance)."""

import math


def recall_at_k(ranked_ids, gold, k):
    if not gold:
        return 0.0
    return len(set(ranked_ids[:k]) & set(gold)) / len(gold)


def mrr_at_k(ranked_ids, gold, k):
    gold = set(gold)
    for i, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in gold:
            return 1.0 / i
    return 0.0


def _dcg(ranked_ids, gold, k):
    gold = set(gold)
    return sum(1.0 / math.log2(i + 1) for i, doc_id in enumerate(ranked_ids[:k], start=1) if doc_id in gold)


def ndcg_at_k(ranked_ids, gold, k):
    if not gold:
        return 0.0
    ideal = min(len(gold), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal + 1))
    return _dcg(ranked_ids, gold, k) / idcg if idcg else 0.0


def top1_accuracy(ranked_ids, gold):
    return 1.0 if ranked_ids and ranked_ids[0] in set(gold) else 0.0
