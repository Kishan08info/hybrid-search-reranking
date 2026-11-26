"""Tokenisation and text helpers (stdlib only).

Shared by the BM25, TF-IDF vector, and reranker modules so every method
sees exactly the same tokens.
"""

import re

STOPWORDS = frozenset(
    """
    a an the and or of to in on for is are was were be been it its this that
    with from by at as we you your our their his her they he she do does did
    can could will would should what how when where which who whom whose
    i me my me us them then than so if but not no yes per per-month
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)?")


def tokenize(text):
    """Lower-case word tokens; keeps hyphenated words and decimals together."""
    return _TOKEN_RE.findall(text.lower())


def content_tokens(text):
    """Tokens with stopwords removed (used for overlap features)."""
    return [t for t in tokenize(text) if t not in STOPWORDS]


def bigrams(tokens):
    return list(zip(tokens, tokens[1:]))


def extract_money(text):
    """Dollar amounts mentioned in text, e.g. '$29' -> [29.0]."""
    return [float(m) for m in re.findall(r"\$(\d+(?:\.\d+)?)", text)]


PLAN_NAMES = ("starter", "growth", "pro", "enterprise", "free", "team")


def extract_plans(text):
    """Plan/tier names mentioned in text (lower-case)."""
    toks = set(tokenize(text))
    return {p for p in PLAN_NAMES if p in toks}


# Synonym groups for query expansion on the vector side. A real embedding
# model matches "price" to "cost" because the vectors are near each other;
# TF-IDF cannot, so the vector retriever expands the query with these
# curated synonyms (weight 0.5) as its semantic stand-in. BM25 gets no
# expansion — that difference is the point of the hybrid.
SYNONYM_GROUPS = (
    ("price", "cost", "charge", "fee", "pricing"),
    ("cheap", "cheapest", "inexpensive", "low", "lowest"),
    ("expensive", "costly", "high", "highest", "premium"),
    ("limit", "quota", "cap", "allowance"),
    ("refund", "reimburse", "repayment"),
    ("delete", "remove", "erase"),
    ("invite", "add"),
    ("verify", "verifying", "check", "confirm", "validate"),
    ("encrypt", "encryption", "secure", "security"),
    ("export", "download", "extract"),
    ("import", "upload", "migrate", "migration"),
    ("schedule", "scheduled", "arrange"),
    ("sync", "syncs"),
    ("prorated", "proration", "prorate"),
    ("change", "changes", "changing", "switch", "upgrade", "downgrade"),
    ("month", "monthly"),
    ("seat", "user", "member"),
    ("invoice", "bill", "billing"),
    ("retry", "retries", "retried"),
    ("cancel", "cancelled", "cancellation"),
    ("fail", "failed", "failure"),
    ("pay", "payment", "paid"),
    ("request", "requests"),
    ("start", "started", "getting", "begin"),
)

SYNONYMS = {}
for _group in SYNONYM_GROUPS:
    for _word in _group:
        SYNONYMS[_word] = [w for w in _group if w != _word]


def expand_with_synonyms(tokens, weight=0.5):
    """[(token, weight)] with synonym expansions added (query side only)."""
    expanded = [(t, 1.0) for t in tokens]
    for t in set(tokens):
        for s in SYNONYMS.get(t, ()):  # noqa: B905 - dict lookup, no default needed
            expanded.append((s, weight))
    return expanded
