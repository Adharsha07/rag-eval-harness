"""Retrieval and answer metrics. All functions are pure and return floats in [0, 1]."""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from typing import Iterable, Sequence

from rag_eval.text import tokenize


def dedupe(ids: Iterable[str]) -> list[str]:
    """Keep the first occurrence of each id, preserving rank order."""
    seen: set[str] = set()
    out = []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def hit_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    rel = set(relevant)
    return 1.0 if rel & set(retrieved[:k]) else 0.0


def recall_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    rel = set(relevant)
    if not rel:
        return 0.0
    return len(rel & set(retrieved[:k])) / len(rel)


def reciprocal_rank(retrieved: Sequence[str], relevant: Iterable[str]) -> float:
    rel = set(relevant)
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: Iterable[str], k: int) -> float:
    rel = set(relevant)
    if not rel:
        return 0.0
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(retrieved[:k]) if d in rel)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / ideal


_PUNCT = re.compile(f"[{re.escape(string.punctuation.replace('$', '').replace('%', ''))}]")


def normalize_answer(text: str) -> str:
    """Lowercase, drop punctuation (keeping $ and %) and articles, squash spaces."""
    text = text.lower().replace(",", "")
    text = _PUNCT.sub(" ", text)
    words = [w for w in text.split() if w not in {"a", "an", "the"}]
    return " ".join(words)


def contains_answer(prediction: str | None, gold: str) -> float:
    if prediction is None:
        return 0.0
    return 1.0 if normalize_answer(gold) in normalize_answer(prediction) else 0.0


def token_f1(prediction: str | None, gold: str) -> float:
    if prediction is None:
        return 0.0
    pred, ref = normalize_answer(prediction).split(), normalize_answer(gold).split()
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def groundedness(answer: str | None, contexts: Sequence[str]) -> float:
    """Share of the answer's content words that appear in the retrieved context.

    An extractive answer always scores 1.0. The metric earns its keep when the
    answerer is a generative model, where a low score flags claims that the
    retrieved text does not support.
    """
    if not answer:
        return 0.0
    words = tokenize(answer)
    if not words:
        return 0.0
    context_words = set(tokenize(" ".join(contexts)))
    return sum(w in context_words for w in words) / len(words)
