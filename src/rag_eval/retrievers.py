"""Two lexical retrievers with the same interface: BM25 and TF-IDF cosine."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Protocol, Sequence

from rag_eval.text import Chunk, tokenize


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int) -> list[Hit]: ...


def _top_k(chunks: Sequence[Chunk], scores: list[float], k: int) -> list[Hit]:
    # Sort by score, then by position so ties are deterministic.
    order = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))
    return [Hit(chunks[i], scores[i]) for i in order[:k] if scores[i] > 0]


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        if not chunks:
            raise ValueError("cannot index an empty corpus")
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self._tfs = [Counter(tokenize(c.index_text)) for c in self.chunks]
        self._lengths = [sum(tf.values()) for tf in self._tfs]
        self._avgdl = sum(self._lengths) / len(self._lengths)
        df: Counter[str] = Counter()
        for tf in self._tfs:
            df.update(tf.keys())
        n = len(self.chunks)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, k: int) -> list[Hit]:
        terms = [t for t in tokenize(query) if t in self._idf]
        scores = []
        for tf, length in zip(self._tfs, self._lengths):
            norm = self.k1 * (1 - self.b + self.b * length / self._avgdl)
            scores.append(
                sum(self._idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in terms if tf[t])
            )
        return _top_k(self.chunks, scores, k)


class TfidfRetriever:
    name = "tfidf"

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            raise ValueError("cannot index an empty corpus")
        self.chunks = list(chunks)
        tfs = [Counter(tokenize(c.index_text)) for c in self.chunks]
        df: Counter[str] = Counter()
        for tf in tfs:
            df.update(tf.keys())
        n = len(self.chunks)
        self._idf = {t: math.log((1 + n) / (1 + d)) + 1 for t, d in df.items()}
        self._vectors = [self._vectorize(tf) for tf in tfs]

    def _vectorize(self, tf: Counter[str]) -> dict[str, float]:
        vec = {t: (1 + math.log(c)) * self._idf[t] for t, c in tf.items() if t in self._idf}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        return {t: v / norm for t, v in vec.items()} if norm else {}

    def search(self, query: str, k: int) -> list[Hit]:
        q = self._vectorize(Counter(tokenize(query)))
        scores = [sum(w * vec.get(t, 0.0) for t, w in q.items()) for vec in self._vectors]
        return _top_k(self.chunks, scores, k)


RETRIEVERS = {"bm25": BM25Retriever, "tfidf": TfidfRetriever}


def build_retriever(name: str, chunks: Sequence[Chunk]) -> Retriever:
    try:
        return RETRIEVERS[name](chunks)
    except KeyError:
        raise ValueError(f"unknown retriever {name!r}; choose from {sorted(RETRIEVERS)}") from None
