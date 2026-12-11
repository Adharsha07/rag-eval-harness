"""Answer generation.

The default answerer is extractive: it returns the retrieved sentence that
covers the most question terms, or abstains when nothing covers enough of
them. It needs no model or API key, so the harness runs anywhere. Any object
with an ``answer(question, hits)`` method can replace it, for example a class
that calls an LLM with the retrieved chunks as context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol, Sequence

from rag_eval.retrievers import Hit
from rag_eval.text import split_sentences, tokenize


_QUANTITY_QUESTION = re.compile(
    r"^(how (many|much|long|often|far|old)|what (percentage|percent|amount)|"
    r"what is the (minimum|maximum|limit|cap|rate)|within how)",
    re.IGNORECASE,
)
_HAS_NUMBER = re.compile(r"\d")


def expects_quantity(question: str) -> bool:
    """True for questions whose answer is a number, amount or duration."""
    return bool(_QUANTITY_QUESTION.match(question.strip()))


@dataclass(frozen=True)
class Answer:
    text: str | None
    confidence: float
    evidence: list[str] = field(default_factory=list)  # chunk ids the answer came from

    @property
    def abstained(self) -> bool:
        return self.text is None


class Answerer(Protocol):
    def answer(self, question: str, hits: Sequence[Hit]) -> Answer: ...


class ExtractiveAnswerer:
    def __init__(
        self, min_coverage: float = 0.6, rank_bonus: float = 0.05, quantity_bonus: float = 0.1
    ) -> None:
        if not 0 <= min_coverage <= 1:
            raise ValueError("min_coverage must be between 0 and 1")
        self.min_coverage = min_coverage
        self.rank_bonus = rank_bonus
        self.quantity_bonus = quantity_bonus

    def answer(self, question: str, hits: Sequence[Hit]) -> Answer:
        q_terms = set(tokenize(question))
        if not q_terms or not hits:
            return Answer(text=None, confidence=0.0)

        wants_number = expects_quantity(question)
        best: tuple[float, float, str, str] | None = None  # (score, coverage, sentence, chunk id)
        for rank, hit in enumerate(hits):
            for sentence in split_sentences(hit.chunk.text):
                coverage = len(q_terms & set(tokenize(sentence))) / len(q_terms)
                # Small bonus for higher-ranked chunks breaks ties toward the retriever's pick.
                score = coverage + self.rank_bonus / (rank + 1)
                # "How many/long/much" questions want a sentence that states a number.
                if wants_number and _HAS_NUMBER.search(sentence):
                    score += self.quantity_bonus
                if best is None or score > best[0]:
                    best = (score, coverage, sentence, hit.chunk.id)

        assert best is not None
        _, coverage, sentence, chunk_id = best
        if coverage < self.min_coverage:
            return Answer(text=None, confidence=coverage)
        return Answer(text=sentence, confidence=coverage, evidence=[chunk_id])
