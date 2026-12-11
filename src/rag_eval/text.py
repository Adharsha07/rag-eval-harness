"""Tokenizing, sentence splitting and chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass

STOPWORDS = frozenset(
    """a about after an and any are as at be before by can could do does for from get
    go has have how i if in into is it its may me must my of on or our should so than
    that the their them there these they this to up was we what when where which who
    will with within would you your""".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)?")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9$])")


def stem(token: str) -> str:
    """A deliberately tiny suffix stripper so 'days' matches 'day'."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return [stem(t) for t in tokens]


def split_sentences(text: str) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    return [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    text: str

    @property
    def index_text(self) -> str:
        """Text the retrievers index: the title helps short chunks match."""
        return f"{self.title}. {self.text}"


def chunk_document(doc: Document, max_words: int = 80, overlap_sentences: int = 1) -> list[Chunk]:
    """Pack whole sentences into chunks of at most ``max_words`` words.

    Consecutive chunks share ``overlap_sentences`` sentences so an answer that
    straddles a boundary is still found whole in one chunk. A single sentence
    longer than ``max_words`` becomes its own chunk rather than being cut.
    """
    if max_words < 1:
        raise ValueError("max_words must be at least 1")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences cannot be negative")

    sentences = split_sentences(doc.text)
    chunks: list[Chunk] = []
    start = 0
    while start < len(sentences):
        end, words = start, 0
        while end < len(sentences):
            n = len(sentences[end].split())
            if end > start and words + n > max_words:
                break
            words += n
            end += 1
        chunks.append(
            Chunk(
                id=f"{doc.id}#{len(chunks)}",
                doc_id=doc.id,
                title=doc.title,
                text=" ".join(sentences[start:end]),
            )
        )
        if end >= len(sentences):
            break
        start = max(end - overlap_sentences, start + 1)
    return chunks
