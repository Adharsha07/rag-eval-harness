"""Run a golden question set through one or more pipeline configs and score them."""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean
from typing import Sequence

from rag_eval import metrics
from rag_eval.answerer import Answerer, ExtractiveAnswerer
from rag_eval.retrievers import build_retriever
from rag_eval.text import Document, chunk_document

log = logging.getLogger(__name__)

# Every question ends in exactly one of these outcomes.
OUTCOMES = (
    "correct",                # answerable, relevant doc retrieved, answer contains the gold answer
    "retrieval_miss",         # answerable, no relevant doc in the top k
    "wrong_answer",           # relevant doc retrieved, but the answer is wrong
    "false_abstain",          # relevant doc retrieved, but the pipeline said "I don't know"
    "correct_abstain",        # unanswerable, and the pipeline abstained
    "answered_unanswerable",  # unanswerable, but the pipeline answered anyway
)


@dataclass(frozen=True)
class EvalExample:
    id: str
    question: str
    relevant_docs: list[str]
    answer: str | None  # None means the corpus does not answer this question

    @property
    def answerable(self) -> bool:
        return self.answer is not None


@dataclass(frozen=True)
class PipelineConfig:
    retriever: str = "bm25"
    k: int = 3
    chunk_words: int = 80
    min_coverage: float = 0.6

    @property
    def name(self) -> str:
        return f"{self.retriever}-k{self.k}-c{self.chunk_words}-t{self.min_coverage:g}"


@dataclass
class Record:
    id: str
    question: str
    gold: str | None
    prediction: str | None
    retrieved_docs: list[str]
    outcome: str
    hit: float | None = None
    reciprocal_rank: float | None = None
    ndcg: float | None = None
    contains_answer: float | None = None
    token_f1: float | None = None
    groundedness: float | None = None


@dataclass
class EvalRun:
    config: PipelineConfig
    records: list[Record]
    summary: dict[str, float | int | dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "config": {**asdict(self.config), "name": self.config.name},
            "summary": self.summary,
            "records": [asdict(r) for r in self.records],
        }


def load_corpus(directory: str | Path) -> list[Document]:
    """Load every .md file in a directory. The first '# ' line is the title."""
    directory = Path(directory)
    docs = []
    for path in sorted(directory.glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        title = path.stem.replace("-", " ").title()
        body = []
        for line in lines:
            if line.startswith("# ") and not body:
                title = line[2:].strip()
            else:
                body.append(line)
        docs.append(Document(id=path.stem, title=title, text="\n".join(body).strip()))
    if not docs:
        raise FileNotFoundError(f"no .md documents found in {directory}")
    log.info("loaded %d documents from %s", len(docs), directory)
    return docs


def load_eval_set(path: str | Path) -> list[EvalExample]:
    examples = []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                examples.append(
                    EvalExample(
                        id=row["id"],
                        question=row["question"],
                        relevant_docs=list(row.get("relevant_docs", [])),
                        answer=row.get("answer"),
                    )
                )
            except (json.JSONDecodeError, KeyError) as exc:
                raise ValueError(f"{path}:{line_no}: bad eval row ({exc})") from exc
    ids = [e.id for e in examples]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate example ids")
    return examples


def validate(docs: Sequence[Document], examples: Sequence[EvalExample]) -> None:
    """Catch eval-set typos before they show up as fake retrieval misses."""
    known = {d.id for d in docs}
    for ex in examples:
        missing = set(ex.relevant_docs) - known
        if missing:
            raise ValueError(f"{ex.id}: relevant_docs not in corpus: {sorted(missing)}")
        if ex.answerable and not ex.relevant_docs:
            raise ValueError(f"{ex.id}: answerable example needs at least one relevant doc")


def _outcome(ex: EvalExample, hit: float | None, abstained: bool, correct: float | None) -> str:
    if not ex.answerable:
        return "correct_abstain" if abstained else "answered_unanswerable"
    if not hit:
        return "retrieval_miss"
    if abstained:
        return "false_abstain"
    return "correct" if correct else "wrong_answer"


def evaluate(
    docs: Sequence[Document],
    examples: Sequence[EvalExample],
    config: PipelineConfig,
    answerer: Answerer | None = None,
) -> EvalRun:
    validate(docs, examples)
    chunks = [c for d in docs for c in chunk_document(d, max_words=config.chunk_words)]
    retriever = build_retriever(config.retriever, chunks)
    answerer = answerer or ExtractiveAnswerer(min_coverage=config.min_coverage)
    log.info("%s: %d chunks, %d questions", config.name, len(chunks), len(examples))

    records = []
    for ex in examples:
        hits = retriever.search(ex.question, config.k)
        docs_ranked = metrics.dedupe(h.chunk.doc_id for h in hits)
        ans = answerer.answer(ex.question, hits)
        rec = Record(
            id=ex.id,
            question=ex.question,
            gold=ex.answer,
            prediction=ans.text,
            retrieved_docs=docs_ranked,
            outcome="",
        )
        if ex.answerable:
            assert ex.answer is not None
            rec.hit = metrics.hit_at_k(docs_ranked, ex.relevant_docs, config.k)
            rec.reciprocal_rank = metrics.reciprocal_rank(docs_ranked, ex.relevant_docs)
            rec.ndcg = metrics.ndcg_at_k(docs_ranked, ex.relevant_docs, config.k)
            rec.contains_answer = metrics.contains_answer(ans.text, ex.answer)
            rec.token_f1 = metrics.token_f1(ans.text, ex.answer)
        if not ans.abstained:
            rec.groundedness = metrics.groundedness(ans.text, [h.chunk.text for h in hits])
        rec.outcome = _outcome(ex, rec.hit, ans.abstained, rec.contains_answer)
        log.debug("%s %s -> %s", ex.id, docs_ranked, rec.outcome)
        records.append(rec)

    return EvalRun(config=config, records=records, summary=summarize(records))


def _avg(values: list[float | None]) -> float:
    vals = [v for v in values if v is not None]
    return round(mean(vals), 3) if vals else 0.0


def summarize(records: Sequence[Record]) -> dict:
    answerable = [r for r in records if r.gold is not None]
    unanswerable = [r for r in records if r.gold is None]
    counts = Counter(r.outcome for r in records)
    good = counts["correct"] + counts["correct_abstain"]
    return {
        "questions": len(records),
        "hit_rate": _avg([r.hit for r in answerable]),
        "mrr": _avg([r.reciprocal_rank for r in answerable]),
        "ndcg": _avg([r.ndcg for r in answerable]),
        "answer_accuracy": _avg([r.contains_answer for r in answerable]),
        "token_f1": _avg([r.token_f1 for r in answerable]),
        "groundedness": _avg([r.groundedness for r in records]),
        "abstention_accuracy": round(counts["correct_abstain"] / len(unanswerable), 3)
        if unanswerable
        else 0.0,
        "overall_accuracy": round(good / len(records), 3) if records else 0.0,
        "outcomes": {o: counts[o] for o in OUTCOMES},
    }
