"""Command line entry point: `rag-eval eval` and `rag-eval ask`."""

from __future__ import annotations

import argparse
import itertools
import logging
import sys
from pathlib import Path

from rag_eval.answerer import ExtractiveAnswerer
from rag_eval.harness import PipelineConfig, evaluate, load_corpus, load_eval_set
from rag_eval.report import render_markdown, write_reports
from rag_eval.retrievers import RETRIEVERS, build_retriever
from rag_eval.text import chunk_document

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = ROOT / "data" / "corpus"
DEFAULT_EVALSET = ROOT / "data" / "eval_set.jsonl"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rag-eval", description=__doc__)
    p.add_argument("-v", "--verbose", action="count", default=0, help="-v for info, -vv for debug")
    sub = p.add_subparsers(dest="command", required=True)

    ev = sub.add_parser("eval", help="score one or more pipeline configs on a golden set")
    ev.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    ev.add_argument("--evalset", type=Path, default=DEFAULT_EVALSET)
    ev.add_argument("--retrievers", nargs="+", default=sorted(RETRIEVERS), choices=sorted(RETRIEVERS))
    ev.add_argument("--k", nargs="+", type=int, default=[1, 3])
    ev.add_argument("--chunk-words", nargs="+", type=int, default=[80])
    ev.add_argument(
        "--min-coverage", nargs="+", type=float, default=[0.4, 0.5, 0.6],
        help="abstention thresholds to sweep: share of question terms a sentence must cover",
    )
    ev.add_argument("--out", type=Path, default=None, help="write report.md and results.json here")
    ev.add_argument("--min-hit-rate", type=float, default=None, help="fail if any run is below this")
    ev.add_argument("--min-accuracy", type=float, default=None, help="fail if any run's overall accuracy is below this")

    ask = sub.add_parser("ask", help="answer one question from the corpus")
    ask.add_argument("question")
    ask.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    ask.add_argument("--retriever", default="bm25", choices=sorted(RETRIEVERS))
    ask.add_argument("--k", type=int, default=3)
    ask.add_argument("--chunk-words", type=int, default=80)
    ask.add_argument("--min-coverage", type=float, default=0.6)
    return p


def _cmd_eval(args: argparse.Namespace) -> int:
    docs = load_corpus(args.corpus)
    examples = load_eval_set(args.evalset)
    runs = [
        evaluate(docs, examples, PipelineConfig(r, k, c, t))
        for r, k, c, t in itertools.product(args.retrievers, args.k, args.chunk_words, args.min_coverage)
    ]
    print(render_markdown(runs))
    if args.out:
        md, js = write_reports(runs, args.out)
        print(f"Wrote {md} and {js}")

    failed = []
    for run in runs:
        s = run.summary
        if args.min_hit_rate is not None and s["hit_rate"] < args.min_hit_rate:
            failed.append(f"{run.config.name}: hit_rate {s['hit_rate']} < {args.min_hit_rate}")
        if args.min_accuracy is not None and s["overall_accuracy"] < args.min_accuracy:
            failed.append(f"{run.config.name}: overall_accuracy {s['overall_accuracy']} < {args.min_accuracy}")
    for msg in failed:
        print(f"GATE FAILED {msg}", file=sys.stderr)
    return 1 if failed else 0


def _cmd_ask(args: argparse.Namespace) -> int:
    docs = load_corpus(args.corpus)
    chunks = [c for d in docs for c in chunk_document(d, max_words=args.chunk_words)]
    hits = build_retriever(args.retriever, chunks).search(args.question, args.k)
    ans = ExtractiveAnswerer(min_coverage=args.min_coverage).answer(args.question, hits)
    print(ans.text if not ans.abstained else "I don't know: the handbook doesn't seem to cover that.")
    print(f"(confidence {ans.confidence:.2f})")
    for h in hits:
        print(f"  [{h.score:.2f}] {h.chunk.id}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    level = [logging.WARNING, logging.INFO, logging.DEBUG][min(args.verbose, 2)]
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")
    return _cmd_eval(args) if args.command == "eval" else _cmd_ask(args)


if __name__ == "__main__":
    raise SystemExit(main())
