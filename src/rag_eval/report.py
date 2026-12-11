"""Markdown and JSON reports for one or more eval runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from rag_eval.harness import OUTCOMES, EvalRun

_COLUMNS = [
    ("hit_rate", "Hit@k"),
    ("mrr", "MRR"),
    ("ndcg", "nDCG@k"),
    ("answer_accuracy", "Answer acc."),
    ("abstention_accuracy", "Abstain acc."),
    ("overall_accuracy", "Overall"),
]


def best_run(runs: Sequence[EvalRun]) -> EvalRun:
    return max(runs, key=lambda r: (r.summary["overall_accuracy"], r.summary["mrr"]))


def render_markdown(runs: Sequence[EvalRun]) -> str:
    if not runs:
        return "No runs.\n"
    lines = ["## Config comparison", ""]
    lines.append("| Config | " + " | ".join(label for _, label in _COLUMNS) + " |")
    lines.append("|---" * (len(_COLUMNS) + 1) + "|")
    for run in runs:
        cells = [f"{run.summary[key]:.2f}" for key, _ in _COLUMNS]
        lines.append(f"| {run.config.name} | " + " | ".join(cells) + " |")

    best = best_run(runs)
    outcomes = best.summary["outcomes"]
    assert isinstance(outcomes, dict)
    lines += ["", f"## Failure breakdown for the best config ({best.config.name})", ""]
    lines.append("| Outcome | Count |")
    lines.append("|---|---|")
    lines += [f"| {o} | {outcomes[o]} |" for o in OUTCOMES]

    failures = [r for r in best.records if r.outcome not in ("correct", "correct_abstain")]
    if failures:
        lines += ["", "## Failing questions", ""]
        for r in failures:
            got = r.prediction if r.prediction is not None else "(abstained)"
            lines.append(f"- **{r.id}** `{r.outcome}`: {r.question}")
            lines.append(f"  - expected: {r.gold if r.gold is not None else '(abstain)'}")
            lines.append(f"  - got: {got}")
            lines.append(f"  - retrieved: {', '.join(r.retrieved_docs) or '(nothing)'}")
    return "\n".join(lines) + "\n"


def write_reports(runs: Sequence[EvalRun], out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md_path, json_path = out / "report.md", out / "results.json"
    md_path.write_text("# RAG eval report\n\n" + render_markdown(runs), encoding="utf-8")
    json_path.write_text(json.dumps([r.to_dict() for r in runs], indent=2), encoding="utf-8")
    return md_path, json_path
