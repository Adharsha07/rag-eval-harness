import json

import pytest

from rag_eval.answerer import Answer
from rag_eval.cli import main
from rag_eval.harness import EvalExample, PipelineConfig, evaluate, load_corpus, load_eval_set, validate
from rag_eval.report import render_markdown, write_reports


@pytest.fixture
def tiny_examples():
    return [
        EvalExample("t1", "How many hours do cats sleep?", ["cats"], "16 hours"),
        EvalExample("t2", "How long can a goldfish live?", ["fish"], "10 years"),
        EvalExample("t3", "What is the capital of France?", [], None),
    ]


def test_end_to_end_on_tiny_corpus(tiny_docs, tiny_examples):
    run = evaluate(tiny_docs, tiny_examples, PipelineConfig(k=2, min_coverage=0.5))
    outcomes = {r.id: r.outcome for r in run.records}
    assert outcomes == {"t1": "correct", "t2": "correct", "t3": "correct_abstain"}
    assert run.summary["overall_accuracy"] == 1.0
    assert run.summary["hit_rate"] == 1.0


class AlwaysAnswers:
    """A stand-in for an overconfident generator that never abstains."""

    def answer(self, question, hits):
        return Answer(text="Cats are carnivores.", confidence=1.0)


def test_failure_modes_are_labelled(tiny_docs, tiny_examples):
    run = evaluate(tiny_docs, tiny_examples, PipelineConfig(k=2), answerer=AlwaysAnswers())
    outcomes = {r.id: r.outcome for r in run.records}
    assert outcomes["t2"] == "wrong_answer"
    assert outcomes["t3"] == "answered_unanswerable"
    assert run.summary["abstention_accuracy"] == 0.0


def test_retrieval_miss_is_separated_from_answer_errors(tiny_docs):
    ex = [EvalExample("m", "Tell me about loyal companions", ["fish"], "goldfish")]
    (rec,) = evaluate(tiny_docs, ex, PipelineConfig(k=1)).records
    assert rec.outcome == "retrieval_miss"


def test_validate_catches_eval_set_typos(tiny_docs):
    with pytest.raises(ValueError, match="not in corpus"):
        validate(tiny_docs, [EvalExample("x", "q", ["cat"], "a")])
    with pytest.raises(ValueError, match="needs at least one"):
        validate(tiny_docs, [EvalExample("x", "q", [], "a")])


def test_load_eval_set_rejects_bad_rows(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": "a", "question": "q"}\n{"question": "no id"}\n')
    with pytest.raises(ValueError, match="bad.jsonl:2"):
        load_eval_set(bad)
    dup = tmp_path / "dup.jsonl"
    dup.write_text('{"id": "a", "question": "q"}\n{"id": "a", "question": "q"}\n')
    with pytest.raises(ValueError, match="duplicate"):
        load_eval_set(dup)


def test_load_corpus_reads_titles(data_dir):
    docs = {d.id: d for d in load_corpus(data_dir / "corpus")}
    assert docs["travel"].title == "Business Travel"
    assert not docs["travel"].text.startswith("#")


def test_load_corpus_empty_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path)


def test_bundled_benchmark_regression(data_dir):
    """Quality gate on the bundled handbook. Lower these only on purpose."""
    docs = load_corpus(data_dir / "corpus")
    examples = load_eval_set(data_dir / "eval_set.jsonl")
    summary = evaluate(docs, examples, PipelineConfig("bm25", k=3, min_coverage=0.5)).summary
    assert summary["hit_rate"] >= 0.9
    assert summary["overall_accuracy"] >= 0.75
    assert summary["groundedness"] == 1.0  # extractive answers can't invent text


def test_reports(tiny_docs, tiny_examples, tmp_path):
    run = evaluate(tiny_docs, tiny_examples, PipelineConfig(k=2, min_coverage=0.9))
    md = render_markdown([run])
    assert "| Config |" in md and "Failure breakdown" in md
    md_path, json_path = write_reports([run], tmp_path)
    assert md_path.read_text().startswith("# RAG eval report")
    assert json.loads(json_path.read_text())[0]["config"]["name"] == run.config.name


def test_cli_eval_gate(data_dir, tmp_path, capsys):
    args = ["eval", "--corpus", str(data_dir / "corpus"), "--evalset", str(data_dir / "eval_set.jsonl"),
            "--retrievers", "bm25", "--k", "3", "--min-coverage", "0.5", "--out", str(tmp_path)]
    assert main(args + ["--min-hit-rate", "0.9"]) == 0
    assert (tmp_path / "results.json").exists()
    assert main(args + ["--min-accuracy", "0.99"]) == 1
    assert "GATE FAILED" in capsys.readouterr().err


def test_cli_ask(data_dir, capsys):
    assert main(["ask", "What is the hotel limit per night in New York City?",
                 "--corpus", str(data_dir / "corpus")]) == 0
    out = capsys.readouterr().out
    assert "$325" in out and "travel#" in out
