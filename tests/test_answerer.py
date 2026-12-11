import pytest

from rag_eval.answerer import ExtractiveAnswerer
from rag_eval.retrievers import BM25Retriever
from rag_eval.text import chunk_document


@pytest.fixture
def hits_for(tiny_docs):
    retriever = BM25Retriever([c for d in tiny_docs for c in chunk_document(d)])
    return lambda q: retriever.search(q, k=3)


def test_extracts_best_covering_sentence(hits_for):
    q = "How many hours do cats sleep?"
    ans = ExtractiveAnswerer().answer(q, hits_for(q))
    assert ans.text == "Cats sleep for 16 hours a day."
    assert ans.evidence == ["cats#0"]
    assert not ans.abstained


def test_abstains_when_coverage_is_low(hits_for):
    q = "What do cats think about taxes and politics?"
    ans = ExtractiveAnswerer(min_coverage=0.6).answer(q, hits_for(q))
    assert ans.abstained
    assert ans.confidence < 0.6


def test_abstains_with_no_hits():
    assert ExtractiveAnswerer().answer("anything", []).abstained


def test_threshold_controls_abstention(hits_for):
    q = "Do cats walk twice?"
    assert ExtractiveAnswerer(min_coverage=0.9).answer(q, hits_for(q)).abstained
    assert not ExtractiveAnswerer(min_coverage=0.3).answer(q, hits_for(q)).abstained


def test_rejects_bad_threshold():
    with pytest.raises(ValueError):
        ExtractiveAnswerer(min_coverage=1.5)


@pytest.mark.parametrize(
    "question,expected",
    [
        ("How long can a goldfish live?", True),
        ("How many sick days do I get?", True),
        ("What is the minimum password length?", True),
        ("Who do I call?", False),
        ("Which days are in the office?", False),
    ],
)
def test_expects_quantity(question, expected):
    from rag_eval.answerer import expects_quantity

    assert expects_quantity(question) is expected


def test_quantity_questions_prefer_sentences_with_numbers(hits_for):
    q = "How long can a goldfish live?"
    assert ExtractiveAnswerer().answer(q, hits_for(q)).text == "A goldfish can live for 10 years."
