import math

import pytest

from rag_eval import metrics as m


def test_dedupe_keeps_rank_order():
    assert m.dedupe(["a", "b", "a", "c", "b"]) == ["a", "b", "c"]


def test_hit_and_recall():
    assert m.hit_at_k(["x", "a"], ["a"], k=1) == 0.0
    assert m.hit_at_k(["x", "a"], ["a"], k=2) == 1.0
    assert m.recall_at_k(["a", "x", "b"], ["a", "b", "c", "d"], k=3) == 0.5
    assert m.recall_at_k(["a"], [], k=1) == 0.0


def test_reciprocal_rank():
    assert m.reciprocal_rank(["x", "y", "a"], ["a"]) == pytest.approx(1 / 3)
    assert m.reciprocal_rank(["x"], ["a"]) == 0.0


def test_ndcg():
    assert m.ndcg_at_k(["a", "b"], ["a", "b"], k=2) == pytest.approx(1.0)
    # One relevant doc at rank 2 out of one possible.
    assert m.ndcg_at_k(["x", "a"], ["a"], k=2) == pytest.approx(1 / math.log2(3))
    assert m.ndcg_at_k(["x"], [], k=1) == 0.0


def test_normalize_keeps_money_and_percent():
    assert m.normalize_answer("The match is 4%, up to $1,000!") == "match is 4% up to $1000"


def test_contains_answer_and_f1():
    pred = "The meal per diem is $85 per day for international travel."
    assert m.contains_answer(pred, "$85") == 1.0
    assert m.contains_answer(pred, "$60") == 0.0
    assert m.contains_answer(None, "$85") == 0.0
    assert 0 < m.token_f1(pred, "$85 per day") < 1
    assert m.token_f1("$85 per day", "$85 per day") == 1.0
    assert m.token_f1(None, "x") == 0.0
    assert m.token_f1("nothing shared", "x") == 0.0


def test_groundedness_flags_unsupported_claims():
    context = ["Laptops are refreshed every 3 years."]
    assert m.groundedness("Laptops are refreshed every 3 years.", context) == 1.0
    assert m.groundedness("Laptops are swapped monthly by the vendor for tablets.", context) < 0.3
    assert m.groundedness(None, context) == 0.0
