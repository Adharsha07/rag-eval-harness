import pytest

from rag_eval.retrievers import BM25Retriever, TfidfRetriever, build_retriever
from rag_eval.text import chunk_document


@pytest.fixture(params=["bm25", "tfidf"])
def retriever(request, tiny_docs):
    chunks = [c for d in tiny_docs for c in chunk_document(d)]
    return build_retriever(request.param, chunks)


def test_finds_the_right_document(retriever):
    hits = retriever.search("How long does a goldfish live?", k=3)
    assert hits[0].chunk.doc_id == "fish"


def test_scores_are_sorted_and_k_is_respected(retriever):
    hits = retriever.search("cats dogs goldfish day", k=2)
    assert len(hits) == 2
    assert hits[0].score >= hits[1].score


def test_no_overlap_returns_nothing(retriever):
    assert retriever.search("quantum chromodynamics", k=3) == []


def test_empty_corpus_rejected():
    for cls in (BM25Retriever, TfidfRetriever):
        with pytest.raises(ValueError):
            cls([])


def test_unknown_retriever_name():
    with pytest.raises(ValueError, match="unknown retriever"):
        build_retriever("dense", [])


def test_bm25_rewards_rare_terms(tiny_docs):
    chunks = [c for d in tiny_docs for c in chunk_document(d)]
    hits = BM25Retriever(chunks).search("loyal day", k=3)
    # 'loyal' only appears in the dogs doc; 'day' appears in two docs.
    assert hits[0].chunk.doc_id == "dogs"
