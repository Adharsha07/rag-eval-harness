import pytest

from rag_eval.text import Document, chunk_document, split_sentences, stem, tokenize


def test_tokenize_lowercases_drops_stopwords_and_stems():
    assert tokenize("How many PTO days do I get?") == ["many", "pto", "day"]


def test_tokenize_keeps_numbers_with_separators():
    assert "1,000" in tokenize("Expenses over $1,000 need approval")
    assert "401" in tokenize("The 401(k) plan")


@pytest.mark.parametrize("word,expected", [("days", "day"), ("policies", "policy"), ("class", "class"), ("bus", "bus")])
def test_stem(word, expected):
    assert stem(word) == expected


def test_split_sentences_handles_whitespace_and_dollar_starts():
    text = "First one.  Second one!\n$500 is the third? Fourth"
    assert split_sentences(text) == ["First one.", "Second one!", "$500 is the third?", "Fourth"]


def test_split_sentences_empty():
    assert split_sentences("   ") == []


def test_chunking_respects_budget_and_overlaps():
    doc = Document("d", "D", " ".join(f"Sentence number {i} has five words." for i in range(10)))
    chunks = chunk_document(doc, max_words=12, overlap_sentences=1)
    assert all(len(c.text.split()) <= 12 for c in chunks)
    # Each chunk after the first starts with the last sentence of the one before it.
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.text.split(". ")[0] in prev.text
    assert chunks[-1].text.endswith("Sentence number 9 has five words.")
    assert [c.id for c in chunks][:2] == ["d#0", "d#1"]


def test_chunking_keeps_overlong_sentence_whole_and_terminates():
    doc = Document("d", "D", "one two three four five six. Seven.")
    chunks = chunk_document(doc, max_words=2, overlap_sentences=3)
    assert [c.text for c in chunks] == ["one two three four five six.", "Seven."]


def test_chunking_rejects_bad_arguments():
    doc = Document("d", "D", "x.")
    with pytest.raises(ValueError):
        chunk_document(doc, max_words=0)
    with pytest.raises(ValueError):
        chunk_document(doc, overlap_sentences=-1)


def test_index_text_includes_title():
    (chunk,) = chunk_document(Document("d", "Travel", "Book through Navan."))
    assert chunk.index_text.startswith("Travel.")
