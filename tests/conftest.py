from pathlib import Path

import pytest

from rag_eval.text import Document

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture
def tiny_docs() -> list[Document]:
    return [
        Document("cats", "Cats", "Cats sleep for 16 hours a day. Cats are carnivores."),
        Document("dogs", "Dogs", "Dogs need a walk twice a day. Dogs are loyal companions."),
        Document("fish", "Fish", "Goldfish live in fresh water. A goldfish can live for 10 years."),
    ]


@pytest.fixture
def data_dir() -> Path:
    return DATA
