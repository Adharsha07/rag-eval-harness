"""rag-eval-harness: a small offline RAG pipeline with an evaluation harness."""

from rag_eval.answerer import Answer, ExtractiveAnswerer
from rag_eval.harness import EvalExample, PipelineConfig, evaluate, load_corpus, load_eval_set
from rag_eval.retrievers import BM25Retriever, Hit, TfidfRetriever
from rag_eval.text import Chunk, Document, chunk_document

__all__ = [
    "Answer",
    "BM25Retriever",
    "Chunk",
    "Document",
    "EvalExample",
    "ExtractiveAnswerer",
    "Hit",
    "PipelineConfig",
    "TfidfRetriever",
    "chunk_document",
    "evaluate",
    "load_corpus",
    "load_eval_set",
]

__version__ = "0.1.0"
