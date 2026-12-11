# rag-eval-harness

A small retrieval-augmented question answering pipeline over an employee handbook, built around an **evaluation harness** that tells you *where* a RAG system fails, not just how often.

It runs fully offline with the Python standard library: no API keys, no model downloads, no vector database.

## Why

Most RAG demos stop at "it answered my question". Real systems fail in different ways that need different fixes:

| Failure | What it means | Typical fix |
|---|---|---|
| `retrieval_miss` | The right document never reached the answer step | Better retrieval: synonyms, embeddings, hybrid search |
| `wrong_answer` | Right document, wrong sentence or claim | Better answer step or prompt |
| `false_abstain` | Right document, but the system said "I don't know" | Lower the abstention threshold |
| `answered_unanswerable` | The handbook doesn't cover it, but the system answered anyway | Raise the threshold, add a groundedness check |

This repo labels every question in a golden set with exactly one of these outcomes, sweeps pipeline settings, and reports which setting wins and which questions still fail.

## What's inside

- **Chunking** that packs whole sentences into word-budgeted chunks with sentence overlap (`src/rag_eval/text.py`)
- **Two retrievers** behind one interface: BM25 and TF-IDF cosine (`retrievers.py`)
- **An extractive answerer** that picks the sentence covering the most question terms, prefers sentences with numbers for "how many / how long" questions, and **abstains** below a coverage threshold (`answerer.py`)
- **Metrics**: Hit@k, MRR, nDCG@k, answer accuracy, token F1, groundedness and abstention accuracy (`metrics.py`)
- **A harness** that validates the golden set, runs a config grid and labels failure modes (`harness.py`)
- **Reports** in Markdown and JSON, and a **CI quality gate** that fails the build when metrics drop (`report.py`, `cli.py`)
- **Sample data**: a 12-document fictional handbook and 26 golden questions, 4 of them deliberately unanswerable (`data/`)
- **50 pytest tests**, including a regression test on the bundled benchmark

## Run it

Requires Python 3.10+.

```bash
git clone https://github.com/Adharsha07/rag-eval-harness.git
cd rag-eval-harness
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                       # 50 tests
rag-eval eval --out reports     # sweep configs, write reports/report.md and results.json
rag-eval ask "What is the hotel limit per night in New York City?"
```

Use it as a CI gate (exit code 1 if any config falls below the bar):

```bash
rag-eval eval --retrievers bm25 --k 3 --min-coverage 0.5 --min-hit-rate 0.9 --min-accuracy 0.75
```

Point it at your own documents with `--corpus path/to/markdown_dir --evalset path/to/questions.jsonl`. Each eval row looks like:

```json
{"id": "q12", "question": "What is the hotel limit per night in New York City?", "relevant_docs": ["travel"], "answer": "$325"}
```

Set `"answer": null` and `"relevant_docs": []` for questions the corpus should *not* answer.

## Sample output

```text
$ rag-eval ask "How many PTO days do full-time employees accrue per year?"
Full-time employees accrue 15 days of PTO per year, earned evenly across each pay period.
(confidence 0.89)
  [14.58] pto-policy#0
  [5.41] sick-leave#0
  [4.81] pto-policy#1

$ rag-eval ask "What is the dress code for client meetings?"
I don't know: the handbook doesn't seem to cover that.
(confidence 0.25)
```

Excerpt from `rag-eval eval` (full version in [`reports/report.md`](reports/report.md)):

| Config | Hit@k | MRR | nDCG@k | Answer acc. | Abstain acc. | Overall |
|---|---|---|---|---|---|---|
| bm25-k3-c80-t0.4 | 0.95 | 0.95 | 0.95 | 0.82 | 0.75 | 0.81 |
| bm25-k3-c80-t0.5 | 0.95 | 0.95 | 0.95 | 0.82 | 0.75 | 0.81 |
| bm25-k3-c80-t0.6 | 0.95 | 0.95 | 0.95 | 0.77 | 0.75 | 0.77 |
| tfidf-k3-c80-t0.5 | 0.95 | 0.95 | 0.95 | 0.82 | 0.75 | 0.81 |

Failure breakdown for the best config: 18 correct, 3 correct abstentions, 1 retrieval miss, 1 wrong answer, 2 false abstentions, 1 answer to an unanswerable question.

## What the eval shows

- **Retrieval isn't the bottleneck here.** BM25 and TF-IDF both reach 0.95 Hit@k. The one miss is a vocabulary gap: "having a baby" never matches "birth or adoption". That's the case for adding embeddings or hybrid search, and the harness will show whether it helps.
- **The answer step is.** Most failures happen after the right document is found, again from word mismatch ("length" vs "characters long", "replaced" vs "refreshed").
- **The abstention threshold is a real trade-off.** Raising it from 0.5 to 0.6 adds false abstentions without stopping the pet insurance question, which shares "Northwind", "offer" and "insurance" with a real benefits sentence. Keyword overlap can't tell "covered" from "mentioned".
- **Groundedness is 1.0 by construction** for an extractive answerer. It's there for when you swap in an LLM, where it flags answer words the retrieved text doesn't support.

## Plug in an LLM

Anything with an `answer(question, hits) -> Answer` method can replace the extractive answerer, so an LLM call slots in without touching the harness:

```python
from rag_eval import Answer, PipelineConfig, evaluate, load_corpus, load_eval_set

class MyLLMAnswerer:
    def answer(self, question, hits):
        context = "\n\n".join(h.chunk.text for h in hits)
        text = call_your_model(question, context)  # return None to abstain
        return Answer(text=text, confidence=1.0, evidence=[h.chunk.id for h in hits])

run = evaluate(load_corpus("data/corpus"), load_eval_set("data/eval_set.jsonl"),
               PipelineConfig("bm25", k=3), answerer=MyLLMAnswerer())
print(run.summary)
```

## Project layout

```text
src/rag_eval/   text.py, retrievers.py, answerer.py, metrics.py, harness.py, report.py, cli.py
data/           corpus/*.md (fictional handbook), eval_set.jsonl (golden questions)
reports/        sample report.md and results.json
tests/          pytest suite
```

## Next steps

- Add a dense retriever (sentence embeddings) and a hybrid BM25 + dense ranker, then compare on the same golden set
- Add an LLM answerer and an LLM-as-judge metric, checked against the exact-match metrics
- Grow the golden set with paraphrased questions to stress vocabulary mismatch

## License

MIT, see [LICENSE](LICENSE). The handbook in `data/corpus` is fictional.
