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

## Architecture and flow

### Architecture diagram

This shows the parts of the project and how data moves between them, from the handbook files and golden questions down to the reports and the CI gate.

```mermaid
flowchart TB
    subgraph Inputs["Inputs"]
        direction LR
        CORPUS[("data/corpus/*.md<br/>12 handbook pages")]
        EVALSET[("data/eval_set.jsonl<br/>26 golden questions")]
    end

    subgraph Interface["Command line, cli.py"]
        direction LR
        EVALCMD["rag-eval eval<br/>config grid sweep"]
        ASKCMD["rag-eval ask<br/>one question"]
    end

    subgraph Loading["Loading and validation, harness.py"]
        direction LR
        LOADC["load_corpus"]
        LOADE["load_eval_set"]
        VALID["validate<br/>relevant_docs exist"]
    end

    subgraph Pipeline["RAG pipeline"]
        CHUNK["chunk_document<br/>text.py"]
        RETR["build_retriever<br/>BM25Retriever or TfidfRetriever<br/>retrievers.py"]
        ANS["ExtractiveAnswerer<br/>answerer.py<br/>answer or abstain"]
        LLM["Your own Answerer<br/>for example an LLM call"]
    end

    subgraph Scoring["Scoring, metrics.py and harness.py"]
        METRICS["metrics.py<br/>Hit at k, MRR, nDCG, accuracy,<br/>token F1, groundedness"]
        OUTCOME["_outcome<br/>one label per question"]
        SUMMARY["summarize<br/>one summary per config"]
    end

    subgraph Outputs["Outputs"]
        direction LR
        REPORTS[("reports/report.md<br/>reports/results.json")]
        GATE{"Quality gate<br/>min hit rate and<br/>min accuracy flags"}
        PRINTED["Answer, confidence<br/>and top chunks"]
    end

    CI["GitHub Actions ci.yml<br/>pytest, then eval gate"]

    CORPUS --> LOADC
    EVALSET --> LOADE
    EVALCMD --> LOADC
    EVALCMD --> LOADE
    ASKCMD --> LOADC
    LOADE --> VALID
    LOADC --> VALID
    VALID -- "eval" --> CHUNK
    LOADC -- "ask" --> CHUNK
    CHUNK --> RETR
    RETR -- "top k chunks" --> ANS
    LLM -.-> ANS
    ANS --> METRICS
    METRICS --> OUTCOME
    OUTCOME --> SUMMARY
    SUMMARY --> REPORTS
    SUMMARY --> GATE
    ANS -- "ask only" --> PRINTED
    CI -.-> EVALCMD
```

Both commands start by loading the handbook with `load_corpus`; `rag-eval eval` also loads the golden questions and checks that every `relevant_docs` id exists in the corpus. The pages are cut into chunks, one of the two retrievers returns the top `k` chunks for a question, and the answerer either returns the best sentence or abstains. In `eval` mode every answer is scored by `metrics.py`, given one outcome label, and rolled up per config into the reports and the quality gate. The dotted line marks the plug-in point: any object with an `answer(question, hits)` method can replace the extractive answerer.

### Step-by-step flow

This is what one `rag-eval eval` run does, from the command to the exit code.

```mermaid
flowchart TD
    START(["Start: rag-eval eval"]) --> LOAD["Load corpus and eval set"]
    LOAD --> ROWS{"Eval rows parse<br/>and ids unique?"}
    ROWS -- "no" --> BADROW(["Stop: ValueError"])
    ROWS -- "yes" --> GRID["Build the config grid<br/>retriever x k x chunk words x min coverage"]
    GRID --> NEXTCFG["Take the next config"]
    NEXTCFG --> DOCS{"Every relevant_docs id<br/>is in the corpus?"}
    DOCS -- "no" --> BADDOC(["Stop: ValueError"])
    DOCS -- "yes" --> INDEX["Chunk documents and build the retriever"]
    INDEX --> SEARCH["Retrieve the top k chunks for the next question"]
    SEARCH --> COVER{"Best sentence covers at least<br/>min coverage of question terms?"}
    COVER -- "no" --> ABSTAIN["Abstain: I don't know"]
    COVER -- "yes" --> ANSWER["Return that sentence"]
    ABSTAIN --> LABEL["Score metrics and assign one outcome label"]
    ANSWER --> LABEL
    LABEL --> MOREQ{"More questions?"}
    MOREQ -- "yes" --> SEARCH
    MOREQ -- "no" --> MORECFG{"More configs?"}
    MORECFG -- "yes" --> NEXTCFG
    MORECFG -- "no" --> REPORT["Print the comparison table<br/>and write reports if --out is set"]
    REPORT --> GATECHECK{"Any config below<br/>--min-hit-rate or --min-accuracy?"}
    GATECHECK -- "yes" --> FAIL(["Exit 1: gate failed"])
    GATECHECK -- "no" --> PASS(["Exit 0"])
```

Bad eval files stop the run early: a row that does not parse, a duplicate id, or a `relevant_docs` id that is not in the corpus raises an error before any scoring. The main decision inside the loop is the abstention threshold: if no retrieved sentence covers enough of the question's terms, the pipeline says "I don't know" instead of answering. At the end, the gate compares every config with `--min-hit-rate` and `--min-accuracy`, and a single config below the bar returns exit code 1, which is what fails the CI build.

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
