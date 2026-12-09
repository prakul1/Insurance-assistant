# Insurance Requirement Assistant

A command-line assistant that answers questions about insurance rules using only
three short, **made-up** documents in `docs/` (motor claims, health policy, claim
process). It cites its sources, says "I don't know" when the documents don't
have the answer, and asks a human to review answers it isn't sure about.

Stack: Python, LangGraph, ChromaDB, OpenAI API, pytest.

## Flow

```mermaid
graph TD;
    START --> retrieve;
    retrieve --> check_relevance;
    check_relevance -. relevant .-> generate;
    check_relevance -. weak, first time .-> rewrite_query;
    check_relevance -. weak after rewrite .-> human_review;
    rewrite_query --> retrieve;
    generate --> check_support;
    check_support -. supported .-> END;
    check_support -. unsupported .-> human_review;
    human_review --> END;
```

| Node | What it does |
|---|---|
| `retrieve` | Embeds the query and gets the 3 closest chunks from ChromaDB |
| `check_relevance` | LLM answers yes/no: do these chunks contain the answer? |
| `rewrite_query` | Runs at most once: LLM rewrites the question as a search query |
| `generate` | LLM answers only from the chunks, cites `[file.md]`, or says "I don't know." |
| `check_support` | LLM answers yes/no: is every fact in the answer stated in the chunks? |
| `human_review` | `interrupt()` pauses the graph; a human chooses **approve / edit / reject** |

The graph is compiled with an `InMemorySaver` checkpointer. That is what lets
`interrupt()` save the paused state and resume with `Command(resume=...)`.
Rejecting returns "I don't know."

## Files

| File | Lines | Purpose |
|---|---|---|
| `llm.py` | 33 | `embed()` and `ask_llm()` wrappers around OpenAI |
| `ingest.py` | 56 | Chunk (60 words, 15 overlap), embed, store in ChromaDB with `source` |
| `assistant.py` | 144 | LangGraph nodes, routing, human review and CLI |
| `evaluate.py` | 54 | 10-question evaluation |
| `tests/test_assistant.py` | – | pytest, LLM and embeddings mocked |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then put your real key in .env
```

`.env` is listed in `.gitignore`, so the key is never committed.

```bash
python ingest.py                                     # build chroma_db/
python assistant.py "How soon must a car accident be reported?"
python evaluate.py
pytest -q
```

Each step logs a line such as `assistant | check_relevance: relevant=True`.

## Evaluation

`evaluate.py` runs 7 answerable questions and 3 unanswerable ones (travel
premium, dental implants, helpline phone number). It reports:

- **Retrieval hits**: for each answerable question, was the expected file among the retrieved chunks?
- **Correct refusals**: did each unanswerable question get "I don't know"?
- **Wrong refusals**: answerable questions that got "I don't know".
- **Needed human review**: how often the graph paused. With no human present, the script auto-approves the draft.

**Results** (one real run, `gpt-4o-mini` + `text-embedding-3-small`, 11 chunks):

| Metric | Result |
|---|---|
| Retrieval hits | 7/7 |
| Correct refusals | 3/3 |
| Wrong refusals | 0/7 |
| Needed human review (auto-approved) | 3/10 |

All 7 answerable questions got the right fact with the right `[source]`, for
example "The deductible for a two-wheeler is 500. [motor_claims.md]". The 3
unanswerable questions got "I don't know." The script doesn't record which
questions paused for review, so we can't tell from this output which 3 they were.
This is a single run, and results can change between runs and models.

Tests (mocked LLM): **8 passed**.

## Limitations

- The relevance and support checks are done by the same LLM, so it can be wrong about its own work. The checks are yes/no and give no score.
- Chunking counts words and ignores headings, so a rule can be split across two chunks. Overlap reduces this but doesn't prevent it.
- The checkpointer is in memory, so a paused review is lost when the program exits. A real system would use a persistent checkpointer such as SQLite.
- The evaluation auto-approves reviews and checks refusals by looking for the text "I don't know". It doesn't grade whether the answers are correct.
- 10 questions over 3 tiny documents is a smoke test, not a benchmark.
- The documents are fictional and not legal or insurance advice.
