# GTM Copilot

A multi-agent assistant for sales teams, built with the [Mistral Agents SDK](https://docs.mistral.ai/studio/agents), FastAPI and React. One agent answers from sales documents. When a question needs numbers, it hands over to a second agent that writes and runs Python on the deals data.

**Status: in progress.** The agent flow is tested with a scripted model. The full-answer evaluation with a live Mistral model is the next step, so no score is reported for it yet.

## How it works

```
question -> knowledge agent -> search_docs          (policy, pricing, competitors)
                            -> ask_kpi_analyst -> KPI analyst -> Python in a sandbox
```

- **Knowledge agent:** searches the documents (BM25) and answers with the section name as its source. It is told never to calculate a number itself.
- **KPI analyst:** has only the deals file and a sandbox. It writes Python, runs it and explains the result.
- **Handoff:** the analyst is a tool of the knowledge agent, so every handoff and every line of code is recorded.
- **Failure:** if the analyst does not finish, the user is told so and no number is given.
- **Log:** each run is saved in `logs/runs.jsonl` with the question, answer, steps, time and user feedback.

## Results so far

| Check | Result |
|---|---|
| Retrieval, right section ranked first | 15 of 16 questions |
| Unit tests (scripted model, real code execution) | 6 of 6 pass |
| Full answers with a live model | not measured yet |

The missed question is "Where are the servers located?". The document says "hosted", and BM25 only matches words. Embeddings would be the fix. The question set is small and was written for this demo, so it is a sanity check, not a benchmark.

## Run it

You need Python 3.12+, a [Mistral API key](https://console.mistral.ai) and Docker for the sandbox.

```bash
pip install -r requirements.txt
export MISTRAL_API_KEY=your-key
uvicorn copilot.api:app          # open http://127.0.0.1:8000

python -m pytest                 # no key needed
python -m evals.run              # retrieval, no key needed
python -m evals.run --full       # full answers, uses the key
```

Set `SANDBOX=mistral` to run the analyst's code on Mistral Cloud instead of Docker.

## Limitations

- There is no login. Do not put the app on the public internet as it is.
- Each question starts fresh, without memory of earlier ones.
- The company, documents and deals are made up.
- The Agents SDK is in public preview, so its version is pinned.
