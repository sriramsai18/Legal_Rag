# Redletter

Ask a question about a contract. Redletter answers in the contract's own words, marks them on the page,
and says when it is not sure.

![An answer in red, pointing at the same words on the contract's page](docs/redletter.png)

A retrieval-augmented (RAG) app that runs offline on a laptop, with a small open model and a second model
trained to doubt its answers. It is a reading aid, not legal advice.

## What it does

* **Quotes instead of paraphrasing.** Every answer is text from the contract, with its section and page.
* **Refuses.** If no quote passes the checks, it says "No clear answer" and keeps near misses for a person.
* **Flags doubt.** "Not sure" means the words are the contract's, but the second model doubts that they answer
  the question.
* **Compares two contracts** side by side, each with its own quote.

## Results

261 questions on 60 contracts from companies used nowhere else in the project, run once
([report](reports/experiments/gate-not-sure.md)):

| | |
|---|---|
| answerable questions answered correctly | 60 of 152 |
| shown answers that need care | 26 of 86 |
| questions with no answer in the contract that were answered anyway | 9 of 109 |
| **correct, among answers without "Not sure"** | **57 of 63 (90%)** |
| correct, among answers with "Not sure" | 3 of 23 (13%) |

"Correct" means every quote comes from a clause that CUAD's legal experts labelled for that question. Their
labels are incomplete, so some answers counted as wrong are in fact fine. The app refuses often, and it can
still be wrong without a warning.

## How it works

```mermaid
flowchart TD
    Q[Question about a contract] --> S["Search: keywords (BM25) and meaning (embeddings)"]
    S --> R[Reranker picks the best 5 passages]
    R --> M[qwen2.5:3b quotes a clause]
    M --> C{"Exact words? Right subject?<br/>Answers the question?"}
    C -- no --> N[No clear answer]
    C -- yes --> J{Trained judge agrees?}
    J -- yes --> A[Answer]
    J -- no --> U["Answer, marked Not sure"]
```

* **Cut-off conditions are restored.** A quote that stops before "provided that" would mislead, so the rest
  is added.
* **The judge** is a DeBERTa-v3 model fine-tuned on Kaggle with about 45,000 labelled pairs from 228 CUAD
  contracts that no question set uses.
* **Changes are tested before they go live.** A new setting is compared on practice questions, then run once
  on a gate set, and `rollback` undoes it.

Built with Python, FAISS, BM25, sentence-transformers, Ollama, LangGraph, FastAPI and plain JavaScript.

## Run it (Windows)

You need Python 3.12+, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com), about 3 GB of model
downloads and `CUAD_v1.zip` from [Zenodo](https://doi.org/10.5281/zenodo.4595826). Without an NVIDIA GPU,
answers are much slower.

```powershell
ollama pull qwen2.5:3b
.\tasks.ps1 setup
.\tasks.ps1 fetch-models
.\tasks.ps1 download -V2 -Zip C:\path\to\CUAD_v1.zip
.\tasks.ps1 ingest -V2
.\tasks.ps1 rollback      # only if you have not trained the judge
.\tasks.ps1 serve -V2
```

The trained judge is too big for git. Either train it ([steps](training/README.md)), or run `rollback` once
as above: the app then starts without "Not sure".

## Limits

* Only English business contracts have been measured. Scanned PDFs do not work.
* The app offers 40 public contracts. Another contract must be indexed first.
* There are no accounts: it is made to run on your own machine.
* A separate sealed test set has not been run yet.
* Qwen2.5-3B is licensed for research and non-commercial use. A commercial product needs another model,
  measured again.

## More

[Every stage and result](docs/DETAILS.md) · [Windows notes](README_LOCAL.md) ·
[Training the judge](training/README.md)

## License and attribution

Code: MIT (see `LICENSE`). Data: CUAD v1 (The Atticus Project, CC BY 4.0), see `NOTICE`. Fonts: SIL OFL.
