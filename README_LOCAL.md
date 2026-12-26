# Running on your laptop (Windows, offline)

Written for: i7-13620H, 16 GB RAM, RTX 4050 6 GB, Windows 64-bit, ~36 GB free disk.
Stages 1 to 3 have been run on this machine.

## Step 0: see which models you already downloaded (no install needed)

With any Python 3.10+ (the script uses only the standard library):

```powershell
python src\legalrag\local_models.py            # table: name, parameters, precision, size, role
python src\legalrag\local_models.py --paths    # also show where each model lives
python src\legalrag\local_models.py --json     # same, machine-readable
python src\legalrag\local_models.py --path D:\AI\models   # also scan another folder
```

It looks in: the Hugging Face cache (`%USERPROFILE%\.cache\huggingface\hub`, or `HF_HOME` /
`HF_HUB_CACHE`), Ollama (`%USERPROFILE%\.ollama\models`, or `OLLAMA_MODELS`), LM Studio folders,
`~\models`, `.\models`, and the old sentence-transformers cache. Parameter counts are **exact** for
safetensors and GGUF files (read from tensor shapes without loading the model) and a labelled
**estimate** for old PyTorch `.bin` files. The last line says which of the five models from the
project spec you already have.

Manual alternatives, if you prefer PowerShell:

```powershell
ollama list                      # name, size, modified
ollama show <name>               # architecture, parameters, context length, quantization
nvidia-smi                       # GPU, driver, VRAM in use
Get-ChildItem "$env:USERPROFILE\.cache\huggingface\hub" -Directory | Select-Object Name
```

## Step 1: setup

1. Install Python 3.12+ and `uv` (`winget install --id=astral-sh.uv`).
2. Unzip this folder somewhere with free space and open PowerShell there.
   If scripts are blocked: `Set-ExecutionPolicy -Scope Process Bypass`.
3. `.\tasks.ps1 setup` (installs dependencies including `sentence-transformers` and PyTorch).
   The PyTorch wheel from PyPI on Windows is normally **CPU-only**. That is fine for
   `bge-small-en-v1.5` (it is small). For CUDA, install the CUDA build using the selector on
   pytorch.org, then `.\tasks.ps1 doctor` should report "CUDA available".
4. `.\tasks.ps1 doctor` shows what is missing (GPU, model, LLM server, data).

Disk: the free space on your drive is tight. Check sizes with Step 0 before downloading anything
new; PyTorch alone takes a few GB.

## Chosen setup for this laptop

* Embeddings: `BAAI/bge-base-en-v1.5`, already in your Hugging Face cache. The spec's default is
  `bge-small-en-v1.5`; this is a recorded deviation and will be reported with the results.
* Answer generation: `qwen2.5:3b` through Ollama (`ollama pull qwen2.5:3b`, about 2 GB). It was
  picked for fit on a 6 GB GPU, not benchmarked here: Stage 2 measures how it actually answers.
  Licence: Qwen2.5-3B is published under the Qwen Research License (research / non-commercial use),
  which is fine for a portfolio project on your own machine but not for a commercial product. If
  that matters, `llama3.2:3b` (Llama community licence) or `qwen2.5:1.5b` (Apache-2.0) are the
  alternatives. Change `llm.model` and nothing else.
* `deepseek-r1:8b` (5.2 GB) is not used; `ollama rm deepseek-r1:8b` frees the space if you want it.

## Step 2: models, offline

* Embeddings: the scanner prints NOTES. A BGE folder without `modules.json` is refused on
  purpose, because sentence-transformers would silently use the wrong (mean) pooling.
  The note shows the one-line command that fetches just the missing config files.
* Embeddings: `config\settings.local.yaml` has `offline: true`, so nothing is downloaded. If
  `BAAI/bge-small-en-v1.5` is in your cache it is found automatically. Otherwise set
  `embedding.model_name` to the folder of any sentence-transformers model Step 0 listed.
* Answer generation: reasoning models (e.g. `deepseek-r1`) print a long chain of thought first.
  The client strips it before citations are parsed, but you must raise `llm.max_tokens` to
  2000+, and on a 6 GB GPU they are slow; a truncated answer raises an error instead of being
  used. For the 50-100 question evaluation runs a small non-reasoning instruct model is a
  better fit. Models listed as `remote (Ollama cloud)` are not offline and are not used.
* Answer generation: run a local OpenAI-compatible server (Ollama by default) and set the model
  name from Step 0 / `ollama list`:
  `$env:LLM_MODEL = "<name>"` (or edit `llm.model`).
  Rule of thumb for memory: parameters x bytes per weight (fp16 = 2, 8-bit = 1, 4-bit = 0.5), plus
  about 1 GB for context. On 6 GB of VRAM that means roughly up to 3B at 8-bit/fp16 or 7-8B at 4-bit
  (tight). If the LLM needs the whole GPU, set `embedding.device: cpu`.

## Step 3: data and run

CUAD is not bundled. Download `CUAD_v1.zip` from Zenodo (DOI 10.5281/zenodo.4595826) once on any
connected machine, then:

```powershell
.\tasks.ps1 download -Zip C:\path\to\CUAD_v1.zip   # annotations are read from the zip too
.\tasks.ps1 ingest
.\tasks.ps1 sample-check
.\tasks.ps1 ask -DocId <doc_id from data\manifest.json> -Question "Which state's law governs this agreement?"
```

The zip's inner layout (PDF file names equal to contract titles) is assumed from CUAD's
documentation and could not be checked here; `download` lists any PDF it cannot match.

## Stage 2: evaluation runbook

```powershell
.\tasks.ps1 golden-validate                  # should print 58 questions, dev/test counts
.\tasks.ps1 eval-retrieval                   # no LLM; minutes at most; dense vs bm25 vs hybrid
.\tasks.ps1 eval-baseline -Limit 5           # 5 questions end to end: measure the time first
.\tasks.ps1 eval-baseline                    # hybrid end to end on the 39 dev questions
.\tasks.ps1 eval-ablation                    # all three arms end to end (about 3x the time)
```
Reports land in `reports\<name>.md` and `.json`. The first call to the model is a warm-up and is
not timed. Keep Ollama running and the GPU free of other heavy programs while you measure latency.

**Judge model (faithfulness / answer relevancy)** needs your decision, because every option has a
cost. Without `-JudgeModel` those two metrics are simply skipped and the report says so.
1. `-JudgeModel qwen2.5:3b`: quick, but the same model that writes the answers, so scores are
   biased upward and noisy. Fine for a smoke test, flagged in the report.
2. `-JudgeModel deepseek-r1:8b`: a different local model, so more independent, but slow on 6 GB
   of VRAM (it thinks at length for every claim); expect hours, so run it overnight.
3. An Ollama cloud model (`...:cloud`): strongest and separate, but it leaves your machine, needs
   internet and may have usage limits or cost. I will not use it unless you say so.
Judge replies are cached in `data\eval_cache`, so re-running is cheap and reproducible.

The held-out test split is protected: `-Split test` is refused without `-Final`. Use it once, at
the very end of tuning, for the numbers you intend to report.

## What to send back for Stage 2

`reports\retrieval-dev.md` and `reports\baseline-dev.md` (plus the `.json` files) after the runs above, and
the one-line timing for `-Limit 5`. Those are the first real numbers.

## Golden set v2: runbook

`-V2` points a task at the 100 new contracts in `data_v2\`; without it you get v1 as before.
```powershell
.\tasks.ps1 download -V2 -Zip C:\path\to\CUAD_v1.zip   # 100 PDFs, about 57 MB
.\tasks.ps1 ingest -V2                                 # embeds about 4,000 chunks; slow on a CPU
.\tasks.ps1 golden-validate -V2                        # 341 questions
.\tasks.ps1 eval-verified -V2 -Limit 5                 # timing first
.\tasks.ps1 eval-verified -V2                          # 131 dev questions -> reports\verified-dev-v2.*
```
Do not run `-Split gate` while tuning, and leave `-Split test -Final` for the end.

## Stage 5: experiments runbook

```powershell
.\tasks.ps1 experiment -V2 -Group clause -Only complete-quotes -Limit 6   # smoke test
.\tasks.ps1 experiment -V2 -Group clause      # baseline + 5 trials
.\tasks.ps1 experiment -V2 -Group relevance
ollama pull llama3.2:3b                       # about 2 GB, once
ollama pull gemma3:4b                         # about 3.3 GB, once
.\tasks.ps1 experiment -V2 -Group second      # an independent model must agree
.\tasks.ps1 experiment -V2 -Group rewrite
.\tasks.ps1 experiment -V2 -Group rank        # stop the reranker burying clauses that search found
.\tasks.ps1 experiment -V2 -Group checks      # rules in code, alone and with better ranking
.\tasks.ps1 experiment -V2 -Group checker     # the two models trained on Kaggle (training\README.md)
.\tasks.ps1 experiment -Everyday -Group checker   # the same trials on 40 questions in everyday words
.\tasks.ps1 experiment -V2 -Group label       # mark answers that the trained judge doubts; also with -Everyday
.\tasks.ps1 experiment -V2 -Group chunks      # embeds all contracts again for each trial
```
A trial that says `WIN on dev` gets **one** run on the gate questions, and only a pass can be promoted. They
come from 60 contracts of their own (`data_gate2\`), which must be indexed once:
```powershell
.\tasks.ps1 gate-setup -Zip C:\path\to\CUAD_v1.zip            # once; slow on a CPU
.\tasks.ps1 gate -V2 -Group clause -Only complete-quotes      # result is final
.\tasks.ps1 promote -V2 -Group clause -Only complete-quotes   # writes config\promoted.yaml
.\tasks.ps1 rollback                                          # undo the newest promotion
```
To train the clause checker on Kaggle, follow `training\README.md`.

Reports land in `reports\experiments\<group>.md`. Stop with Ctrl+C at any time: finished trials and
LLM replies are kept, so the same command continues. Run one command at a time.

## Stages 6 to 8: the app, monitoring, Docker

```powershell
.\tasks.ps1 setup                       # once: installs LangGraph and FastAPI
.\tasks.ps1 serve -V2                   # starts Redletter and opens it (about 30 s); Ollama must be running
.\tasks.ps1 serve -Label                # the same with doubtful answers marked "Not sure" (not gated yet)
.\tasks.ps1 reviews -V2                 # questions it refused although a clause came close
.\tasks.ps1 monitor -V2                 # 24 questions asked again; exit code 1 after a drop
.\tasks.ps1 heal -V2                    # monitor, then trials and gate if the quality dropped
docker compose up --build               # the same app in a container: http://localhost:8000
```

## Stage 3: runbook

Plug the laptop in first: on battery the GPU was capped at 210-600 MHz and answers took 5-20 s
instead of about 0.6 s. Close Docker/WSL if memory is short (about 3 GB free is comfortable).

```powershell
.\tasks.ps1 setup                       # also repairs the environment after moving the folder
.\tasks.ps1 fetch-models                # once, online; skips files you already have
.\tasks.ps1 doctor
.\tasks.ps1 eval-verified -Limit 5      # smoke test and timing
.\tasks.ps1 eval-stage3                 # hybrid vs hybrid_rerank vs verified, dev split
.\tasks.ps1 ask -Verified -DocId <id>,<id2> -Question "Compare the governing law."
```
PyTorch from PyPI is CPU-only on Windows, so the reranker runs on the CPU. On this RTX 4050 with a CUDA
build it took about 0.25 s per question. When the project is inside OneDrive,
`tasks.ps1` keeps the Python environment in `%LOCALAPPDATA%\legal-rag\venv`, because OneDrive locks
files in a synced `.venv`. If you call `uv` directly, set `UV_PROJECT_ENVIRONMENT` to that path first.
