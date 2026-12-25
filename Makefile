.PHONY: golden-validate eval-retrieval eval-baseline eval-ablation eval-stage3 fetch-models install install-dense test lint typecheck check download ingest ingest-offline sample-check

install:            ## dev environment without the heavy embedding model
	uv sync --extra dev

install-dense:      ## adds sentence-transformers (needed for the real bge embedder)
	uv sync --extra dev --extra dense

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

check: lint typecheck test

download:           ## CUAD annotations (GitHub) + PDFs (Zenodo); or: make download ZIP=/path/CUAD_v1.zip
	uv run legalrag download $(if $(ZIP),--zip $(ZIP),)

ingest:             ## real pipeline: bge embeddings (needs Hugging Face access)
	uv run legalrag ingest

ingest-offline:     ## DEV ONLY: hashing embedder + synthetic PDFs; validates mechanics, not quality
	uv run legalrag dev-render-pdfs
	uv run legalrag ingest --backend hashing

sample-check:       ## gold-span first-hit rank for the 5 sample questions
	uv run legalrag check-retrieval

golden-validate:    ## check the frozen golden set against the manifest
	uv run legalrag golden validate

eval-retrieval:     ## fast, no LLM: retrieval metrics for dense / bm25 / hybrid on the dev split
	uv run legalrag eval --name retrieval-dev --generate none

eval-baseline:      ## hybrid end to end (+ judged metrics if JUDGE_MODEL is set)
	uv run legalrag eval --name baseline-dev --arms hybrid --generate hybrid $(if $(JUDGE_MODEL),--judge --judge-model $(JUDGE_MODEL),)

eval-ablation:      ## dense vs bm25 vs hybrid, each end to end (slow)
	uv run legalrag eval --name ablation-dev --arms dense,bm25,hybrid --generate dense,bm25,hybrid $(if $(JUDGE_MODEL),--judge --judge-model $(JUDGE_MODEL),)

fetch-models:       ## one-time download of the Stage 3 reranker and NLI verifier
	uv run legalrag fetch-models

eval-stage3:        ## hybrid vs hybrid_rerank vs verified, each end to end (slow)
	uv run legalrag eval --name stage3-dev --arms hybrid,hybrid_rerank,verified --generate hybrid,hybrid_rerank,verified $(if $(JUDGE_MODEL),--judge --judge-model $(JUDGE_MODEL),)
