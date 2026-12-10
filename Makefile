-include .env
export

PY ?= python

.PHONY: install install-dev test lint fmt data export ollama-models benchmark gateway ui up down parity pull-lineage publish-card

install:            ## serving + eval + ui deps
	pip install -e ".[data,serve,ui]"

install-dev:
	pip install -e ".[data,serve,ui,dev]"

test:
	pytest -q

lint:
	ruff check src tests

fmt:
	ruff check --fix src tests && ruff format src tests

data:               ## download, clean, split, push dataset to the Hub (use NO_PUSH=1 to skip)
	$(PY) -m dslm.data.prepare $(if $(NO_PUSH),--no-push,)

export:             ## (GPU box / Colab) merge + GGUF + push adapter & GGUF to the Hub
	$(PY) -m dslm.training.export --push

ollama-models:      ## pull base model + register fine-tuned GGUF in Ollama
	bash scripts/register_ollama.sh

benchmark:          ## base vs fine-tuned vs frontier (+ cascade replay)
	$(PY) -m dslm.evaluation.benchmark

parity:             ## verify served prompt == training prompt (needs Ollama running)
	$(PY) -m dslm.evaluation.parity

gateway:
	uvicorn dslm.serving.gateway:app --host 0.0.0.0 --port 8000

ui:
	streamlit run src/dslm/ui/app.py

up:
	docker compose -f docker/docker-compose.yml --env-file .env up --build -d

down:
	docker compose -f docker/docker-compose.yml down

pull-lineage:       ## fetch train_metrics.json + data_manifest.json from the Hub (for the dashboard)
	$(PY) -m dslm.hub pull-lineage

publish-card:       ## write model cards with benchmark numbers + tag the version on the Hub
	$(PY) -m dslm.hub publish-card
