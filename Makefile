SHELL := /bin/bash

.PHONY: setup lint type test quality dvc-repro dvc-push train evaluate api ui benchmark docker-up docker-down

setup:
	uv sync --all-extras
	uv run pre-commit install
	uv run pre-commit install --hook-type pre-push
	uv run pre-commit install --hook-type post-checkout

format:
	uv run ruff check --fix src services apps tests scripts
	uv run ruff format src services apps tests scripts

lint:
	uv run ruff check src services apps tests scripts
	uv run ruff format --check src services apps tests scripts

type:
	uv run mypy src services tests scripts

test:
	uv run pytest

quality: lint type test

dvc-repro:
	uv run dvc repro

dvc-push:
	uv run dvc push

train:
	uv run flowtaxi-train --params-file params.yaml

evaluate:
	uv run flowtaxi-evaluate --params-file params.yaml

api:
	uv run uvicorn services.api.main:app --host 0.0.0.0 --port 8080 --reload

ui:
	ARROW_DEFAULT_MEMORY_POOL=system OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES uv run streamlit run apps/streamlit_app/app.py

benchmark:
	uv run python scripts/benchmark_api.py --api-url $${FLOWTAXI_API_URL:-http://localhost:8080}

docker-up:
	docker compose up --build

docker-down:
	docker compose down
