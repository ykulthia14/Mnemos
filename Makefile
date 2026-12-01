# GNU Make shortcuts; Windows PowerShell users can run equivalent commands below.
.PHONY: help install test lint build up down logs status download clean features train export

help:
	@echo "make install test lint build up down logs status download clean features train export"

install:
	python -m pip install -r requirements-dev.txt

test:
	python -m pytest -v

lint:
	python -m ruff check .

build:
	docker compose build mlflow api app training

up:
	docker compose up --build -d mlflow api app

down:
	docker compose down

logs:
	docker compose logs -f

status:
	docker compose ps

download:
	docker compose --profile training run --rm --no-deps training python -m src.data.download

clean:
	docker compose --profile training run --rm --no-deps training python -m src.data.clean

features:
	docker compose --profile training run --rm --no-deps training python -m src.data.features

train:
	docker compose --profile training run --rm training python -m src.train

export:
	docker compose --profile training run --rm training python -m src.train --export
