.PHONY: up down migrate seed verify clean

up:
	docker compose up -d
	@echo "Waiting for postgres to be healthy..."
	@until docker compose ps db --format '{{.Health}}' | grep -q healthy; do sleep 1; done
	@echo "Postgres ready."

down:
	docker compose down

migrate:
	alembic upgrade head

seed: migrate
	python seed.py

# Offline verification — no Postgres needed
verify:
	python verify_ranking.py
	python verify_diversity.py
	python verify_new_pop.py
	python verify_hybrid_lexical.py
	python verify_bug_fts.py

clean:
	docker compose down -v
	find . -type d -name __pycache__ -exec rm -rf {} +
