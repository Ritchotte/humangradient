# make demo    run everything here with the pretend model
# make test    all the tests
# make check   style and types

# Set DATABASE_URL yourself to use your own Postgres instead of Docker.
ifeq ($(origin DATABASE_URL), undefined)
DATABASE := docker compose up --detach --wait
endif
DATABASE_URL ?= postgresql://postgres:postgres@localhost:5433/human_gradient
TEST_DATABASE_URL ?= $(DATABASE_URL)_test
ADMIN_TOKEN ?= local
export DATABASE_URL TEST_DATABASE_URL ADMIN_TOKEN

PYTHON := uv run --no-sync python

.PHONY: demo test e2e check install database

demo: install database
	$(PYTHON) -m api.seed
	@echo "Open http://localhost:5173. The password for /#admin is $(ADMIN_TOKEN)"
	@trap 'trap - INT TERM EXIT; kill 0' INT TERM EXIT; \
	$(PYTHON) -m uvicorn api.main:app --port 8000 & \
	$(PYTHON) -m worker.run & \
	(cd web && npm run dev) & \
	wait

test: install database
	$(PYTHON) -m tests.make_database
	$(PYTHON) -m pytest -q
	cd web && npx playwright install chromium
	. .venv/bin/activate && cd web && npm run e2e

check: install
	uv run --no-sync ruff check .
	uv run --no-sync ruff format --check .
	uv run --no-sync mypy
	cd web && npm run lint && npm run build

install:
	uv sync --quiet --extra dev --extra deploy --extra plot
	cd web && npm install --silent --no-audit --no-fund

database:
	$(DATABASE)
