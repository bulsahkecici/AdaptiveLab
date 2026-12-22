.PHONY: setup dev test lint simulate benchmark ope drift objective rollout public-data reproduce traffic train demo build docker-up docker-scale docker-down

PYTHON := .venv/bin/python
PIP := .venv/bin/pip

setup:
	python3.12 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev,neural,causal,postgres,redis,data]"
	cd frontend && npm install

dev:
	$(PYTHON) -m uvicorn app.main:app --app-dir backend --reload --host 127.0.0.1 --port 8020

test:
	$(PYTHON) -m pytest --cov=adaptivelab --cov=app --cov-report=term-missing
	cd frontend && npm test

lint:
	.venv/bin/ruff check src backend tests scripts
	.venv/bin/mypy src/adaptivelab backend/app

simulate:
	$(PYTHON) -c "from adaptivelab.environments.bandits import BernoulliBandit; from adaptivelab.policies.registry import make_policy; from adaptivelab.simulation.runner import run_simulation; env=BernoulliBandit([0.2,0.5,0.4], seed=1); print(run_simulation(env, make_policy('ucb1', 3, seed=1), horizon=200).summary())"

benchmark:
	$(PYTHON) scripts/reproduce.py benchmark

ope:
	$(PYTHON) scripts/reproduce.py ope

drift:
	$(PYTHON) scripts/reproduce.py drift

objective:
	$(PYTHON) scripts/reproduce.py objective

rollout:
	$(PYTHON) scripts/reproduce.py rollout

public-data:
	$(PYTHON) scripts/reproduce.py open-bandit yahoo uplift headlines real-customers

reproduce:
	$(PYTHON) scripts/reproduce.py all

traffic:
	$(PYTHON) scripts/simulate_traffic.py

train:
	$(PYTHON) -c "from adaptivelab.environments.bandits import ContextualBandit; from adaptivelab.policies.registry import make_policy; from adaptivelab.simulation.runner import run_simulation; env=ContextualBandit(seed=2); print(run_simulation(env, make_policy('linucb', env.n_arms, seed=2, context_dim=env.context_dim), horizon=300).summary())"

demo:
	$(PYTHON) scripts/demo.py

build:
	cd frontend && npm run build

docker-up:
	docker compose up --build

# Four API processes that share their state through Redis.
docker-scale:
	docker compose -f docker-compose.yml -f docker-compose.scale.yml up --build

docker-down:
	docker compose -f docker-compose.yml -f docker-compose.scale.yml down
