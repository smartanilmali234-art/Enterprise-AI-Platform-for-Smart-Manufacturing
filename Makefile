# Smart Manufacturing Real-Time Platform — Makefile
# Convenience targets for training, running, testing and cleaning.

.PHONY: help install train api dashboard up down test lint clean

PYTHON ?= python3
API_PORT ?= 8000
DASH_PORT ?= 8501

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Install Python dependencies
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

train: ## Train the predictive-maintenance model
	$(PYTHON) 01-Predictive-Maintenance/train_model.py

api: ## Run the real-time FastAPI inference service
	$(PYTHON) -m uvicorn api.app:app --host 0.0.0.0 --port $(API_PORT)

dashboard: ## Run the Streamlit control tower (requires `make api` in another shell)
	$(PYTHON) -m streamlit run app.py --server.port=$(DASH_PORT) --server.address=0.0.0.0

up: ## Build + run the full stack with docker compose
	docker compose up --build

down: ## Stop the docker compose stack
	docker compose down

test: ## Run the test suite
	$(PYTHON) -m pytest tests/ -v

lint: ## Quick syntax check of all Python files
	@find . -name "*.py" -not -path "./.git/*" | xargs -r $(PYTHON) -m py_compile

clean: ## Remove build artifacts
	rm -rf __pycache__ .pytest_cache */__pycache__ models/*.joblib
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
