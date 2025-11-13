# Makefile for Predictive Maintenance MLOps Platform

.PHONY: help setup install data features train-xgb train-transformer train-all serve monitor deploy clean

# Default target
help:
	@echo "=================================================================="
	@echo "Industrial Equipment Predictive Maintenance Platform"
	@echo "=================================================================="
	@echo ""
	@echo "Available targets:"
	@echo ""
	@echo "  setup              - Complete project setup (venv, install, data, features)"
	@echo "  install            - Install Python dependencies"
	@echo "  data               - Download and prepare dataset"
	@echo "  features           - Run feature engineering pipeline"
	@echo "  train-xgb          - Train XGBoost model"
	@echo "  train-transformer  - Train Transformer model"
	@echo "  train-all          - Train both models"
	@echo "  serve              - Start API server"
	@echo "  mlflow             - Start MLflow UI"
	@echo "  docker-up          - Start all Docker services"
	@echo "  docker-down        - Stop all Docker services"
	@echo "  monitor            - Run drift detection"
	@echo "  test               - Run tests"
	@echo "  lint               - Run code quality checks"
	@echo "  format             - Format code with black"
	@echo "  clean              - Clean generated files"
	@echo ""

# Setup
setup:
	@echo "Running complete setup..."
	./setup.sh

install:
	@echo "Installing dependencies..."
	pip install -r requirements.txt

# Data pipeline
data:
	@echo "Downloading and preparing dataset..."
	python src/data/download_data.py

features:
	@echo "Running feature engineering..."
	python src/features/engineering.py

# Model training
train-xgb:
	@echo "Training XGBoost model..."
	python src/training/train.py --model xgboost

train-transformer:
	@echo "Training Transformer model..."
	python src/training/train.py --model transformer --max-epochs 20

train-all:
	@echo "Training both models..."
	python src/training/train.py --model both

train-optuna:
	@echo "Training XGBoost with Optuna hyperparameter tuning..."
	python src/training/train.py --model xgboost --use-optuna --n-trials 50

# Serving
serve:
	@echo "Starting API server..."
	uvicorn src.serving.api:app --reload --port 8000

mlflow:
	@echo "Starting MLflow UI..."
	mlflow ui --port 5000

# Docker
docker-up:
	@echo "Starting Docker services..."
	docker-compose up -d
	@echo ""
	@echo "Services available at:"
	@echo "  - API:        http://localhost:8000"
	@echo "  - MLflow:     http://localhost:5000"
	@echo "  - Prometheus: http://localhost:9090"
	@echo "  - Grafana:    http://localhost:3000 (admin/admin)"

docker-down:
	@echo "Stopping Docker services..."
	docker-compose down

docker-logs:
	docker-compose logs -f

# Monitoring
monitor:
	@echo "Running drift detection..."
	python src/monitoring/drift_detection.py

# Testing
test:
	@echo "Running tests..."
	pytest tests/ -v --cov=src --cov-report=term-missing

# Code quality
lint:
	@echo "Running linting..."
	flake8 src/ --max-line-length=100 --extend-ignore=E203,W503
	mypy src/ --ignore-missing-imports || true

format:
	@echo "Formatting code..."
	black src/ --line-length=100

# Kubernetes
k8s-deploy:
	@echo "Deploying to Kubernetes..."
	kubectl apply -f k8s/namespace.yaml
	kubectl apply -f k8s/deployments/

k8s-status:
	@echo "Checking Kubernetes deployment status..."
	kubectl get all -n predictive-maintenance

k8s-logs:
	kubectl logs -f deployment/xgboost-model -n predictive-maintenance

# Cleanup
clean:
	@echo "Cleaning up..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name ".coverage" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	@echo "Cleanup complete!"

# Development
dev: docker-up serve

# Production build
build:
	@echo "Building Docker image..."
	docker build -t predictive-maintenance:latest .

# Full pipeline
pipeline: data features train-all monitor
	@echo "Full pipeline complete!"
