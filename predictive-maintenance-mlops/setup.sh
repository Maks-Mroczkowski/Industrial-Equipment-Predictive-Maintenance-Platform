#!/bin/bash

# Setup script for Predictive Maintenance MLOps Platform
# This script will set up the entire development environment

set -e  # Exit on error

echo "=================================================================="
echo "Industrial Equipment Predictive Maintenance Platform"
echo "Setup Script"
echo "=================================================================="

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print success messages
print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

# Function to print info messages
print_info() {
    echo -e "${YELLOW}→ $1${NC}"
}

# Check Python version
print_info "Checking Python version..."
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
REQUIRED_VERSION="3.9"

if [ "$(printf '%s\n' "$REQUIRED_VERSION" "$PYTHON_VERSION" | sort -V | head -n1)" != "$REQUIRED_VERSION" ]; then
    echo "Error: Python $REQUIRED_VERSION or higher is required. Found: $PYTHON_VERSION"
    exit 1
fi
print_success "Python version: $PYTHON_VERSION"

# Create virtual environment
print_info "Creating virtual environment..."
python3 -m venv venv
print_success "Virtual environment created"

# Activate virtual environment
print_info "Activating virtual environment..."
source venv/bin/activate
print_success "Virtual environment activated"

# Upgrade pip
print_info "Upgrading pip..."
pip install --upgrade pip --quiet
print_success "Pip upgraded"

# Install dependencies
print_info "Installing Python dependencies (this may take a few minutes)..."
pip install -r requirements.txt --quiet
print_success "Python dependencies installed"

# Create necessary directories
print_info "Creating directory structure..."
mkdir -p data/{raw,processed,feature_store}
mkdir -p models
mkdir -p monitoring/{evidently_reports,grafana_dashboards,prometheus_config}
mkdir -p mlflow
print_success "Directories created"

# Copy environment file
print_info "Setting up environment variables..."
if [ ! -f .env ]; then
    cp .env.example .env
    print_success "Environment file created (.env)"
    echo "  Please edit .env with your configuration"
else
    print_success "Environment file already exists"
fi

# Download and prepare data
print_info "Downloading and preparing dataset..."
python src/data/download_data.py
print_success "Dataset prepared"

# Run feature engineering
print_info "Running feature engineering pipeline..."
python src/features/engineering.py
print_success "Feature engineering complete"

# Check if Docker is installed
if command -v docker &> /dev/null; then
    print_success "Docker is installed"

    # Ask if user wants to start services
    read -p "Do you want to start Docker services (Redis, MLflow, Prometheus, Grafana)? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        print_info "Starting Docker services..."
        docker-compose up -d
        print_success "Docker services started"
        echo ""
        echo "  Services available at:"
        echo "    - MLflow UI:     http://localhost:5000"
        echo "    - Prometheus:    http://localhost:9090"
        echo "    - Grafana:       http://localhost:3000 (admin/admin)"
        echo "    - Redis:         localhost:6379"
    fi
else
    echo "  Docker not found. Please install Docker to use containerized services."
fi

# Training models
read -p "Do you want to train models now? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    print_info "Training XGBoost model..."
    python src/training/train.py --model xgboost
    print_success "XGBoost model trained"

    read -p "Train Transformer model? (this takes longer) (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        print_info "Training Transformer model..."
        python src/training/train.py --model transformer --max-epochs 10
        print_success "Transformer model trained"
    fi
fi

echo ""
echo "=================================================================="
echo "Setup Complete!"
echo "=================================================================="
echo ""
echo "Next steps:"
echo ""
echo "1. Activate virtual environment:"
echo "   source venv/bin/activate"
echo ""
echo "2. Start the API server:"
echo "   uvicorn src.serving.api:app --reload --port 8000"
echo ""
echo "3. View MLflow experiments:"
echo "   mlflow ui --port 5000"
echo ""
echo "4. Run drift detection:"
echo "   python src/monitoring/drift_detection.py"
echo ""
echo "5. Access services:"
echo "   - API docs:      http://localhost:8000/docs"
echo "   - MLflow:        http://localhost:5000"
echo "   - Prometheus:    http://localhost:9090"
echo "   - Grafana:       http://localhost:3000"
echo ""
echo "For more information, see README.md"
echo "=================================================================="
