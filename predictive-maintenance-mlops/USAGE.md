# Usage Guide - Industrial Equipment Predictive Maintenance Platform

This guide will walk you through using the platform from setup to deployment.

## Table of Contents

1. [Quick Start](#quick-start)
2. [Data Pipeline](#data-pipeline)
3. [Model Training](#model-training)
4. [Model Serving](#model-serving)
5. [Monitoring & Drift Detection](#monitoring--drift-detection)
6. [Deployment](#deployment)
7. [API Usage](#api-usage)

---

## Quick Start

### 1. Initial Setup

```bash
# Clone the repository
cd predictive-maintenance-mlops

# Run setup script
./setup.sh
```

The setup script will:
- Create virtual environment
- Install dependencies
- Download and prepare dataset
- Run feature engineering
- Optionally start Docker services
- Optionally train initial models

### 2. Manual Setup (Alternative)

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Prepare data
python src/data/download_data.py
python src/features/engineering.py
```

---

## Data Pipeline

### Download Dataset

```bash
python src/data/download_data.py
```

This generates synthetic turbofan engine sensor data similar to NASA C-MAPSS dataset with:
- 100 training engines
- 100 test engines
- 21 sensor measurements per cycle
- Run-to-failure scenarios

### Feature Engineering

```bash
python src/features/engineering.py
```

Generates 60+ features including:
- **Rolling statistics**: mean, std, min, max (windows: 10, 50, 100)
- **Trend features**: linear regression slopes
- **Lag features**: t-1, t-5, t-10
- **Rate of change**: velocity and acceleration
- **Frequency features**: FFT analysis
- **Interaction features**: sensor relationships

Output:
- `data/processed/train_processed.parquet`
- `data/processed/test_processed.parquet`

---

## Model Training

### Start MLflow Tracking Server

```bash
mlflow ui --port 5000
```

Access at: http://localhost:5000

### Train XGBoost Model

```bash
# Basic training
python src/training/train.py --model xgboost

# With hyperparameter tuning
python src/training/train.py --model xgboost --use-optuna --n-trials 50
```

### Train Transformer Model

```bash
python src/training/train.py --model transformer --max-epochs 30
```

### Train Both Models (Comparison)

```bash
python src/training/train.py --model both
```

This will:
1. Train both XGBoost and Transformer
2. Log experiments to MLflow
3. Compare performance metrics
4. Save models to `models/` directory

### View Results in MLflow

1. Navigate to http://localhost:5000
2. Select "predictive-maintenance" experiment
3. Compare runs by metrics (precision, recall, F1, ROC-AUC)
4. View feature importance plots
5. Download trained models

---

## Model Serving

### Start API Server Locally

```bash
# Start Redis (required for caching)
docker-compose up -d redis

# Start API
uvicorn src.serving.api:app --reload --port 8000
```

Access API documentation at: http://localhost:8000/docs

### Start All Services with Docker Compose

```bash
docker-compose up -d
```

This starts:
- **Redis** (port 6379): Prediction caching
- **MLflow** (port 5000): Experiment tracking
- **API** (port 8000): Prediction service
- **Prometheus** (port 9090): Metrics collection
- **Grafana** (port 3000): Dashboards

### API Endpoints

**Health Check**
```bash
curl http://localhost:8000/health
```

**Single Prediction**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "data": [{
      "engine_id": 1,
      "cycle": 100,
      "operational_setting_1": 0.0001,
      "operational_setting_2": 0.0003,
      "operational_setting_3": 100.2,
      "sensor_1": 520.5,
      "sensor_2": 642.1,
      ...
    }]
  }'
```

**Batch Prediction**
```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{ "data": [...] }'
```

**Configure A/B Testing**
```bash
curl -X POST http://localhost:8000/config/ab-test?champion_percentage=0.8
```

**View Prometheus Metrics**
```bash
curl http://localhost:8000/metrics
```

---

## Monitoring & Drift Detection

### Run Drift Detection

```bash
python src/monitoring/drift_detection.py
```

This will:
1. Compare reference data (training) vs. current data (test)
2. Detect data drift in sensor readings
3. Detect target drift (failure rate changes)
4. Check data quality issues
5. Generate HTML reports in `monitoring/evidently_reports/`
6. Output recommendation for retraining

### View Drift Reports

```bash
open monitoring/evidently_reports/data_drift_*.html
```

### Automated Monitoring

The drift detection runs automatically via GitHub Actions:
- **Schedule**: Weekly on Sundays at 2 AM UTC
- **Trigger**: Manual via workflow dispatch
- **Actions**:
  - Detects drift
  - Triggers retraining if threshold exceeded
  - Validates new models
  - Shadow testing
  - Production deployment

### Prometheus Metrics

Access Prometheus at: http://localhost:9090

Key metrics:
- `predictions_total{model_type, result}`: Total predictions
- `prediction_latency_seconds`: Prediction latency histogram
- `cache_hits_total`: Cache hit rate
- `model_health{model_type}`: Model health status

### Grafana Dashboards

Access Grafana at: http://localhost:3000 (admin/admin)

Dashboards include:
- Prediction throughput and latency
- Model performance metrics
- Cache performance
- System resource utilization

---

## Deployment

### Local Deployment (Docker Compose)

```bash
docker-compose up -d
```

### Kubernetes Deployment

#### 1. Create Namespace

```bash
kubectl apply -f k8s/namespace.yaml
```

#### 2. Deploy Redis

```bash
kubectl apply -f k8s/deployments/redis-deployment.yaml
```

#### 3. Deploy Model Services

```bash
kubectl apply -f k8s/deployments/xgboost-deployment.yaml
```

#### 4. Verify Deployment

```bash
# Check pods
kubectl get pods -n predictive-maintenance

# Check services
kubectl get svc -n predictive-maintenance

# View logs
kubectl logs -f deployment/xgboost-model -n predictive-maintenance
```

#### 5. Port Forward (for local testing)

```bash
kubectl port-forward service/xgboost-service 8000:8000 -n predictive-maintenance
```

#### 6. Scale Deployment

```bash
# Manual scaling
kubectl scale deployment/xgboost-model --replicas=5 -n predictive-maintenance

# Auto-scaling is configured via HPA (see xgboost-deployment.yaml)
```

### Production Deployment (GitHub Actions)

#### Staging Deployment
Push to `develop` branch triggers:
1. Code quality checks
2. Unit tests
3. Docker image build
4. Deploy to staging environment
5. Smoke tests

#### Production Deployment
Push to `main` branch triggers:
1. All staging steps
2. Blue-green deployment
3. Health checks
4. Slack notification

---

## API Usage

### Python Client Example

```python
import requests
import pandas as pd

# Load test data
test_df = pd.read_parquet('data/processed/test_processed.parquet')
sample = test_df.iloc[0]

# Prepare request
data = {
    "data": [{
        "engine_id": int(sample['engine_id']),
        "cycle": int(sample['cycle']),
        "operational_setting_1": float(sample['operational_setting_1']),
        "operational_setting_2": float(sample['operational_setting_2']),
        "operational_setting_3": float(sample['operational_setting_3']),
        **{f"sensor_{i}": float(sample[f'sensor_{i}']) for i in range(1, 22)}
    }],
    "use_cache": True
}

# Make prediction
response = requests.post('http://localhost:8000/predict', json=data)
result = response.json()

print(f"Failure Probability: {result['predictions'][0]['failure_probability']:.2%}")
print(f"Recommendation: {result['predictions'][0]['recommendation']}")
print(f"Model Used: {result['model_used']}")
print(f"Latency: {result['latency_ms']:.2f}ms")
```

### Performance Testing

```bash
# Install hey (HTTP load generator)
brew install hey  # macOS
# or download from https://github.com/rakyll/hey

# Run load test
hey -n 1000 -c 10 -m POST \
  -H "Content-Type: application/json" \
  -D request_body.json \
  http://localhost:8000/predict
```

---

## Troubleshooting

### Models Not Loading

```bash
# Check if models exist
ls -la models/

# Retrain models
python src/training/train.py --model both
```

### Redis Connection Error

```bash
# Check if Redis is running
docker ps | grep redis

# Start Redis
docker-compose up -d redis

# Test connection
redis-cli ping
```

### High Latency

1. Enable caching in prediction requests
2. Increase API workers: `--workers 4`
3. Scale Kubernetes deployment
4. Check Prometheus metrics for bottlenecks

### Data Drift False Positives

Adjust drift threshold in drift detection:
```python
detector = DriftDetector(drift_threshold=0.20)  # Increase from 0.15
```

---

## Best Practices

### Model Development

1. Always track experiments in MLflow
2. Version datasets with DVC
3. Use feature importance for model interpretability
4. Validate on hold-out test set before deployment

### Production Deployment

1. Start with champion model (XGBoost) at 80% traffic
2. Gradually increase challenger traffic based on performance
3. Monitor latency and error rates closely
4. Set up alerts for drift detection

### Monitoring

1. Review drift reports weekly
2. Monitor cache hit rates (target: >60%)
3. Track p95 latency (target: <100ms)
4. Set up Slack alerts for critical issues

---

## Additional Resources

- **MLflow Documentation**: https://mlflow.org/docs/latest/
- **Evidently AI**: https://docs.evidentlyai.com/
- **FastAPI**: https://fastapi.tiangolo.com/
- **Kubernetes**: https://kubernetes.io/docs/

---

## Support

For issues or questions:
1. Check GitHub Issues
2. Review logs: `docker-compose logs -f api`
3. Check health endpoint: `/health`
4. Review monitoring dashboards

---

Built with Python, PyTorch, XGBoost, MLflow, Feast, Evidently, Kubernetes, FastAPI, and TorchServe.
