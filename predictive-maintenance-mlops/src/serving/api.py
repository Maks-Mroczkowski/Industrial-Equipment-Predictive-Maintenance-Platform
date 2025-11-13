"""
FastAPI serving layer for predictive maintenance models
Includes A/B testing, caching, and monitoring
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
from datetime import datetime
import redis
import json
from pathlib import Path
import time
from prometheus_client import Counter, Histogram, Gauge, generate_latest
from fastapi.responses import Response
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Prometheus metrics
PREDICTION_COUNTER = Counter(
    'predictions_total',
    'Total number of predictions',
    ['model_type', 'result']
)
PREDICTION_LATENCY = Histogram(
    'prediction_latency_seconds',
    'Prediction latency in seconds',
    ['model_type']
)
CACHE_HIT_COUNTER = Counter(
    'cache_hits_total',
    'Total number of cache hits'
)
CACHE_MISS_COUNTER = Counter(
    'cache_misses_total',
    'Total number of cache misses'
)
MODEL_HEALTH = Gauge(
    'model_health',
    'Model health status (1=healthy, 0=unhealthy)',
    ['model_type']
)

# Initialize FastAPI app
app = FastAPI(
    title="Predictive Maintenance API",
    description="Production-grade API for equipment failure prediction",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
MODELS = {}
REDIS_CLIENT = None
AB_TEST_SPLIT = 0.8  # 80% to champion, 20% to challenger


# Pydantic models
class SensorData(BaseModel):
    """Single sensor reading"""
    engine_id: int = Field(..., description="Engine unit ID")
    cycle: int = Field(..., description="Current cycle number")
    operational_setting_1: float
    operational_setting_2: float
    operational_setting_3: float
    sensor_1: float
    sensor_2: float
    sensor_3: float
    sensor_4: float
    sensor_5: float
    sensor_6: float
    sensor_7: float
    sensor_8: float
    sensor_9: float
    sensor_10: float
    sensor_11: float
    sensor_12: float
    sensor_13: float
    sensor_14: float
    sensor_15: float
    sensor_16: float
    sensor_17: float
    sensor_18: float
    sensor_19: float
    sensor_20: float
    sensor_21: float


class PredictionRequest(BaseModel):
    """Prediction request"""
    data: List[SensorData] = Field(..., description="List of sensor readings")
    use_cache: bool = Field(True, description="Whether to use Redis cache")
    force_model: Optional[str] = Field(None, description="Force specific model (xgboost/transformer)")


class PredictionResponse(BaseModel):
    """Prediction response"""
    predictions: List[Dict[str, Any]]
    model_used: str
    latency_ms: float
    from_cache: bool
    timestamp: str


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    models_loaded: Dict[str, bool]
    redis_connected: bool
    timestamp: str


# Initialize Redis
def init_redis(host: str = "localhost", port: int = 6379, db: int = 0):
    """Initialize Redis client"""
    global REDIS_CLIENT
    try:
        REDIS_CLIENT = redis.Redis(
            host=host,
            port=port,
            db=db,
            decode_responses=True,
            socket_timeout=5
        )
        REDIS_CLIENT.ping()
        logger.info(f"✓ Redis connected: {host}:{port}")
        return True
    except Exception as e:
        logger.warning(f"⚠️  Redis connection failed: {e}")
        REDIS_CLIENT = None
        return False


# Load models
def load_models():
    """Load XGBoost and Transformer models"""
    global MODELS

    try:
        # Import model classes
        import sys
        sys.path.append(str(Path(__file__).parent.parent))
        from models.xgboost_model import XGBoostPredictor

        # Load XGBoost model
        model_dir = Path(__file__).parent.parent.parent / "models"
        xgb_path = model_dir / "xgboost_champion"

        if xgb_path.with_suffix('.json').exists():
            xgb_model = XGBoostPredictor()
            xgb_model.load_model(xgb_path)
            MODELS['xgboost'] = xgb_model
            MODEL_HEALTH.labels(model_type='xgboost').set(1)
            logger.info("✓ XGBoost model loaded")
        else:
            logger.warning("⚠️  XGBoost model not found")
            MODEL_HEALTH.labels(model_type='xgboost').set(0)

        # Note: Transformer model loading would be similar
        # For now, we'll focus on XGBoost as the champion model
        logger.info(f"✓ Models loaded: {list(MODELS.keys())}")

    except Exception as e:
        logger.error(f"❌ Error loading models: {e}")
        raise


# A/B testing router
def select_model(force_model: Optional[str] = None) -> str:
    """
    Select model based on A/B testing split
    """
    if force_model and force_model in MODELS:
        return force_model

    # Random selection based on split
    if np.random.random() < AB_TEST_SPLIT:
        return 'xgboost'  # Champion
    else:
        return 'transformer' if 'transformer' in MODELS else 'xgboost'


# Cache key generation
def generate_cache_key(sensor_data: SensorData) -> str:
    """Generate cache key from sensor data"""
    # Use engine_id, cycle, and hash of sensor values
    sensor_values = [
        sensor_data.sensor_1, sensor_data.sensor_2, sensor_data.sensor_3,
        sensor_data.sensor_4, sensor_data.sensor_5
    ]
    sensor_hash = hash(tuple(sensor_values))
    return f"pred:{sensor_data.engine_id}:{sensor_data.cycle}:{sensor_hash}"


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize models and Redis on startup"""
    logger.info("="*70)
    logger.info("Starting Predictive Maintenance API")
    logger.info("="*70)

    # Load models
    load_models()

    # Initialize Redis
    init_redis()

    logger.info("✓ API ready to serve predictions")
    logger.info("="*70)


# Health check endpoint
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    redis_connected = REDIS_CLIENT is not None and REDIS_CLIENT.ping()

    return HealthResponse(
        status="healthy" if MODELS else "degraded",
        models_loaded={name: True for name in MODELS.keys()},
        redis_connected=redis_connected,
        timestamp=datetime.now().isoformat()
    )


# Prediction endpoint
@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Predict equipment failure probability
    """
    start_time = time.time()

    if not MODELS:
        raise HTTPException(status_code=503, detail="Models not loaded")

    # Select model (A/B testing)
    model_name = select_model(request.force_model)
    model = MODELS.get(model_name)

    if model is None:
        raise HTTPException(status_code=404, detail=f"Model {model_name} not found")

    predictions = []
    from_cache = False

    # Convert request data to DataFrame
    data_dict = [item.dict() for item in request.data]
    df = pd.DataFrame(data_dict)

    # Check cache (if enabled and Redis available)
    cache_key = None
    if request.use_cache and REDIS_CLIENT and len(request.data) == 1:
        cache_key = generate_cache_key(request.data[0])
        try:
            cached_result = REDIS_CLIENT.get(cache_key)
            if cached_result:
                CACHE_HIT_COUNTER.inc()
                from_cache = True
                predictions = [json.loads(cached_result)]
                logger.info(f"Cache hit for {cache_key}")
        except Exception as e:
            logger.warning(f"Cache read error: {e}")

    # Make prediction if not cached
    if not from_cache:
        if REDIS_CLIENT:
            CACHE_MISS_COUNTER.inc()

        try:
            # Predict using selected model
            # Note: In production, you'd need to ensure the data has all required features
            # For simplicity, we'll use the raw sensor data
            X, _ = model.prepare_data(df)

            # Get prediction probabilities
            probabilities = model.predict(X)
            binary_predictions = model.predict_binary(X, threshold=0.5)

            # Format predictions
            for i, (prob, pred) in enumerate(zip(probabilities, binary_predictions)):
                pred_result = {
                    "engine_id": request.data[i].engine_id,
                    "cycle": request.data[i].cycle,
                    "failure_probability": float(prob),
                    "failure_predicted": bool(pred),
                    "recommendation": "Schedule maintenance" if pred else "Normal operation",
                    "confidence": float(abs(prob - 0.5) * 2)  # Distance from decision boundary
                }
                predictions.append(pred_result)

            # Cache result (if single prediction)
            if cache_key and REDIS_CLIENT and len(predictions) == 1:
                try:
                    REDIS_CLIENT.setex(
                        cache_key,
                        300,  # 5 minutes TTL
                        json.dumps(predictions[0])
                    )
                except Exception as e:
                    logger.warning(f"Cache write error: {e}")

            # Update Prometheus metrics
            for pred in predictions:
                result = "failure" if pred["failure_predicted"] else "normal"
                PREDICTION_COUNTER.labels(model_type=model_name, result=result).inc()

        except Exception as e:
            logger.error(f"Prediction error: {e}")
            raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    # Calculate latency
    latency_ms = (time.time() - start_time) * 1000
    PREDICTION_LATENCY.labels(model_type=model_name).observe(latency_ms / 1000)

    return PredictionResponse(
        predictions=predictions,
        model_used=model_name,
        latency_ms=latency_ms,
        from_cache=from_cache,
        timestamp=datetime.now().isoformat()
    )


# Batch prediction endpoint
@app.post("/predict/batch")
async def predict_batch(request: PredictionRequest):
    """
    Batch prediction for multiple sensor readings
    More efficient for large-scale predictions
    """
    # Disable cache for batch predictions
    request.use_cache = False
    return await predict(request)


# Metrics endpoint for Prometheus
@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint"""
    return Response(content=generate_latest(), media_type="text/plain")


# Model info endpoint
@app.get("/models")
async def list_models():
    """List available models"""
    return {
        "models": list(MODELS.keys()),
        "champion": "xgboost",
        "challenger": "transformer" if "transformer" in MODELS else None,
        "ab_test_split": AB_TEST_SPLIT
    }


# A/B test configuration endpoint
@app.post("/config/ab-test")
async def configure_ab_test(champion_percentage: float):
    """
    Configure A/B test split
    """
    global AB_TEST_SPLIT

    if not 0 <= champion_percentage <= 1:
        raise HTTPException(status_code=400, detail="Percentage must be between 0 and 1")

    AB_TEST_SPLIT = champion_percentage

    return {
        "message": "A/B test configuration updated",
        "champion_percentage": AB_TEST_SPLIT,
        "challenger_percentage": 1 - AB_TEST_SPLIT
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
