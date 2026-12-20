from contextlib import asynccontextmanager
import hashlib
import logging
import os
from pathlib import Path
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
import torch

from .model import encode, tokens
from .pipeline import load_artifact

logger = logging.getLogger('intent_service')


class PredictionRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=32)

    @field_validator('texts')
    @classmethod
    def validate_texts(cls, texts):
        if any(not text.strip() or len(text) > 4000 or not tokens(text) for text in texts):
            raise ValueError('Each text must contain words and be at most 4000 characters')
        return texts


class Prediction(BaseModel):
    label: str
    score: float


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model_version: str
    predictions: list[Prediction]


def create_app(model_path=None):
    @asynccontextmanager
    async def lifespan(app):
        path = Path(model_path or os.getenv('MODEL_PATH', 'artifacts/model.pt'))
        # Missing/corrupt artifacts deliberately prevent readiness at startup.
        app.state.model, app.state.bundle = load_artifact(path)
        app.state.version = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        yield
        del app.state.model

    app = FastAPI(title='Intent Classification API', version='1.0.0', lifespan=lifespan)

    @app.middleware('http')
    async def log_request(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        logger.info('method=%s path=%s status=%s duration_ms=%.2f', request.method,
                    request.url.path, response.status_code, (time.perf_counter() - start) * 1000)
        return response

    @app.get('/health/live')
    def live():
        return {'status': 'alive'}

    @app.get('/health/ready')
    def ready(request: Request):
        if not hasattr(request.app.state, 'model'):
            return JSONResponse(status_code=503, content={'status': 'not_ready'})
        return {'status': 'ready', 'model_version': request.app.state.version}

    @app.post('/predict', response_model=PredictionResponse)
    def predict(payload: PredictionRequest, request: Request):
        state = request.app.state
        with torch.inference_mode():
            probabilities = state.model(encode(payload.texts, state.bundle['vocab'])).softmax(-1)
            scores, indices = probabilities.max(-1)
        return {'model_version': state.version, 'predictions': [
            {'label': state.bundle['labels'][index], 'score': score}
            for index, score in zip(indices.tolist(), scores.tolist())]}

    return app


app = create_app()
