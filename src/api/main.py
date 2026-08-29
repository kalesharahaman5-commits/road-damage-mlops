"""FastAPI inference service: GET /health, POST /predict, GET /metrics"""
import base64, io, os, time
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from PIL import Image, UnidentifiedImageError
from src import __version__
from src.model.inference import Predictor
from src.monitoring.middleware import METRICS, LoggingMiddleware, logger

MODEL_PATH = os.environ.get("MODEL_PATH", "artifacts/model.pt")
app = FastAPI(title="Road Damage Classifier", version=__version__)
app.add_middleware(LoggingMiddleware)

_predictor: Predictor = None

def get_predictor():
    global _predictor
    if _predictor is None:
        mp = Path(MODEL_PATH)
        if not mp.exists():
            raise HTTPException(503, f"Model not found at {mp}. Train first.")
        _predictor = Predictor(mp)
    return _predictor

@app.on_event("startup")
def startup():
    logger.info(f'"starting, MODEL_PATH={MODEL_PATH}"')
    try: get_predictor(); logger.info('"model loaded"')
    except HTTPException as e: logger.info(f'"model not preloaded: {e.detail}"')

@app.get("/")
def root(): return {"service": "road-damage-classifier", "version": __version__, "docs": "/docs"}

@app.get("/health")
def health():
    loaded = _predictor is not None
    return {"status": "ok", "model_loaded": loaded,
            "model_arch": _predictor.arch if loaded else "unknown", "version": __version__}

@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    p = get_predictor()
    try:
        img = Image.open(io.BytesIO(await file.read()))
    except UnidentifiedImageError:
        raise HTTPException(400, "Cannot decode image.")
    t0 = time.time()
    result = p.predict(img)
    lat = (time.time()-t0)*1000
    request.state.predicted_class = result["class"]
    return {**result, "latency_ms": round(lat, 2)}

class B64Request(BaseModel):
    image_b64: str

@app.post("/predict-b64")
async def predict_b64(request: Request, payload: B64Request):
    p = get_predictor()
    try:
        img = Image.open(io.BytesIO(base64.b64decode(payload.image_b64)))
    except Exception as e:
        raise HTTPException(400, f"Base64 decode failed: {e}")
    t0 = time.time()
    result = p.predict(img)
    lat = (time.time()-t0)*1000
    request.state.predicted_class = result["class"]
    return {**result, "latency_ms": round(lat, 2)}

@app.get("/metrics", response_class=PlainTextResponse)
def metrics_prometheus(): return METRICS.prometheus()

@app.get("/metrics/json")
def metrics_json(): return METRICS.snapshot()
