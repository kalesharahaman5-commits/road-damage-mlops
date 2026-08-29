"""Unit tests — inference + API endpoints for road damage classifier (M3 requirement)."""
import base64
import pytest
from PIL import Image
from src.model.inference import Predictor
from src.data.dataset import CLASSES


# ── Inference tests ────────────────────────────────────────────────────────────
def test_predictor_loads(tiny_model_checkpoint):
    p = Predictor(tiny_model_checkpoint, device="cpu")
    assert p.model is not None and p.arch == "mobilenet"

def test_predict_returns_road_damage_class(tiny_model_checkpoint, dummy_image):
    p = Predictor(tiny_model_checkpoint, device="cpu")
    r = p.predict(dummy_image)
    assert r["class"] in CLASSES           # must be "crack" or "pothole"
    assert 0 <= r["confidence"] <= 1
    assert abs(sum(r["probabilities"].values()) - 1.0) < 1e-3

def test_predict_deterministic(tiny_model_checkpoint, dummy_image):
    p = Predictor(tiny_model_checkpoint, device="cpu")
    assert p.predict(dummy_image)["class_index"] == p.predict(dummy_image)["class_index"]

def test_predict_various_image_sizes(tiny_model_checkpoint):
    """Road cameras produce images of different resolutions."""
    p = Predictor(tiny_model_checkpoint, device="cpu")
    for size in [(50, 50), (640, 480), (1280, 720)]:
        r = p.predict(Image.new("RGB", size, (128, 128, 128)))
        assert r["class"] in CLASSES


# ── API tests ──────────────────────────────────────────────────────────────────
@pytest.fixture
def api_client(tiny_model_checkpoint, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tiny_model_checkpoint))
    from src.api import main as m
    m._predictor = None
    from src.monitoring.middleware import METRICS; METRICS.__init__()
    from fastapi.testclient import TestClient
    return TestClient(m.app)

def test_health_endpoint(api_client):
    r = api_client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_predict_crack_or_pothole(api_client, dummy_image_bytes):
    r = api_client.post("/predict", files={"file": ("road.jpg", dummy_image_bytes, "image/jpeg")})
    assert r.status_code == 200
    assert r.json()["class"] in ("crack", "pothole")

def test_predict_base64(api_client, dummy_image_bytes):
    b64 = base64.b64encode(dummy_image_bytes).decode()
    r = api_client.post("/predict-b64", json={"image_b64": b64})
    assert r.status_code == 200
    assert r.json()["class"] in ("crack", "pothole")

def test_invalid_file_returns_400(api_client):
    r = api_client.post("/predict", files={"file": ("bad.jpg", b"notanimage", "image/jpeg")})
    assert r.status_code == 400

def test_metrics_endpoint(api_client, dummy_image_bytes):
    api_client.post("/predict", files={"file": ("road.jpg", dummy_image_bytes, "image/jpeg")})
    r = api_client.get("/metrics")
    assert r.status_code == 200 and "roaddmg_requests_total" in r.text
