"""Structured logging + in-memory Prometheus-style metrics."""
import json, logging, time
from collections import deque
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

logger = logging.getLogger("road_damage_mlops")
logger.setLevel(logging.INFO)
if not logger.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter('{"time":"%(asctime)s","level":"%(levelname)s","msg":%(message)s}'))
    logger.addHandler(h)


class Metrics:
    def __init__(self, window=1000):
        self.request_count = self.prediction_count = self.error_count = 0
        self.latencies = deque(maxlen=window)
        self.per_class = {"crack": 0, "pothole": 0}

    def record(self, lat_ms, is_pred, is_err, cls=None):
        self.request_count += 1
        self.latencies.append(lat_ms)
        if is_pred:
            self.prediction_count += 1
            if cls in self.per_class: self.per_class[cls] += 1
        if is_err: self.error_count += 1

    def snapshot(self):
        lats = sorted(self.latencies)
        avg  = sum(lats)/len(lats) if lats else 0
        p95  = lats[int(0.95*len(lats))] if len(lats)>1 else (lats[0] if lats else 0)
        return {"request_count": self.request_count, "prediction_count": self.prediction_count,
                "error_count": self.error_count, "avg_latency_ms": round(avg,2),
                "p95_latency_ms": round(p95,2), "per_class": dict(self.per_class)}

    def prometheus(self):
        s = self.snapshot()
        return (f"# HELP roaddmg_requests_total Total requests\n"
                f"roaddmg_requests_total {s['request_count']}\n"
                f"roaddmg_predictions_total {s['prediction_count']}\n"
                f"roaddmg_errors_total {s['error_count']}\n"
                f"roaddmg_latency_avg_ms {s['avg_latency_ms']}\n"
                f"roaddmg_latency_p95_ms {s['p95_latency_ms']}\n")


METRICS = Metrics()


class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        t0 = time.time()
        try:
            response = await call_next(request)
            status = response.status_code
        except Exception as exc:
            lat = (time.time()-t0)*1000
            METRICS.record(lat, False, True)
            logger.info(json.dumps({"path": request.url.path, "status": 500, "err": str(exc)}))
            raise
        lat = (time.time()-t0)*1000
        is_pred = request.url.path.endswith("/predict")
        cls = getattr(request.state, "predicted_class", None)
        METRICS.record(lat, is_pred, status>=400, cls)
        logger.info(json.dumps({"method": request.method, "path": request.url.path,
                                "status": status, "latency_ms": round(lat,2), "class": cls}))
        response.headers["X-Response-Time-Ms"] = f"{lat:.2f}"
        return response
