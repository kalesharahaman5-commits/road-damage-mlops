# Road Damage Detection — MLOps Pipeline (AIMLCZG523 Assignment 2)
# CREATED BY KALESHA MR (2024ac05948) ********--- 
Binary image classification: **crack vs pothole** detection for smart city / road inspection platforms.

End-to-end MLOps: DVC versioning → PyTorch training + MLflow tracking → FastAPI service →
Docker containerisation → GitHub Actions + Jenkins CI/CD → Kubernetes / Docker Compose deployment →
Prometheus monitoring.

---

## Dataset

**Road Damage Dataset (Maeda et al. 2018)  **
- Kaggle: https://www.kaggle.com/datasets/felipemateus/road-damage-dataset
- Classes: `crack` (surface cracks) and `pothole` (road potholes)
- Pre-processed to 224×224 RGB, split 80/10/10 (train/val/test)
- Data augmentation: random crop, horizontal flip, colour jitter, rotation

No Kaggle account? Use the synthetic generator:
```bash
python scripts/generate_synthetic_data.py --output_dir data/raw --per_class 100
```

---

## Quick start (Windows PowerShell)

```powershell
# 1. Create venv with Python 3.11
py -3.11 -m venv venv
.\venv\Scripts\activate

# 2. Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-dev.txt

# 3. Generate synthetic data
python scripts\generate_synthetic_data.py --output_dir data\raw --per_class 50

# 4. Train model
python -m src.model.train --data_dir data\raw --epochs 3

# 5. Run tests
pytest tests\ -v

# 6. Start API
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Open http://localhost:8000/docs — FastAPI UI showing /health and /predict endpoints.

---

## Docker

```powershell
docker build -t road-damage-classifier .
docker run -d -p 8000:8000 -v ${PWD}\artifacts:/app/artifacts road-damage-classifier
curl http://localhost:8000/health
```

Or with docker compose:
```powershell
docker compose up -d
```

---

## CI/CD

### GitHub Actions
Push to `main` → tests → Docker build → push to GHCR → deploy → smoke test.
See `.github/workflows/ci-cd.yml`

### Jenkins
See `JENKINS_SETUP.md` for complete guide.
Pipeline: Checkout → Test → Docker Build → Push → Deploy → Smoke Test

---

## Project structure

```
road_damage_detection/
├── src/
│   ├── data/        preprocess.py, dataset.py (crack/pothole classes)
│   ├── model/       architecture.py, train.py (MLflow), inference.py
│   ├── api/         main.py (FastAPI: /health /predict /metrics)
│   └── monitoring/  middleware.py (Prometheus + JSON logging)
├── tests/           14 unit tests (preprocessing + inference + API)
├── k8s/             deployment.yaml, service.yaml
├── .github/         ci-cd.yml (GitHub Actions)
├── Jenkinsfile      Jenkins declarative pipeline (5 stages)
├── Dockerfile       Multi-stage CPU build
├── docker-compose.yml
├── dvc.yaml         DVC data + artifact versioning
└── smoke_test.sh    Post-deploy health + prediction test
```

---

## Marks map (50 total)

| Milestone | Marks | Covered by |
|---|---|---|
| M1 — Model dev + experiment tracking | 10 | MLflow in `train.py` + `dvc.yaml` |
| M2 — Packaging + containerisation | 10 | FastAPI `main.py` + `Dockerfile` |
| M3 — CI pipeline | 10 | GitHub Actions + `Jenkinsfile` + `tests/` |
| M4 — CD + deployment | 10 | `docker-compose.yml` + `k8s/` + `smoke_test.sh` |
| M5 — Monitoring + submission | 10 | Prometheus `/metrics` + structured logging |
