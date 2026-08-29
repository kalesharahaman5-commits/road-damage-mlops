#!/usr/bin/env bash
set -euo pipefail
BASE="${BASE:-http://localhost:8000}"
echo "=== Smoke test: $BASE ==="
HEALTH=$(curl -sf "$BASE/health")
echo "[1/3] Health: $HEALTH"
echo "$HEALTH" | python3 -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if d['status']=='ok' else 1)"
python3 -c "from PIL import Image; Image.new('RGB',(224,224),(50,50,200)).save('/tmp/s.jpg')"
echo "[2/3] Sample image created"
PRED=$(curl -sf -X POST -F "file=@/tmp/s.jpg" "$BASE/predict")
echo "[3/3] Prediction: $PRED"
echo "$PRED" | python3 -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if 'class' in d else 1)"
echo "✅ All smoke tests passed"
