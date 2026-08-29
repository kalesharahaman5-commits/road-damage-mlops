"""Model loading and single-image prediction."""
from pathlib import Path
from typing import Union, Dict
import torch
from PIL import Image
from src.data.preprocess import preprocess_image
from src.data.dataset import IDX_TO_CLASS
from src.model.architecture import build_model


class Predictor:
    def __init__(self, model_path: Union[str, Path], device: str = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(str(model_path), map_location=self.device, weights_only=False)
        arch = ckpt.get("arch", "mobilenet") if isinstance(ckpt, dict) else "mobilenet"
        self.model = build_model(arch, pretrained=False).to(self.device)
        state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        self.model.load_state_dict(state)
        self.model.eval()
        self.arch = arch

    @torch.no_grad()
    def predict(self, image: Image.Image) -> Dict:
        tensor = preprocess_image(image).to(self.device)
        logits = self.model(tensor)
        probs  = torch.softmax(logits, dim=1)[0].cpu().tolist()
        idx    = int(torch.argmax(logits, dim=1).item())
        return {
            "class": IDX_TO_CLASS[idx], "class_index": idx,
            "confidence": round(probs[idx], 4),
            "probabilities": {IDX_TO_CLASS[i]: round(p, 4) for i, p in enumerate(probs)},
        }
