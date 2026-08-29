import io, pytest, torch
from pathlib import Path
from PIL import Image
import numpy as np


@pytest.fixture
def dummy_image():
    arr = (np.random.rand(300,300,3)*255).astype("uint8")
    return Image.fromarray(arr)

@pytest.fixture
def dummy_image_bytes(dummy_image):
    buf = io.BytesIO(); dummy_image.save(buf, format="JPEG"); return buf.getvalue()

@pytest.fixture
def tiny_model_checkpoint(tmp_path):
    from src.model.architecture import build_model
    model = build_model("mobilenet", pretrained=False)
    path = tmp_path/"model.pt"
    torch.save({"state_dict": model.state_dict(), "arch": "mobilenet"}, path)
    return path
