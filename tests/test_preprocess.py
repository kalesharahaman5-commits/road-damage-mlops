"""Unit tests — image preprocessing for road damage detection (M3 requirement)."""
import torch
from PIL import Image
from src.data.preprocess import preprocess_image, get_train_transform, get_eval_transform, IMG_SIZE


def test_preprocess_shape(dummy_image):
    t = preprocess_image(dummy_image)
    assert t.shape == (1, 3, IMG_SIZE, IMG_SIZE)
    assert t.dtype == torch.float32

def test_preprocess_greyscale():
    """Road images may be captured in greyscale — must be converted to RGB."""
    grey = Image.new("L", (100, 100), 128)
    t = preprocess_image(grey)
    assert t.shape[1] == 3

def test_preprocess_normalization_bounds(dummy_image):
    t = preprocess_image(dummy_image)
    assert t.min() > -5.0 and t.max() < 5.0

def test_train_transform_stochastic(dummy_image):
    """Training augmentation should be random (different output each call)."""
    tf = get_train_transform()
    assert not torch.equal(tf(dummy_image), tf(dummy_image))

def test_eval_transform_deterministic(dummy_image):
    """Inference transform must be deterministic."""
    tf = get_eval_transform()
    assert torch.equal(tf(dummy_image), tf(dummy_image))
