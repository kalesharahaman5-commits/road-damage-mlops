"""PyTorch Dataset for Road Damage Detection.
Directory layout: root/crack/*.jpg  root/pothole/*.jpg

Dataset reference: Road Damage Dataset (Maeda et al. 2018):
  https://www.kaggle.com/datasets/felipemateus/road-damage-dataset
"""
from pathlib import Path
from typing import Callable, Optional, List, Tuple
from PIL import Image
from torch.utils.data import Dataset

CLASSES = ["crack", "pothole"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
IDX_TO_CLASS = {i: c for c, i in CLASS_TO_IDX.items()}


class RoadDamageDataset(Dataset):
    def __init__(self, root: str, transform: Optional[Callable] = None):
        self.root = Path(root)
        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []
        for cls in CLASSES:
            cls_dir = self.root / cls
            if not cls_dir.is_dir():
                continue
            for img in cls_dir.iterdir():
                if img.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    self.samples.append((img, CLASS_TO_IDX[cls]))
        if not self.samples:
            raise RuntimeError(
                f"No images found under {root}. Expected subfolders: {CLASSES}\n"
                f"Run: python scripts/generate_synthetic_data.py --output_dir {root}"
            )

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def split_dataset(dataset, ratios=(0.8, 0.1, 0.1), seed=42):
    from torch.utils.data import random_split
    import torch
    n = len(dataset)
    n_train = int(ratios[0] * n)
    n_val   = int(ratios[1] * n)
    n_test  = n - n_train - n_val
    return random_split(dataset, [n_train, n_val, n_test],
                        generator=torch.Generator().manual_seed(seed))
