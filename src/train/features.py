"""Frozen-backbone feature extraction with an on-disk cache keyed by backbone, dataset and split."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


@torch.inference_mode()
def extract_features(backbone: torch.nn.Module, dataset, device: str = "cuda", batch_size: int = 128,
                     num_workers: int = 2, amp: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return (features float32 [N, D], labels int64 [N]). Dataset yields (tensor, label, meta)."""
    backbone.eval().to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=min(num_workers, 2),
                        pin_memory=device.startswith("cuda"))
    feats, labels = [], []
    use_amp = amp and device.startswith("cuda")
    for x, y, _ in loader:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            f = backbone(x.to(device, non_blocking=True))
        feats.append(f.float().cpu().numpy())
        labels.append(np.asarray(y).reshape(-1))
    return np.concatenate(feats), np.concatenate(labels).astype(np.int64)


def cached_features(backbone, name: str, dataset_name: str, split: str, dataset, feature_dir: str | Path,
                    **kw) -> tuple[np.ndarray, np.ndarray]:
    path = Path(feature_dir) / f"{name}__{dataset_name}__{split}.npz"
    if path.exists():
        z = np.load(path)
        return z["x"], z["y"]
    x, y = extract_features(backbone, dataset, **kw)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, x=x, y=y)
    return x, y
