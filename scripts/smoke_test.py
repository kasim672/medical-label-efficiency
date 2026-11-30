"""Smoke runs on 8 real RetinaMNIST images. They check that the code paths execute. No metric value is reported.

  flock -w 1200 /tmp/s2_gpu.lock python scripts/smoke_test.py --stage all

Stages: registry (DINOv2 ViT-S/14 features, probe fit on the 8 images, metric code), finetune (2 optimisation
steps), ddpm (2 steps at 64 px). Prints only pass or fail and finiteness checks.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.medmnist_data import get_dataset  # noqa: E402

N = 8


def eight_indices(labels: np.ndarray) -> np.ndarray:
    """First 8 distinct-class-first indices: one per class, then the first unused."""
    first = [int(np.flatnonzero(labels == c)[0]) for c in np.unique(labels)]
    rest = [i for i in range(len(labels)) if i not in first]
    return np.array((first + rest)[:N])


def stage_registry(device: str) -> None:
    from src.eval.metrics import compute_metrics
    from src.models.registry import build_backbone
    from src.train.features import extract_features
    from src.train.linear_probe import fit_probe
    bb, tf, _ = build_backbone("dinov2_vits14")
    ds = get_dataset("retinamnist", "test", size=224, transform=tf)
    sub = torch.utils.data.Subset(ds, eight_indices(ds.labels).tolist())
    x, y = extract_features(bb, sub, device=device, batch_size=8, num_workers=0)
    assert x.shape == (N, 384) and np.isfinite(x).all()
    res = fit_probe(x, y, 5)
    p = res.predict_proba(x)
    m = compute_metrics(y, p, ordinal=True)
    assert p.shape == (N, 5) and all(np.isfinite(v) for v in m.values() if v == v)
    print("registry: features", x.shape, "probe fit and metric code executed, finite")


def stage_finetune(device: str) -> None:
    from src.models.registry import Classifier, build_backbone
    from src.train.finetune import finetune
    bb, tf, _ = build_backbone("dinov2_vits14")
    ds = get_dataset("retinamnist", "train", size=224, transform=tf)
    sub = torch.utils.data.Subset(ds, eight_indices(ds.labels).tolist())
    cfg = {"base_lr": 1e-4, "weight_decay": 0.05, "steps": 2, "warmup_frac": 0.5, "amp": "bf16", "num_workers": 0,
           "effective_batch": 8, "eval_every": 1, "n_boot": 5, "layer_decay": 0.75, "family": "vit"}
    with tempfile.TemporaryDirectory() as d:
        out = finetune(Classifier(bb, 5), sub, sub, sub, ds.labels[eight_indices(ds.labels)], 5, True, cfg, device,
                       d + "/ck", d + "/out", 8, save_checkpoint=False)
    assert out["steps"] == 2 and np.isfinite([h["train_loss"] for h in out["history"]]).all()
    print("finetune: 2 optimisation steps executed, losses finite")


def stage_ddpm(device: str) -> None:
    import yaml
    from src.generative.ddpm import GaussianDiffusion, EMA, to_signed
    from src.generative.train import build_model, train_step
    cfg = yaml.safe_load(open("configs/generative.yaml"))
    ds = get_dataset("retinamnist", "train", size=64)
    idx = eight_indices(ds.labels)
    x = to_signed(torch.from_numpy(np.asarray(ds.images[idx])).permute(0, 3, 1, 2).float() / 255.0).to(device)
    y = torch.from_numpy(ds.labels[idx]).to(device)
    model = build_model(cfg, 5).to(device)
    diff = GaussianDiffusion(model, cfg["diffusion"]["timesteps"], cfg["diffusion"]["p_uncond"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
    ema = EMA(model, cfg["train"]["ema_decay"])
    losses = [train_step(diff, opt, x, y, ema, amp=True) for _ in range(2)]
    assert np.isfinite(losses).all()
    print("ddpm: 2 steps on 8 real 64 px images executed, losses finite")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "registry", "finetune", "ddpm"])
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for name, fn in (("registry", stage_registry), ("finetune", stage_finetune), ("ddpm", stage_ddpm)):
        if a.stage in ("all", name):
            fn(dev)
    print("SMOKE_OK")
