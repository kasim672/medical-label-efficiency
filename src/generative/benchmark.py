"""Throughput of one DDPM training step on random tensors (at most 30 steps).

    flock -w 1200 /tmp/s2_gpu.lock python -m src.generative.benchmark --batch 64 --steps 30
"""
from __future__ import annotations

import argparse
import json
import time

import torch
import yaml

from .ddpm import EMA, GaussianDiffusion
from .train import build_model, train_step


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/generative.yaml")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--classes", type=int, default=7)
    ap.add_argument("--amp", type=int, default=1)
    args = ap.parse_args()
    if args.steps > 30:
        raise SystemExit("at most 30 steps")
    cfg = yaml.safe_load(open(args.config))
    dev = torch.device("cuda")
    torch.manual_seed(0)
    model = build_model(cfg, args.classes).to(dev)
    d = GaussianDiffusion(model, cfg["diffusion"]["timesteps"], cfg["diffusion"]["p_uncond"])
    ema = EMA(model, cfg["train"]["ema_decay"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
    x = torch.rand(args.batch, 3, 64, 64, device=dev) * 2 - 1
    y = torch.randint(0, args.classes, (args.batch,), device=dev)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(3):  # warm-up, counted inside the step limit below
        train_step(d, opt, x, y, ema, amp=bool(args.amp))
    torch.cuda.synchronize()
    t0 = time.time()
    n = max(1, args.steps - 3)
    for _ in range(n):
        train_step(d, opt, x, y, ema, amp=bool(args.amp))
    torch.cuda.synchronize()
    dt = (time.time() - t0) / n
    print(json.dumps({"params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2), "batch": args.batch,
                      "amp_bf16": bool(args.amp), "steps_timed": n, "sec_per_step": round(dt, 4),
                      "images_per_sec": round(args.batch / dt, 1),
                      "peak_vram_MB": round(torch.cuda.max_memory_allocated() / 2**20, 0),
                      "gpu": torch.cuda.get_device_name(0)}))


if __name__ == "__main__":
    main()
