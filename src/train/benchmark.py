"""Throughput and peak-VRAM measurement on random tensors (at most 30 steps per mode).

Run only under the GPU lock:  flock -w 1200 /tmp/s2_gpu.lock -c 'python -m src.train.benchmark ...'
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.models.registry import Classifier, build_backbone, load_specs
from src.train.finetune import build_optimiser, train_step


def _sync() -> None:
    torch.cuda.synchronize()


def bench_extraction(name: str, batch: int, steps: int, device: str) -> dict:
    model, _, _ = build_backbone(name, pretrained=name != "retfound_vitl16")
    model.eval().to(device)
    s = model.spec.input_size
    x = torch.randn(batch, 3, s, s, device=device)
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(3):
            model(x)
        _sync(); t = time.time()
        for _ in range(steps):
            model(x)
        _sync(); dt = time.time() - t
    r = {"mode": "extract_fp16", "batch": batch, "steps": steps, "img_per_s": batch * steps / dt,
         "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9}
    del model, x; torch.cuda.empty_cache()
    return r


def bench_finetune(name: str, batch: int, steps: int, device: str) -> dict:
    backbone, _, _ = build_backbone(name, pretrained=name != "retfound_vitl16")
    if backbone.spec.ft_grad_checkpointing:
        backbone.set_grad_checkpointing(True)
    model = Classifier(backbone, 5).to(device)
    opt = build_optimiser(model, 1e-5, 1e-3, 0.05)
    s = backbone.spec.input_size
    x = torch.randn(batch, 3, s, s); y = torch.randint(0, 5, (batch,))
    loss_fn = F.cross_entropy
    torch.cuda.reset_peak_memory_stats()
    try:
        for _ in range(2):
            train_step(model, (x, y), loss_fn, opt, None, device)
        _sync(); t = time.time()
        for _ in range(steps):
            train_step(model, (x, y), loss_fn, opt, None, device)
        _sync(); dt = time.time() - t
        r = {"mode": "finetune_bf16", "batch": batch, "steps": steps, "img_per_s": batch * steps / dt,
             "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
             "grad_checkpointing": bool(backbone.spec.ft_grad_checkpointing)}
    except torch.cuda.OutOfMemoryError:
        r = {"mode": "finetune_bf16", "batch": batch, "error": "CUDA out of memory"}
    del model, opt; torch.cuda.empty_cache()
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="*", default=None)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--extract-batch", type=int, default=128)
    ap.add_argument("--out", default="results/benchmarks/backbone_throughput_rtx4060.json")
    a = ap.parse_args()
    assert a.steps <= 30, "protocol allows at most 30 steps"
    specs = load_specs()
    results = []
    for n in a.names or list(specs):
        for fn, b in ((bench_extraction, a.extract_batch), (bench_finetune, specs[n].ft_batch_size)):
            r = {"name": n, **fn(n, b, a.steps, "cuda")}
            print(json.dumps(r), flush=True); results.append(r)
    Path(a.out).write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "results": results}, indent=1))


if __name__ == "__main__":
    main()
