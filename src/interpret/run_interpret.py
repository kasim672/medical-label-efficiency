"""Interpretability driver for one fine-tuned checkpoint (protocol section 9; not run on real checkpoints).

For the fixed stratified sample of test images it computes, per explanation method, the deletion and insertion
areas against random cell orders, and the randomisation sanity check (full re-initialisation) on a subset.
Output: one JSON file with per-image rows and a summary per method. Faithfulness is to the model, not clinical.

Example:
  python -m src.interpret.run_interpret --backbone dinov2_vits14 --dataset retinamnist \\
      --checkpoint checkpoints/<run>/last.pt --output results/interpret/<run>.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from src.interpret.faithfulness import deletion_insertion
from src.interpret.registry import available_methods, build_explainable, explain
from src.interpret.sampling import stratified_sample
from src.interpret.sanity import SANITY_THRESHOLD, fails_sanity_check, rank_correlation, randomise_all


def analyse_images(model: nn.Module, images: torch.Tensor, methods: Sequence[str] | None = None,
                   n_random: int = 3, n_sanity: int = 20, cell: int = 16, seed: int = 0, device: str = "cpu") -> dict:
    """Faithfulness and sanity check for ``images`` (N, C, H, W, already normalised) on the predicted class."""
    model = model.to(device).eval()
    methods = list(methods or available_methods(model))
    fill = images.mean(dim=(0, 2, 3)).to(device)            # mean colour of the analysed images, model-input space
    randomised = randomise_all(model, seed).to(device).eval()
    rows, correlations = [], {m: [] for m in methods}
    for i in range(len(images)):
        x = images[i:i + 1].to(device)
        target = int(model(x).argmax(1))
        for m in methods:
            sal = explain(model, x, m, target)[0].detach()
            f = deletion_insertion(model, x[0], sal, target=target, cell=cell, fill=fill, n_random=n_random, seed=seed)
            row = {"image": i, "method": m, "target": target,
                   **{k: f[k] for k in ("deletion_auc", "insertion_auc", "random_deletion_auc", "random_insertion_auc",
                                        "deletion_minus_random", "insertion_minus_random")}}
            if i < n_sanity:
                sal_r = explain(randomised, x, m, target)[0].detach()
                row["sanity_spearman"] = rank_correlation(sal, sal_r)
                correlations[m].append(row["sanity_spearman"])
            rows.append(row)
    summary = {}
    for m in methods:
        mine = [r for r in rows if r["method"] == m]
        summary[m] = {
            "n_images": len(mine),
            "deletion_minus_random_mean": float(np.mean([r["deletion_minus_random"] for r in mine])),
            "insertion_minus_random_mean": float(np.mean([r["insertion_minus_random"] for r in mine])),
            "sanity_median_spearman": float(np.nanmedian(correlations[m])) if correlations[m] else None,
            "fails_sanity_check": fails_sanity_check(correlations[m]) if correlations[m] else None,
            "sanity_threshold": SANITY_THRESHOLD}
    return {"rows": rows, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--dataset", required=True, choices=["retinamnist", "dermamnist"])
    ap.add_argument("--checkpoint", required=True, help="last.pt written by src.train.finetune")
    ap.add_argument("--output", required=True)
    ap.add_argument("--n-images", type=int, default=100)
    ap.add_argument("--min-per-class", type=int, default=10)
    ap.add_argument("--n-sanity", type=int, default=20)
    ap.add_argument("--methods", nargs="*", default=None, choices=["gradcam", "rollout"])
    ap.add_argument("--weights", default=None, help="local RETFound checkpoint")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    from src.data.medmnist_data import get_dataset, load_labels
    from src.models.registry import load_specs, missing_weights_reason
    reason = missing_weights_reason(a.backbone, a.weights)
    if reason:
        print("SKIP", reason, flush=True)
        return
    out = Path(a.output)
    if out.exists():
        raise SystemExit(f"{out} exists; use a new output path")
    labels = load_labels(a.dataset, "test", a.size, a.data_root)
    idx = stratified_sample(labels, a.n_images, a.min_per_class, seed=0)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=True)
    k = int(labels.max()) + 1
    model, tf = build_explainable(a.backbone, k, weights=a.weights, pretrained=load_specs()[a.backbone].source == "open_clip",
                                  head_state=ck["state_dict"])
    ds = get_dataset(a.dataset, "test", size=a.size, root=a.data_root, transform=tf)
    images = torch.stack([ds[int(i)][0] for i in idx])
    res = analyse_images(model, images, a.methods, n_sanity=a.n_sanity, device=a.device)
    res.update(backbone=a.backbone, dataset=a.dataset, checkpoint=Path(a.checkpoint).parent.name,
               test_indices=idx.tolist(), claim="faithfulness to the model; no clinical meaning")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
