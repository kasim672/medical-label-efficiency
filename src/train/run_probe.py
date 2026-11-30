"""Linear-probe driver (protocol section 6; not run).

Example:
  python -m src.train.run_probe --backbones dinov2_vits14 --datasets retinamnist --fractions 0.01 0.1 \
      --seeds 0 1 2 --feature-dir features --output-dir results/linear_probe --checkpoint-dir checkpoints/linear_probe
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.data.medmnist_data import get_dataset
from src.eval.metrics import apply_temperature, bootstrap_ci, compute_metrics, fit_temperature, run_summary
from src.models.registry import build_backbone, missing_weights_reason
from src.train.data import protocol, train_subset_indices, val_subset_indices
from src.train.features import cached_features
from src.train.linear_probe import fit_probe, select_C


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/protocol.yaml")
    ap.add_argument("--backbones", nargs="*", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--fractions", nargs="*", type=float, default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--weights", default=None, help="local RETFound checkpoint (.pth)")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--feature-dir", default="features")
    ap.add_argument("--checkpoint-dir", required=True, help="probe weights (npz) are written here")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    P = protocol(a.protocol)
    names = a.backbones or P["backbones"]
    dsets = a.datasets or list(P["datasets"])
    fracs = a.fractions or P["label_fractions"]
    seeds = a.seeds if a.seeds is not None else P["seeds"]
    lp = P["linear_probe"]
    for bname in names:
        reason = missing_weights_reason(bname, a.weights)
        if reason:
            print("SKIP", reason, flush=True)
            continue
        backbone, tf, _ = build_backbone(bname, weights=a.weights)
        for dname in dsets:
            info = P["datasets"][dname]
            k, ordinal = info["n_classes"], info["ordinal"]
            data = {s: cached_features(backbone, bname, dname, s,
                                       get_dataset(dname, s, size=info["size"], root=a.data_root, transform=tf),
                                       a.feature_dir, device=a.device) for s in ("train", "val", "test")}
            for frac in fracs:
                for seed in seeds:
                    tr = train_subset_indices(dname, frac, seed, a.data_root)
                    va = val_subset_indices(data["val"][1], frac, seed, P["validation"]["policy"])
                    for cw in lp["class_weight"]:
                        tag = f"{bname}__{dname}__f{frac:g}__s{seed}__{cw}"
                        cwarg = None if cw == "none" else cw
                        xtr, ytr = data["train"][0][tr], data["train"][1][tr]
                        xva, yva = data["val"][0][va], data["val"][1][va]
                        prim = fit_probe(xtr, ytr, k, lp["C"], cwarg, lp["standardise_features"], lp["max_iter"], seed)
                        sec = select_C(xtr, ytr, xva, yva, k, lp["secondary_C_grid"], class_weight=cwarg,
                                       standardise=lp["standardise_features"], max_iter=lp["max_iter"], seed=seed)
                        yt = data["test"][1]
                        out = {"tag": tag, "n_train": int(len(tr)), "n_val_subset": int(len(va)),
                               "n_val_full": int(len(data["val"][1]))}
                        for name, res in (("primary", prim), ("secondary_C_on_validation", sec)):
                            pt = res.predict_proba(data["test"][0])         # test evaluated once per probe
                            pv_sub, pv_full = res.predict_proba(xva), res.predict_proba(data["val"][0])
                            out[name] = {
                                "C": res.C, "grid_val_macro_f1": res.grid_val_macro_f1,
                                "test": run_summary(yt, pt, ordinal),
                                "test_ci": bootstrap_ci(yt, pt, ordinal, P["test"]["bootstrap_resamples"]),
                                "test_calibrated_same_fraction_val": _cal(yt, pt, yva, pv_sub),
                                "test_calibrated_full_val_optimistic": _cal(yt, pt, data["val"][1], pv_full)}
                        Path(a.output_dir).mkdir(parents=True, exist_ok=True)
                        Path(a.checkpoint_dir).mkdir(parents=True, exist_ok=True)
                        (Path(a.output_dir) / f"{tag}.json").write_text(json.dumps(out, indent=1))
                        np.savez_compressed(Path(a.checkpoint_dir) / f"{tag}.npz", coef=prim.clf.coef_,
                                            intercept=prim.clf.intercept_, mean=prim.mean, std=prim.std)
                        print(tag, "n_train=%d" % len(tr), flush=True)


def _cal(y, probs, y_val, probs_val) -> dict:
    t = fit_temperature(y_val, probs_val)
    m = compute_metrics(y, apply_temperature(probs, t))
    return {"temperature": t, **{k: m[k] for k in ("ece", "ece_equal_mass", "nll", "brier")}}


if __name__ == "__main__":
    main()
