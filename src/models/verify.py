"""Load every registered backbone, report load keys, parameter counts and output shape.

Usage: python -m src.models.verify [--out results/benchmarks/backbone_parameters_and_licences.json] [--device cpu]
Loading a model is not training. Run as `flock -w 1800 /tmp/s2_heavy.lock choom -n 900 -- ...` for large models.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.models.registry import build_backbone, count_parameters, load_specs


@torch.no_grad()
def verify_one(name: str, device: str = "cpu") -> dict:
    spec = load_specs()[name]
    out = {"name": name, "hf_repo": spec.hf_repo, "licence": spec.licence}
    try:
        model, tf, rep = build_backbone(name)
    except FileNotFoundError as e:
        return {**out, "status": "not_loaded", "reason": str(e)}
    model.eval().to(device)
    x = torch.randn(2, 3, spec.input_size, spec.input_size, device=device)
    y = model(x)
    return {**out, "status": "loaded", "params": count_parameters(model),
            "params_m": round(count_parameters(model) / 1e6, 2), "output_shape": list(y.shape),
            "feat_dim_matches_spec": y.shape[-1] == spec.feat_dim,
            "missing_keys": rep.missing_keys, "unexpected_keys": rep.unexpected_keys, "note": rep.note}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/benchmarks/backbone_parameters_and_licences.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--names", nargs="*", default=None)
    a = ap.parse_args()
    names = a.names or list(load_specs())
    results = [verify_one(n, a.device) for n in names]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=1))
    for r in results:
        print(json.dumps(r))


if __name__ == "__main__":
    main()


def direct_key_report(name: str) -> dict:
    """Compare checkpoint keys with the encoder's keys without relying on the loader."""
    import glob
    import os
    from safetensors.torch import load_file
    spec = load_specs()[name]
    model, _, _ = build_backbone(name)
    keys = set(model.encoder.state_dict().keys())
    if spec.source == "timm":
        pat = os.path.expanduser(f"~/.cache/huggingface/hub/models--{spec.hf_repo.replace('/', '--')}/snapshots/*/model.safetensors")
        ck = set(load_file(glob.glob(pat)[0]).keys())
    else:
        pat = os.path.expanduser(f"~/.cache/huggingface/hub/models--{spec.hf_repo.replace('/', '--')}/snapshots/*/open_clip_pytorch_model.bin")
        sd = torch.load(glob.glob(pat)[0], map_location="cpu", weights_only=True)
        ck = {k[len("visual.trunk."):] for k in sd if k.startswith("visual.trunk.")}
    return {"name": name, "encoder_keys_not_in_checkpoint": sorted(keys - ck),
            "checkpoint_keys_not_in_encoder": sorted(ck - keys)}
