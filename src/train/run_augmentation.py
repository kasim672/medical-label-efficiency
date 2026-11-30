"""Driver for the augmentation arms 1 to 4 of hypothesis H4 (protocol section 11 and amendment A10).

Example:
  python -m src.train.run_augmentation --backbones vits16_in21k dinov2_vits14 --datasets retinamnist \
      --fraction 0.1 --seeds 0 --lr vits16_in21k=1e-4 --lr dinov2_vits14=1e-4 \
      --generator-dir <dir with ddpm_<dataset>_f<fraction>_s<seed>/ddpm.pt> \
      --checkpoint-dir <dir> --output-dir <dir>

For each dataset, seed and backbone the driver trains arms 1 to 3 on the real subset and arm 4 on the real subset plus
a synthetic bank. The bank is sampled from the generator checkpoint of the same dataset, fraction and seed (regime G1)
and cached in ``<output-dir>/banks/``. Without a generator checkpoint arm 4 is skipped with a SKIP line and the other
arms still run. ``--dry-run`` prints the planned runs and exits without loading any model.
Each run writes the files of ``run_finetune``: ``test_metrics.json`` and ``test_probs.npz``, plus ``arm_info.json``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml

from src.data.medmnist_data import get_dataset, load_labels
from src.generative.augment import SyntheticBank, generate_bank
from src.generative.ddpm import GaussianDiffusion
from src.train.arms import (ARM_NAMES, ArmPlan, build_arm_train_set, check_bank_clean, expected_provenance,
                            indices_sha256, plan_arm)
from src.train.augment import build_train_transform
from src.train.data import protocol, train_subset_indices, val_subset_indices

GEN_SIZE = 64   # the augmentation experiment runs at 64 x 64, upsampled to the backbone input size


def generator_dir(root: Path, dataset: str, fraction: float, seed: int) -> Path:
    """Directory written by scripts/train_generative.sh."""
    return Path(root) / f"ddpm_{dataset}_f{fraction:g}_s{seed}"


def load_generator(gdir: Path, cfg: dict, dataset: str, fraction: float, seed: int, train_indices,
                   device: str) -> Optional[tuple[GaussianDiffusion, dict]]:
    """Load the EMA weights. Returns None when ``ddpm.pt`` is absent. Refuses a generator whose training subset
    differs from the classifier's subset, because the generator would then have used labels the classifier lacks."""
    ckpt = Path(gdir) / "ddpm.pt"
    if not ckpt.exists():
        return None
    run = Path(gdir) / "run.json"
    if not run.exists():
        raise ValueError(f"{run} is missing: the training subset of the generator cannot be verified")
    info = json.loads(run.read_text())
    gen_sha = indices_sha256(info["subset_indices"])
    if gen_sha != indices_sha256(train_indices):
        raise ValueError("the generator was trained on a different labelled subset than the classifier (G1 requires "
                         "the same dataset, fraction and seed)")
    if info["args"]["dataset"] != dataset or float(info["args"]["fraction"]) != float(fraction) \
            or int(info["args"]["seed"]) != int(seed):
        raise ValueError("generator run.json does not match the requested dataset, fraction and seed")
    from src.generative.train import build_model
    state = torch.load(ckpt, map_location="cpu")
    model = build_model(cfg, int(state["num_classes"]))
    model.load_state_dict(state["ema"])
    diffusion = GaussianDiffusion(model.to(device), cfg["diffusion"]["timesteps"], cfg["diffusion"]["p_uncond"])
    return diffusion, {"generator_steps": int(state["step"]), "generator_checkpoint": ckpt.name,
                       "generator_subset_sha256": gen_sha}


def sample_bank(diffusion: GaussianDiffusion, plan: ArmPlan, cfg: dict, device: str, expected: dict,
                gen_meta: dict, seed: int) -> SyntheticBank:
    s = cfg["sampling"]
    source = {**expected, **gen_meta, "guidance": s["guidance"], "sampling_steps": s["steps"],
              "split": "train", "minority_classes": list(plan.minority)}
    return generate_bank(diffusion, plan.synthetic_per_class, torch.device(device), cfg["model"]["image_size"],
                         s["guidance"], s["steps"], seed=seed, source=source)


def load_cached_bank(path: Path, expected: dict) -> Optional[SyntheticBank]:
    if not path.exists():
        return None
    bank = SyntheticBank.load(path)
    for k, v in expected.items():
        if bank.source.get(k) != v:
            raise ValueError(f"cached bank {path} has {k}={bank.source.get(k)!r}, expected {v!r}")
    return bank


def parse_lrs(items: list[str]) -> dict[str, float]:
    out = {}
    for it in items:
        name, _, val = it.partition("=")
        if not val:
            raise argparse.ArgumentTypeError(f"--lr expects BACKBONE=VALUE, got {it!r}")
        out[name] = float(val)
    return out


def run_tag(backbone: str, dataset: str, fraction: float, seed: int, plan: ArmPlan, loss: str, lr) -> str:
    lr_s = f"{lr:g}" if lr is not None else "unset"
    return f"{backbone}__{dataset}__f{fraction:g}__s{seed}__arm{plan.arm}_{plan.name}__{loss}__lr{lr_s}"


def planned_runs(a: argparse.Namespace, P: dict) -> list[dict]:
    lrs = parse_lrs(a.lr)
    rows = []
    for dataset in a.datasets:
        labels = load_labels(dataset, "train", GEN_SIZE, a.data_root)
        k = P["datasets"][dataset]["n_classes"]
        for seed in a.seeds:
            idx = train_subset_indices(dataset, a.fraction, seed, a.data_root)
            for backbone in a.backbones:
                for arm in a.arms:
                    plan = plan_arm(arm, labels[idx], k, a.max_ratio)
                    n = plan.n_real + plan.n_synthetic
                    from src.train.finetune import n_optimisation_steps
                    ft = P["finetune"]
                    steps = a.steps or n_optimisation_steps(n, ft["steps_per_epoch_factor"], ft["steps_min"],
                                                            ft["steps_max"], ft["effective_batch"])
                    gen = "not needed"
                    if plan.needs_bank:
                        gen = "no --generator-dir" if not a.generator_dir else (
                            "found" if (generator_dir(Path(a.generator_dir), dataset, a.fraction, seed)
                                        / "ddpm.pt").exists() else "MISSING (arm skipped)")
                    rows.append({"generator": gen, "tag": run_tag(backbone, dataset, a.fraction, seed, plan, a.loss, lrs.get(backbone)),
                                 "dataset": dataset, "seed": seed, "backbone": backbone, "steps": steps,
                                 "plan": plan.as_dict()})
    return rows


def print_plan(rows: list[dict]) -> None:
    print(f"planned runs: {len(rows)}")
    for r in rows:
        p = r["plan"]
        extra = f" synthetic={p['synthetic_per_class']} generator={r['generator']}" if p["needs_bank"] else ""
        print(f"  {r['tag']}  n_real={p['n_real']} n_synthetic={p['n_synthetic']} steps={r['steps']} "
              f"sampler={p['sampler']} classical_aug={p['classical_augmentation']} minority={list(p['minority'])}{extra}")


def prepare_arm4(a, P, cfg, dataset, seed, idx, plan, labels, out_root) -> Optional[SyntheticBank]:
    """Load the cached bank or sample it from the generator checkpoint. None means: skip arm 4."""
    expected = expected_provenance(dataset, a.fraction, seed, idx)
    bank_file = out_root / "banks" / f"bank_{dataset}_f{a.fraction:g}_s{seed}.npz"
    bank = load_cached_bank(bank_file, expected)
    if bank is not None:
        return bank
    gdir = generator_dir(Path(a.generator_dir), dataset, a.fraction, seed)
    loaded = load_generator(gdir, cfg, dataset, a.fraction, seed, idx, a.device)
    if loaded is None:
        print(f"SKIP arm 4 {dataset} s{seed}: generator checkpoint {gdir / 'ddpm.pt'} not found", flush=True)
        return None
    diffusion, meta = loaded
    bank = sample_bank(diffusion, plan, cfg, a.device, expected, meta, seed)
    del diffusion
    if a.device != "cpu":
        torch.cuda.empty_cache()
    forbidden = {s: get_dataset(dataset, s, size=GEN_SIZE, root=a.data_root).images for s in ("val", "test")}
    check_bank_clean(bank, forbidden)
    bank.save(bank_file)
    return bank


def train_arm(a, P, dataset, seed, backbone_name, lr, plan, bank, idx, out_root, ck_root, expected) -> dict:
    from src.models.registry import Classifier, build_backbone
    from src.train.finetune import finetune
    info = P["datasets"][dataset]
    cfg = dict(P["finetune"], base_lr=lr, secondary_selection=False)
    if a.steps:
        cfg["steps"] = a.steps
    backbone, tf, _ = build_backbone(backbone_name, weights=None)
    cfg["family"] = backbone.spec.family
    if backbone.spec.ft_grad_checkpointing:
        backbone.set_grad_checkpointing(True)
    model = Classifier(backbone, info["n_classes"])
    aug = build_train_transform(GEN_SIZE, tf, info["flips"], cfg["augmentation"]["crop_scale"],
                                cfg["augmentation"]["jitter"])
    root = a.data_root
    base = get_dataset(dataset, "train", size=GEN_SIZE, root=root)
    forbidden = {s: get_dataset(dataset, s, size=GEN_SIZE, root=root).images for s in ("val", "test")}
    train_ds, train_labels, weights = build_arm_train_set(plan, base, idx, base.labels, info["n_classes"], tf, aug,
                                                          bank, expected, forbidden)
    val_ds = get_dataset(dataset, "val", size=GEN_SIZE, root=root, transform=tf)
    test_ds = get_dataset(dataset, "test", size=GEN_SIZE, root=root, transform=tf)
    va_idx = val_subset_indices(val_ds.labels, a.fraction, seed, P["validation"]["policy"])
    tag = run_tag(backbone_name, dataset, a.fraction, seed, plan, a.loss, lr)
    out_dir = out_root / tag
    result = finetune(model, train_ds, val_ds, test_ds, train_labels, info["n_classes"], info["ordinal"], cfg,
                      a.device, ck_root / tag, out_dir, a.batch_size or backbone.spec.ft_batch_size, seed, a.loss,
                      va_idx, save_checkpoint=not a.no_checkpoint, sample_weights=weights)
    (out_dir / "arm_info.json").write_text(json.dumps({
        "plan": plan.as_dict(), "dataset": dataset, "fraction": a.fraction, "seed": seed, "backbone": backbone_name,
        "input_resolution": f"{GEN_SIZE} x {GEN_SIZE} upsampled to {backbone.spec.input_size} x "
                            f"{backbone.spec.input_size}",
        "n_train_total": int(len(train_ds)),
        "train_class_counts": np.bincount(train_labels, minlength=info["n_classes"]).tolist(),
        "bank_source": bank.source if bank is not None else None, "regime": "G1" if bank is not None else None,
    }, indent=1))
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", default="configs/protocol.yaml")
    ap.add_argument("--generative-config", default="configs/generative.yaml")
    ap.add_argument("--backbones", nargs="+", default=["vits16_in21k", "dinov2_vits14"])
    ap.add_argument("--datasets", nargs="+", default=["retinamnist", "dermamnist"])
    ap.add_argument("--fraction", type=float, default=0.1)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--arms", nargs="+", type=int, default=[1, 2, 3, 4], choices=sorted(ARM_NAMES))
    ap.add_argument("--lr", nargs="*", default=[], help="BACKBONE=VALUE, the rate chosen by the learning-rate search")
    ap.add_argument("--loss", default="ce", choices=["ce", "class_balanced", "focal_class_balanced"])
    ap.add_argument("--max-ratio", type=float, default=5.0, help="cap of synthetic to real count per class")
    ap.add_argument("--steps", type=int, default=None, help="override the step rule (smoke tests only)")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--no-checkpoint", action="store_true")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--generator-dir", default=None, help="directory holding ddpm_<dataset>_f<fraction>_s<seed>/")
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--dry-run", action="store_true", help="print the planned runs and exit")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    if not 0 < a.fraction < 1:
        ap.error("--fraction must lie in (0, 1): the label-fair generator regime G1 needs a labelled subset")
    P = protocol(a.protocol)
    rows = planned_runs(a, P)
    if a.dry_run:
        print_plan(rows)
        return
    cfg = yaml.safe_load(Path(a.generative_config).read_text())
    lrs = parse_lrs(a.lr)
    out_root, ck_root = Path(a.output_dir), Path(a.checkpoint_dir)
    for dataset in a.datasets:
        labels = load_labels(dataset, "train", GEN_SIZE, a.data_root)
        for seed in a.seeds:
            idx = train_subset_indices(dataset, a.fraction, seed, a.data_root)
            expected = expected_provenance(dataset, a.fraction, seed, idx)
            bank = None
            for backbone_name in a.backbones:
                lr = lrs.get(backbone_name)
                if lr is None:
                    ap.error(f"--lr {backbone_name}=VALUE is required for a real run")
                for arm in a.arms:
                    plan = plan_arm(arm, labels[idx], P["datasets"][dataset]["n_classes"], a.max_ratio)
                    tag = run_tag(backbone_name, dataset, a.fraction, seed, plan, a.loss, lr)
                    if (out_root / tag / "test_metrics.json").exists():
                        print(f"DONE {tag}", flush=True)
                        continue
                    if plan.needs_bank:
                        bank = bank or prepare_arm4(a, P, cfg, dataset, seed, idx, plan, labels, out_root)
                        if bank is None:
                            continue
                    res = train_arm(a, P, dataset, seed, backbone_name, lr, plan, bank if plan.needs_bank else None,
                                    idx, out_root, ck_root, expected)
                    print(f"{tag} steps={res['steps']} test_macro_f1={res['test']['metrics']['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
