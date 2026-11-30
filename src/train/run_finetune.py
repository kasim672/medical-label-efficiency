"""Fine-tuning driver for one backbone, dataset, label fraction, seed and loss (protocol section 6).

Example:
  python -m src.train.run_finetune --backbone dinov2_vits14 --dataset retinamnist --fraction 0.1 --seed 0 \\
      --lr 1e-4 --loss ce --checkpoint-dir checkpoints/ft --output-dir results/finetune

The learning rate is chosen once per backbone from {3e-5, 1e-4, 3e-4} at fraction 1.0, seed 0, on the full
validation split (``--lr-search``), then passed with ``--lr`` for every other run.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import Subset

from src.data.medmnist_data import get_dataset, load_labels
from src.models.registry import Classifier, build_backbone, missing_weights_reason
from src.train.augment import build_train_transform
from src.train.data import protocol, train_subset_indices, val_subset_indices
from src.train.finetune import LOSS_KINDS, finetune


def run_one(a: argparse.Namespace, lr: float, out_root: Path, ck_root: Path, P: dict) -> dict:
    cfg = dict(P["finetune"])
    cfg.update(base_lr=lr, secondary_selection=a.secondary_selection)
    if a.steps:
        cfg["steps"] = a.steps
    info = P["datasets"][a.dataset]
    backbone, tf, _ = build_backbone(a.backbone, weights=a.weights)
    cfg["family"] = backbone.spec.family
    if backbone.spec.ft_grad_checkpointing:
        backbone.set_grad_checkpointing(True)
    model = Classifier(backbone, info["n_classes"])
    aug = build_train_transform(info["size"], tf, info["flips"], cfg["augmentation"]["crop_scale"],
                                cfg["augmentation"]["jitter"])
    root, size = a.data_root, info["size"]
    tr_idx = train_subset_indices(a.dataset, a.fraction, a.seed, root)
    labels_full = load_labels(a.dataset, "train", size, root)
    val_labels = load_labels(a.dataset, "val", size, root)
    va_idx = val_subset_indices(val_labels, a.fraction, a.seed, P["validation"]["policy"])
    train_ds = Subset(get_dataset(a.dataset, "train", size=size, root=root, transform=aug), tr_idx.tolist())
    val_ds = get_dataset(a.dataset, "val", size=size, root=root, transform=tf)
    test_ds = get_dataset(a.dataset, "test", size=size, root=root, transform=tf)
    tag = f"{a.backbone}__{a.dataset}__f{a.fraction:g}__s{a.seed}__{a.loss}__lr{lr:g}"
    return finetune(model, train_ds, val_ds, test_ds, labels_full[tr_idx], info["n_classes"], info["ordinal"], cfg,
                    a.device, ck_root / tag, out_root / tag, a.batch_size or backbone.spec.ft_batch_size, a.seed,
                    a.loss, va_idx, save_checkpoint=not a.no_checkpoint)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default="configs/protocol.yaml")
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--fraction", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loss", default="ce", choices=list(LOSS_KINDS))
    ap.add_argument("--lr", type=float, default=None, help="base learning rate (required unless --lr-search)")
    ap.add_argument("--lr-search", action="store_true", help="run the three-value grid (use fraction 1.0, seed 0)")
    ap.add_argument("--weights", default=None, help="local RETFound checkpoint")
    ap.add_argument("--steps", type=int, default=None, help="override the step rule (smoke tests only)")
    ap.add_argument("--secondary-selection", action="store_true")
    ap.add_argument("--no-checkpoint", action="store_true")
    ap.add_argument("--batch-size", type=int, default=None, help="micro-batch size")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    P = protocol(a.protocol)
    reason = missing_weights_reason(a.backbone, a.weights)
    if reason:
        print("SKIP", reason, flush=True)
        return
    if a.lr_search and (a.fraction != 1.0 or a.seed != 0):
        ap.error("the learning-rate search uses fraction 1.0 and seed 0")
    lrs = P["finetune"]["lr_grid"] if a.lr_search else [a.lr]
    if lrs == [None]:
        ap.error("--lr is required unless --lr-search")
    for lr in lrs:
        res = run_one(a, lr, Path(a.output_dir), Path(a.checkpoint_dir), P)
        v = res["val_full"]["metrics"]["macro_f1"]
        print(f"{a.backbone} {a.dataset} f{a.fraction:g} s{a.seed} lr={lr:g} steps={res['steps']} val_macro_f1={v:.4f}")


if __name__ == "__main__":
    main()
