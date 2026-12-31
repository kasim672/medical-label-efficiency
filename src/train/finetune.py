"""Fine-tuning loop following docs/experimental_protocol.md section 6.

- All weights trainable, AdamW, weight decay 0.05, linear warm-up over 10 % of the steps then cosine decay.
- Effective batch size 32 (micro-batches with gradient accumulation), bfloat16 autocast.
- Layer-wise learning-rate decay of 0.75 for ViTs.
- Number of optimisation steps fixed by n_train: clip(30 * ceil(n_train / 32), 300, 6000).
- The last checkpoint is evaluated. There is no early stopping and no checkpoint selection in the primary
  result. The validation subset at the same fraction and seed is used for logging, for the secondary
  "selection on a same-fraction validation subset" analysis (cfg ``secondary_selection``) and for temperature scaling.
- The test split is evaluated once per output directory.
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, RandomSampler, WeightedRandomSampler

from src.eval.metrics import (apply_temperature, bootstrap_ci, compute_metrics, fit_temperature, macro_f1,
                              run_summary)

LOSS_KINDS = ("ce", "class_balanced", "focal_class_balanced")


def n_optimisation_steps(n_train: int, per_epoch: int = 30, lo: int = 300, hi: int = 6000, batch: int = 32) -> int:
    return int(min(max(per_epoch * math.ceil(n_train / batch), lo), hi))


def class_weights(counts: np.ndarray, kind: str, beta: float = 0.999) -> Optional[torch.Tensor]:
    """None for plain CE; class-balanced kinds use the effective number of samples (Cui et al., 2019)."""
    if kind == "ce":
        return None
    if kind not in LOSS_KINDS:
        raise ValueError(f"unknown loss {kind!r}")
    counts = np.maximum(np.asarray(counts, dtype=np.float64), 1.0)
    w = (1.0 - beta) / (1.0 - np.power(beta, counts))
    w = w / w.sum() * len(counts)
    return torch.tensor(w, dtype=torch.float32)


def make_loss(kind: str, weight: Optional[torch.Tensor], gamma: float = 2.0):
    """Cross-entropy, class-balanced cross-entropy, or focal loss (gamma) with class-balanced weights."""
    if kind in ("ce", "class_balanced"):
        return lambda logits, y: F.cross_entropy(logits, y, weight=weight)
    if kind == "focal_class_balanced":
        def focal(logits, y):
            logp = F.log_softmax(logits, dim=1).gather(1, y[:, None])[:, 0]
            w = weight[y] if weight is not None else 1.0
            return (-w * (1 - logp.exp()) ** gamma * logp).mean()
        return focal
    raise ValueError(f"unknown loss {kind!r}")


def warmup_cosine(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


cosine_with_warmup = warmup_cosine


def _layer_id(name: str, n_layers: int) -> int:
    key = name.split("encoder.", 1)[-1] if name.startswith("backbone.") else name
    if key.startswith(("cls_token", "pos_embed", "reg_token", "patch_embed", "norm_pre", "pos_drop")):
        return 0
    if key.startswith("blocks."):
        return int(key.split(".")[1]) + 1
    return n_layers + 1


def build_optimiser(model: nn.Module, base_lr: float, weight_decay: float, betas=(0.9, 0.999),
                    layer_decay: float = 1.0) -> torch.optim.AdamW:
    """AdamW with layer-wise learning-rate decay. With ``layer_decay`` = 1 every parameter uses ``base_lr``.

    Layer id 0 is the patch embedding, i + 1 is block i, the last id holds the final norm and the head
    (learning rate ``base_lr``). Biases and 1-d parameters get no weight decay.
    """
    blocks = getattr(getattr(getattr(model, "backbone", model), "encoder", None), "blocks", None)
    n_layers = len(blocks) if blocks is not None else 0
    groups: dict = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lid = _layer_id(name, n_layers) if (layer_decay != 1.0 and n_layers) else n_layers + 1
        scale = layer_decay ** (n_layers + 1 - lid) if n_layers else 1.0
        wd = weight_decay if p.ndim > 1 else 0.0
        g = groups.setdefault((lid, wd), {"params": [], "lr": base_lr * scale, "weight_decay": wd, "layer_id": lid})
        g["params"].append(p)
    return torch.optim.AdamW(list(groups.values()), betas=betas)


@torch.inference_mode()
def predict_probs(model: nn.Module, dataset: Dataset, device: str, batch_size: int = 64, num_workers: int = 2,
                  amp: str = "bf16") -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=min(num_workers, 2))
    probs, ys = [], []
    dt = torch.bfloat16 if amp == "bf16" else torch.float16
    for x, y, _ in loader:
        with torch.autocast(device_type=device.split(":")[0], dtype=dt, enabled=amp != "none" and device != "cpu"):
            logits = model(x.to(device))
        probs.append(F.softmax(logits.float(), dim=1).cpu().numpy())
        ys.append(np.asarray(y).reshape(-1))
    return np.concatenate(probs), np.concatenate(ys).astype(np.int64)


def train_step(model, batches, loss_fn, optimiser, scheduler, device, amp: str = "bf16", scaler=None) -> float:
    """One optimiser step over a list of micro-batches (gradient accumulation)."""
    model.train()
    dt = torch.bfloat16 if amp == "bf16" else torch.float16
    optimiser.zero_grad(set_to_none=True)
    total = 0.0
    for batch in batches:
        x, y = batch[0].to(device), torch.as_tensor(batch[1]).reshape(-1).long().to(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=dt, enabled=amp != "none" and device != "cpu"):
            loss = loss_fn(model(x).float(), y) / len(batches)
        scaler.scale(loss).backward() if scaler is not None else loss.backward()
        total += float(loss.detach())
    if scaler is not None:
        scaler.step(optimiser); scaler.update()
    else:
        optimiser.step()
    if scheduler is not None:
        scheduler.step()
    return total


def _micro_batches(ds: Dataset, micro: int, n_micro: int, seed: int, num_workers: int,
                   sample_weights: Optional[np.ndarray] = None) -> Iterator:
    g = torch.Generator().manual_seed(seed)
    if sample_weights is None:
        sampler = RandomSampler(ds, replacement=False, num_samples=n_micro * micro, generator=g)
    else:  # class-balanced oversampling: draw with replacement in proportion to the weights
        sampler = WeightedRandomSampler(torch.as_tensor(sample_weights, dtype=torch.double), n_micro * micro,
                                        replacement=True, generator=g)
    return iter(DataLoader(ds, batch_size=micro, sampler=sampler, drop_last=True, num_workers=min(num_workers, 2)))


def _calibrated(y, probs, t) -> dict:
    m = compute_metrics(y, apply_temperature(probs, t))
    return {"temperature": t, **{k: m[k] for k in ("ece", "ece_equal_mass", "nll", "brier")}}


def finetune(model: nn.Module, train_ds: Dataset, val_ds: Dataset, test_ds: Dataset, train_labels: np.ndarray,
             n_classes: int, ordinal: bool, cfg: dict, device: str, checkpoint_dir: str | Path,
             output_dir: str | Path, micro_batch: int, seed: int = 0, loss_kind: str = "ce",
             val_indices: Optional[np.ndarray] = None, save_checkpoint: bool = True,
             sample_weights: Optional[np.ndarray] = None) -> dict:
    """Fine-tune and evaluate. ``val_ds`` is the full official validation split; ``val_indices`` selects the
    subset at the same fraction and seed (None means the full split, which is only right at fraction 1.0)."""
    out_dir, ck_dir = Path(output_dir), Path(checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / "test_metrics.json"
    if final.exists():
        raise RuntimeError(f"{final} exists: the test split is evaluated once per run; use a new output dir")
    torch.manual_seed(seed); np.random.seed(seed)
    model.to(device)
    eff = cfg.get("effective_batch", 32)
    micro_batch = min(micro_batch, eff)
    accum = max(1, eff // micro_batch)
    steps = cfg.get("steps") or n_optimisation_steps(len(train_ds), cfg.get("steps_per_epoch_factor", 30),
                                                     cfg.get("steps_min", 300), cfg.get("steps_max", 6000), eff)
    warmup = int(round(cfg.get("warmup_frac", 0.1) * steps))
    w = class_weights(np.bincount(train_labels, minlength=n_classes), loss_kind, cfg.get("cb_beta", 0.999))
    loss_fn = make_loss(loss_kind, w.to(device) if w is not None else None, cfg.get("focal_gamma", 2.0))
    layer_decay = cfg.get("layer_decay", 0.75) if cfg.get("family", "vit") == "vit" else 1.0
    opt = build_optimiser(model, cfg["base_lr"], cfg["weight_decay"], tuple(cfg.get("betas", (0.9, 0.999))), layer_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_cosine(s, steps, warmup))
    scaler = torch.amp.GradScaler("cuda") if cfg.get("amp") == "fp16" and device != "cpu" else None
    it = _micro_batches(train_ds, micro_batch, steps * accum, seed, cfg.get("num_workers", 2), sample_weights)
    val_idx = np.arange(len(val_ds)) if val_indices is None else np.asarray(val_indices)
    eval_every = cfg.get("eval_every") or max(1, steps // 10)
    sub_val = torch.utils.data.Subset(val_ds, val_idx.tolist())
    history, best, t0, losses = [], (-1.0, None, -1), time.time(), []
    for step in range(steps):
        losses.append(train_step(model, [next(it) for _ in range(accum)], loss_fn, opt, sched, device,
                                 cfg.get("amp", "bf16"), scaler))
        if (step + 1) % eval_every == 0 or step + 1 == steps:
            p, yv = predict_probs(model, sub_val, device, amp=cfg.get("amp", "bf16"))
            f1 = macro_f1(yv, p.argmax(1), n_classes)
            history.append({"step": step + 1, "train_loss": float(np.mean(losses[-eval_every:])), "val_subset_macro_f1": f1})
            if cfg.get("secondary_selection") and f1 > best[0]:
                best = (f1, copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()}), step + 1)
    train_seconds = time.time() - t0
    if save_checkpoint:
        ck_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "steps": steps}, ck_dir / "last.pt")
    amp = cfg.get("amp", "bf16")
    pv_full, yv_full = predict_probs(model, val_ds, device, amp=amp)
    pv_sub, yv_sub = pv_full[val_idx], yv_full[val_idx]
    pt, yt = predict_probs(model, test_ds, device, amp=amp)          # the single test evaluation (last checkpoint)
    result = {
        "protocol": "last checkpoint, no selection", "steps": steps, "micro_batch": micro_batch, "accumulation": accum,
        "base_lr": cfg["base_lr"], "layer_decay": layer_decay, "loss": loss_kind, "seed": seed,
        "sampler": "class_balanced_with_replacement" if sample_weights is not None else "uniform_without_replacement",
        "n_train": int(len(train_ds)), "n_val_subset": int(len(val_idx)), "n_val_full": int(len(val_ds)),
        "train_seconds": train_seconds, "history": history,
        "val_subset": run_summary(yv_sub, pv_sub, ordinal), "val_full": run_summary(yv_full, pv_full, ordinal),
        "test": run_summary(yt, pt, ordinal), "test_ci": bootstrap_ci(yt, pt, ordinal, cfg.get("n_boot", 2000)),
        "test_calibrated_same_fraction_val": _calibrated(yt, pt, fit_temperature(yv_sub, pv_sub)),
        "test_calibrated_full_val_optimistic": _calibrated(yt, pt, fit_temperature(yv_full, pv_full)),
    }
    if cfg.get("secondary_selection") and best[1] is not None:
        model.load_state_dict(best[1])
        ps, _ = predict_probs(model, test_ds, device, amp=amp)
        result["secondary_selection"] = {"selected_step": best[2], "val_subset_macro_f1": best[0],
                                         "test": compute_metrics(yt, ps, ordinal), "label_use": "more labels than the fraction"}
    final.write_text(json.dumps(result, indent=1))
    np.savez_compressed(out_dir / "test_probs.npz", probs=pt, y=yt, val_probs=pv_full, val_y=yv_full, val_idx=val_idx)
    return result
