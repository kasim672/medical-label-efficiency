"""Training entry point for the class-conditional DDPM (written, not run in this repository's setup session).

Example:
    python -m src.generative.train --dataset retinamnist --fraction 0.1 --seed 0 \
        --out /path/to/outdir --config configs/generative.yaml

The generator is trained only on the labelled subset selected by
``--fraction`` and ``--seed`` (nested subsets from src.data.medmnist_data).
``--fraction 1`` uses the full training split. Validation and test images are
never read.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from .ddpm import EMA, GaussianDiffusion, to_signed
from .unet import UNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(cfg: dict, num_classes: int) -> UNet:
    m = cfg["model"]
    return UNet(
        num_classes=num_classes,
        base_channels=m["base_channels"],
        channel_mults=tuple(m["channel_mults"]),
        num_res_blocks=m["num_res_blocks"],
        attn_resolutions=tuple(m["attn_resolutions"]),
        image_size=m["image_size"],
        dropout=m["dropout"],
    )


class TensorImages(Dataset):
    """uint8 NHWC array + labels -> ([-1, 1] CHW float, label). Optional horizontal flip."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, hflip: bool = True) -> None:
        self.images, self.labels, self.hflip = images, labels.astype(np.int64), hflip

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        x = to_signed(torch.from_numpy(self.images[i]).permute(2, 0, 1).float() / 255.0)
        if self.hflip and torch.rand(()) < 0.5:
            x = x.flip(-1)
        return x, int(self.labels[i])


def train_step(
    diffusion: GaussianDiffusion,
    opt: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    ema: Optional[EMA] = None,
    grad_clip: float = 1.0,
    amp: bool = False,
) -> float:
    """One optimisation step. Returns the loss value."""
    diffusion.train()
    opt.zero_grad(set_to_none=True)
    dev_type = x.device.type
    with torch.autocast(device_type=dev_type, dtype=torch.bfloat16, enabled=amp and dev_type == "cuda"):
        loss = diffusion.loss(x, y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(diffusion.model.parameters(), grad_clip)
    opt.step()
    if ema is not None:
        ema.update(diffusion.model)
    return float(loss.detach())


def load_subset_arrays(name: str, fraction: float, seed: int, root: str = "data"):
    """Training images (64x64) and labels for the chosen labelled subset."""
    from src.data.medmnist_data import get_dataset, load_label_subsets, splits_path

    ds = get_dataset(name, "train", size=64, root=root)
    if fraction >= 1.0:
        idx = np.arange(len(ds))
    else:
        subsets = load_label_subsets(splits_path(name, root))
        idx = np.asarray(subsets[f"seed_{seed}"][f"{fraction:g}"], dtype=np.int64)
    return ds.images[idx], ds.labels[idx], idx


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["retinamnist", "dermamnist"])
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/generative.yaml")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--root", default="data")
    ap.add_argument("--time-limit-s", type=float, default=540.0,
                    help="stop and checkpoint after this many seconds; rerun the same command to resume")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    tc = cfg["train"]
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    images, labels, idx = load_subset_arrays(args.dataset, args.fraction, args.seed, args.root)
    from src.data.medmnist_data import class_names

    n_classes = len(class_names(args.dataset))
    model = build_model(cfg, n_classes).to(device)
    diffusion = GaussianDiffusion(model, cfg["diffusion"]["timesteps"], cfg["diffusion"]["p_uncond"])
    ema = EMA(model, tc["ema_decay"])
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    loader = DataLoader(TensorImages(images, labels, cfg["datasets"][args.dataset].get("hflip", tc["hflip"])), batch_size=min(tc["batch_size"], len(labels)),
                        shuffle=True, drop_last=len(labels) >= tc["batch_size"], num_workers=min(tc["num_workers"], 2))
    max_steps = args.max_steps or tc["max_steps"]
    (out / "run.json").write_text(json.dumps({"args": vars(args), "config": cfg, "n_train_images": int(len(labels)),
                                              "subset_indices": idx.tolist()}))
    step, t0, log = 0, time.time(), []
    ckpt = out / "ddpm.pt"
    if ckpt.exists():  # resume
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state["model"])
        ema.shadow.load_state_dict(state["ema"])
        opt.load_state_dict(state["opt"])
        step = int(state["step"])
        print(f"resumed at step {step}", flush=True)

    def save() -> None:
        torch.save({"model": model.state_dict(), "ema": ema.shadow.state_dict(), "opt": opt.state_dict(),
                    "step": step, "num_classes": n_classes}, ckpt)

    while step < max_steps and time.time() - t0 < args.time_limit_s:
        for x, y in loader:
            loss = train_step(diffusion, opt, x.to(device), y.to(device), ema, tc["grad_clip"], tc["amp"])
            step += 1
            if step % 100 == 0:
                log.append({"step": step, "loss": loss, "elapsed_s": round(time.time() - t0, 1)})
                print(log[-1], flush=True)
            if step % tc["checkpoint_every"] == 0 or step == max_steps:
                save()
            if step >= max_steps or time.time() - t0 >= args.time_limit_s:
                break
    save()
    (out / "train_log.json").write_text(json.dumps(log))


if __name__ == "__main__":
    main()
