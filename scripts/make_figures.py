"""Data and encoder-attention figures. Everything is computed from the local data files; no model is trained.

  python scripts/make_figures.py --figures all
Figures: class_distribution, sample_grids, subset_sizes, ham10000_leakage, attention_rollout.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.leakage import DX_ORDER, lesion_statistics, simulate_image_level_split  # noqa: E402
from src.data.medmnist_data import (SPLITS, class_names, get_dataset, load_label_subsets, load_labels,  # noqa: E402
                                    splits_path, subset_class_counts)

OUT = Path("figures")
DATASETS = {"retinamnist": "RetinaMNIST (DeepDRiD, grades 0 to 4)", "dermamnist": "DermaMNIST (HAM10000)"}
SHORT = {"retinamnist": [str(i) for i in range(5)], "dermamnist": ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]}
SIZE = 224


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


def class_distribution() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    table = {}
    for ax, (name, title) in zip(axes, DATASETS.items()):
        k = len(class_names(name))
        counts = {s: np.bincount(load_labels(name, s, SIZE), minlength=k) for s in SPLITS}
        table[name] = {s: c.tolist() for s, c in counts.items()}
        w = 0.27
        for j, s in enumerate(SPLITS):
            ax.bar(np.arange(k) + (j - 1) * w, counts[s], w, label=f"{s} (n={counts[s].sum()})")
        ax.set_xticks(range(k)); ax.set_xticklabels(SHORT[name]); ax.set_yscale("log")
        ax.set_xlabel("class"); ax.set_ylabel("images (log scale)"); ax.set_title(title, fontsize=9); ax.legend(fontsize=7)
    save(fig, "class_distribution")
    (OUT / "class_distribution.json").write_text(json.dumps(table, indent=1))


def sample_grids(n_per_class: int = 5, seed: int = 0) -> None:
    for name, title in DATASETS.items():
        ds = get_dataset(name, "train", size=SIZE)
        labels, k = ds.labels, len(class_names(name))
        rng = np.random.default_rng(seed)
        fig, axes = plt.subplots(k, n_per_class, figsize=(1.6 * n_per_class, 1.6 * k))
        for c in range(k):
            idx = rng.choice(np.flatnonzero(labels == c), size=min(n_per_class, int((labels == c).sum())), replace=False)
            for j in range(n_per_class):
                ax = axes[c, j]; ax.axis("off")
                if j < len(idx):
                    ax.imshow(np.asarray(ds.images[idx[j]]))
                if j == 0:
                    ax.text(-0.08, 0.5, SHORT[name][c], transform=ax.transAxes, ha="right", va="center", fontsize=8)
        fig.suptitle(f"{title}: training split, random images per class (seed {seed})", fontsize=9)
        save(fig, f"sample_grid_{name}")


def subset_sizes() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    rows = {}
    for ax, (name, title) in zip(axes, DATASETS.items()):
        labels = load_labels(name, "train", SIZE)
        subs = load_label_subsets(splits_path(name))["seed_0"]
        k = len(class_names(name))
        fracs = sorted(subs, key=float)
        bottom = np.zeros(len(fracs))
        for c in range(k):
            vals = np.array([subset_class_counts(labels, subs[f][:], k)[c] for f in fracs])
            ax.bar(range(len(fracs)), vals, bottom=bottom, label=SHORT[name][c]); bottom += vals
        for i, f in enumerate(fracs):
            ax.text(i, bottom[i], str(int(bottom[i])), ha="center", va="bottom", fontsize=8)
        ax.set_yscale("log"); ax.set_xticks(range(len(fracs))); ax.set_xticklabels([f"{float(f)*100:g} %" for f in fracs])
        ax.set_xlabel("label fraction of the official training split"); ax.set_ylabel("labelled images (log scale)")
        ax.set_title(title + ", seed 0", fontsize=9); ax.legend(fontsize=6, ncol=2)
        rows[name] = {f: int(b) for f, b in zip(fracs, bottom)}
    save(fig, "label_subset_sizes")
    (OUT / "label_subset_sizes.json").write_text(json.dumps(rows, indent=1))


def ham10000_leakage(meta_path: str = "data/external/HAM10000_metadata.tab") -> None:
    meta = pd.read_csv(meta_path, sep="\t")
    st = lesion_statistics(meta)
    sim = simulate_image_level_split(meta)
    per = meta.groupby("lesion_id").size().value_counts().sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].bar(per.index.astype(str), per.values)
    for x, v in zip(per.index.astype(str), per.values):
        axes[0].text(x, v, str(v), ha="center", va="bottom", fontsize=7)
    axes[0].set_xlabel("images per lesion"); axes[0].set_ylabel("lesions")
    axes[0].set_title(f"HAM10000: {st['n_unique_lesions']} lesions, {st['n_images']} images;\n"
                      f"{st['share_images_in_multi_image_lesions']*100:.1f} % of images belong to multi-image lesions", fontsize=8)
    m, s = sim["share_of_test_images_with_lesion_in_train_mean"], sim["share_of_test_images_with_lesion_in_train_std"]
    axes[1].bar(["test", "validation"], [m * 100, sim["share_of_val_images_with_lesion_in_train_mean"] * 100],
                yerr=[s * 100, 0], capsize=4)
    axes[1].set_ylabel("images whose lesion also has a training image (%)")
    axes[1].set_title(f"Simulation: random image-level split 0.7/0.1/0.2, {sim['n_draws']} draws\n"
                      "(not the official DermaMNIST split, whose lesion ids are not released)", fontsize=8)
    save(fig, "ham10000_lesion_multiplicity_and_simulated_leakage")
    (OUT / "ham10000_leakage.json").write_text(json.dumps({"lesion_statistics": st, "simulation": sim}, indent=1))


def attention_rollout(n: int = 4, seed: int = 0) -> None:
    import torch
    from src.interpret import build_explainable, explain
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, tf = build_explainable("dinov2_vits14", 2)
    model.to(dev)
    fig, axes = plt.subplots(4, n, figsize=(2.0 * n, 8.4))
    rows = []
    for r, name in enumerate(("retinamnist", "dermamnist")):
        ds = get_dataset(name, "test", size=SIZE)
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(ds), size=n, replace=False)
        x = torch.stack([tf(ds[int(i)][0]) for i in idx]).to(dev)
        with torch.no_grad():
            maps = explain(model, x, "rollout").cpu().numpy()
        for j, i in enumerate(idx):
            img = np.asarray(ds.images[int(i)])
            a, b = axes[2 * r, j], axes[2 * r + 1, j]
            a.imshow(img); a.axis("off"); a.set_title(f"{name[:-5]} test #{int(i)}", fontsize=7)
            b.imshow(img); b.imshow(maps[j], cmap="jet", alpha=0.45); b.axis("off")
            rows.append({"dataset": name, "test_index": int(i), "label": int(ds.labels[int(i)])})
    fig.suptitle("DINOv2 ViT-S/14 attention rollout: pretrained encoder attention, no task training\n"
                 "(random images, seed 0; no claim about clinically relevant regions. Isolated hot patches may be\n high-norm artefact tokens of DINOv2 without registers: UNVERIFIED)", fontsize=8)
    save(fig, "attention_rollout_dinov2_vits14")
    (OUT / "attention_rollout_images.json").write_text(json.dumps(rows, indent=1))


FUNCS = {"class_distribution": class_distribution, "sample_grids": sample_grids, "subset_sizes": subset_sizes,
         "ham10000_leakage": ham10000_leakage, "attention_rollout": attention_rollout}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", nargs="+", default=["all"], choices=["all", *FUNCS])
    a = ap.parse_args()
    for k, fn in FUNCS.items():
        if "all" in a.figures or k in a.figures:
            fn()
