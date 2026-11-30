"""Concept analysis: k-means on patch features with exemplar crops.

Patch tokens of a timm ViT (prefix tokens removed) are clustered with k-means.
Each cluster is a candidate concept. For each cluster the patches closest to
the centroid are returned as exemplars (image index, grid row, grid column,
and the pixel crop). ``cluster_label_table`` reports how each cluster is
distributed over image-level class labels. A cluster is a statistical group of
similar patches. Whether it matches a clinical structure has to be judged by
a qualified reader, and no clinical meaning is assigned here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch import nn

from .common import unwrap


@torch.no_grad()
def patch_features(model: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    """Patch-token features (B, P, D) and the patch grid (gh, gw) from a timm ViT."""
    vit = unwrap(model).eval()
    tokens = vit.forward_features(x)  # (B, prefix + P, D)
    npre = int(getattr(vit, "num_prefix_tokens", 1))
    grid = tuple(vit.patch_embed.grid_size)
    patches = tokens[:, npre:]
    if patches.shape[1] != grid[0] * grid[1]:
        raise ValueError(f"expected {grid[0] * grid[1]} patch tokens, got {patches.shape[1]}")
    return patches, (int(grid[0]), int(grid[1]))


@dataclass
class ConceptResult:
    centroids: np.ndarray            # (k, D)
    assignments: np.ndarray          # (N_images, P) cluster id per patch
    grid: tuple[int, int]
    exemplars: dict[int, list[tuple[int, int, int]]]  # cluster -> [(image, row, col)]


def cluster_patches(feats: np.ndarray, grid: tuple[int, int], k: int = 8, n_exemplars: int = 6, seed: int = 0,
                    l2_normalise: bool = True) -> ConceptResult:
    """k-means over all patches. ``feats``: (N_images, P, D)."""
    from sklearn.cluster import KMeans

    n, p, d = feats.shape
    flat = feats.reshape(n * p, d).astype(np.float32)
    if l2_normalise:
        flat = flat / np.clip(np.linalg.norm(flat, axis=1, keepdims=True), 1e-8, None)
    if len(flat) < k:
        raise ValueError(f"{len(flat)} patches is fewer than k={k}")
    km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(flat)
    dist = np.linalg.norm(flat - km.cluster_centers_[km.labels_], axis=1)
    exemplars: dict[int, list[tuple[int, int, int]]] = {}
    for c in range(k):
        members = np.flatnonzero(km.labels_ == c)
        best = members[np.argsort(dist[members])[:n_exemplars]]
        exemplars[c] = [(int(i // p), int((i % p) // grid[1]), int(i % grid[1])) for i in best]
    return ConceptResult(km.cluster_centers_, km.labels_.reshape(n, p), grid, exemplars)


def exemplar_crops(images: torch.Tensor, result: ConceptResult, cluster: int, margin: int = 0) -> list[torch.Tensor]:
    """Pixel crops (C, h, w) for the exemplars of one cluster. ``images``: (N, C, H, W)."""
    _, _, hh, ww = images.shape
    ph, pw = hh // result.grid[0], ww // result.grid[1]
    crops = []
    for i, r, c in result.exemplars[cluster]:
        y0, x0 = max(0, r * ph - margin), max(0, c * pw - margin)
        crops.append(images[i, :, y0 : min(hh, (r + 1) * ph + margin), x0 : min(ww, (c + 1) * pw + margin)])
    return crops


def cluster_label_table(result: ConceptResult, image_labels: np.ndarray, n_classes: int) -> np.ndarray:
    """(k, n_classes) share of each cluster's patches that come from images of each class (rows sum to 1)."""
    k = result.centroids.shape[0]
    table = np.zeros((k, n_classes))
    for img, lab in enumerate(np.asarray(image_labels)):
        table[:, lab] += np.bincount(result.assignments[img], minlength=k)
    return table / np.clip(table.sum(1, keepdims=True), 1, None)
