"""Model-parameter randomisation sanity check (Adebayo et al., 2018), protocol section 9."""
from __future__ import annotations

import copy

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn

SANITY_THRESHOLD = 0.5   # convention: median Spearman correlation above this fails the check


def _reinit(module: nn.Module, generator: torch.Generator) -> None:
    """Re-initialise one module (not its children). Direct parameters of modules without ``reset_parameters``
    (class token, position embedding) get N(0, 0.02^2)."""
    if hasattr(module, "reset_parameters"):
        module.reset_parameters()
    else:
        with torch.no_grad():
            for p in module.parameters(recurse=False):
                if p.ndim >= 2:
                    p.copy_(torch.randn(p.shape, generator=generator) * 0.02)


def randomise_all(model: nn.Module, seed: int = 0) -> nn.Module:
    """Copy of ``model`` with every parameter re-initialised."""
    out = copy.deepcopy(model)
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    for m in out.modules():
        _reinit(m, g)
    return out


def randomise_top_down(model: nn.Module, blocks: list[nn.Module], n_top: int, seed: int = 0) -> nn.Module:
    """Cascading randomisation: copy of ``model`` where the head and the last ``n_top`` of ``blocks`` (given as
    modules of the ORIGINAL model, in forward order) are re-initialised."""
    out = copy.deepcopy(model)
    names = {id(b): n for n, b in model.named_modules()}
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    targets = [names[id(b)] for b in blocks[len(blocks) - n_top:]] if n_top else []
    for n, m in out.named_modules():
        if n in targets or n == "head" or n.endswith(".head"):
            for sub in m.modules():
                _reinit(sub, g)
    return out


def rank_correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    """Spearman rank correlation between two saliency maps (any shape); nan for constant maps."""
    x, y = a.flatten().float().cpu().numpy(), b.flatten().float().cpu().numpy()
    if x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(spearmanr(x, y).statistic)


def fails_sanity_check(correlations: list[float], threshold: float = SANITY_THRESHOLD) -> bool:
    """True when the median correlation is above the threshold (the explanation barely depends on the weights)."""
    return bool(np.nanmedian(correlations) > threshold)
