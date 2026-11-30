"""Smoke tests for the generative modules. CPU only, tiny dimensions, no downloads of data."""
import numpy as np
import pytest
import torch

from src.generative.augment import (
    AugmentedTrainSet, SyntheticBank, class_counts, generate_bank, minority_classes, synthetic_targets,
)
from src.generative.ddpm import EMA, GaussianDiffusion
from src.generative.schedule import cosine_betas, make_constants
from src.generative.train import train_step
from src.generative.unet import UNet


def tiny_unet(n_classes=3, size=16):
    return UNet(n_classes, base_channels=16, channel_mults=(1, 2), num_res_blocks=1, attn_resolutions=(8,), image_size=size)


def test_cosine_schedule_monotone():
    b = cosine_betas(100)
    c = make_constants(b)
    assert b.shape == (100,) and (b > 0).all() and (b <= 0.999).all()
    assert (c.alpha_bar[1:] < c.alpha_bar[:-1]).all()
    assert c.alpha_bar[0] > 0.99 and c.alpha_bar[-1] < 1e-3


def test_unet_shapes_and_default_config_builds():
    net = tiny_unet()
    x = torch.randn(2, 3, 16, 16)
    out = net(x, torch.tensor([3, 40]), torch.tensor([0, 3]))  # label 3 is the null label
    assert out.shape == x.shape
    full = UNet(num_classes=5)  # default 64x64 configuration
    assert full(torch.randn(1, 3, 64, 64), torch.tensor([10]), torch.tensor([2])).shape == (1, 3, 64, 64)


def test_ddpm_two_steps_cpu_and_loss_finite():
    torch.manual_seed(0)
    d = GaussianDiffusion(tiny_unet(), timesteps=20, p_uncond=0.5)
    opt = torch.optim.AdamW(d.model.parameters(), lr=1e-3)
    ema = EMA(d.model, 0.9)
    x, y = torch.rand(4, 3, 16, 16) * 2 - 1, torch.tensor([0, 1, 2, 1])
    before = [p.detach().clone() for p in d.model.parameters()]
    losses = [train_step(d, opt, x, y, ema) for _ in range(2)]
    assert all(np.isfinite(losses))
    assert any(not torch.equal(a, b) for a, b in zip(before, d.model.parameters()))
    grads = [p.grad for p in d.model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_sampler_range_shape_and_determinism():
    d = GaussianDiffusion(tiny_unet(), timesteps=20)
    y = torch.tensor([0, 2])
    g1, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    a = d.sample(y, 16, guidance=2.0, steps=5, generator=g1)
    b = d.sample(y, 16, guidance=2.0, steps=5, generator=g2)
    assert a.shape == (2, 3, 16, 16) and a.min() >= -1 and a.max() <= 1
    assert torch.equal(a, b)
    d.sample(y, 16, guidance=1.0, steps=20, eta=1.0)  # full-length stochastic path


def test_sampler_restores_train_mode():
    d = GaussianDiffusion(tiny_unet(), timesteps=10)
    d.model.train()
    d.sample(torch.tensor([0]), 16, steps=2)
    assert d.model.training


def test_minority_and_targets():
    counts = np.array([486, 128, 206, 194, 66])  # RetinaMNIST train class counts from the committed split file
    minority = minority_classes(counts)
    assert minority == [1, 4]
    t = synthetic_targets(counts, minority, max_ratio=5.0)
    assert t == {1: 358, 4: 330}  # min(486 - n, 5 * n)


class _Base:
    def __init__(self, split, n=10):
        self.split, self.labels = split, np.arange(n) % 3

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        from PIL import Image
        return Image.new("RGB", (16, 16)), int(self.labels[i]), {"image_id": str(i)}


def _bank(source=None):
    return SyntheticBank(np.zeros((4, 16, 16, 3), np.uint8), np.array([1, 1, 2, 2]), source or {"seed": 0})


@pytest.mark.parametrize("split", ["val", "test"])
def test_augmentation_refuses_non_train_splits(split):
    with pytest.raises(ValueError, match="train split"):
        AugmentedTrainSet(_Base(split), [0, 1], _bank())


def test_augmented_train_set_contents_and_provenance():
    ds = AugmentedTrainSet(_Base("train"), [0, 1, 2], _bank(), size=32, expected_subset={"seed": 0})
    assert len(ds) == 7
    img, lab, meta = ds[4]
    assert img.size == (32, 32) and lab == 1 and meta["is_synthetic"]
    assert ds[0][2]["is_synthetic"] is False
    with pytest.raises(ValueError, match="provenance"):
        AugmentedTrainSet(_Base("train"), [0], _bank(), expected_subset={"seed": 1})


def test_bank_roundtrip(tmp_path):
    b = _bank({"dataset": "x", "seed": 2})
    b.save(tmp_path / "b.npz")
    r = SyntheticBank.load(tmp_path / "b.npz")
    assert np.array_equal(r.images, b.images) and r.source == b.source


def test_generate_bank_counts():
    d = GaussianDiffusion(tiny_unet(), timesteps=10)
    bank = generate_bank(d, {1: 3, 2: 2}, torch.device("cpu"), image_size=16, steps=2, batch_size=2)
    assert bank.images.shape == (5, 16, 16, 3) and bank.images.dtype == np.uint8
    assert class_counts(bank.labels, 3).tolist() == [0, 3, 2]


def test_fid_kid_runs_with_cached_inception_weights():
    pytest.importorskip("torch_fidelity")
    from src.generative.metrics import fid_kid

    rng = np.random.default_rng(0)
    real = rng.integers(0, 255, (8, 3, 32, 32), dtype=np.uint8)
    fake = rng.integers(0, 255, (8, 3, 32, 32), dtype=np.uint8)
    with pytest.warns(UserWarning, match="biased"):
        out = fid_kid(real, fake, device=torch.device("cpu"), feature=64, kid_subset_size=4, kid_subsets=3, batch_size=4)
    assert np.isfinite(out["fid"]) and np.isfinite(out["kid_mean"]) and out["n_real"] == 8
