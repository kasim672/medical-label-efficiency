"""The run drivers skip RETFound cleanly when its gated weights are absent."""
import sys

import pytest

from src.models.registry import missing_weights_reason


def test_reason_for_missing_and_absent_file(tmp_path):
    assert "not provided" in missing_weights_reason("retfound_vitl16", None)
    assert "not found" in missing_weights_reason("retfound_vitl16", str(tmp_path / "none.pth"))
    present = tmp_path / "w.pth"
    present.write_bytes(b"x")
    assert missing_weights_reason("retfound_vitl16", str(present)) is None


def test_open_backbones_are_never_skipped():
    for name in ("resnet50_in1k", "vits16_in21k", "dinov2_vits14", "dinov2_vitb14", "biomedclip_vitb16"):
        assert missing_weights_reason(name, None) is None


def test_unknown_backbone_raises():
    with pytest.raises(KeyError):
        missing_weights_reason("no_such_model", None)


def test_finetune_driver_skips(monkeypatch, capsys, tmp_path):
    from src.train import run_finetune
    monkeypatch.setattr(sys, "argv", ["run_finetune", "--backbone", "retfound_vitl16", "--dataset", "retinamnist",
                                      "--fraction", "0.1", "--lr", "1e-4", "--device", "cpu",
                                      "--checkpoint-dir", str(tmp_path / "c"), "--output-dir", str(tmp_path / "o")])
    run_finetune.main()
    assert "SKIP" in capsys.readouterr().out
    assert not (tmp_path / "o").exists()


def test_probe_driver_skips(monkeypatch, capsys, tmp_path):
    from src.train import run_probe
    monkeypatch.setattr(sys, "argv", ["run_probe", "--backbones", "retfound_vitl16", "--device", "cpu",
                                      "--checkpoint-dir", str(tmp_path / "c"), "--output-dir", str(tmp_path / "o")])
    run_probe.main()
    assert "SKIP" in capsys.readouterr().out
    assert not (tmp_path / "o").exists()
