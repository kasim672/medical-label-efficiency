# Reproducibility

## Environment

- Python 3.11. PyTorch 2.11.0 and torchvision 0.26.0 are installed separately: the CUDA 12.8 wheel for local GPU work, the CPU wheel in CI. Other pinned packages are in `requirements.txt`.
- Local hardware for the measurements: NVIDIA GeForce RTX 4060 8 GB, 16 CPU cores, about 12 GB free RAM. The repository also runs its tests on CPU.
- DataLoader workers: at most 2.

```bash
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Data

```bash
python scripts/download_data.py        # RetinaMNIST 64 and 224, DermaMNIST 64, 128 and 224 (about 1.7 GB, MD5 checked)
python -m src.data.verify --datasets retinamnist --sizes 64 224 --out data/verification_report_retinamnist.json
python -m src.data.verify --datasets dermamnist --sizes 64 128 --out data/verification_report_dermamnist.json
python -m src.data.verify --datasets dermamnist --sizes 224 --out data/verification_report_dermamnist_224.json
python -m src.data.make_splits --root data
```

`dermamnist_224.npz` is 1,091,112,502 bytes (MD5 8974907d8e169bef5f5b96bc506ae45d). Building its `.npy` cache takes about 1.4 GB of disk, and its training array about 1.05 GB of RAM (run with a memory limit as needed). The cache is memory-mapped at training time. Keep at least 4 GB of disk free.

The label subsets in `data/splits/` are committed. A test compares the committed subsets with the real labels when the data are present, and subset generation is deterministic for a given seed.

## Model weights

Downloaded from the Hugging Face hub on first use: the four timm models and BiomedCLIP (about 1.4 GB). Run offline afterwards with `HF_HUB_OFFLINE=1`. FID and KID need the Inception-v3 weights of torch-fidelity (95.6 MB, sha256 6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2), downloaded to the torch hub cache on first use.

RETFound (3.95 GB, gated):

1. Create a Hugging Face account and open https://huggingface.co/YukunZhou/RETFound_mae_natureCFP.
2. Accept the terms and run `huggingface-cli login`.
3. Download `RETFound_mae_natureCFP.pth` by hand.
4. Pass `--weights /path/RETFound_mae_natureCFP.pth` to the run scripts.

Without this file every run script prints a `SKIP` line for RETFound and continues with the other encoders.

## Tests

```bash
python -m pytest -q
```

Markers: `data` (needs downloaded files), `gpu` (needs CUDA), `integration`. Tests that need data, weights or a GPU skip with a stated reason. `docs/test_output.txt` holds the output of the last full run.

## Experiments

Commands are in the README. Each run writes its configuration, seed, library versions and data checksums next to its metrics. Fine-tuning writes `last.pt` to the checkpoint directory, and `test_metrics.json` and `test_probs.npz` to the output directory. Learning rate: run `--lr-search` once per encoder at fraction 1.0 and seed 0, then pass the chosen value with `--lr`. Large outputs belong outside the repository and are git-ignored.

## Determinism

Subsets are seeded and deterministic. GPU kernels (bf16 autocast, attention) are not bit-for-bit reproducible, so small differences between repeated runs are expected and are why three seeds are used.

## Status of the entry points

The parts of `run_probe.py` and `run_finetune.py` are covered by unit tests on synthetic data, and `python scripts/smoke_test.py --stage all` (feature extraction on 8 real images, 2 fine-tuning steps, 2 DDPM steps on 8 real 64 x 64 images) prints `SMOKE_OK` with finite losses. Smoke-test numbers are not results. The interpretability driver (`src.interpret.run_interpret`), the augmentation-arm driver (`src.train.run_augmentation`) and the paired comparison (`src.eval.compare`) are covered by tests on synthetic data and tiny models. The RETFound skip is tested for `run_probe` and `run_finetune`.
