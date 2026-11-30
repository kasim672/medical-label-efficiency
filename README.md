# Label-efficient retinal grading and skin-lesion classification with pretrained image encoders

[![tests](https://github.com/kasim672/medical-label-efficiency/actions/workflows/tests.yml/badge.svg)](https://github.com/kasim672/medical-label-efficiency/actions/workflows/tests.yml)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)
[![python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
![status: pipeline and protocol, no experiments run](https://img.shields.io/badge/status-pipeline%20and%20protocol%2C%20no%20experiments%20run-orange)

This repository prepares a controlled comparison of pretrained image encoders on two small medical image classification tasks: diabetic retinopathy grading (RetinaMNIST) and skin-lesion classification (DermaMNIST). Each encoder is evaluated with a linear probe and with full fine-tuning on 1 %, 5 %, 10 % and 100 % of the training labels. The repository also contains a class-conditional diffusion model for label-fair augmentation of minority classes, a driver for the four augmentation arms of hypothesis H4, and saliency tools (Grad-CAM, attention rollout) with deletion and insertion faithfulness tests. The data pipeline, models, evaluation code and drivers are implemented and tested. No experiment has been run, so no results are reported.

## At a glance

| | |
|---|---|
| Research question | How much do domain-specific and general foundation encoders improve over ImageNet transfer when only 1 to 10 % of the training labels are used? Does label-fair generative augmentation help minority classes? |
| Data | RetinaMNIST (1,080 / 120 / 400 images, 5 grades) and DermaMNIST (7,007 / 1,003 / 2,005 images, 7 classes), MedMNIST+ v3.0 |
| Methods | Linear probe and full fine-tuning of ResNet-50, ViT-S/16, DINOv2 ViT-S/14 and ViT-B/14, BiomedCLIP and RETFound; class-conditional DDPM augmentation; Grad-CAM and attention rollout |
| Status | Pipeline, models, evaluation code, protocol and the H4 augmentation driver are implemented and tested. No experiment has been run. RETFound weights are not available locally. |
| Hardware used | Development and throughput measurements on one NVIDIA RTX 4060 8 GB laptop GPU. The planned core runs target the same GPU (about 24 GPU hours) |

![Class counts per split](figures/class_distribution.png)

Figure: images per class in the official train, validation and test splits of both datasets (log axis). The imbalance (7.4 to 1 for RetinaMNIST, 58.7 to 1 for DermaMNIST) is the main reason for using label-fair subsets and balanced-accuracy as the primary metric.

## Contents

1. [Quick start](#quick-start)
2. [Research questions and pre-registered hypotheses](#1-research-questions-and-pre-registered-hypotheses)
3. [Motivation](#2-motivation)
4. [What this repository provides](#3-what-this-repository-provides)
5. [Data](#4-data)
6. [Methods](#5-methods)
7. [Planned experiments](#6-planned-experiments)
8. [Validity and limitations](#7-validity-and-limitations)
9. [Ethics statement](#8-ethics-statement)
10. [Reproduce](#9-reproduce)
11. [Repository structure](#10-repository-structure)
12. [References and licences](#11-references-and-licences)
13. [Citation and licence](#12-citation-and-licence)

## Quick start

```bash
git clone https://github.com/kasim672/medical-label-efficiency.git
cd medical-label-efficiency
python3.11 -m venv .venv && source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128   # CPU build: .../whl/cpu
pip install -r requirements.txt
python scripts/download_data.py                              # about 1.7 GB, verifies size and MD5
python -m pytest -q -m "not integration"                     # needs no weights or GPU; data tests skip without data
scripts/run_linear_probe.sh --backbones dinov2_vits14 --datasets retinamnist   # first experiment (E1), bash; not run yet
```

The experiment scripts are bash scripts. On Windows use WSL2, or call the Python module they wrap (`python -m src.train.run_probe --help`). Experiments are listed in [Planned experiments](#6-planned-experiments) and the full command list is in [Reproduce](#9-reproduce).

## 1. Research questions and pre-registered hypotheses

- Q1. With 1, 5, 10 and 100 % of the training labels, how much do RETFound, BiomedCLIP and DINOv2 improve retinal grading and skin-lesion classification over ImageNet transfer?
- Q2. Do the representations highlight regions that matter for the prediction? The protocol tests faithfulness of saliency maps, not clinical meaning.
- Q3. Does class-conditional generative augmentation help minority classes when the generator uses no more labels than the classifier?

| ID | Hypothesis (confirmatory) |
|---|---|
| H1 | On RetinaMNIST at 1, 5 and 10 % labels, a linear probe on RETFound features has higher balanced accuracy than a linear probe on ImageNet ViT-S/16 features (confounded with model size). |
| H2 | On both datasets at 1, 5 and 10 % labels, a linear probe on DINOv2 ViT-S/14 features has higher balanced accuracy than one on ImageNet ViT-S/16 features (size-matched). |
| H3 | On DermaMNIST, a linear probe on RETFound features does not exceed one on DINOv2 ViT-B/14 features by 0.03 balanced accuracy (domain-mismatch control). |
| H4 | At 10 % labels, label-fair synthetic images for minority classes raise macro-F1 over a class-balanced-sampling control by at least 0.02 on at least one dataset. |

All other comparisons are exploratory. Decision rules, metrics and the amendment log are in [docs/experimental_protocol.md](docs/experimental_protocol.md). H1 and H3 need the RETFound weights, which are not available locally (see Data and models).

## 2. Motivation

Medical image datasets with expert labels are small and class-imbalanced. Raghu et al. found that ImageNet transfer gave little benefit over training from scratch on two large medical tasks, while Azizi et al. reported gains from self-supervised pretraining on dermatology and chest X-ray classification. RETFound is a masked autoencoder pretrained on 904,170 colour fundus photographs and 736,442 OCT scans and is reported to need fewer labels for retinal disease tasks (Zhou et al., Nature 2023). Huix et al. compared natural-image foundation models on four medical datasets and found DINOv2 consistently better than ImageNet pretraining. These studies use different data, resolutions and protocols, so their results do not settle the ranking at 1 to 10 % of the labels on small public benchmarks. This repository defines a protocol for that setting before any run. See [docs/literature_review.md](docs/literature_review.md) for the 59 references.

## 3. What this repository provides

- `src/data`: MedMNIST+ loaders with a verified item contract, nested stratified label subsets (1, 5, 10, 100 %; seeds 0, 1, 2), checksum and count verification, and a lesion-leakage estimate for HAM10000.
- `src/models`: registry of six encoders with exact preprocessing, load verification and parameter counts.
- `src/train`: linear probe (logistic regression on frozen features), fine-tuning loop, class-balanced loss, and a throughput benchmark.
- `src/eval`: balanced accuracy, macro-F1, macro one-vs-rest AUROC, quadratic weighted kappa, expected calibration error, per-class recall, bootstrap intervals, and paired comparison between two models (`compare.py`).
- `src/generative`: class-conditional DDPM (19.41 M parameters) with classifier-free guidance, DDIM sampler, synthetic-augmentation guards, per-class KID and FID.
- `src/interpret`: Grad-CAM, attention rollout, deletion and insertion faithfulness, randomisation sanity check, patch-concept clusters, and a driver for fine-tuned checkpoints (`run_interpret.py`).
- `docs/`: literature review, research plan, pre-registered protocol, data card, model card, methodology, reproducibility notes and limitations.
- `tests/`: the test suite passes on the development machine (result in `docs/test_output.txt`). Without the data, weights and GPU, tests that need them skip with a reason.

## 4. Data

| | RetinaMNIST | DermaMNIST |
|---|---|---|
| Source | DeepDRiD fundus photographs | HAM10000 dermatoscopic images |
| Task | 5 ordinal diabetic retinopathy grades | 7 diagnostic classes |
| Split sizes (train / val / test) | 1,080 / 120 / 400 | 7,007 / 1,003 / 2,005 |
| Sizes used | 64 x 64 (generation) and 224 x 224 (classification) | 64 x 64 (generation) and 224 x 224 (classification) |
| Largest / smallest training class | 486 / 66 = 7.4 | 4,693 / 80 = 58.7 |
| Licence | CC BY 4.0 in MedMNIST; upstream DeepDRiD repository declares CC BY-SA 4.0 (treat as CC BY-SA 4.0) | CC BY-NC 4.0 (non-commercial use only) |

Source: MedMNIST+ v3.0, Zenodo record 10519652 (DOI 10.5281/zenodo.10519652). Split counts were checked against `medmnist.INFO` and file sizes and MD5 checksums against the Zenodo record by `src/data/verify.py`. Class counts, the nested subsets, licences, and the leakage analysis are in [docs/data_card.md](docs/data_card.md).

![Class counts per split](figures/class_distribution.png)

Figure: images per class in the official train, validation and test splits (log axis). Produced by `scripts/make_figures.py`. `figures/label_subset_sizes.png` shows the 1, 5 and 10 % subsets, and `figures/sample_grid_*.png` show random training images.

At 1 % labels RetinaMNIST has 11 training images and DermaMNIST has 71. Several classes then have a single image.

Leakage: HAM10000 contains several images of the same lesion (1,956 of 7,470 lesions have more than one image). If DermaMNIST was split by image, a simulation gives about 35 % of test images with a sibling image in the training set. Whether the real split is by image could not be checked. RetinaMNIST patient overlap between train and validation also could not be checked. DermaMNIST results will carry this caveat.

![HAM10000 lesion multiplicity and simulated leakage](figures/ham10000_lesion_multiplicity_and_simulated_leakage.png)

Figure: images per lesion in the HAM10000 metadata (left) and the share of test and validation images whose lesion also has a training image under a random image-level 0.7/0.1/0.2 split, 200 draws (right). It is a simulation, not the official DermaMNIST split.

![Attention rollout of the pretrained DINOv2 ViT-S/14](figures/attention_rollout_dinov2_vits14.png)

Figure: attention rollout of the pretrained DINOv2 ViT-S/14 encoder on 8 test images (4 RetinaMNIST, 4 DermaMNIST; indices and labels in `figures/attention_rollout_images.json`). The encoder has had no task training, so the maps show pretrained attention and say nothing about a trained classifier or about clinical relevance. Produced by `scripts/make_figures.py`.

## 5. Methods

```mermaid
flowchart LR
    A[MedMNIST+ npz files] --> B[verify counts and checksums]
    B --> C[nested label subsets: 1, 5, 10, 100 %, seeds 0 to 2]
    C --> D[frozen encoder features]
    C --> E[full fine-tuning]
    C --> G[class-conditional DDPM on the same subset]
    G --> H[synthetic minority images]
    H --> E
    D --> F[linear probe]
    F --> I[metrics on the test split, bootstrap intervals]
    E --> I
    E --> J[Grad-CAM, rollout, deletion and insertion]
    G --> K[KID and nearest-neighbour memorisation check]
```

### Models

Throughput was measured once per model on random tensors (20 steps, RTX 4060 8 GB, GPU shared with other jobs), so it excludes image decoding. Extraction uses fp16 at batch 128. Fine-tuning uses bf16 autocast and AdamW.

| Encoder | Parameters | Input | Weights licence | Extraction (img/s) | Fine-tune batch | Fine-tune (img/s) | Fine-tune peak VRAM (GB) |
|---|---:|---|---|---:|---:|---:|---:|
| ResNet-50 (timm `resnet50.a1_in1k`) | 23.51 M | 224 x 224 | Apache 2.0 | 1,008 | 32 | 290 | 1.89 |
| ViT-S/16 (ImageNet-21k, fine-tuned on ImageNet-1k) | 21.67 M | 224 x 224 | Apache 2.0 | 1,655 | 64 | 430 | 2.62 |
| DINOv2 ViT-S/14 | 21.63 M | 224 x 224 | Apache 2.0 | 1,130 | 64 | 310 | 3.57 |
| DINOv2 ViT-B/14 | 85.72 M | 224 x 224 | Apache 2.0 | 404 | 32 | 110 | 4.71 |
| BiomedCLIP vision tower, ViT-B/16 | 85.80 M | 224 x 224 | MIT | 574 | 32 | 150 | 3.75 |
| RETFound ViT-L/16 (random initialisation, gradient checkpointing) | about 304 M (not measured) | 224 x 224 | reported CC BY-NC 4.0, UNVERIFIED | 181 | 8 | 27.5 | 6.09 |
| Class-conditional DDPM U-Net (trained from scratch) | 19.41 M | 64 x 64 | MIT (this repository) | not measured | 64 | 177 (bf16 training) | 5.73 |

The RETFound row measures the architecture with random weights. The weights (3.95 GB, gated on Hugging Face) are not downloaded, so no RETFound result can be produced until they are obtained. Details are in [docs/model_card.md](docs/model_card.md).

### Evaluation protocol

- The test split is evaluated once per run. Model selection uses no test data.
- Metrics: balanced accuracy (primary), macro-F1, macro one-vs-rest AUROC, quadratic weighted kappa (RetinaMNIST), expected calibration error (15 equal-width bins, and equal-mass), negative log-likelihood, Brier score, temperature scaling, per-class recall and confusion matrix.
- Uncertainty: mean and standard deviation over seeds 0, 1 and 2, and a bootstrap over test images.
- Linear-probe and fine-tuning results are always reported together. Details are in [docs/methodology.md](docs/methodology.md).

Earlier differences between the code and the pre-registered protocol (checkpoint choice, augmentation, bootstrap size, faithfulness settings, DermaMNIST resolution, missing metrics) were closed on 2026-11-30 by amendments A1 to A8, before any run (protocol sections 14 and 15). Fine-tuning evaluates the last checkpoint, uses a learning rate chosen from {3e-5, 1e-4, 3e-4} on the 100 % fraction, and uses steps `clip(30 * ceil(n / 32), 300, 6000)` at effective batch 32. Bootstrap: 2,000 resamples.

## 6. Planned experiments

GPU times are lower bounds for one RTX 4060 8 GB. They multiply the measured fine-tuning throughput on random tensors by the number of images processed (protocol step rule: effective batch 32, `clip(30 * ceil(n / 32), 300, 6000)` steps per run), and ignore data loading, evaluation and GPU sharing. The estimates are in [docs/research_plan.md](docs/research_plan.md).

| Experiment | Question | Configuration | Estimated GPU time |
|---|---|---|---|
| E1 Linear probes | Q1, H1 to H3 | 6 encoders x 2 datasets x 4 fractions x 3 seeds x 2 variants = 288 fits on cached features | under 1 h of GPU for feature extraction (11,615 images per encoder at 181 to 1,655 img/s); fits run on CPU |
| E2 Fine-tuning, cross-entropy | Q1 | 6 encoders x 2 datasets x 4 fractions x 3 seeds = 144 runs | about 15 h (of which RETFound about 8.9 h) |
| E3 Loss variants | exploratory | class-balanced and focal loss at 1 % and 10 % | about 5 h (RETFound about 3.0 h) |
| E4 Interpretability | Q2 | 100 images per dataset, 2 methods, 3 random orders, 10 % and 100 % fractions | about 8 h, from inference throughput |
| E5 Generative augmentation | Q3, H4 | 18 DDPMs at 20,000 steps, then classifier arms 1 to 4 (`src/train/run_augmentation.py`; core plan: 6 DDPMs at 10,000 steps, 2 encoders x 2 datasets x 3 seeds x 4 arms = 48 runs) | about 36 h for the full set of generators (2.0 h each at 177 img/s). Core plan: 6.0 h for the generators, about 0.6 h for the 48 classifier runs (777,600 images; 0.60 h from the measured fine-tuning throughput) and about 0.1 h to sample the banks (estimate; sampling speed is not measured) |

The learning-rate search adds 3 runs per encoder at the 100 % fraction, which the table does not include.

The full protocol is about 65 GPU hours with RETFound and the generators (about 88 h with an assumed overhead factor of 1.3). Without RETFound the fine-tuning part is about 8 h shorter.

### Core plan (amendment A9 of the protocol)

The first runs use a subset of the protocol that fits about 24 GPU hours (18.0 h from the estimates, 23.4 h with the overhead factor of 1.3, which is an assumption until a real run is timed). The choices and their reasons are in amendment A9 of [docs/experimental_protocol.md](docs/experimental_protocol.md):

| Part | Core plan | Full protocol |
|---|---|---|
| Encoders for E1 to E3 | ResNet-50, ViT-S/16, DINOv2 ViT-S/14, DINOv2 ViT-B/14, BiomedCLIP | the same plus RETFound |
| Learning-rate search | RetinaMNIST only, rate frozen for DermaMNIST | each dataset |
| Interpretability (E4) | ResNet-50, ViT-S/16, DINOv2 ViT-S/14; 10 % and 100 %; seed 0 | six encoders; seeds 0 to 2 |
| Generators (E5) | 10,000 steps, label-fair, 10 % labels, 6 generators (about 1.0 h each) | 20,000 steps, 18 generators (about 2.0 h each) |
| Augmentation arms | arms 1 to 4, ViT-S/16 and DINOv2 ViT-S/14, 10 % labels | arm 5 (generator on all labels) added |

### Hypotheses that depend on RETFound

H1 and H3 need the RETFound weights, which are gated and 3.95 GB, so they are not part of the core plan and remain open (reported as "not run", not as failed). H2 and H4 do not need RETFound. Every run script skips RETFound with a `SKIP` line and exit status 0 when `--weights` is absent or the file does not exist.

### Drivers

`python -m src.interpret.run_interpret` runs the faithfulness and sanity analysis on one fine-tuned checkpoint (E4), and `python -m src.eval.compare` computes the paired difference (balanced accuracy, or macro-F1 with `--metric macro_f1` for H4), bootstrap interval and decision rule of protocol section 10 from saved test probabilities. Both are tested on synthetic data only. `python -m src.train.run_augmentation` (E5) loads a trained generator, samples a synthetic bank for the minority classes with its provenance (dataset, fraction, seed, hash of the labelled subset, generator steps, guidance, sampling steps), builds the training set of each of arms 1 to 4 (protocol section 11 and amendment A10) and trains the classifier with the fine-tuning code. It writes `test_metrics.json`, `test_probs.npz` and `arm_info.json` per run, the same metric set and layout as `run_finetune`. It refuses a bank that holds a validation or test image or comes from a generator trained on another subset, skips arm 4 with a `SKIP` line when the generator checkpoint is missing, and `--dry-run` prints the planned runs. It is tested with tiny models on synthetic data only (2-step smoke run per arm).

## 7. Validity and limitations

The main threats are listed in [docs/limitations.md](docs/limitations.md): possible image-level leakage in DermaMNIST, label noise in both datasets, the small RetinaMNIST test set (400 images), low image resolution, confounding of RETFound with model size, near-single-image classes at 1 % labels, and the fact that saliency maps are not clinical evidence.

## 8. Ethics statement

Only public, de-identified datasets are used, with no attempt to identify individuals or link records. The models are research artefacts and must not be used for diagnosis, screening or treatment decisions. No clinical claim is made, and no performance on real clinical populations is implied. Both datasets come from few sites and do not represent the global population. Skin-tone and device information is not available, so subgroup performance cannot be reported. Synthetic images derived from DermaMNIST inherit its non-commercial licence.

## 9. Reproduce

Setup with the CUDA build of PyTorch (locally) or the CPU build (CI):

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128   # CPU: .../whl/cpu
pip install -r requirements.txt
```

Download the data (about 1.7 GB including the DermaMNIST 224 x 224 file, 1.09 GB; verifies size and MD5):

```bash
python scripts/download_data.py
```

Tests (no data, weights or GPU needed; data-dependent tests skip):

```bash
python -m pytest -q -m "not integration"
```

Smoke test (2 optimisation steps on 8 real images; not a result): `python scripts/smoke_test.py --stage all`.

Experiments (not run yet; the commands are written but untested end to end):

```bash
scripts/run_linear_probe.sh --backbones dinov2_vits14 --datasets retinamnist     # E1
scripts/run_finetune.sh dinov2_vits14 retinamnist 1.0 0 ce --lr-search            # E2, learning-rate grid (fraction 1.0, seed 0)
scripts/run_finetune.sh dinov2_vits14 retinamnist 0.1 0 ce --lr <chosen>          # E2
scripts/run_finetune.sh dinov2_vits14 retinamnist 0.1 0 class_balanced --lr <chosen>  # E3
scripts/train_generative.sh retinamnist 0.1 0 outputs/generative                  # E5, generator
GEN=outputs/generative scripts/run_augmentation.sh retinamnist 0 --lr vits16_in21k=<chosen> dinov2_vits14=<chosen>   # E5, arms 1 to 4
scripts/run_augmentation.sh retinamnist 0 --dry-run                               # E5, print the planned runs
python -m src.interpret.run_interpret --backbone dinov2_vits14 --dataset retinamnist --checkpoint <run>/last.pt --output <out>.json   # E4
python -m src.eval.compare --a '<runs A>/test_probs.npz' --b '<runs B>/test_probs.npz' --ordinal   # paired comparison
python -m src.train.benchmark --steps 20                                          # throughput
```

RETFound needs manual access (without `--weights` every run script prints a `SKIP` line and continues with the other encoders): accept the terms for `YukunZhou/RETFound_mae_natureCFP` on Hugging Face, download `RETFound_mae_natureCFP.pth`, and pass `--weights`. See [docs/reproducibility.md](docs/reproducibility.md).

## 10. Repository structure

```
configs/        backbones, data, protocol, generative and interpretability settings
data/splits/    committed label-subset indices and class counts; verification and leakage reports
docs/           index (docs/README.md), literature review, plan, protocol, data card, model card, methodology, reproducibility, limitations
figures/        data, leakage and attention-rollout figures (`scripts/make_figures.py`)
results/        throughput files in results/benchmarks/ and, later, run outputs
scripts/        download, run and figure scripts
src/            data, models, train, eval, generative, interpret
tests/          unit and data-dependent tests
```

## 11. References and licences

Literature review: [docs/literature_review.md](docs/literature_review.md). Bibliography: [docs/references.bib](docs/references.bib).

Licences: code MIT. Data and model weights keep their own licences: RetinaMNIST CC BY 4.0 (MedMNIST) with upstream DeepDRiD CC BY-SA 4.0; DermaMNIST CC BY-NC 4.0; timm ResNet-50, ViT-S/16 and DINOv2 weights Apache 2.0; BiomedCLIP MIT; RETFound weights UNVERIFIED (reported as CC BY-NC 4.0, login required). Required data citations are listed in the data card.

## 12. Citation and licence

Cite this repository with [CITATION.cff](CITATION.cff). The code is released under the [MIT licence](LICENSE).
