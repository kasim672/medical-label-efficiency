# Research plan

Status: plan written on 2026-11-30. No experiment has been run and no result exists. The design choices and decision rules are fixed in `experimental_protocol.md`. The background is in `literature_review.md`.

## Aim

Measure how much retinal, biomedical and general self-supervised foundation models improve retinal grading and skin-lesion classification over ImageNet transfer when labels are few and classes are imbalanced. Test whether their explanations are faithful to the model, and whether label-fair generative augmentation helps minority classes.

## Duration and effort

Five months of part-time work by one person, with a fallback to a three-month core. Hardware: one RTX 4060 with 8 GB of memory, shared with other jobs.

### Compute estimate

Source: throughput measured on random tensors at 224 x 224 (30 or fewer steps per model) and recorded in `results/benchmarks/` and `model_card.md`. The estimates apply the step rule of the protocol (effective batch 32, `clip(30 * ceil(n / 32), 300, 6000)` steps, giving 300, 300, 300, 1,020 steps for RetinaMNIST and 300, 330, 660, 6,000 for DermaMNIST at 1, 5, 10, 100 %). They are lower bounds: they ignore data loading, evaluation and any slowdown from a shared GPU.

| Model | Fine-tune throughput (img/s) | Cross-entropy sweep, 3 seeds (h) | Loss variants at 1 % and 10 %, 3 seeds (h) |
| --- | ---: | ---: | ---: |
| ResNet-50 (ImageNet) | 290 | 0.85 | 0.29 |
| ViT-S/16 (ImageNet) | 430 | 0.57 | 0.19 |
| DINOv2 ViT-S/14 | 310 | 0.79 | 0.27 |
| DINOv2 ViT-B/14 | 110 | 2.24 | 0.76 |
| BiomedCLIP ViT-B/16 | 150 | 1.64 | 0.56 |
| RETFound ViT-L/16 (micro-batch 8, gradient checkpointing, peak 6.09 GB) | 27.5 | 8.92 | 3.02 |
| Total | | 15.0 | 5.1 |

- Fine-tuning: about 20 GPU hours.
- Interpretability (100 images per dataset, 2 explanation methods, 3 random orders, 392 forward passes per curve pair, 10 % and 100 % fractions, 3 seeds, 6 models): about 8 GPU hours, from the measured inference throughput.
- Generators: 18 diffusion models (2 datasets x 2 fractions x 3 seeds for the label-fair regime, plus 2 datasets x 3 seeds for the upper bound), each about 2.0 h at 20,000 steps (176.8 images/s in bfloat16): about 36 GPU hours. This is the largest item. Cutting the step budget for the 1 % fraction, where the generator has 11 or 71 training images, is a likely amendment and is not yet decided. Sampling time was not measured.
- Linear probes: feature extraction for 11,615 images per model takes under a minute per model at the measured extraction speeds. The logistic regressions run on the CPU.
- Learning-rate search (3 rates, fraction 1.0, seed 0, protocol amendment A3): on RetinaMNIST only, 97,920 images per encoder, about 0.7 h for the five encoders without RETFound (2,425 s) and about 1.0 h for RETFound (3,561 s). Repeating it on DermaMNIST would add about 4.0 h for the five encoders. This is not included in the totals below.
- Total: about 65 GPU hours, which is about 400 jobs if each job is limited to 10 minutes and resumable.


## Phases

### Month 1: data, audit and infrastructure

- The data interface, the label subsets (JSON in `data/splits/`), the model registry, the metric code and the generative and interpretability modules exist with unit tests. This month integrates them and runs them on real batches.
- Run the data audit of protocol section 3: class counts, checksums, nearest-neighbour similarity between validation or test images and training images.
- Obtain model weights through the project download tools. The retinal model needs a login and acceptance of its conditions on the hosting site. This step is a dependency that cannot be automated.
- Repeat the throughput and memory measurement on real batches, since the existing numbers use random tensors. Confirm whether the retinal ViT-large fits in full fine-tuning on a shared GPU or needs the low-rank fallback.
- Deliverable: integrated, tested pipeline, audit report with its distributions, cost table from real batches.

### Month 2: frozen-backbone baselines

- Extract and cache features for all models, splits and sizes. Fit the linear probes for all fractions and seeds.
- Test hypotheses H1 to H3 and produce the label-efficiency curves and the labels-to-reach table.
- Deliverable: result tables with seed spread and bootstrap intervals, first figure set, short written summary including every null result.

### Month 3: fine-tuning and imbalance

- Fine-tune the five primary models. Select the learning rate on the 100 % fraction only, then freeze it.
- Run the class-balanced loss variants at 1 % and 10 %.
- Compute calibration measures with the binning stated.
- Deliverable: linear-probe against fine-tuning comparison, per-class recall tables, reliability diagrams.
- Checkpoint for the three-month core: if time is short, stop here and write up. The core answers the first question and part of the third.

### Month 4: interpretability

- Compute Grad-CAM and attention rollout for the fine-tuned models, the deletion and insertion curves with their random baselines, and the randomisation checks.
- Deliverable: faithfulness tables, example figures chosen by a fixed rule, a statement of which explanation methods pass the sanity check for which model.
- Optional, only with a separate decision on download budget: lesion-mask overlap on a matched subset of skin images.

### Month 5: generative augmentation and write-up

- Train the class-conditional diffusion models for the label-fair regime (1 % and 10 % labels) and, as an upper bound, for the full training split. Generate images, run the memorisation check and the per-class KID.
- Train the classifier arms of protocol section 11 and test hypothesis H4.
- Write the report. Update the repository documentation so that it states which results exist, and which analyses were exploratory.

## Risks and mitigations

| Risk | Effect | Mitigation |
| --- | --- | --- |
| Retinal model weights are gated, and the file (3.95 GB) exceeds the download cap used for this work | Month 2 and 3 rows for that model are missing; H1 and H3 cannot be tested | Run all other models first. Mark the rows "not run". Do not substitute another model. The deferral row lists the manual steps |
| Leakage between training and test images (several images per patient or lesion) | Inflated scores, especially for fine-tuning | Audit in month 1. Report results on the full and the filtered test set |
| Very small training subsets at 1 % (1 to 5 images in some classes) | Large seed variance | Three seeds, spread reported, no ranking from 1 % alone |
| 8 GB of GPU memory is too small for full fine-tuning of the ViT-large model | The retinal model is adapted differently from the others | Low-rank fallback fixed in advance and labelled in every table |
| Diffusion models trained on 70 images memorise them | Apparent augmentation gain without new information | Nearest-neighbour check, results with and without near-copies |
| Per-class FID is not reliable at these class sizes | Misleading quality claims | KID as the primary measure, FID only on pooled classes, no clinical plausibility claim |
| Differences between models are smaller than seed noise | No ranking possible | Decision rules in the protocol require the difference to exceed the seed spread. A null result is reported |
| Licence limits (non-commercial terms on the skin data and on the retinal weights) | Limits on reuse of the outputs | Record each licence. Share code and tables, not data or weights |

## Outputs

- Code with unit tests and a documented data interface.
- Fixed label subsets and configuration files.
- Result tables and figures with uncertainty.
- A written report with a limitations section.
- No clinical claims.

## Dependencies

- Libraries in the training environment: `torch`, `timm`, `open_clip`, `medmnist`, `torchmetrics`, `torch_fidelity`, `scikit-learn`, `scipy`, `peft`. No diffusion or Grad-CAM library is installed; the code is written directly on `torch`.
- DermaMNIST at 224 x 224 (1,091,112,502 bytes) was downloaded and verified on 2026-11-30 (protocol amendment A1).
- Weights: one gated download (retinal model), several open downloads. Sizes are checked before each download.
- Inception-v3 weights for FID and KID: already cached (95.6 MB).
