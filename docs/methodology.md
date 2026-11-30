# Methodology

This document describes what the code does. The pre-registered design, hypotheses and decision rules are in `experimental_protocol.md`, which takes precedence where the two differ. Where code and protocol differ, section 15 of the protocol lists the difference and the amendment log records how it was closed.

No experiment has been run.

## 1. Data and label subsets

- Datasets: RetinaMNIST and DermaMNIST from MedMNIST+ v3.0 at 224 x 224 (classification) and 64 x 64 (generative experiments), with the official train, validation and test splits.
- `src/data/medmnist_data.py::make_label_subsets`: for each seed and class, one random permutation of that class's training indices. A fraction f takes the first `max(1, round(f * n_class))` indices of each class. Subsets are therefore stratified, contain at least one image per class, and are nested across fractions for a seed. Fractions 1 %, 5 %, 10 % and 100 %, seeds 0, 1, 2. Index files are in `data/splits/`.
- The test split is never subsampled. A validation subset with the same fraction and seed (same construction, at least one image per class) is used for logging, temperature scaling and an optional secondary checkpoint selection, which is labelled as using more labels than the fraction. The full validation split is used only for the learning-rate search at fraction 1.0 and for the "optimistic" temperature scaling (protocol amendment A2).
- `src/data/verify.py` checks file size, MD5, split counts, per-class counts and exact duplicates. `src/data/leakage.py` estimates lesion-level leakage from the HAM10000 metadata table (aggregate statistics only).

## 2. Encoders and features

- `src/models/registry.py` builds six encoders from `configs/backbones.yaml` with each model's own mean, standard deviation and interpolation, no centre crop.
- Linear-probe features are the encoder output before any projection head: the class token after the final norm for ViTs, global average pooling for ResNet-50, the 768-dimensional trunk output for BiomedCLIP, and mean-pooled patch tokens with LayerNorm for RETFound.
- Features are extracted once per model and split without augmentation.

## 3. Linear probe

- Multinomial logistic regression on features standardised with the mean and standard deviation of the labelled subset.
- L-BFGS, at most 1,000 iterations, C = 1.0 fixed in the primary analysis. Secondary analysis: C in {0.01, 0.1, 1, 10} chosen on the same-fraction validation subset (`select_C`), labelled as using more labels than the fraction.
- Variants: unweighted and class-weighted by inverse class frequency.

## 4. Fine-tuning

- All weights trainable, AdamW (betas 0.9 and 0.999, weight decay 0.05), cosine schedule with 10 % linear warm-up, bf16 autocast, effective batch 32 by gradient accumulation, layer-wise learning-rate decay 0.75 for ViTs.
- Steps: `clip(30 * ceil(n_train / 32), 300, 6000)`, fixed by the subset size. The last checkpoint is evaluated (`last.pt`); there is no early stopping.
- Base learning rate: one value per encoder from {3e-5, 1e-4, 3e-4}, chosen with `--lr-search` at fraction 1.0 and seed 0 on the full validation split, then frozen.
- Augmentation: random resized crop (scale 0.7 to 1.0), colour jitter 0.1; no flips for RetinaMNIST (fixed fundus layout), horizontal and vertical flips for DermaMNIST.
- Losses: cross-entropy, class-balanced cross-entropy (effective number of samples, beta 0.999, Cui et al., 2019), and focal loss with class-balanced weights (gamma 2).
- The test split is evaluated once per run. A second run into the same output directory raises an error.
- RETFound ViT-L is fine-tuned with micro-batch 8 and gradient checkpointing (peak 6.09 GB on random tensors). If that does not fit in a real run, LoRA with rank 16 is used and every such row is labelled.

## 5. Metrics

`src/eval/metrics.py`, tested against scikit-learn:

- balanced accuracy, macro-F1, macro one-vs-rest AUROC, quadratic weighted kappa, and the kappa of the expected-grade prediction (RetinaMNIST);
- expected calibration error with 15 equal-width bins and with equal-mass bins, negative log-likelihood, Brier score;
- temperature scaling fitted on the same-fraction validation subset (primary) and on the full validation split (labelled optimistic);
- per-class recall and confusion matrix;
- percentile bootstrap over test images, 2,000 resamples, one index matrix shared across models and seeds (`bootstrap_ci`, `bootstrap_seed_mean` for the seed mean and paired differences);
- `src/eval/compare.py`: paired difference in balanced accuracy between two models from saved `test_probs.npz` files, with the bootstrap interval, the larger seed standard deviation and the support rule of protocol section 10;
- `labels_to_reach`: label-efficiency interpolation in log(number of training images).

## 6. Generative augmentation

- `src/generative`: class-conditional DDPM at 64 x 64 with classifier-free guidance and a strided DDIM sampler. One model per dataset, fraction and seed, trained on the labelled subset only, so that the generator uses no label that the classifier lacks.
- Minority classes are those with fewer labelled images than the median class. The synthetic count per class is `min(largest_count - n, 5 * n)`.
- `AugmentedTrainSet` refuses to wrap any split other than train and checks the provenance of the synthetic bank.
- Quality: per-class KID with Inception-v3 features, FID on pooled classes only, nearest-neighbour memorisation check.

## 7. Interpretability

- `src/interpret`: Grad-CAM (ResNet-50 target layer `layer4`; for ViTs the patch tokens entering the last block, because the gradient at the block output on patch tokens is zero), attention rollout (timm ViTs, including the BiomedCLIP vision trunk), deletion and insertion faithfulness, k-means concept clusters over patch features.
- Faithfulness settings: 14 x 14 grid of 16 px cells, 100 test images per dataset (at least 10 per class), 3 random cell orders, deletion with the dataset mean colour, insertion from a Gaussian-blurred copy (sigma 8 px). `src/interpret/sanity.py` implements the randomisation check (full and cascading re-initialisation, Spearman correlation, failure if the median exceeds 0.5).
- `src/interpret/run_interpret.py` applies these to one fine-tuned checkpoint (stratified test sample, both methods where available, deletion and insertion against random orders, randomisation check on the first 20 images) and writes one JSON file. It is tested on small random models only.
- The unit tests show that a good saliency map scores better than a bad one on a synthetic model. They do not show that maps are clinically meaningful.

## 8. Uncertainty and decisions

Seed mean and standard deviation (three seeds), bootstrap intervals over test images, and the decision thresholds of protocol section 10 (0.03 balanced accuracy for H1 to H3, 0.02 macro-F1 for H4). No p-values are reported. Null results are reported in the same tables as positive ones.
