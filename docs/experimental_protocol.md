# Experimental protocol (pre-registration)

Version: 1.4 (amendments A1 to A10, 2026-12-01 03:30). Version 1.3: amendments A1 to A9, 2026-11-30 21:00. Frozen at git tag protocol-v1 (the first commit of this repository).
Version 1.2: amendments A1 to A8, 2026-11-30 18:20. Version 1.1 date: 2026-11-30 (1.0 was written at 16:00 and revised at 16:30 to match the assets and code verified in this repository; no training run existed at either time).
Status: written before any training run. At the time of writing no model has been trained or evaluated in this repository, and no result exists. Changes after this version are listed in the amendment log (section 14) with a date and a reason. Results that depart from this protocol are labelled as exploratory.

Names in square brackets, such as [Cui et al.], refer to entries in `references.bib` and to the numbered list in `literature_review.md`.

The numbers in section 2 and the subset sizes in section 4 were computed from the label arrays of the official MedMNIST splits (labels only). All other numbers are design choices, not measurements. Thresholds marked "convention" are not derived from data.

## 1. Questions and hypotheses

Questions:

- Q1. With 1, 5, 10 and 100 % of the training labels, how much do RETFound, BiomedCLIP and DINOv2 improve retinal grading and skin-lesion classification over ImageNet transfer?
- Q2. Do the representations highlight regions that matter for the prediction? This protocol tests faithfulness, not clinical meaning (section 9).
- Q3. Does class-conditional generative augmentation help minority classes when the generator uses no more labels than the classifier?

Confirmatory hypotheses (decision rules in section 10):

- H1. On RetinaMNIST at 1, 5 and 10 % labels, a linear probe on RETFound features has higher balanced accuracy than a linear probe on ImageNet ViT-S/16 features. The comparison is confounded with model size (see section 5).
- H2. On both datasets at 1, 5 and 10 % labels, a linear probe on DINOv2 ViT-S/14 features has higher balanced accuracy than a linear probe on ImageNet ViT-S/16 features (size-matched).
- H3. On DermaMNIST, a linear probe on RETFound features does not exceed one on DINOv2 ViT-B/14 features by the margin in section 10 (control for domain mismatch).
- H4. At 10 % labels, adding label-fair synthetic images for minority classes raises macro-F1 over the class-balanced-sampling control on at least one dataset.

All other comparisons are exploratory: BiomedCLIP against the others, linear probe against fine-tuning, loss variants, calibration, explanation methods.

## 2. Data

| Item | RetinaMNIST | DermaMNIST |
| --- | --- | --- |
| Source | DeepDRiD, regular fundus images | HAM10000, dermoscopy |
| Task | 5 ordinal diabetic retinopathy grades (0 to 4) | 7 classes (akiec, bcc, bkl, df, mel, nv, vasc) |
| Official split (train / val / test) | 1,080 / 120 / 400 | 7,007 / 1,003 / 2,005 |
| Train class counts (class 0 first) | 486, 128, 206, 194, 66 | 228, 359, 769, 80, 779, 4,693, 99 |
| Largest to smallest class (train) | 7.4 : 1 | 58.7 : 1 |
| Resolutions used | 224 x 224 (classification); 64 x 64 (generation and the augmentation experiment) | 224 x 224 (classification; file `dermamnist_224.npz`, 1,091,112,502 bytes, downloaded and verified on 2026-11-30, see amendment A1); 64 x 64 (generation and the augmentation experiment) |
| Licence of the MedMNIST release (package metadata) | CC BY 4.0 | CC BY-NC 4.0 |

Source of the numbers: the `medmnist` 3.0.2 metadata for split sizes and licences, and the label arrays for the class counts. Split sizes from the arrays match the metadata. Labels are identical at 64 x 64 and 224 x 224 for RetinaMNIST (checked). For DermaMNIST the counts were read from the 64 x 64 arrays, and a check of the files found that labels at 64 x 64 and 128 x 128 are identical.

Consequence of the DermaMNIST resolution: the source images are 600 x 450 pixels, so the 224 x 224 version still loses detail relative to the source. Absolute scores on the two datasets are not compared with each other. (Version 1.1 planned 128 x 128 images upsampled to 224 x 224; amendment A1 replaces this with the 224 x 224 file.) The 128 x 128 file stays on disk and is not used for classification.

Licence note: the MedMNIST release of RetinaMNIST is CC BY 4.0 by its package metadata. The upstream DeepDRiD repository declares CC BY-SA 4.0 (not re-checked here). Until this is clarified, anything derived from RetinaMNIST that is shared (for example generated images) is treated as CC BY-SA 4.0.

Rules:

- Official splits only. No re-splitting and no image is moved between splits. Images flagged by the audit in section 3 are reported separately, not deleted.
- Public, de-identified data only. DermaMNIST results are for non-commercial research use. Model weights keep their own licences (section 5).
- No clinical claim is made from any result. Grades and lesion labels are used as benchmark labels.

## 3. Data audit before any training result is reported

The audit checks leakage that the dataset documentation does not exclude (RetinaMNIST: random 9:1 image-level split of the training pool, with about four images per patient in DeepDRiD; DermaMNIST: 7:1:2 split, with several images per lesion in HAM10000).

1. Verify array shapes, label ranges, class counts and the file checksums given in the package metadata.
   Already available from the HAM10000 metadata table (aggregate statistics, computed by `src/data/leakage.py` and stored in `data/leakage_ham10000.json`): 10,015 images, 7,470 unique lesions, 1,956 lesions with more than one image (at most 6), 4,501 images (44.9 %) in such lesions. A simulation of a random image-level 7:1:2 split gives a mean of 35.1 % of test images (standard deviation 1.0 % over 200 draws) with another image of the same lesion in the training split. The real DermaMNIST split could not be matched to lesions, because the MedMNIST arrays carry no identifiers. The simulation is therefore an upper-risk estimate, not a measurement.
2. For every validation and test image, find its nearest training image by cosine similarity of DINOv2 ViT-B/14 CLS features, and by L2 distance of 64 x 64 pixels. Report the distribution of both.
3. Flag a test image when its feature cosine similarity to a training image is at least 0.95 (convention, chosen before seeing the distribution; the full distribution is reported so that any other cut-off can be read from it).
4. Report every primary metric twice: on the full test set, and on the test set without flagged images. Report the share of flagged images per class.
5. Report the same check between the validation and training sets. If the share is high, the validation set is not used for any decision other than those in section 6.

A large gap between the two test-set results is reported as leakage evidence, whatever its direction.

## 4. Label subsets

- Fractions: 0.01, 0.05, 0.10, 1.0 of the official training split. Seeds: 0, 1, 2.
- Construction: for each seed, a random permutation of the training indices of each class. Per-class count `n_c(f) = max(1, round(f * N_c))`, as implemented in `src/data/medmnist_data.py`. For the class sizes of both training splits this equals `max(1, floor(f * N_c + 0.5))`; no class size gives a tie at 0.5. The subset for fraction `f` is the first `n_c(f)` indices of each class permutation. This makes subsets nested in `f` for a fixed seed and stratified by construction.
- Resulting sizes at 1 / 5 / 10 %: RetinaMNIST 11 / 53 / 109 images (class counts at 1 %: 5, 1, 2, 2, 1); DermaMNIST 71 / 350 / 701 images (class counts at 1 %: 2, 4, 8, 1, 8, 47, 1).
- The subsets are written as JSON index lists to `data/splits/` (keys `seed_<s>` and the fraction) and committed. The validation and test splits are never subsampled.

At 1 % some classes have one training image. Results at this fraction are reported with their seed spread and are not used for ranking on their own.

## 5. Models

| ID | Backbone (parameters) | Source and licence | Used in |
| --- | --- | --- | --- |
| M1 | ImageNet ViT-S/16, in21k pretraining, in1k fine-tuned (21.67 M) | `timm/vit_small_patch16_224.augreg_in21k_ft_in1k`, Apache 2.0 | primary baseline for H1 and H2 |
| M2 | ImageNet ResNet-50 (23.51 M) | `timm/resnet50.a1_in1k`, Apache 2.0 | primary |
| M3s | DINOv2 ViT-S/14 (21.63 M) | `timm/vit_small_patch14_dinov2.lvd142m`, Apache 2.0 | primary, size-matched to M1 (H2) |
| M3 | DINOv2 ViT-B/14 (85.72 M) | `timm/vit_base_patch14_dinov2.lvd142m`, Apache 2.0 | primary |
| M4 | BiomedCLIP vision tower, ViT-B/16 (85.80 M) | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` via `open_clip`, MIT | primary |
| M5 | RETFound MAE ViT-L/16 (about 304 M, standard ViT-L; not measured) | `YukunZhou/RETFound_mae_natureCFP`, gated (login and acceptance of conditions); CC BY-NC 4.0 on the model card | primary |

Parameter counts and licences of M1 to M4 are from the load verification of `src/models/verify.py` (see `model_card.md`); the weights of M5 were not loaded there.

Optional controls, not part of the planned runs because each needs a further download decision: an ImageNet ViT-B/16 and an ImageNet or DINOv2 ViT-L, to separate model size from pretraining data in the comparison with M5.

Notes:

- M5 is the only retinal foundation model with released weights in this plan and has no smaller variant. Its parameter count is about 14 times that of M1. A gain of M5 over M1 therefore mixes pretraining data and model size. M3 and M4 give intermediate sizes, and the optional ViT-L controls above would separate the two effects. H1 is worded accordingly. M5 is also run on DermaMNIST as a domain-mismatch control (H3).
- M5 needs a Hugging Face login and acceptance of conditions. The weight file is 3,952,489,221 bytes, above the 3 GB download cap, so it is not downloaded (manual steps in `reproducibility.md`). That size is far larger than 304 M parameters stored in 32-bit floats (about 1.2 GB), so the checkpoint probably holds more than the encoder (for example the decoder or optimiser state). This is not verified. Until the weights are available, M5 rows are marked "not run" and no substitute is used. H1 and H3 cannot be tested without M5; they stay open, not failed.
- Feature used for the linear probe: the backbone output before any projection head (CLS token after the final norm for ViTs, global average pool for ResNet-50).
- Input preprocessing: resize to 224 x 224 if needed, then the mean and standard deviation of the pretraining source of each model (the values in its configuration, recorded in the run log). No other preprocessing for the 224 data.
- Zero-shot BiomedCLIP with text prompts may be reported as a descriptive reference. It is not part of any hypothesis.

## 6. Training and evaluation procedure

Linear probe (primary for H1 to H3):

- Features of the frozen backbone are extracted once per model and split, without augmentation, and cached. Features are standardised with the mean and standard deviation of the labelled training subset.
- Classifier: multinomial logistic regression with L2 penalty, inverse regularisation strength C = 1.0, L-BFGS, at most 1,000 iterations. C is fixed and not tuned in the primary analysis. A secondary analysis chooses C from {0.01, 0.1, 1, 10} on the official validation split. It is flagged as using more labels than the training fraction.
- Variants: unweighted, and class-weighted by inverse class frequency in the labelled subset.

Fine-tuning:

- All weights trainable, AdamW, weight decay 0.05, cosine schedule with 10 % linear warm-up, effective batch size 32 (micro-batches with gradient accumulation where needed), bfloat16 autocast. Layer-wise learning-rate decay of 0.75 for ViTs.
- Number of optimisation steps: `clip(30 * ceil(n_train / 32), 300, 6000)`, fixed by `n_train` and not by validation performance. The last checkpoint is evaluated. No early stopping and no checkpoint selection.
- Base learning rate: chosen per backbone from {3e-5, 1e-4, 3e-4} on the official validation split at the 100 % fraction with seed 0, then frozen for all fractions, seeds and datasets of that backbone. This is the only use of validation data for tuning.
- Augmentation: random resized crop (scale 0.7 to 1.0, aspect ratio 0.9 to 1.1), colour jitter 0.1 (brightness, contrast, saturation). Flips: none for RetinaMNIST, horizontal and vertical flips for DermaMNIST (amendment A4). No mixup, no cutmix.
- M5 (ViT-L) memory: the benchmark measured full fine-tuning at micro-batch 8 with gradient checkpointing and bfloat16 at a peak of 6.09 GB on random tensors (27.5 images/s), which fits an 8 GB card when no other job holds the GPU. If it does not fit in a real run, M5 is fine-tuned with LoRA (rank 16 on the attention projections). This fallback is fixed now so that it is not a post-hoc choice. Rows produced with it are labelled "LoRA".
- Loss variants (fine-tuning): (a) cross-entropy, (b) class-balanced cross-entropy with beta = 0.999 [Cui et al.], (c) focal loss with gamma = 2 and class-balanced weights. The primary analysis uses (a). Variants (b) and (c) are run at 1 % and 10 % only.
- Ordinal handling for RetinaMNIST: the prediction is the arg-max class. The expected grade from the softmax, rounded to the nearest grade, is reported as a secondary prediction for kappa.

Runs (upper bound, before the cost estimate in `research_plan.md`):

- Linear probe: 6 models (M1, M2, M3s, M3, M4, M5) x 2 datasets x 4 fractions x 3 seeds x 2 variants = 288 fits on cached features.
- Fine-tuning, cross-entropy: 6 models x 2 datasets x 4 fractions x 3 seeds = 144 runs.
- Fine-tuning, loss variants: 6 models x 2 datasets x 2 fractions x 3 seeds x 2 variants = 144 runs.
- Cost: see `research_plan.md`. It uses the throughput measured on random tensors (`results/benchmarks/`, see `model_card.md`). Real-data runs will be slower by the cost of data loading. The schedule may be reduced after the first real runs, with an entry in the amendment log.

## 7. Metrics

All metrics are computed on the full official test split unless stated otherwise.

- Balanced accuracy (mean per-class recall), macro-F1, macro AUROC one-vs-rest (computed from the softmax probabilities).
- Quadratic weighted kappa for RetinaMNIST [Cohen 1968], from `sklearn.metrics.cohen_kappa_score(weights="quadratic")`.
- Per-class recall and a confusion matrix for every run.
- Accuracy is reported but not used in any decision.
- Expected calibration error (ECE) with 15 equal-width bins on the maximum softmax probability, from uncalibrated outputs (primary). Also reported: ECE with equal-mass bins, negative log-likelihood and the Brier score. ECE is known to depend on binning [Nixon et al.], so the binning is stated in every table.
- Secondary calibration: temperature scaling fitted on the validation split restricted to the same fraction as the training subset (same construction as section 4, at least one image per class). A second variant uses the full validation split and is labelled as optimistic.
- Missing classes: if a class is absent from a test split, macro metrics skip it and the run log states so. Both official test splits contain every class (counts in section 2 and the DermaMNIST test counts 66, 103, 220, 23, 223, 1,341, 29; RetinaMNIST test counts 174, 46, 92, 68, 20).

Uncertainty:

- Seed mean and sample standard deviation (3 seeds, `ddof=1`). With three seeds the standard deviation is itself uncertain and is shown as a spread, not as a confidence interval.
- A bootstrap over test images (2,000 resamples, the same resample for all seeds and models) gives a 95 % interval for each metric of the seed-mean and for each paired difference between models.

Label efficiency:

- Reference level: the seed-mean balanced accuracy of M1 at the 100 % fraction. For each other model, the number of labels needed to reach that level is interpolated linearly in log(number of training images) between the four fractions. If the level is not reached at 100 %, the result is reported as "not reached".

## 8. Frozen-feature versus fine-tuned comparison

The linear probe and fine-tuning are always shown together in the same table for each model, dataset and fraction. No ranking of backbones is made from one adaptation method alone. A difference in the sign of the ranking between the two methods is reported.

## 9. Interpretability

Scope: fine-tuned models at the 10 % and 100 % fractions (cross-entropy), seed 0 to 2, M1 to M5 and M3s. Images: 100 test images per dataset drawn once with a fixed seed, stratified by class (at least 10 per class), the same for all models. The sample size is set by cost (about 8 GPU hours in total for 100 images and 3 random orders, from measured inference throughput); it gives wide intervals for per-class statements, so the analysis is pooled over classes.

Methods:

- Grad-CAM [Selvaraju et al.] on the last convolutional stage (ResNet-50) and on the patch tokens entering the last transformer block (`blocks[-1].norm1`, ViTs; amendment A7).
- Attention rollout [Abnar and Zuidema] for timm ViTs (M1, M3s, M3), with mean fusion over heads and the residual connection added. Raw last-layer CLS attention is shown as a reference.
- Chefer-style relevance propagation is optional and reported only if time allows.
- BiomedCLIP (M4, an `open_clip` model) and RETFound (M5) get Grad-CAM-style maps only until an attention adapter exists for them. The interpretability code states that no such adapter has been written for `open_clip` models. Amendment A7: rollout was run on the BiomedCLIP vision trunk (a timm ViT inside `open_clip`) with pretrained weights on 2 test images only; it is to be checked on fine-tuned weights, and the rows stay "exploratory" until then. RETFound shares the timm architecture, but the code was not tested with its weights.

Faithfulness, computed on the class predicted by the model:

- Deletion and insertion curves [Petsiuk et al.] on a 14 x 14 grid of 16 x 16 pixel cells (196 steps). Deletion replaces cells with the dataset mean colour. Insertion starts from a Gaussian-blurred copy of the image (sigma 8 px) and adds cells.
- Summary: area under each curve. A random-order baseline (mean of 3 random cell orders per image) is computed for every image. The reported quantity is the difference between the method and its random baseline.

Sanity check [Adebayo et al.]:

- Randomise the weights of the whole network (a single full re-initialisation, plus top-down cascading randomisation of blocks for a 20-image subset) and compute the Spearman rank correlation between the original and the randomised explanation. A method is reported as "failing the sanity check" for a model if the median correlation is above 0.5 (convention).

What is not claimed:

- Neither dataset has region annotations in the MedMNIST release, so no statement is made that the highlighted regions are clinically meaningful. The text of any report says "faithful to the model" or "not faithful to the model", never "clinically relevant".
- Optional extension, not part of this protocol version: HAM10000 provides lesion segmentation masks in its source release. Matching masks to DermaMNIST images needs the original image identifiers, which the MedMNIST arrays do not contain. It would require obtaining the source images (the image archive is split into two files of roughly 1.4 GB each, per the Harvard Dataverse file list) and matching by image content. This is deferred and needs a separate decision on download budget.

## 10. Decision rules for the confirmatory hypotheses

Let `d` be the seed-mean difference in balanced accuracy between two models for the same dataset, fraction and adaptation method.

- H1 is supported at a fraction if `d >= 0.03` (convention: a minimum difference of interest), the 95 % bootstrap interval of `d` excludes 0, and `d` exceeds the larger seed standard deviation of the two models. H1 is supported overall if it holds at all three fractions (1, 5, 10 %). If it holds at some, the result is reported as "partly supported" with the fractions named.
- H2 uses the same rule for each dataset separately.
- H3 is supported if the seed-mean balanced accuracy of M5 is not higher than that of M3 by `0.03` or more at 1, 5 and 10 %.
- H4 is supported on a dataset if, at 10 % labels, the label-fair synthetic-augmentation arm (section 11, G1) exceeds the class-balanced-sampling arm by `0.02` or more in macro-F1 with a 95 % bootstrap interval that excludes 0.
- No p-values are reported. With four confirmatory hypotheses and two datasets, an effect that holds on one dataset only is reported as such and is not generalised.
- A negative or null result is reported in the same tables and text as a positive one.

## 11. Generative augmentation

Models and data:

- Class-conditional denoising diffusion model [Ho et al.] with classifier-free guidance [Ho and Salimans], on 64 x 64 RGB images. The settings are those of `configs/generative.yaml`: U-Net with 19.41 M parameters (base 64 channels, multipliers 1, 2, 2, 4, attention at 16 and 8 pixels), 1,000 diffusion steps with a cosine schedule, label-drop probability 0.1, exponential moving average 0.999, 20,000 training steps at batch 64, guidance scale 2.0, 100 strided DDIM sampling steps. The generator benchmark measured 177 images/s in bfloat16 on random tensors, which gives about 2.0 h for 20,000 steps per generator (an estimate, not a measurement of a real run).
- Generated classes (primary): classes whose count in the labelled subset is below the median class count, as implemented in `src/generative/augment.py`. On the full training splits this selects classes 1 and 4 of RetinaMNIST and `akiec`, `df` and `vasc` of DermaMNIST. At 1 % and 10 % the selection is recomputed from the subset counts of each seed and is logged. This rule does not include melanoma (779 of 7,007 training images, above the median of 359). An exploratory variant generates every class except the largest one, which includes melanoma, and is reported separately.
- A class-conditional GAN baseline is optional and not part of the confirmatory analysis.

Regimes:

- G1 (label-fair, confirmatory): the generator is trained only on the labelled subset of the same fraction and seed as the classifier (1 % and 10 %). Unlabelled training images are not used by the generator.
- G2 (upper bound, exploratory): the generator is trained on the full labelled training split. G2 results are labelled as using more labels than the classifier.

Augmentation arms (same classifier, same labelled subset, same seeds):

1. Real subset only.
2. Real subset with a class-balanced sampler (oversampling of real images).
3. Real subset with classical image augmentation only (the section 6 augmentation).
4. Real subset plus synthetic images (G1), with each generated class topped up to the size of the largest class in the labelled subset, at most 5 times its real count.
5. As arm 4 with G2 (exploratory).

The comparison that matters for H4 is arm 4 against arm 2.

Generated images are used only as additional training images. Validation, temperature scaling and all test metrics use real images only, and no generated image is placed in a validation or test split.

Image resolution for this experiment: the classifier sees 64 x 64 images upsampled to 224 x 224 for all arms, real and synthetic, so that only the content differs. Classifier: fine-tuned M1 and M3s (the size-matched pair). These results are not mixed with the 224 x 224 results of section 6.

Quality and validity checks:

- Per-class kernel inception distance (KID) between generated and real training images of the class, with Inception-v3 features (primary) and DINOv2 features (secondary). KID subset size is `min(100, n_real, n_generated)`, with 50 subsets. FID is computed only on pooled classes: per-class FID is not reported because the real class sizes (80 to 779 training images) are far below the 2,048 feature dimensions and the covariance estimate is not reliable [Heusel et al.; Bińkowski et al.]. Neither metric is read as evidence of clinical plausibility.
- Memorisation check [Carlini et al.]: for each generated image, the nearest real training image (DINOv2 cosine similarity and pixel L2). Images with similarity at least 0.95 to a training image are counted, and the augmentation result is reported with and without them.
- Downstream gain: change in balanced accuracy, macro-F1 and minority-class recall, per seed, with the intervals of section 7.
- The Inception-v3 weights for FID and KID (95.6 MB) were downloaded and are cached; sha256 6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2 (see `reproducibility.md`).

## 12. Compute and data constraints

- One GPU with 8 GB of memory, 16 CPU cores, about 10 GB of free RAM. Data loading uses at most 2 worker processes. GPU jobs are serialised and each kept short.
- The data are small (the 224 x 224 arrays are the largest object). No new dataset download is planned. An extra high-resolution retinal set is not part of this version.
- A job that needs more than the available memory is not run silently at reduced settings. The reduction is entered in the amendment log.

## 13. Reporting

- Every run is logged with its configuration, seed, git commit, library versions and data checksums. Failed or diverged runs stay in the log and in the count.
- Result tables show all models and fractions defined here, with "not run" where a run is missing and the reason.
- Figures: label-efficiency curves (metric against labelled images, log axis, with seed spread), per-class recall at 1 % and 10 %, reliability diagrams, deletion and insertion curves, example explanations (selected by a fixed rule, not by appearance), generated sample grids with the nearest real neighbour.
- The README of the repository states which results exist. Before any run it says that there are none.

## 14. Amendment log

| Date | Section | Change | Reason |
| --- | --- | --- | --- |
| 2026-11-30 16:00 | all | Version 1.0 written | initial version |
| 2026-11-30 16:30 | 2, 3, 4, 5, 6, 9, 10, 11 | Version 1.1: DermaMNIST classification at 128 px (224 px file deferred); size-matched pair M1 (ViT-S/16) and M3s (DINOv2 ViT-S/14) as primary baselines for H1 and H2; model identifiers, parameter counts and licences taken from the backbone verification file; subset rule written as implemented (`round`); minority rule, 5x cap, sampler and schedule taken from the generative configuration; Inception weights already cached; interpretability sample reduced to 100 images per dataset and 3 random orders for cost | align the protocol with assets and code verified by other components. No training run, evaluation or test-set inspection existed before this revision |
| 2026-11-30 18:20 | 2, 6, 9, 14, 15 | Amendments A1 to A8 below, made before any training run, evaluation or test-set inspection existed. They close the eight differences of section 15 (the code was changed to follow this protocol except where stated) | integration of the code with the protocol |
| | A1 | DermaMNIST is classified at 224 x 224. `dermamnist_224.npz` was downloaded (1,091,112,502 bytes, MD5 8974907d8e169bef5f5b96bc506ae45d, checked). Split sizes 7,007 / 1,003 / 2,005; labels identical to the 64 and 128 versions in all splits; committed subsets regenerate identically from the 224 labels. The 128 x 128 fallback is not used | file obtained (section 15 item 5) |
| | A2 | Checkpoint choice: the last checkpoint is evaluated (section 6 unchanged). The same-fraction validation subset is used for logging, temperature scaling and an optional secondary selection, labelled "more labels than the fraction". The full validation split is used only for the learning-rate search at fraction 1.0 and for the "optimistic" temperature scaling | code followed the protocol (section 15 item 1) |
| | A3 | Hyperparameters and budget as in section 6: learning-rate grid {3e-5, 1e-4, 3e-4} at fraction 1.0, seed 0, steps `clip(30 * ceil(n / 32), 300, 6000)`, linear-probe C = 1.0 with the secondary grid {0.01, 0.1, 1, 10}, layer-wise decay 0.75 for ViTs. Weights are saved as `last.pt` only | section 15 items 2 and 3 |
| | A4 | Augmentation by dataset: no flips for RetinaMNIST (fundus images have a fixed layout of optic disc and macula relative to the eye), horizontal and vertical flips for DermaMNIST. The 15-degree rotation of the earlier code was removed. The DDPM follows the same flip rule | section 15 item 4; the protocol text listed flips for both datasets without a justification for fundus images |
| | A5 | Bootstrap with 2,000 resamples, one index matrix shared across models and seeds of a test split | section 15 item 6 |
| | A6 | Faithfulness settings as in section 9 (14 x 14 grid of 16 px cells, 100 test images per dataset with at least 10 per class, 3 random orders, deletion fill with the dataset mean colour, insertion from a Gaussian-blurred copy with sigma 8 px, randomisation sanity check with failure rule median Spearman correlation above 0.5) | section 15 item 7 |
| | A7 | Grad-CAM for ViTs uses the patch tokens entering the last block, because the gradient on the patch tokens at the output of the last block is exactly zero (only the class token feeds the head; empty maps were observed on five ViTs). Attention rollout runs on the BiomedCLIP vision trunk (see section 9) | code behaviour found during integration |
| | A8 | Metrics added to `src/eval/metrics.py`: equal-mass ECE, negative log-likelihood, Brier score, expected-grade prediction with its kappa, temperature scaling, confusion matrix, `labels_to_reach`. Loss variants: `ce`, `class_balanced`, `focal_class_balanced` | section 15 item 8 |
| 2026-11-30 21:00 | 6, 9, 11 | Amendment A9 below (core plan). Made before any training run, evaluation or test-set inspection existed. The sections named above stay the full protocol (the extended plan). The core plan is the subset of it that fits about 24 GPU hours on one RTX 4060 8 GB. Every result table states whether a row belongs to the core plan or to the extended plan | the full protocol costs about 88 GPU hours with a 1.3 overhead factor (`research_plan.md`), which does not fit the compute available |
| | A9.1 | Generators: 10,000 training steps at batch 64 instead of 20,000 (section 11). Only the label-fair regime G1 at 10 % labels is trained: 2 datasets x 3 seeds = 6 generators of about 1.0 h each (10,000 x 64 / 176.8 img/s = 3,620 s). G1 at 1 % labels and G2 are not part of the core plan. Other generator settings are unchanged | 18 generators at 20,000 steps need about 36 h by themselves. H4 is stated at 10 % labels, so the 1 % and G2 generators are not needed for the confirmatory test. A generator trained for fewer steps may be worse. If so, an H4 result that is null or negative cannot rule out a benefit from a longer-trained generator, and the report says so |
| | A9.2 | Interpretability: three encoders (ResNet-50 M2, ViT-S/16 M1, DINOv2 ViT-S/14 M3s), fine-tuned models at the 10 % and 100 % fractions, seed 0 only, cross-entropy (section 9 listed M1 to M5 and M3s, seeds 0 to 2). Images, methods, grid, random orders and sanity check are unchanged | the inference cost of section 9 is about 8 GPU h for 6 models x 2 fractions x 3 seeds. The core plan has 6 configurations of about 0.22 h each (1.3 h; 1.5 h budgeted). These three encoders cover one convolutional network and two size-matched ViTs. Statements about DINOv2 ViT-B/14, BiomedCLIP and RETFound are not made, and with one seed no seed spread exists for the faithfulness numbers |
| | A9.3 | Learning-rate search on RetinaMNIST only (3 rates, fraction 1.0, seed 0, full validation split of 120 images). The chosen rate is frozen for that backbone on both datasets (section 6 had the search on each dataset the rate was used for) | searching DermaMNIST as well adds about 4.0 h for five encoders. The rate chosen on a 120-image validation split is noisy, and it may be far from the best rate for DermaMNIST. Both points are stated in the results and in `limitations.md`. Because the search uses the full validation split at fraction 1.0, the rate is chosen with more labels than the 1, 5 and 10 % fractions provide. Every results table states this |
| | A9.4 | RETFound (M5) is outside the core plan: its weights are not available locally (gated, 3.95 GB). H1 and H3 stay open and are reported as "not run", not as failed. The run scripts skip M5 without weights and print a SKIP line. If the weights are obtained, the M5 runs are added as a separate, dated entry and no other decision changes | download and licence conditions, see section 5 |
| | A9.5 | Loss variants (section 6) and the linear probes are run for the five encoders M1, M2, M3s, M3 and M4. The H4 classifier arms 1 to 4 are run with M1 and M3s at 10 % labels, 3 seeds, 2 datasets. Arm 5 (G2) is not run | follows from A9.1 and A9.4 |
| | A9.6 | Consequence for hypotheses: H2 and H4 are testable in the core plan. H1 and H3 are not. Q2 is answered for three encoders only. The 1.3 overhead factor in the core-plan time estimate is an assumption and is replaced by the measured ratio after the first real run. If the measured ratio is above 1.33 the generators are reduced to 2 seeds first, with a further dated entry |
| 2026-12-01 03:30 | 11 | Amendment A10 below. Made before any training run, evaluation or test-set inspection existed. It records how the driver `src/train/run_augmentation.py` reads section 11 | the driver had to fix points that section 11 leaves open |
| | A10 | (a) Arms 1, 2 and 4 use no classical augmentation, and arm 3 uses only the section 6 augmentation, so that arm 4 against arm 2 differs only in the source of the extra minority-class images (generated against repeated real ones). (b) Arm 2 draws each training example with probability proportional to 1 / (count of its class in the labelled subset), with replacement; arms 1, 3 and 4 draw uniformly without replacement. (c) The number of optimisation steps follows the section 6 rule applied to the size of the arm's own training set, synthetic images included. At 10 % labels this gives 300 steps for every RetinaMNIST arm and 660 steps (arms 1 to 3) against 870 steps (arm 4) for DermaMNIST, computed from the subset sizes (701 real and 205 synthetic images at seed 0). Arm 4 therefore sees about 32 % more updates than arm 2 on DermaMNIST, and the report states this difference with every DermaMNIST H4 row. (d) Classification runs on the 64 x 64 images upsampled to the encoder input size, with the same path for real and synthetic images. (e) The driver refuses a generator whose training subset (hash of the indices in its `run.json`) differs from the classifier's subset, refuses a bank that declares a non-train origin, holds a pixel-identical copy of a validation or test image, holds a non-minority class or exceeds the 5 x cap, and skips arm 4 with a SKIP line when the generator checkpoint is absent. (f) The classifier learning rate of each encoder is the one chosen by the learning-rate search (A3, A9.3). The loss is cross-entropy | closes the open points of arm definition, sampler, step count and leakage control before the first run. Point (c) is a confound that the protocol rule creates. It is kept because the rule is fixed by `n_train` and not by results; an exploratory repetition of arm 2 and arm 4 with equal steps may be added as a dated entry |

## 15. Differences with code and configuration found on 2026-11-30 (closed by amendments A1 to A8 at 18:20, before any run)

Found by reading `configs/protocol.yaml`, `configs/interpret.yaml`, `src/train/finetune.py` and `src/eval/metrics.py`. None of them has produced a result. Each item is closed either by changing the code to follow this protocol or by an entry in the amendment log made before the first run. A change made after results exist is not allowed.

| # | Topic | This protocol | Code or configuration at the time of reading |
| --- | --- | --- | --- |
| 1 | Checkpoint choice in fine-tuning | last checkpoint, no selection | `src/train/finetune.py` keeps the best epoch by macro-F1 on the full official validation split (its module text says so), which at 1 % labels is larger than the training subset (120 against 11 images; 1,003 against 71). `configs/protocol.yaml` instead sets a validation policy `same_fraction`. The code and its configuration disagree with each other |
| 2 | Hyperparameter choice | learning rate from a 3-value grid, chosen on the 100 % fraction only; linear-probe C fixed at 1.0 | configuration: fixed learning rates 1e-5 (backbone) and 1e-3 (head), 30 epochs; linear-probe weight decay grid of 6 values chosen on validation macro-F1 |
| 3 | Optimisation budget | steps by the rule in section 6 | epochs (30) |
| 4 | Augmentation | random resized crop, flips, light colour jitter | horizontal flip and rotation up to 15 degrees |
| 5 | DermaMNIST resolution | 128 x 128, upsampled | `configs/protocol.yaml` sets 224 for both datasets; the 224 file is not downloaded |
| 6 | Bootstrap | 2,000 resamples | 1,000 resamples |
| 7 | Faithfulness settings | 14 x 14 grid of 16 px cells (196 steps), 100 images per dataset, 3 random orders | `configs/interpret.yaml`: 20 steps, 8 px cells, 25 images per class, blur baseline |
| 8 | Ordinal secondary prediction, equal-mass ECE, NLL, Brier score, temperature scaling | required | not found in `src/eval/metrics.py` (top-label ECE with 15 equal-width bins, balanced accuracy, macro-F1, macro AUROC, QWK and a bootstrap are there) |

Item 1 matters most. A validation split that is larger than the labelled set gives the method labels that the stated label fraction does not allow. The `same_fraction` policy in the configuration is label-fair and is acceptable as a secondary analysis ("selection on a same-fraction validation subset"). It selects on 5 to 7 images at 1 % and is noisy there, which is why this protocol uses no selection in the primary analysis.
