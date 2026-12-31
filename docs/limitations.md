# Scope of the results

These are the known limits of the design and the data. They apply to any result produced with this code.

## Data

- **Possible image-level leakage in DermaMNIST.** HAM10000 holds 10,015 images of 7,470 lesions, and 1,956 lesions have more than one image. The MedMNIST description says the images were split 7:1:2 and does not say that the split respects `lesion_id`. If the split is by image, a simulation of 200 random splits gives 35.1 % of test images (standard deviation 1.0 percentage point) with another image of the same lesion in the training set. The real split could not be checked, because MedMNIST files contain no lesion identifiers. DermaMNIST test scores may be optimistic, most for methods that memorise. Differences between methods are less affected than absolute values.
- **RetinaMNIST patient overlap.** DeepDRiD has several fundus images per patient. Train and validation are a 9:1 split of the source training set, and patient separation is not documented in the material read. It cannot be checked from the MedMNIST files. The test set is the source validation set.
- **Label noise.** Neither dataset reports inter-rater agreement in the material read for this repository. DR grading from fundus photographs and diagnosis from dermoscopy both involve rater disagreement in general. Label noise sets an upper bound on any metric and affects classes with few images most.
- **Small RetinaMNIST.** The training split has 1,080 images, validation 120 and test 400. The smallest test class (grade 4) has 20 images, so per-class recall has wide intervals. At 1 % labels there are 11 training images, with one image in two grades. Validation has 120 images, so differences of a few points in balanced accuracy are within sampling noise.
- **Image resolution.** RetinaMNIST at 224 x 224 is a reduction of source images of 1,736 x 1,824 pixels. DermaMNIST at 224 x 224 is a reduction of 600 x 450 pixels. Small lesions, microaneurysms and fine texture may be lost. Encoders pretrained at higher resolution (DINOv2 at 518 pixels, RETFound on full-size fundus images) are used out of their training regime. Preprocessing used to create the 64, 128 and 224 pixel variants is UNVERIFIED. Results do not transfer to full-resolution clinical images.
- **Class imbalance.** The largest training class is 7.4 times (RetinaMNIST) and 58.7 times (DermaMNIST) the smallest. Accuracy is therefore not used for decisions. At 1 % labels, DermaMNIST classes `df` and `vasc` have one training image each.
- **Population.** HAM10000 comes from two sites (Vienna and Queensland) and DeepDRiD from three screening studies. Skin tone and device are not in the files, so subgroup performance cannot be reported.
- **Pretraining overlap.** DeepDRiD is not named among the RETFound pretraining sources in the text read, and overlap is not expected. Overlap is judged from the named sources. FLAIR is not among the encoders.

## Design

- **Validation data and label fractions.** At 1 % labels the official validation split (120 and 1,003 images) is larger than the training subset (11 and 71 images). Using it for selection gives the model more labels than the fraction states. The primary analysis therefore evaluates the last checkpoint without selection. The same-fraction validation subset (5 to 7 images at 1 % labels) is used for temperature scaling and an optional secondary selection, and is noisy at 1 %. The learning rate is chosen on the full validation split at the 100 % fraction only, which uses more labels than the 1, 5 and 10 % fractions. In the core plan (amendment A9.3) it is chosen on RetinaMNIST only (120 validation images) and reused for DermaMNIST, so it may be far from the best rate there. The RetinaMNIST validation split may share patients with the training split, which can make the chosen rate optimistic.
- **RETFound and model size.** RETFound is a ViT-L with about 14 times the parameters of ViT-S/16. A gain over ViT-S/16 mixes pretraining data and model size (H1). The protocol has no ViT-L control. RETFound weights are gated and are loaded from a local file passed with `--weights`; every driver skips RETFound when the file is absent, so H1 and H3 can only be tested with that file.
- **Few seeds.** Three seeds give a standard deviation that is itself uncertain. It is reported as a spread, not as a confidence interval.
- **Generators with few images.** A diffusion model trained on 11 to 71 images may copy them. Nearest-neighbour checks are in the protocol. Per-class FID is unreliable at these sizes, so KID is primary. Neither metric measures clinical plausibility.
- **Synthetic images at 64 x 64.** The augmentation experiment upsamples 64 x 64 images to 224 x 224 for all arms. Its results are not comparable with the 224 x 224 experiments.
- **Saliency maps.** Grad-CAM and attention rollout are visualisations. Faithfulness (deletion and insertion) depends on the baseline and the cell size. Attention rollout works for timm ViTs. It was run on the BiomedCLIP vision trunk and on the other ViTs with pretrained weights on 2 test images, on pretrained weights only. Rollout maps of DINOv2 show isolated bright patches in low-information regions; this may be artefact tokens reported for DINOv2 without registers (UNVERIFIED). The maps are not clinical evidence.
- **Throughput measurements.** Throughput figures come from random tensors and exclude data loading and evaluation. Real runs are slower.
- **Test coverage of the drivers.** The probe and fine-tuning entry points are covered by unit tests and an 8-image smoke test, not by an end-to-end run on a full dataset. The augmentation-arm driver, the interpretability driver and the paired-comparison code are tested on synthetic data and tiny models only.
- **Augmentation choice.** RetinaMNIST uses no flips and DermaMNIST uses flips. A difference in augmentation between the two datasets is part of every cross-dataset comparison.

## Use

- No clinical claims. The models must not be used for diagnosis, screening or treatment decisions.
- No performance on any clinical population is implied. MedMNIST images are curated, downsampled research images.

## Licences

| Item | Licence | Consequence |
|---|---|---|
| DermaMNIST (HAM10000) | CC BY-NC 4.0 | Non-commercial use only, including derived and generated images. |
| RetinaMNIST | CC BY 4.0 per MedMNIST; the upstream DeepDRiD repository declares CC BY-SA 4.0 | Treat as CC BY-SA 4.0 (attribution, share-alike) for any redistribution until clarified. Which statement governs is UNVERIFIED. |
| RETFound weights | reported CC BY-NC 4.0; UNVERIFIED | Gated download. The weights are not redistributed here. |
| Other model weights | Apache 2.0 (ResNet-50, ViT-S/16, DINOv2), MIT (BiomedCLIP) | As stated on the model cards. |
| Code | MIT | Applies to this repository only. |

Data and weights are not committed. Code, tables and figures derived from aggregate statistics are shared.
