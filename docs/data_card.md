# Data card

This repository uses two public, de-identified image datasets distributed as MedMNIST+ files:
RetinaMNIST (retinal fundus photographs, diabetic retinopathy grade) and DermaMNIST
(dermatoscopic skin-lesion images, 7 diagnostic classes). The repository makes no clinical claims.
Models trained on these data are research artefacts and must not be used for diagnosis.

All facts below were checked on 2026-11-30 against the sources named in each row. Items that could not
be checked are marked UNVERIFIED.

## Sources

| Item | Value |
|---|---|
| Distribution | MedMNIST+ v3.0, Zenodo record 10519652, DOI 10.5281/zenodo.10519652, published 2024-01-16 |
| Record licence (Zenodo metadata) | CC BY 4.0 |
| Files used | `retinamnist_64.npz`, `retinamnist_224.npz`, `dermamnist_64.npz`, `dermamnist_224.npz` (`dermamnist_128.npz` is also downloaded and not used for classification) |
| File sizes and MD5 | Read from the Zenodo record API; all files match both size and MD5 after download |
| Array format | Keys `{train,val,test}_images` (N x H x W x 3, uint8) and `{train,val,test}_labels` (N x 1) |
| Python package | `medmnist==3.0.2` (installed for its metadata; the loaders in `src/data` read the npz files directly) |

| File | Bytes | MD5 |
|---|---|---|
| `retinamnist_64.npz` | 13,200,879 | afda852cc34dcda56f86ad2b2457dbcc |
| `retinamnist_224.npz` | 127,992,567 | eae7e3b6f3fcbda4ae613ebdcbe35348 |
| `dermamnist_64.npz` | 100,130,190 | b70a2f5635c6199aeaa28c31d7202e1f |
| `dermamnist_128.npz` | 372,579,947 | 2defd784463fa5243564e855ed717de1 |

| `dermamnist_224.npz` | 1,091,112,502 | 8974907d8e169bef5f5b96bc506ae45d |

`dermamnist_224.npz` was downloaded after the first version of this card and verified with `src.data.verify` (report `data/verification_report_dermamnist_224.json`): split sizes 7,007 / 1,003 / 2,005, class counts identical to those below, image shape 224 x 224 x 3 (uint8). Labels of the 64, 128 and 224 versions are identical in all three splits, and the committed label subsets regenerate identically from the 224 labels (`data/dermamnist_224_label_check.json`). Exact duplicates inside the 224 file: 2 groups, none across splits. The 128 x 128 file stays on disk and is not used for classification.

### Datasets

| | RetinaMNIST | DermaMNIST |
|---|---|---|
| Source dataset | DeepDRiD (2nd Diabetic Retinopathy Grading and Image Quality Estimation Challenge) | HAM10000 |
| Task | 5-level ordinal grading of diabetic retinopathy | 7-class single-label classification |
| Source images | 3 x 1,736 x 1,824 (MedMNIST v2 paper) | 3 x 600 x 450 (MedMNIST v2 paper) |
| Image sizes used | 64 x 64 and 224 x 224 | 64 x 64 and 224 x 224 |
| Source reference | Liu et al., Patterns, article 100512 (2022), DOI 10.1016/j.patter.2022.100512 | Tschandl, Rosendahl, Kittler, Sci Data 5:180161 (2018), DOI 10.1038/sdata.2018.161; data DOI 10.7910/DVN/DBW86T |
| MedMNIST split rule (as stated in the MedMNIST v2 paper) | Source training set split 9:1 into train and validation; source validation set used as test | Images split 7:1:2 into train, validation and test |

Preprocessing for the larger MedMNIST+ sizes is not described in the MedMNIST v2 paper, which documents
the 28 x 28 version (centre crop to the short edge for retina images, then resize). The preprocessing of
the 64, 128 and 224 variants is UNVERIFIED here.

## Licences

| Dataset | MedMNIST metadata | Upstream source terms | Consequence |
|---|---|---|---|
| RetinaMNIST | CC BY 4.0 (`medmnist.INFO`) | The DeepDRiD GitHub repository (deepdrdoc/DeepDRiD) declares CC-BY-SA-4.0 | The two statements differ. Treat the data as CC BY-SA 4.0 (attribution and share-alike) for any redistribution of the images or of derived images. Which statement governs is UNVERIFIED. |
| DermaMNIST | CC BY-NC 4.0 (`medmnist.INFO`) | The Harvard Dataverse record of HAM10000 (DOI 10.7910/DVN/DBW86T, version 4) carries the CC BY-NC 4.0 public licence text. The Scientific Data article text is CC BY 4.0. | Non-commercial use only. Images, derived images and generated images from DermaMNIST must not be used commercially. The MedMNIST v2 paper states that the MedMNIST authors obtained permission to redistribute the datasets released under CC BY-NC. |

The raw files are not committed to this repository (`data/raw/` and `data/cache/` are git-ignored).
Users download them from Zenodo with `scripts/download_data.py`.

Required citations when using the data:

- Yang J, Shi R, Wei D, Liu Z, Zhao L, Ke B, Pfister H, Ni B. MedMNIST v2, a large-scale lightweight
  benchmark for 2D and 3D biomedical image classification. Scientific Data 10:41 (2023). DOI 10.1038/s41597-022-01721-8.
- Yang J, Shi R, Ni B. MedMNIST Classification Decathlon: A Lightweight AutoML Benchmark for Medical Image
  Analysis. IEEE ISBI 2021 (arXiv:2010.14925). DOI 10.1109/ISBI48211.2021.9434062 (listed as the second publication on the Zenodo record).
- Liu R et al. DeepDRiD: Diabetic Retinopathy, Grading and Image Quality Estimation Challenge. Patterns, article 100512 (2022). DOI 10.1016/j.patter.2022.100512.
- Tschandl P, Rosendahl C, Kittler H. The HAM10000 dataset. Scientific Data 5:180161 (2018). DOI 10.1038/sdata.2018.161.
- Codella N et al. Skin lesion analysis toward melanoma detection 2018: a challenge hosted by the
  International Skin Imaging Collaboration (ISIC). arXiv:1902.03368 (cited by MedMNIST v2 for DermaMNIST).

## Counts

Counts per split equal the official counts in `medmnist.INFO` and the MedMNIST v2 paper for both image sizes
of each dataset. The paper reports totals per split; it does not report counts per class, so the class counts
below were taken from the files and cross-checked as described in the next paragraph.

DermaMNIST class counts summed over the three splits are 327, 514, 1,099, 115, 1,113, 6,705 and 142.
These equal the per-class image counts that were computed from the HAM10000 metadata table
(`HAM10000_metadata.tab`, 10,015 rows, 830,428 bytes, downloaded from Harvard Dataverse for this check;
the served file is the ingested tabular version and its MD5 differs from the one listed on the record,
so it is used for aggregate statistics only). The
labels are identical for the 64, 128 and 224 sizes of DermaMNIST, and for the 64 and 224 sizes of RetinaMNIST.

### RetinaMNIST (5 grades, ordinal)

| Split | n | grade 0 | grade 1 | grade 2 | grade 3 | grade 4 |
|---|---|---|---|---|---|---|
| train | 1,080 | 486 | 128 | 206 | 194 | 66 |
| val | 120 | 54 | 12 | 28 | 20 | 6 |
| test | 400 | 174 | 46 | 92 | 68 | 20 |

Class names in `medmnist.INFO` are the digits 0 to 4. The clinical meaning of each grade is defined in the
DeepDRiD documentation, which was not retrieved here (UNVERIFIED). Imbalance in train: largest class /
smallest class = 486 / 66 = 7.4.

### DermaMNIST (7 classes)

| Label | Class | train | val | test | total |
|---|---|---|---|---|---|
| 0 | actinic keratoses and intraepithelial carcinoma (akiec) | 228 | 33 | 66 | 327 |
| 1 | basal cell carcinoma (bcc) | 359 | 52 | 103 | 514 |
| 2 | benign keratosis-like lesions (bkl) | 769 | 110 | 220 | 1,099 |
| 3 | dermatofibroma (df) | 80 | 12 | 23 | 115 |
| 4 | melanoma (mel) | 779 | 111 | 223 | 1,113 |
| 5 | melanocytic nevi (nv) | 4,693 | 671 | 1,341 | 6,705 |
| 6 | vascular lesions (vasc) | 99 | 14 | 29 | 142 |
| | all | 7,007 | 1,003 | 2,005 | 10,015 |

Imbalance in train: 4,693 / 80 = 58.7. The nevus class holds 67.0% of the training images.

## Nested label subsets

`src/data/medmnist_data.py::make_label_subsets` draws, for each seed and each class, one random permutation
of the training indices of that class. A fraction f takes the first `max(1, round(f * n_class))` indices of
each class permutation. Subsets for a smaller fraction are therefore contained in the subsets for larger
fractions of the same seed, and every class has at least one image. Fractions: 1%, 5%, 10% and 100%.
Seeds: 0, 1, 2. The index files are `data/splits/{retinamnist,dermamnist}_train_label_subsets.json`
and are committed. Validation and test splits are always used in full.

Per-class image counts in the training subsets. The counts do not depend on the seed (only the chosen
indices do).

| Dataset | Fraction | Images | Per class (label order) |
|---|---|---|---|
| RetinaMNIST | 1% | 11 | 5, 1, 2, 2, 1 |
| RetinaMNIST | 5% | 53 | 24, 6, 10, 10, 3 |
| RetinaMNIST | 10% | 109 | 49, 13, 21, 19, 7 |
| DermaMNIST | 1% | 71 | 2, 4, 8, 1, 8, 47, 1 |
| DermaMNIST | 5% | 350 | 11, 18, 38, 4, 39, 235, 5 |
| DermaMNIST | 10% | 701 | 23, 36, 77, 8, 78, 469, 10 |

At 1%, four of the five RetinaMNIST grades and three of the seven DermaMNIST classes have at most two
training images. Metrics for such classes have high variance across seeds.

Protocol note: the validation split (120 images for RetinaMNIST, 1,003 for DermaMNIST) is larger than the
1% training subset. Using the full validation split for model selection while training on 1% of the labels
gives the model more labelled data than the label fraction suggests. Experiments should either report
results without validation-based selection at small fractions, or draw validation images from the label
budget.

## Leakage

### Known from the documentation

- HAM10000 contains several images of the same lesion, taken at different magnifications, angles or with
  different cameras. The HAM10000 article states this ("the number of images in the datasets does not
  correspond to the number of unique lesions"). The metadata table has a `lesion_id` column.
- Computed from the metadata table (`src/data/leakage.py`, output `data/leakage_ham10000.json`):
  10,015 images, 7,470 unique lesions, 1,956 lesions with more than one image (up to 6 images), and 4,501
  images (44.9%) belong to those lesions. No lesion has conflicting diagnosis labels.
- The MedMNIST v2 paper states that datasets without an official split are split "randomly at the patient
  level" at 7:1:2. For DermaMNIST the dataset description says only "we split the images into training,
  validation and test set with a ratio of 7:1:2". HAM10000 provides no patient identifier, only
  `lesion_id`. The MedMNIST description does not say that the split respects `lesion_id`.
- MedMNIST files contain only images and labels. They do not contain image names or lesion identifiers.

### Estimate if the split is random by image

Simulation (200 random 7:1:2 image-level splits of the HAM10000 metadata, seed 0): on average 35.1% of test
images (standard deviation 1.0 percentage point across draws) have another image of the same lesion in the
training set. This is the leakage expected if DermaMNIST was split by image. It is an estimate, not a
measurement of the real DermaMNIST split.

### Cannot be checked here

- Whether the real DermaMNIST split is by image or by lesion. Matching MedMNIST rows to `lesion_id` would
  need the original HAM10000 images (two zip files of 1.37 GB and 1.40 GB on Harvard Dataverse, together
  above the remaining download budget) and an image matching step. Exact-duplicate hashing on the 64 x 64, 128 x 128 and
  224 x 224 arrays found 2 duplicate image pairs, both inside a single split, and none across splits. That
  test cannot detect different photographs of one lesion.
- Whether RetinaMNIST train and validation (a 9:1 split of the DeepDRiD training set) separate patients.
  DeepDRiD contains several fundus images per patient, and MedMNIST states the 9:1 split without
  mentioning patients. Patient identifiers are not in the MedMNIST files. The test set is the source
  validation set of DeepDRiD, which is an official source split (patient separation from the source
  training set is not documented in the material retrieved here, UNVERIFIED).
- Exact-duplicate hashing of RetinaMNIST (64 and 224) found no duplicate images in or across splits.

Consequence for experiments: DermaMNIST test accuracy may be optimistic if the split is by image.
Differences between methods are less affected than absolute values, but near-duplicate sensitivity can
favour methods that memorise (for example full fine-tuning at 100% labels). Results on DermaMNIST should
carry this caveat until a lesion-grouped split is available.

## Ethics and data protection

- Only public, de-identified data is used. No patient-level or institution-level data is collected.
- HAM10000: the article states that images with identifiable content (garments, jewellery, tattoos) were
  excluded, EXIF data was cleared, and the data collection was approved by the ethics committees of the
  Medical University of Vienna (protocol 1804/2017) and the University of Queensland (protocol 2017001223).
- DeepDRiD: the de-identification and consent procedure was not retrieved here (UNVERIFIED). The data is
  distributed publicly by its authors and by the MedMNIST authors.
- No attempt is made to identify individuals or to link images to other records. The metadata table used
  for the leakage estimate contains age, sex and body site per lesion; it is stored in git-ignored
  `data/external/` and only aggregate statistics are committed.
- Non-commercial terms apply to DermaMNIST (CC BY-NC 4.0), as described under Licences.
- Known biases: HAM10000 comes from two sites (Vienna, Austria and Queensland, Australia). Fundus images
  in DeepDRiD come from three screening studies named in the DeepDRiD repository README (Niching, Shanghai
  and Nationwide). Neither dataset represents the global
  population, and skin-tone and device information is not part of the MedMNIST files. Per-group
  performance cannot be reported.

## Loading

```python
from src.data.medmnist_data import get_dataset, class_names, make_label_subsets, load_label_subsets

train = get_dataset("retinamnist", "train", size=224, root="data")   # (PIL.Image, label:int, meta:dict)
subsets = load_label_subsets("data/splits/retinamnist_train_label_subsets.json")
indices = subsets["seed_0"]["0.01"]
```

Array sizes of the largest split (train): RetinaMNIST 64 x 64, 13 MB; RetinaMNIST 224 x 224, 163 MB;
DermaMNIST 64 x 64, 86 MB; DermaMNIST 128 x 128, 344 MB; DermaMNIST 224 x 224, 1.05 GB (about 1.4 GB of `.npy` cache for the 224 file).
`get_dataset` reads a split from the npz when no cache exists. For large arrays, run `prepare_cache` once
(see `reproducibility.md` for the commands). The cache holds one `.npy` file per split, which `get_dataset` opens
with memory mapping, so training processes do not each hold a copy in RAM.

## Not done

- An additional higher-resolution retinal dataset was not downloaded. The DeepDRiD GitHub repository is
  the source of RetinaMNIST (1.34 GB as reported by the GitHub API, including all challenge data), so it
  is not an independent second dataset and it would not fit the remaining download budget.

## Deferred downloads

The data files are downloaded with `scripts/download_data.py`, which uses `src/common/download.py` and checks the byte size and MD5 value listed in `configs/data.yaml`. Setting the environment variable `DOWNLOAD_LOG_FILE` makes the downloader append one provenance line per file to a local file; by default nothing is logged.

One item is not downloaded by any script:

| Item | Size | Manual steps |
|---|---|---|
| RETFound weights `YukunZhou/RETFound_mae_natureCFP`, file `RETFound_mae_natureCFP.pth` | 3,952,489,221 bytes (3.95 GB), gated | Create a Hugging Face account, accept the terms at https://huggingface.co/YukunZhou/RETFound_mae_natureCFP, log in with `huggingface-cli login`, download the file, and pass its path with `--weights`. Needed for H1 and H3. |
