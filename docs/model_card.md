# Model card

This file lists every pretrained model and the generative model used in the repository. No model in this repository is reported as trained or evaluated on the target data. All numbers below are parameter counts and throughput measured on random tensors. They are not results.

Measurement conditions: NVIDIA GeForce RTX 4060 8 GB, 20 steps per mode, random tensors at 224 x 224, the GPU shared with other jobs. Extraction uses fp16 autocast at batch 128 and times the model only. Fine-tuning uses bf16 autocast and AdamW. The raw numbers are in `results/benchmarks/backbone_throughput_rtx4060.json` and `ddpm_throughput_rtx4060.json`; parameter counts, licences and key checks are in `backbone_parameters_and_licences.json` and `backbone_checkpoint_key_check.json`.

## Encoders

| ID in `configs/backbones.yaml` | Source | Parameters (encoder) | Feature size | Weights licence | Pretraining data |
|---|---|---:|---:|---|---|
| `resnet50_in1k` | `timm/resnet50.a1_in1k` | 23,508,032 | 2048 | Apache 2.0 (model card) | ImageNet-1k, "ResNet strikes back" a1 recipe |
| `vits16_in21k` | `timm/vit_small_patch16_224.augreg_in21k_ft_in1k` | 21,665,664 | 384 | Apache 2.0 (model card) | ImageNet-21k, fine-tuned on ImageNet-1k |
| `dinov2_vits14` | `timm/vit_small_patch14_dinov2.lvd142m` | 21,628,800 | 384 | Apache 2.0 (model card) | LVD-142M, 142 million curated natural images |
| `dinov2_vitb14` | `timm/vit_base_patch14_dinov2.lvd142m` | 85,724,928 | 768 | Apache 2.0 (model card) | LVD-142M |
| `biomedclip_vitb16` | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` via `open_clip` | 85,798,656 (vision trunk) | 768 | MIT (model card) | UNVERIFIED (see the model card of the weights) |
| `retfound_vitl16` | `YukunZhou/RETFound_mae_natureCFP`, `RETFound_mae_natureCFP.pth` | about 304 M (standard ViT-L) | 1024 | reported CC BY-NC 4.0; UNVERIFIED (gated) | 904,170 colour fundus photographs, per the literature review |

Load checks (`python -m src.models.verify`): for the first five models, no encoder key is missing from the checkpoint. Only the classifier head is dropped for ResNet-50 and ViT-S/16. For BiomedCLIP the 768-dimensional class token of the vision trunk is used, before the 512-dimensional projection. The trunk followed by the projection reproduces the `open_clip` output with a maximum absolute difference of 0.0.

RETFound status: the weights are gated (login and acceptance of conditions) and the file is 3,952,489,221 bytes, above the 3 GB download limit used for this work. The loader is tested with a fake checkpoint only. The architecture is a timm `vit_large_patch16_224` with mean pooling over patch tokens and a final LayerNorm, as in the authors' code. The real key names are UNVERIFIED. RETFound runs need the weights downloaded by hand and passed with `--weights` (see `docs/reproducibility.md`); without the file every driver skips RETFound.

## Preprocessing

Images are resized to 224 x 224 when needed, converted to tensors and normalised with the mean and standard deviation of each model's own configuration. No centre crop is applied, because the fundus rim and lesion borders carry content. The timm configurations specify a centre crop (crop ratio 0.95 for ResNet-50, 0.9 for ViT-S/16), so this is a deliberate deviation. DINOv2 is built at 224 x 224 (16 x 16 patches of 14 pixels). timm resamples the 518-pixel position embedding on load, which differs from the resolution used in pretraining.

## Measured throughput and peak VRAM

| Model | Extraction (img/s) | Extraction peak VRAM (GB) | Fine-tune batch | Fine-tune (img/s) | Fine-tune peak VRAM (GB) |
|---|---:|---:|---:|---:|---:|
| ResNet-50 | 1,008 | 0.84 | 32 | 290 | 1.89 |
| ViT-S/16 | 1,655 | 0.49 | 64 | 430 | 2.62 |
| DINOv2 ViT-S/14 | 1,130 | 0.59 | 64 | 310 | 3.57 |
| DINOv2 ViT-B/14 | 404 | 1.25 | 32 | 110 | 4.71 |
| BiomedCLIP ViT-B/16 | 574 | 1.07 | 32 | 150 | 3.75 |
| RETFound ViT-L/16, random weights, gradient checkpointing | 181 | 2.14 | 8 | 27.5 | 6.09 |

Real runs are slower because of image decoding, evaluation passes and GPU sharing.

## Class-conditional DDPM

| Item | Value |
|---|---|
| Code | `src/generative`, settings in `configs/generative.yaml` |
| Architecture | U-Net, base 64 channels, multipliers 1, 2, 2, 4, 2 residual blocks per level, attention at 16 and 8 pixels, time and class conditioning by FiLM |
| Parameters | 19.41 M |
| Resolution | 64 x 64 |
| Diffusion | 1,000 steps, cosine schedule, label dropout 0.1 for classifier-free guidance, EMA 0.999 |
| Sampling | 100 strided DDIM steps, guidance scale 2.0 |
| Weights | none; trained from scratch, one model per dataset, fraction and seed, on the labelled subset only |
| Licence of generated images | follow the source data: CC BY-NC 4.0 for DermaMNIST, CC BY-SA 4.0 for RetinaMNIST until the upstream terms are clarified |
| Measured training throughput (batch 64, random tensors, 30 steps) | bf16: 0.362 s per step, 176.8 img/s, peak 5,726 MB. fp32: 0.500 s per step, 128.0 img/s, peak 6,506 MB |
| Training cost reference | The measured bf16 throughput above corresponds to about 7,240 s for 20,000 steps. This is arithmetic on the measured speed. The measured speed covers training steps |

The generator can only reproduce the images it sees. At 1 % labels some classes have one training image.

## Intended use and limits

The models are research artefacts for a label-efficiency comparison. They must not be used for diagnosis or screening. Saliency maps from these models are visualisations, not clinical findings. See `docs/limitations.md`.

## Citations to verify before publication

Not re-fetched in this documentation pass: BiomedCLIP (Zhang et al., arXiv 2303.00915), DINOv2 (Oquab et al., arXiv 2304.07193), ViT augreg (Steiner et al., 2021), ResNet strikes back (Wightman et al., 2021). RETFound: Zhou et al., Nature 2023, DOI 10.1038/s41586-023-06555-x. The entries in `docs/references.bib` take precedence.
