"""Training augmentation (protocol section 6): random resized crop (scale 0.7 to 1.0), flips, light colour jitter.

Flips are set per dataset in configs/protocol.yaml. Fundus images carry anatomy with a fixed layout (optic disc
and macula position relative to the eye), so RetinaMNIST uses no flips. Dermoscopy images have no canonical
orientation, so DermaMNIST uses horizontal and vertical flips. No mixup, no cutmix.
"""
from __future__ import annotations

from torchvision import transforms


def build_train_transform(native_size: int, final_transform, flips: dict, crop_scale=(0.7, 1.0),
                          jitter: float = 0.1) -> transforms.Compose:
    """PIL image at the native size -> augmentation -> the backbone's resize, ToTensor and Normalize."""
    ops = [transforms.RandomResizedCrop(native_size, scale=tuple(crop_scale), ratio=(0.9, 1.1),
                                        interpolation=transforms.InterpolationMode.BICUBIC)]
    if flips.get("horizontal"):
        ops.append(transforms.RandomHorizontalFlip())
    if flips.get("vertical"):
        ops.append(transforms.RandomVerticalFlip())
    ops.append(transforms.ColorJitter(brightness=jitter, contrast=jitter, saturation=jitter))
    ops.append(final_transform)
    return transforms.Compose(ops)
