"""Convert aligned LIBERO patch labels or pixel masks into ordered camera targets."""

import numpy as np
from PIL import Image


def patch_mask(value):
    """Accept a 16x16/256 patch map or aligned 224x224 pixel mask.

    Pixel masks become fractional occupancy of the matching row-major 14x14
    SigLIP patches. Do not threshold fractional coverage or silently resize.
    Labels use [0,1], not [0,255].
    """
    mask = np.asarray(value, dtype=np.float32)
    if not np.all(np.isfinite(mask)) or np.any((mask < 0) | (mask > 1)):
        raise ValueError("CORA masks must be finite and in [0,1]")
    if mask.shape == (224, 224):
        mask = mask.reshape(16, 14, 16, 14).mean(axis=(1, 3))
    if mask.shape not in ((16, 16), (256,)):
        raise ValueError(f"expected 16x16, 256 or aligned 224x224 mask, got {mask.shape}")
    return mask.reshape(256)


def libero_patch_masks(data, base_image, wrist_image):
    if base_image.shape != (224, 224, 3) or wrist_image.shape != (224, 224, 3):
        raise ValueError("CORA masks require prealigned 224x224 images; implicit image resizing is unsafe")
    if "cora_base_patches" not in data or "cora_wrist_patches" not in data:
        raise ValueError("both CORA view mask fields are required (use zeros for empty targets)")
    return np.stack(
        (patch_mask(data["cora_base_patches"]), patch_mask(data["cora_wrist_patches"]), np.zeros(256, dtype=np.float32))
    )


def pixel_mask(value, image):
    mask = np.asarray(value, dtype=np.float32)
    if mask.shape != image.shape[:2]:
        raise ValueError(f"CORA needs a current-frame pixel mask {image.shape[:2]}, got {mask.shape}")
    if not np.isfinite(mask).all() or np.any((mask < 0) | (mask > 1)):
        raise ValueError("CORA pixel masks must be finite and in [0,1]")
    return mask


def libero_pixel_masks(data, base_image, wrist_image):
    if "cora_base_mask" not in data or "cora_wrist_mask" not in data:
        raise ValueError("CORA requires both current-frame camera masks")
    if base_image.shape != wrist_image.shape:
        raise ValueError("CORA requires matching source resolution across LIBERO views")
    return np.stack(
        (
            pixel_mask(data["cora_base_mask"], base_image),
            pixel_mask(data["cora_wrist_mask"], wrist_image),
            np.zeros(base_image.shape[:2], dtype=np.float32),
        )
    )


def resize_pixel_masks(masks, height, width):
    """Use the same rounded size and pad offsets as RGB; retain fractional masks."""
    if masks.ndim != 3:
        raise ValueError("CORA masks must be [views,height,width]")
    if masks.shape[-2:] == (height, width):
        return masks
    h, w = masks.shape[-2:]
    ratio = max(w / width, h / height)
    nh, nw = int(h / ratio), int(w / ratio)
    top, left = max(0, int((height - nh) / 2)), max(0, int((width - nw) / 2))
    result = np.zeros((len(masks), height, width), np.float32)
    for view, mask in enumerate(masks):
        resized = Image.fromarray(mask.astype(np.float32)).resize((nw, nh), resample=Image.Resampling.BILINEAR)
        result[view, top : top + nh, left : left + nw] = np.asarray(resized)
    return result
