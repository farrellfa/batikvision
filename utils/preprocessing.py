"""Shared image preprocessing utilities for BatikVision training and Flask inference."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

IMG_SIZE = (224, 224)

# ImageNet BGR channel means used by Keras ResNet50 (Caffe mode)
IMAGENET_BGR_MEAN = np.array([103.939, 116.779, 123.68], dtype=np.float32)


def load_image_rgb_224(image_source) -> Image.Image:
    """Open an image path or file-like object, honor EXIF orientation, convert RGB, resize 224x224."""
    if isinstance(image_source, Image.Image):
        img = image_source
    else:
        img = Image.open(image_source)
    img = ImageOps.exif_transpose(img).convert("RGB")
    if img.size != IMG_SIZE:
        img = img.resize(IMG_SIZE, Image.Resampling.LANCZOS)
    return img


def preprocess_for_cnn(img: Image.Image) -> np.ndarray:
    """Return float32 array scaled to [0, 1] with shape (224, 224, 3)."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return arr


def preprocess_for_resnet50(img: Image.Image) -> np.ndarray:
    """Return float32 array in Keras ResNet50 Caffe format (RGB->BGR, zero-centered)."""
    arr = np.asarray(img, dtype=np.float32)
    # RGB -> BGR
    arr = arr[..., ::-1].copy()
    arr -= IMAGENET_BGR_MEAN
    return arr
