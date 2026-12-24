# dataset-fixer
# Copyright (c) 2026 Tristan Walter
# SPDX-License-Identifier: AGPL-3.0-only
# See ADDITIONAL-TERMS.txt for the terms under section 7.

"""Opt-in RF-DETR detection geometry shared by training and prediction."""
from dataclasses import dataclass
from typing import Literal

from PIL import Image, ImageOps
from rfdetr.config import TrainConfig


class AspectTrainConfig(TrainConfig):
    # RF-DETR serializes model_dump() into both best weights and recovery files.
    resize_mode: Literal["letterbox", "rectangular"]


@dataclass(frozen=True)
class AspectResize:
    mode: str
    edge: int
    block: int

    def geometry(self, width, height):
        scale = self.edge / max(width, height)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        step = self.edge if self.mode == "letterbox" else self.block
        dw, dh = (-w) % step, (-h) % step
        left, top = dw // 2, dh // 2
        return (w, h), (left, top, dw - left, dh - top)

    def __call__(self, image, target=None):
        from rfdetr.datasets._torchvision import Resize
        (w, h), padding = self.geometry(*image.size)
        image, target = Resize((h, w))(image, target)
        image = ImageOps.expand(image, padding, fill=(124, 116, 104))
        if target is not None:
            x, y = padding[:2]
            boxes = target["boxes"]
            target["boxes"] = boxes + boxes.new_tensor([x, y, x, y])
            target["size"] = target["size"].new_tensor(image.size[::-1])
        return image, target

    def predict(self, native, path, threshold):
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        width, height = image.size
        (w, h), (x, y, _, _) = self.geometry(width, height)
        canvas, _ = self(image)
        result = native.predict(canvas, shape=canvas.size[::-1], threshold=threshold, include_source_image=False)
        boxes = result.xyxy.astype(float, copy=True)
        boxes[:, ::2] = (boxes[:, ::2] - x).clip(0, w) * width / w
        boxes[:, 1::2] = (boxes[:, 1::2] - y).clip(0, h) * height / h
        return result, boxes


def _generated_resize(step):
    from rfdetr.datasets._torchvision import RandomResize
    if isinstance(step, RandomResize):
        return True
    # Custom CPU augmentations wrap the generated resize in an Albumentations sequence.
    parts = getattr(getattr(step, "transform", None), "transforms", ())
    return len(parts) == 1 and [type(t).__name__ for t in getattr(parts[0], "transforms", ())] == [
        "SmallestMaxSize", "CappedLongestMaxSize"]


def configure_dataset(dataset, mc, tc):
    if not hasattr(tc, "resize_mode") or getattr(dataset, "_df_resize_installed", False):
        return dataset
    steps = getattr(dataset._transforms, "transforms", ())
    indices = [i for i, step in enumerate(steps) if _generated_resize(step)]
    if len(indices) != 1:
        raise ValueError("Cannot identify the generated RF-DETR resize. Use a supported RF-DETR release or resize_mode='native'.")
    # Even in 1.14, a fixed (H, W) resizes directly, while the proportional
    # pipeline caps the long edge at 1333. Only replace that sizing step.
    steps[indices[0]] = AspectResize(tc.resize_mode, mc.resolution, mc.patch_size * mc.num_windows)
    dataset._df_resize_installed = True
    return dataset
