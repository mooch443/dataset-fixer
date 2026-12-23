# dataset-fixer
# Copyright (c) 2026 Tristan Walter
# SPDX-License-Identifier: AGPL-3.0-only
# See ADDITIONAL-TERMS.txt for the terms under section 7.

"""Training-only, scale-preserving hard negatives for native RF-DETR detection."""
from __future__ import annotations

import math
import random
from copy import copy
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Negative:
    box: tuple
    source_wh: tuple | None
    name: str = ""

    def validate_labels(self, annotations, width, height):
        bounds = _bounds(self.box, width, height, 1.5)
        if self.source_wh and not _contains(bounds, (a.bbox for a in annotations)):
            raise ValueError(f"{self.name}: object outside the largest composite patch. Use a labeled full frame.")

    @classmethod
    def parse(cls, row, width, height):
        def coords(key, size, kind):
            values = row.get(key)
            if (not isinstance(values, (tuple, list)) or len(values) != size or
                    not all(type(v) in kind and math.isfinite(v) for v in values)):
                raise ValueError(f"Invalid hard negative {key}")
            return tuple(values)

        box = coords("xyxy", 4, (int, float))
        x, y, r, b = box
        if not (0 <= x < r <= width and 0 <= y < b <= height):
            raise ValueError("Hard negatives require an in-image xyxy target")
        if "crop_xyxy" not in row:
            return cls(box, None, Path(row["image"]).name)
        w, h = coords("source_wh", 2, (int,))
        x, y, r, b = coords("crop_xyxy", 4, (int,))
        if not (0 <= x < r <= w and 0 <= y < b <= h and (r-x, b-y) == (width, height)):
            raise ValueError("crop_xyxy must match the PNG dimensions within source_wh")
        return cls(box, (w, h), Path(row["image"]).name)


def _bounds(box, width, height, margin):
    x, y, r, b = box
    pad = max(r - x, b - y) * margin
    return (max(0, int(x - pad)), max(0, int(y - pad)),
            min(width, math.ceil(r + pad)), min(height, math.ceil(b + pad)))


def _contains(bounds, animals):
    left, top, right, bottom = bounds
    # Allow subpixel roundoff from normalized YOLO coordinates.
    return all(left - 1e-3 <= x and top - 1e-3 <= y and r <= right + 1e-3 and b <= bottom + 1e-3
               for x, y, r, b in animals)


def _paste(image, box, patch, source_wh, boxes, animals=()):
    """Match local appearance without covering labels or shrinking the target."""
    import numpy as np
    from PIL import Image

    w, h = image.size
    sx, sy = w / source_wh[0], h / source_wh[1]
    x, y, r, b = box
    for margin in (1.5, 0.5):
        left, top, right, bottom = bounds = _bounds(box, *patch.size, margin)
        if not _contains(bounds, animals):
            continue
        pw = max(1, round((right - left) * sx))
        ph = max(1, round((bottom - top) * sy))
        tile = patch.crop((left, top, right, bottom)).resize((pw, ph), Image.Resampling.BILINEAR)
        ax, ay = pw / (right - left), ph / (bottom - top)
        x1, y1 = (x - left) * ax, (y - top) * ay
        x2, y2 = (r - left) * ax, (b - top) * ay

        def signature(pic):
            return np.asarray(pic.resize((8, 8), Image.Resampling.BOX), dtype=np.float32)

        reference = signature(tile)
        best = None
        for _ in range(24):
            u, v = random.randint(0, w - pw), random.randint(0, h - ph)
            # If a target touches the crop edge, keep that cut at the canvas edge.
            if x1 < 2 or pw - x2 < 2:
                u = 0 if x1 < 2 else w - pw
            if y1 < 2 or ph - y2 < 2:
                v = 0 if y1 < 2 else h - ph
            if any(u < c and v < d and u + pw > a and v + ph > b0 for a, b0, c, d in boxes):
                continue
            delta = signature(image.crop((u, v, u + pw, v + ph))) - reference
            score = np.abs(delta).mean()
            if best is None or score < best[0]:
                best = score, u, v, delta.mean(axis=(0, 1))
        if best is None:
            continue
        _, u, v, offset = best
        values = np.asarray(tile, np.float32) + np.clip(offset, -48, 48)
        tile = Image.fromarray(np.clip(values, 0, 255).astype("uint8"))

        # Round the corners and fade smoothly to zero outside the protected box.
        def distance(n, lo, hi):
            pos = np.arange(n, dtype=np.float32) + 0.5
            return np.maximum(0, np.maximum((lo - pos) / max(lo, 1), (pos - hi) / max(n - hi, 1)))

        radius = np.hypot(distance(ph, y1, y2)[:, None], distance(pw, x1, x2))
        # Keep labeled objects opaque and feather their edges into the host.
        mapped = []
        for start_x, start_y, end_x, end_y in animals:
            x0 = max(0, (start_x - left) * ax)
            y0 = max(0, (start_y - top) * ay)
            x3 = min(pw, (end_x - left) * ax)
            y3 = min(ph, (end_y - top) * ay)
            mapped.append([u + x0, v + y0, u + x3, v + y3])
            radius = np.minimum(radius, np.hypot(distance(ph, y0, y3)[:, None], distance(pw, x0, x3)))
        alpha = (1 + np.cos(np.pi * np.minimum(radius, 1))) * 127.5
        result = image.copy()
        result.paste(tile, (u, v), Image.fromarray(alpha.astype("uint8")))
        return result, [u + x1, v + y1, u + x2, v + y2], mapped
    return None


class HardNegativeTransform:
    """Wrap the training transform only. No state is shared between worker processes."""

    def __init__(self, dataset, negatives, extra_names):
        self.raw = copy(dataset)
        self.transform = self.raw._transforms
        self.raw._transforms = None
        self.negatives = {}
        self.backgrounds = []
        for index, key in enumerate(dataset.ids):
            name = Path(dataset.coco.imgs[key]["file_name"]).name
            if name in negatives:
                self.negatives[key] = negatives[name]
            elif name not in extra_names and dataset.coco.imgToAnns.get(key):
                self.backgrounds.append(index)
        if len(self.negatives) != len(negatives):
            raise ValueError("RF-DETR did not load all hard negatives")
        if not self.backgrounds and any(n.source_wh for n in negatives.values()):
            raise ValueError("Cropped hard negatives need annotated training images")

    def __call__(self, image, target, *, preview=False):
        import torch

        spec = self.negatives.get(target["image_id"].item())
        if spec is None:
            return self.transform(image, target)
        box = spec.box
        if spec.source_wh:
            for index in random.sample(self.backgrounds, min(12, len(self.backgrounds))):
                base, labels = self.raw[index]
                placed = _paste(base, box, image, spec.source_wh, labels["boxes"].tolist(),
                                target["boxes"].tolist())
                if placed:
                    image, box, mapped = placed
                    combined = dict(labels, image_id=target["image_id"])
                    if mapped:
                        extra = labels["boxes"].new_tensor(mapped)
                        combined["boxes"] = torch.cat((labels["boxes"], extra))
                        area = (extra[:, 2:] - extra[:, :2]).prod(dim=1)
                        combined["area"] = torch.cat((labels["area"], area))
                        for key in ("labels", "iscrowd"):
                            combined[key] = torch.cat((labels[key], target[key]))
                    target = combined
                    break
            else:
                raise ValueError("No unobstructed placement for hard negative on training images")

        # Carry a private marker through the same stochastic geometry as the real boxes.
        marker = {"boxes": [box], "labels": [-1], "area": [(box[2] - box[0]) * (box[3] - box[1])], "iscrowd": [0]}
        for _ in range(32):
            trial = target.copy()
            for key, value in marker.items():
                trial[key] = torch.cat((target[key], target[key].new_tensor(value)))
            pixels, out = self.transform(image, trial)
            keep = out["labels"] != -1
            if (~keep).any():
                if preview:
                    # Only the renderer needs the private marker and pre-transform scene.
                    return image, box, target["boxes"].tolist(), pixels, out
                out = out.copy()
                for key in marker:
                    out[key] = out[key][keep]
                return pixels, out
        raise ValueError("Augmentation discarded the hard negative in all 32 attempts")
