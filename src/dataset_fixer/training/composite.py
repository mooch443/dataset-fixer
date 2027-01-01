# dataset-fixer
# Copyright (c) 2026 Tristan Walter
# SPDX-License-Identifier: AGPL-3.0-only
# See ADDITIONAL-TERMS.txt for the terms under section 7.

"""Training-only target tracking and scale-preserving negative composites for native RF-DETR training."""
from __future__ import annotations

import math
import random
from copy import copy
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrackedTarget:
    box: tuple
    source_wh: tuple | None
    name: str = ""
    class_id: int | None = None

    def validate_labels(self, annotations, width, height):
        bounds = _bounds(self.box, width, height, 1.5)
        if self.source_wh and not _contains(bounds, (a.bbox for a in annotations)):
            raise ValueError(f"{self.name}: object outside the largest composite patch. Use a labeled full frame.")

    @classmethod
    def parse(cls, row, width, height, annotations):
        if "target_index" in row:
            index = row["target_index"]
            if type(index) is not int or not 0 <= index < len(annotations):
                raise ValueError("target_index must select a zero-based nonempty YOLO label row")
            selected = annotations[index]
            return cls(selected.bbox, None, Path(row["image"]).name, selected.class_id)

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
        spec = cls(box, (w, h), Path(row["image"]).name)
        spec.validate_labels(annotations, width, height)
        return spec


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


def _paste(image, box, patch, source_wh, boxes, animals=(), *, geometry=False):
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
        placed = result, [u + x1, v + y1, u + x2, v + y2], mapped
        return (*placed, (bounds, u, v, pw, ph)) if geometry else placed
    return None


def _paste_annotations(combined, target, placement):
    """Apply the exact image crop, resize and translation to instance targets."""
    import torch

    (left, top, right, bottom), x, y, w, h = placement
    if "keypoints" in target:
        points = target["keypoints"].clone()
        xy = points[..., :2]
        xy.sub_(xy.new_tensor([left, top])).mul_(xy.new_tensor([w / (right-left), h / (bottom-top)]))
        inside = ((xy >= 0) & (xy < xy.new_tensor([w, h]))).all(-1)
        xy.add_(xy.new_tensor([x, y]))
        points[~inside | (points[..., 2] == 0)] = 0
        combined["keypoints"] = torch.cat((combined["keypoints"], points))
    if "masks" in target:
        masks = target["masks"][:, top:bottom, left:right]
        canvas = combined["masks"].new_zeros((len(masks), *combined["masks"].shape[1:]))
        resized = torch.nn.functional.interpolate(masks[:, None].float(), (h, w), mode="nearest-exact")
        canvas[:, y:y+h, x:x+w] = resized[:, 0]
        combined["masks"] = torch.cat((combined["masks"], canvas))


class TrackedTransform:
    """Wrap the training transform only. No state is shared between worker processes."""

    def __init__(self, dataset, targets, extra_names):
        self.raw = copy(dataset)
        self.transform = self.raw._transforms
        self.raw._transforms = None
        self.targets = {}
        self.backgrounds = []
        for index, key in enumerate(dataset.ids):
            name = Path(dataset.coco.imgs[key]["file_name"]).name
            if name in targets:
                self.targets[key] = targets[name]
            elif name not in extra_names and dataset.coco.imgToAnns.get(key):
                self.backgrounds.append(index)
        if len(self.targets) != len(targets):
            raise ValueError("RF-DETR did not load all hard targets")
        if not self.backgrounds and any(n.source_wh for n in targets.values()):
            raise ValueError("Cropped hard targets need annotated training images")

    def __call__(self, image, target, *, preview=False):
        import torch

        spec = self.targets.get(target["image_id"].item())
        if spec is None:
            return self.transform(image, target)
        box = spec.box
        if spec.source_wh:
            for index in random.sample(self.backgrounds, min(12, len(self.backgrounds))):
                base, labels = self.raw[index]
                placed = _paste(base, box, image, spec.source_wh, labels["boxes"].tolist(),
                                target["boxes"].tolist(), geometry=True)
                if placed:
                    image, box, mapped, placement = placed
                    combined = dict(labels, image_id=target["image_id"])
                    if mapped:
                        extra = labels["boxes"].new_tensor(mapped)
                        combined["boxes"] = torch.cat((labels["boxes"], extra))
                        area = (extra[:, 2:] - extra[:, :2]).prod(dim=1)
                        combined["area"] = torch.cat((labels["area"], area))
                        _paste_annotations(combined, target, placement)
                        for key in ("labels", "iscrowd"):
                            combined[key] = torch.cat((labels[key], target[key]))
                    target = combined
                    break
            else:
                raise ValueError("No unobstructed placement for hard negative on training images")

        # Tag the real positive in place. Only background targets need an
        # additional box. Match after conversion, which can reorder YOLO rows.
        fields = ("boxes", "labels", "area", "iscrowd")
        marked = target.copy()
        if spec.class_id is not None:
            delta = (target["boxes"] - target["boxes"].new_tensor(box)).abs().amax(dim=1)
            match = (target["labels"] == spec.class_id) & (delta < 0.05)
            if match.sum().item() != 1:
                raise ValueError(f"{spec.name}: cannot uniquely identify hard positive in native labels")
            marked["labels"] = target["labels"].masked_fill(match, -1)
        else:
            area = (box[2] - box[0]) * (box[3] - box[1])
            for key, value in zip(fields, (box, -1, area, 0)):
                marked[key] = torch.cat((target[key], target[key].new_tensor([value])))

            # Keep all per-instance tensors aligned until the marker is removed.
            for key in ("keypoints", "masks"):
                if key in target:
                    values = target[key]
                    dummy = values.new_zeros((1, *values.shape[1:]))
                    if key == "masks":
                        x, y, r, b = box
                        dummy[0, int(y):math.ceil(b), int(x):math.ceil(r)] = True
                    marked[key] = torch.cat((values, dummy))
                    fields += (key,)

        for _ in range(32):
            trial = {k: v.clone() if torch.is_tensor(v) else v for k, v in marked.items()}
            pixels, out = self.transform(image, trial)
            marker = out["labels"] == -1
            if marker.sum().item() != 1:
                continue
            if preview:
                return image, box, target["boxes"].tolist(), pixels, out
            out = out.copy()
            if spec.class_id is not None:
                out["labels"] = out["labels"].masked_fill(marker, spec.class_id)
            else:
                for key in fields:
                    out[key] = out[key][~marker]
            return pixels, out
        kind = "positive" if spec.class_id is not None else "negative"
        raise ValueError(f"{spec.name}: augmentation discarded the hard {kind} in all 32 attempts")
