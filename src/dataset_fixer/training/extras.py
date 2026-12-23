# dataset-fixer
# Copyright (c) 2026 Tristan Walter
# SPDX-License-Identifier: AGPL-3.0-only
# See ADDITIONAL-TERMS.txt for the terms under section 7.

"""Resolve supplemental detection pairs into a private training projection."""
from __future__ import annotations

import json
from collections.abc import Mapping
from copy import copy
from dataclasses import replace
from pathlib import Path

from ..io import _image_size, _parse_yolo_line
from ..models import Sample, Task
from ..sources import filesystem_path
from ..utils import IMAGE_SUFFIXES, sha256_file
from ..validation import validate_dataset


def _pairs(source):
    base = Path.cwd()
    if isinstance(source, (str, Path)):
        path = filesystem_path(source)
        if path.is_dir():
            base = path
            source = {"images": "images", "labels": "labels"}
        else:
            base = path.parent
            source = json.loads(path.read_text(encoding="utf-8"))

    def resolve(value):
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError("Expected an extra image or label path")
        return (base / filesystem_path(value)).resolve()

    if isinstance(source, Mapping):
        if set(source) != {"images", "labels"}:
            raise ValueError("Use images and labels directories for extra_samples")
        images, labels = resolve(source["images"]), resolve(source["labels"])
        for folder in images, labels:
            if not folder.is_dir():
                raise NotADirectoryError(folder)
        for image in sorted(images.rglob("*")):
            if image.is_file() and image.suffix.lower() in IMAGE_SUFFIXES:
                yield image.resolve(), labels / image.relative_to(images).with_suffix(".txt"), None
        return
    if not isinstance(source, (list, tuple)):
        raise ValueError("Expected a list of extra image/label pairs")
    for pair in source:
        metadata = None
        if isinstance(pair, Mapping) and set(pair) in (
            {"image", "label", "xyxy"}, {"image", "label", "xyxy", "source_wh", "crop_xyxy"}
        ):
            metadata = pair
            pair = (pair["image"], pair["label"])
        if isinstance(pair, Mapping) and set(pair) == {"image", "label"}:
            pair = (pair["image"], pair["label"])
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Each extra sample needs an image and a label path or explicit null")
        yield resolve(pair[0]), None if pair[1] is None else resolve(pair[1]), metadata


def training_view(dataset, source, repeats):
    if dataset.task != Task.DETECT:
        raise ValueError("extra_samples requires object detection")
    held = {sha256_file(s.image_path) for s in dataset._samples if s.split != "train"}
    extras = []
    negatives = {}
    for image, label, metadata in _pairs(source):
        if image.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image extension: {image}")
        digest = sha256_file(image)
        if digest in held:
            raise ValueError(f"Extra sample duplicates a held-out image: {image}")
        width, height = _image_size(image)
        if metadata:
            from .composite import Negative
            negatives[len(extras)] = Negative.parse(metadata, width, height)
        rows = [] if label is None else label.read_text(encoding="utf-8").splitlines()
        try:
            boxes = [_parse_yolo_line(line, Task.DETECT, dataset._metadata, width, height)
                     for line in rows if line.strip()]
        except ValueError as exc:
            raise ValueError(f"Invalid extra label {label}: {exc}") from exc
        if metadata:
            negatives[len(extras)].validate_labels(boxes, width, height)
        extras.append(Sample(image, Path(image.name), "train", width, height, boxes, source_sha256=digest))
    if not extras:
        raise ValueError("extra_samples contains no images")
    validate_dataset(extras, dataset._metadata, Task.DETECT)
    view = copy(dataset)
    view._samples = list(dataset._samples)
    used = {s.relative_path.with_suffix("") for s in dataset._samples if s.split == "train"}
    from ..convert import _yolo_relative_path
    targets, extra_names = {}, set()
    for index, sample in enumerate(extras):
        for repeat in range(repeats):
            name = Path(f"extra-{sample.source_sha256[:16]}-{index}-{repeat}")
            if name in used:
                raise ValueError(f"Extra sample would overwrite {name}")
            view._samples.append(replace(sample, relative_path=name.with_suffix(sample.image_path.suffix.lower())))
            filename = _yolo_relative_path(view._samples[-1], flat=True).name
            extra_names.add(filename)
            if index in negatives:
                targets[filename] = negatives[index]
    return view, targets, extra_names
