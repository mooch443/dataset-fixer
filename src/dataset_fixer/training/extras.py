# dataset-fixer
# Copyright (c) 2026 Tristan Walter
# SPDX-License-Identifier: AGPL-3.0-only
# See ADDITIONAL-TERMS.txt for the terms under section 7.

"""Resolve supplemental training pairs into a private training projection."""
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


def _pairs(source, suffix=".txt"):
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
                yield image.resolve(), labels / image.relative_to(images).with_suffix(suffix), None
        return
    if not isinstance(source, (list, tuple)):
        raise ValueError("Expected a list of extra image/label pairs")
    for pair in source:
        metadata = None
        if isinstance(pair, Mapping) and set(pair) in (
            {"image", "label", "target_index"}, {"image", "label", "xyxy"}, {"image", "label", "xyxy", "source_wh", "crop_xyxy"}
        ):
            metadata = pair
            pair = (pair["image"], pair["label"])
        if isinstance(pair, Mapping) and set(pair) == {"image", "label"}:
            pair = (pair["image"], pair["label"])
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Each extra sample needs an image and a label path or explicit null")
        yield resolve(pair[0]), None if pair[1] is None else resolve(pair[1]), metadata


def _sources(config, suffix=".txt"):
    source = config.extra_samples
    if isinstance(source, Mapping) and source and set(source) <= {"positive", "negative"}:
        sources = source.items()
    else:
        sources = [(None, source)]
    for group, items in sources:
        for image, label, metadata in _pairs(items, suffix):
            yield group, image, label, metadata


def training_view(dataset, config, selection, *, output_dir=None):
    from .config import ModelTypes
    from ..convert import _semantic_case_id, _yolo_relative_path

    repeats = config.extra_repeats
    shares = (config.extra_positive_fraction, config.extra_negative_fraction)
    fractional = shares != (None, None)
    masks = dataset.format == "semantic_masks"
    view = copy(dataset)
    if masks:
        view._mask_paths = dict(dataset._mask_paths)
    held = {sha256_file(s.image_path) for s in dataset._samples if s.split != "train"}
    extras = []
    tracked = {}
    kinds = []
    for group, image, label, metadata in _sources(config, ".png" if masks else ".txt"):
        if image.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image extension: {image}")
        digest = sha256_file(image)
        if digest in held:
            raise ValueError(f"Extra sample duplicates a held-out image: {image}")
        width, height = _image_size(image)
        if masks:
            from PIL import Image
            from ..convert import _mask_values
            if label is None:
                label = output_dir / "extra-masks" / f"{digest}.png"
                label.parent.mkdir(parents=True, exist_ok=True)
                Image.new("L", (width, height)).save(label)
            mask, _ = _mask_values(label, threshold=128)
            if mask.shape != (height, width):
                raise ValueError(f"Extra mask dimensions differ from image: {label}")
            if image in view._mask_paths and view._mask_paths[image] != label:
                raise ValueError(f"Conflicting masks for {image}")
            view._mask_paths[image] = label
            boxes, positive = [], bool(mask.any())
        else:
            rows = [] if label is None else label.read_text(encoding="utf-8").splitlines()
            try:
                boxes = [_parse_yolo_line(line, dataset.task, dataset._metadata, width, height)
                         for line in rows if line.strip()]
            except ValueError as exc:
                raise ValueError(f"Invalid extra label {label}: {exc}") from exc
            positive = bool(boxes) and (not metadata or "target_index" in metadata)
        if metadata:
            if masks or dataset.task == Task.POLO:
                raise ValueError("Tracked regions require boxes, pose or instance polygons. Use image and label pairs for other tasks.")
            from .composite import TrackedTarget
            spec = TrackedTarget.parse(metadata, width, height, boxes)
            if group == "negative" and spec.class_id is not None:
                raise ValueError("A target_index cannot belong to a negative source")
            tracked[len(extras)] = spec
        if group == "positive" and not positive:
            raise ValueError("Positive extras require real labels and no background target")
        kinds.append("negative" if group == "negative" or not positive else "positive")
        extras.append(Sample(image, Path(image.name), "train", width, height, boxes, source_sha256=digest))
    if not extras:
        raise ValueError("extra_samples contains no images")
    if not masks:
        validate_dataset(extras, dataset._metadata, dataset.task)
    view._samples = list(dataset._samples)
    used = {s.relative_path.with_suffix("") for s in dataset._samples if s.split == "train"}
    targets, extra_names = {}, {}
    if fractional:
        for kind, share in zip(("positive", "negative"), shares):
            if share and kind not in kinds:
                raise ValueError(f"No {kind} extra samples for requested fraction")
    for index, sample in enumerate(extras):
        if fractional and not shares[int(kinds[index] == "negative")]:
            continue
        for repeat in range(repeats):
            name = Path(f"extra-{sample.source_sha256[:16]}-{index}-{repeat}")
            if name in used:
                raise ValueError(f"Extra sample would overwrite {name}")
            view._samples.append(replace(sample, relative_path=name.with_suffix(sample.image_path.suffix.lower())))
            item = view._samples[-1]
            if selection.task == "semantic_segment":
                filename = _semantic_case_id(item) + (".png" if selection.family == ModelTypes.YOLO else "")
            else:
                filename = _yolo_relative_path(item, flat=selection.family == ModelTypes.RFDETR).name
            extra_names[filename] = kinds[index]
            if index in tracked:
                targets[filename] = tracked[index]
    return view, targets, extra_names


class EpochMix:
    """Map prepared filenames to pools after native dataset sorting."""

    def __init__(self, names, config):
        self.names = names
        self.fractions = (config.extra_positive_fraction or 0, config.extra_negative_fraction or 0)
        self.seed = config.seed

    def pools(self, paths):
        groups = {None: [], "positive": [], "negative": []}
        loaded = set()
        for i, name in enumerate(paths):
            group = self.names.get(name)
            groups[group].append(i)
            if group:
                loaded.add(name)
        if loaded != self.names.keys() or not groups[None]:
            raise ValueError("Training requires all extra samples and at least one original training image")
        return tuple(groups.values())

    def sampler(self, paths, alignment):
        return EpochSampler(self.pools(paths), self.fractions, self.seed, alignment)

    def probabilities(self, paths):
        """nnU-Net samples source cases with replacement for a fixed patch budget."""
        weights = [0.] * len(paths)
        for pool, share in zip(self.pools(paths), (1 - sum(self.fractions), *self.fractions)):
            for position in pool:
                weights[position] = share / len(pool)
        return weights


class EpochSampler:
    """Keep the original pass, shuffle each extra pool in cycles, then mix."""

    def __init__(self, pools, fractions, seed, alignment):
        self.pools, self.seed, self.epoch = pools, seed, 0
        base = len(pools[0])
        if fractions is None:
            positive, negative = map(len, pools[1:])
        else:
            total = base / (1 - sum(fractions))
            positive, negative = (round(total * f) for f in fractions)
        pad = -(base + positive + negative) % alignment
        self.counts = (base + pad, positive, negative)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return sum(self.counts)

    def __iter__(self):
        from random import Random
        rng = Random(self.seed + self.epoch)
        self.epoch += 1  # Older Ultralytics loaders iterate without set_epoch.
        indices = []
        for pool, count in zip(self.pools, self.counts):
            while count:
                n = min(count, len(pool))
                indices.extend(rng.sample(pool, n))
                count -= n
        rng.shuffle(indices)
        return iter(indices)


def mixed_batches(data, dataset, mix):
    from torch.utils.data import BatchSampler

    if getattr(data.trainer, "world_size", 1) != 1:
        raise ValueError("Extra fractions require single-device training")
    batch = data._resolve_batch_size() if hasattr(data, "_resolve_batch_size") else data.train_config.batch_size
    accum = (data._effective_grad_accum_steps() if hasattr(data, "_effective_grad_accum_steps")
             else data.train_config.grad_accum_steps)
    names = (Path(dataset.coco.imgs[key]["file_name"]).name for key in dataset.ids)
    sampler = mix.sampler(names, batch * accum)
    batches = BatchSampler(sampler, batch, drop_last=False)
    batches.set_epoch = sampler.set_epoch
    return batches


def replace_sampler(loader, sampler):
    """Reuse native worker, collation and transfer options on legacy loaders."""
    return type(loader)(
        loader.dataset, sampler=sampler, batch_size=loader.batch_size,
        num_workers=loader.num_workers, collate_fn=loader.collate_fn,
        worker_init_fn=loader.worker_init_fn, pin_memory=loader.pin_memory,
        generator=loader.generator, persistent_workers=loader.persistent_workers,
        prefetch_factor=loader.prefetch_factor,
    )


def mixed_yolo_trainer(base, mix):
    class MixedTrainer(base):
        def get_dataloader(self, dataset_path, batch_size=16, rank=-1, mode="train"):
            loader = super().get_dataloader(dataset_path, batch_size, rank, mode)
            if mode != "train":
                return loader
            if rank != -1 or self.args.rect:
                raise ValueError("YOLO extra fractions require single-device training with rect=False")
            root = Path(dataset_path)
            paths = (Path(p).relative_to(root).as_posix() for p in loader.dataset.im_files)
            return replace_sampler(loader, mix.sampler(paths, loader.batch_size))

    return MixedTrainer
