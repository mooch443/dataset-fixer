# dataset-fixer
# Copyright (c) 2026 Tristan Walter
# SPDX-License-Identifier: AGPL-3.0-only
# See ADDITIONAL-TERMS.txt for the terms under section 7.

"""Render actual native augmentation samples through dataset-fixer's renderer."""
from __future__ import annotations

import json
import random
import tempfile
from contextlib import contextmanager
from dataclasses import replace
from itertools import zip_longest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from .config import ModelTypes, TrainingConfig
from .selection import select
from .augmentations import validate_augmentations


def _annotations(target, width, height):
    from ..models import Annotation
    rows = []
    if "locations" in target:
        return [Annotation(int(label), point=(float(x) * width, float(y) * height), radius=float(radius))
                for label, (x, y), radius in zip(target["labels"], target["locations"],
                                                 np.asarray(target["radii"]).reshape(-1))]
    boxes = np.asarray(target.get("boxes", []))
    labels = np.asarray(target.get("labels", []))
    points = np.asarray(target.get("keypoints", []))
    masks = np.asarray(target.get("masks", []))
    for i, (box, label) in enumerate(zip(boxes, labels)):
        x, y, w, h = box * [width, height, width, height]
        keypoints = None
        polygon = None
        if len(points):
            keypoints = [(float(p[0] * width), float(p[1] * height), float(p[2]) if len(p) > 2 else 2.0) for p in points[i]]
        if len(masks):
            import cv2
            mask = cv2.resize(masks[i].astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                polygon = max(contours, key=len).reshape(-1, 2).astype(float).tolist()
        rows.append(Annotation(int(label), bbox=(x-w/2, y-h/2, x+w/2, y+h/2), keypoints=keypoints, polygon=polygon))
    return rows


@contextmanager
def _preview_seed(seed):
    """Keep preview randomness reproducible without changing the caller's RNGs."""
    import torch
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.random.default_generator.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def visualize_augmentations(dataset, *, augmentations, weights, type, version, s,
                           model_type, config, split, options, selection=None):
    """Prepare native targets, then delegate all presentation to visualization."""
    if dataset.task.value == "id":
        from ..id.evaluation import augmentation_preview
        return augmentation_preview(dataset, augmentations, config, split, options, weights=weights)
    from ..convert import _semantic_case_id, _yolo_relative_path
    from ..planning import clone_sample
    from ..visualization import annotation_item, finish_visualization, select_visualization_records, visualize_records, VisualizationItem
    from .backends import prepare_data

    candidates = [sample for sample in dataset._samples if split is None or sample.split == split]
    selected = select_visualization_records(candidates, options)
    # The paired grid only has originals for the requested dataset. Training-only
    # extras belong to a separate view, including when previewing another split.
    config = replace(config or TrainingConfig(), seed=options.seed, extra_samples=None, extra_repeats=1,
                     extra_positive_fraction=None, extra_negative_fraction=None)
    selection = selection or select(dataset, type=type, version=version, s=s, weights=weights,
                       model_type=model_type, config=config)
    if config.resolution is None and selection.resolution is not None and not ({"imgsz", "model"} & config.backend_options.keys()):
        config = replace(config, resolution=selection.resolution)
    validate_augmentations(selection.family, config, augmentations)
    # Preview the training pipeline over the requested split(s), retaining the
    # full eligible pool for native mosaic/mixing. Only this private view is relabelled.
    preview_samples = []
    for sample in candidates:
        copied = clone_sample(sample, split="train")
        copied.relative_path = Path(sample.split) / sample.relative_path
        preview_samples.append(copied)
    view = dataset._materialized_view(preview_samples, view={"kind": "augmentation-preview", "split": split})
    originals = {copied.relative_path: original for copied, original in zip(preview_samples, candidates)}
    if selection.family == ModelTypes.NNUNET:
        config = replace(config, workers=0)  # deterministic native transforms, no background workers
    with tempfile.TemporaryDirectory(prefix="dataset-fixer-preview-") as temporary, _preview_seed(options.seed):
        result = SimpleNamespace(dataset=view, selection=selection, config=config, output_dir=Path(temporary),
                                 metadata={}, auxiliary_files={})
        prepared = prepare_data(result)
        by_source = {sample.image_path.resolve(): originals[sample.relative_path]
                     for sample in result.dataset._samples}
        if selection.family == ModelTypes.NNUNET:
            source_lookup = {_semantic_case_id(sample): by_source[sample.image_path.resolve()]
                             for sample in result.dataset._samples}
        elif "cases" in prepared.paths:
            cases = json.loads(prepared.paths["cases"].read_text())
            source_lookup = {
                str((prepared.location / row["prepared_image"]).resolve()):
                by_source[Path(row["source_image"]).resolve()] for row in cases
            }
        else:
            source_lookup = {str((prepared.location / "train" / "images" / _yolo_relative_path(
                sample, flat=selection.family == ModelTypes.RFDETR)).resolve()): originals[sample.relative_path]
                for sample in preview_samples}
        rows = _native_samples(result, prepared, augmentations, source_lookup, selected)
        items = []
        for pixels, annotations, semantic, source in rows:
            if pixels.shape[-1] == 1:
                pixels = np.repeat(pixels, 3, axis=-1)
            sample = replace(source, width=pixels.shape[1], height=pixels.shape[0], annotations=annotations)
            mask = None
            if semantic is not None:
                import cv2
                foreground = ((semantic > 0) & (semantic != 255)).astype(np.uint8)
                mask = cv2.resize(foreground, (sample.width, sample.height), interpolation=cv2.INTER_NEAREST) > 0
            augmented = annotation_item(sample, dataset.task, dataset._metadata, options,
                                        image=Image.fromarray(pixels), mask=mask, paired=False)
            original = annotation_item(source, dataset.task, dataset._metadata, options, paired=False)
            items.append(VisualizationItem(source.image_path, augmented.label,
                (replace(original.panels[0], title="Original"), replace(augmented.panels[0], title="Augmented")),
                augmented.foreground))
        chart = visualize_records(items, fit_aspect=True, options=replace(options, samples=None), prepare=lambda item: item,
                                  title=f"{selection.name} — native augmentation pipeline")
        return finish_visualization(chart, options)


def _rf_preview_dataset(result, prepared, augmentations):
    from .backends import rfdetr_configs, rfdetr_train_config
    from rfdetr.datasets.yolo import build_roboflow_from_yolo
    variant, mc, native_options = rfdetr_configs(result.selection, result.config, prepared, augmentations)
    for name in ("native_callbacks", "trainer", "trainer_options"):
        native_options.pop(name, None)
    tc = rfdetr_train_config(variant, dataset_dir=str(prepared.location), dataset_file="yolo", **native_options)
    dataset = build_roboflow_from_yolo("train", SimpleNamespace(**{**mc.model_dump(), **tc.model_dump()}), mc.resolution)
    if hasattr(tc, "resize_mode"):
        from .rf_resize import configure_dataset
        configure_dataset(dataset, mc, tc)
    return dataset


def _rf_pixels(image):
    pixels = image.numpy().transpose(1, 2, 0)
    if pixels.dtype == np.uint8:
        return pixels
    return np.clip((pixels * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]) * 255, 0, 255).astype(np.uint8)


def _hard_panel(title, image, box, labels, *, zoom=True):
    from PIL import ImageDraw
    from ..visualization import VisualizationPanel

    x, y, r, b = box
    side = min(*image.size, max(32, round(4 * max(r-x, b-y)))) if zoom else max(image.size)
    left = max(0, min(image.width-side, round((x+r-side)/2)))
    top = max(0, min(image.height-side, round((y+b-side)/2)))
    view = image.crop((left, top, min(left+side, image.width), min(top+side, image.height)))
    scale = 384 / side
    view = view.resize((round(view.width*scale), round(view.height*scale)), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(view)
    for rect, color in [(label, "#39caff") for label in labels] + [(box, "#99ff32")]:
        a, c, d, e = rect
        draw.rectangle(((a-left)*scale, (c-top)*scale, (d-left)*scale, (e-top)*scale), outline=color, width=2)
    return VisualizationPanel(title, np.asarray(view))


def _hard_preview(result, augmentations, options, *, positive):
    from .composite import TrackedTransform
    from ..visualization import VisualizationItem, finish_visualization, visualize_records

    native = _rf_preview_dataset(result, result.prepared, augmentations)
    transform = TrackedTransform(native, *result._hard_targets)
    # Repeats share a spec. Sample sources once, alternating crops and full frames.
    unique = {transform.targets[key]: i for i, key in enumerate(native.ids) if key in transform.targets
              and (transform.targets[key].class_id is not None) == positive}
    groups = [[spec for spec in unique if bool(spec.source_wh) == crop] for crop in (True, False)]
    for group in groups:
        random.shuffle(group)
    specs = [spec for pair in zip_longest(*groups) for spec in pair if spec is not None]

    def render(spec):
        raw = transform.raw[unique[spec]]
        before, box, labels, pixels, target = transform(*raw, preview=True)
        after = Image.fromarray(_rf_pixels(pixels))
        rows = _annotations(target, *after.size)
        marker, = [row.bbox for row in rows if row.class_id == -1]
        animals = [row.bbox for row in rows if row.class_id != -1]
        panels = (_hard_panel("Before", before, box, labels),
                  _hard_panel("Augmented", after, marker, animals),
                  _hard_panel("Full augmented view", after, marker, animals, zoom=False))
        kind = "Composite" if spec.source_wh else "Full frame"
        return VisualizationItem(Path(spec.name), f"{spec.name}  ·  {kind}", panels, np.zeros((384, 384), bool))

    title = ("Hard positives — green target (retained) · blue other labels" if positive else
             "Hard negatives — green target (background) · blue training labels")
    chart = visualize_records(specs[:options.samples], fit_aspect=True, options=replace(options, samples=None, columns=2),
                              prepare=render, title=title)
    finish_visualization(chart, options)


def _native_samples(result, prepared, augmentations, source_lookup, selected):
    """Thin adapters from native data loaders to RGB pixels and domain targets."""
    from .backends import train_nnunet, _yolo_options
    selection, config = result.selection, result.config
    rows = []
    selected_paths = [sample.image_path.resolve() for sample in selected]

    def indices(paths):
        lookup = {source_lookup[str(Path(path).resolve())].image_path.resolve(): i for i, path in enumerate(paths)}
        return [lookup[path] for path in selected_paths]

    if selection.family == ModelTypes.RFDETR:
        native = _rf_preview_dataset(result, prepared, augmentations)
        paths = [native.sv_dataset.get_image_info(i).image_path for i in range(len(native))]
        for i in indices(paths):
            image, target = native[i]
            pixels = _rf_pixels(image)
            rows.append((pixels, _annotations(target, pixels.shape[1], pixels.shape[0]), None, source_lookup[str(Path(paths[i]).resolve())]))
    elif selection.family == ModelTypes.YOLO:
        from ultralytics.cfg import get_cfg
        from ultralytics.data.build import build_yolo_dataset
        import yaml
        values = yaml.safe_load(prepared.data_yaml.read_text())
        native_options = _yolo_options(config, augmentations)
        for name in ("native_callbacks", "trainer"):
            native_options.pop(name, None)
        task = {"semantic_segment": "semantic", "polo": "locate"}.get(selection.task, selection.task)
        hyp = get_cfg(overrides={**native_options, "task": task})
        native = build_yolo_dataset(hyp, str(prepared.location / "train" / "images"),
                                    batch=hyp.batch if isinstance(hyp.batch, int) and hyp.batch > 0 else 1,
                                    data=values, mode="train")
        for i in indices(native.im_files):
            item = native[i]
            pixels = item["img"].numpy().transpose(1, 2, 0)
            target = {"boxes": item.get("bboxes", []), "labels": np.asarray(item.get("cls", [])).reshape(-1),
                      "keypoints": item.get("keypoints", [])}
            if task == "locate":
                target.update(locations=item["locations"], radii=item["radii"])
            if task == "segment":
                masks = np.asarray(item["masks"])
                target["masks"] = np.stack([masks[0] == j + 1 for j in range(len(target["labels"]))]) if hyp.overlap_mask and len(target["labels"]) else masks
            semantic = np.asarray(item["semantic_mask"]).squeeze() if task == "semantic" else None
            rows.append((pixels, _annotations(target, pixels.shape[1], pixels.shape[0]), semantic,
                         source_lookup[str(Path(native.im_files[i]).resolve())]))
    else:
        def collect(trainer):
            import torch
            old_threads = torch.get_num_threads()
            loaders = ()
            try:
                keys = list(source_lookup)
                trainer.do_split = lambda: (keys, keys)
                loaders = trainer.get_dataloaders()
                by_path = {source.image_path.resolve(): key for key, source in source_lookup.items()}
                for path in selected_paths:
                    key = by_path[path]
                    loaders[0].data_loader.indices = [key]
                    batch = next(loaders[0])
                    pixels = batch["data"][0].numpy().transpose(1, 2, 0)
                    pixels = np.clip((pixels - pixels.min()) / max(float(np.ptp(pixels)), 1e-8) * 255, 0, 255).astype(np.uint8)
                    target = batch["target"][0] if isinstance(batch["target"], list) else batch["target"]
                    rows.append((pixels, [], target[0, 0].numpy(), source_lookup[key]))
            finally:
                for loader in loaders:
                    if hasattr(loader, "_finish"):
                        loader._finish()
                torch.set_num_threads(old_threads)
        train_nnunet(result, prepared, augmentations, preview=collect)
    return rows


def publish_augmentation_preview(result, augmentations):
    """Shared startup artifact, rendered locally once and logged to the owned run."""
    if result.config.augmentation_samples == 0:
        return
    from ..visualization import VisualizationOptions
    config = result.config
    if result.selection.family == ModelTypes.ID:
        config = replace(config, backend_options={**config.backend_options,
                         "preprocessing": result.metadata["identity"]["preprocessing"]})
    path = result.output_dir / "augmentations.png"
    options = VisualizationOptions(samples=config.augmentation_samples, columns=3, seed=config.seed, show=False, destination=path)
    with _preview_seed(config.seed):
        visualize_augmentations(result.dataset, augmentations=augmentations,
            weights=result.selection.weights, type=result.selection.family, version=None, s=None,
            model_type=result.selection.task, config=config, split="train", options=options, selection=result.selection)
    _publish_grid(result, path)
    targets = getattr(result, "_hard_targets", None)
    for positive, filename in ((False, "hard_samples.png"), (True, "hard_positives.png")):
        if not targets or not any((t.class_id is not None) == positive for t in targets[0].values()):
            continue
        path = result.output_dir / filename
        with _preview_seed(config.seed):
            _hard_preview(result, augmentations, replace(options, destination=path), positive=positive)
        _publish_grid(result, path)


def _publish_grid(result, path):
    result.auxiliary_files[f"training/{path.name}"] = path
    from ..wandb import _optional_logging
    with _optional_logging(result.wandb_run) as run:
        if run is not None:
            import wandb
            run.log({f"training/{path.stem}": wandb.Image(str(path))})
