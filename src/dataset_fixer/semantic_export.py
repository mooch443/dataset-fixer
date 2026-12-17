# dataset-fixer
# Copyright (c) 2026 Tristan Walter
# SPDX-License-Identifier: AGPL-3.0-only
# See ADDITIONAL-TERMS.txt for the terms under section 7.

from __future__ import annotations

import os
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping

import numpy as np
from PIL import Image
from tqdm.auto import tqdm

from .artifacts import (
    DATASET_INFO_SCHEMA,
    LINEAGE_SCHEMA,
    collect_report_payloads,
    dataset_info_path,
    lineage_path,
    prune_report_directory,
    source_dataset_id,
    source_info_path,
    split_image_summary,
    stable_dataset_id,
    write_json,
    write_lineage,
)
from .dataset_comparison import (
    compare_dataset_states,
    dataset_report_state,
    report_state_from_samples,
)
from .errors import DatasetValidationError, ValidationIssue
from .models import Sample, Task
from .segmentation import rasterize_annotations
from .sources import filesystem_path
from .split_group_audit import (
    audit_split_groups,
    print_split_group_audit,
    write_split_group_audit,
)
from .utils import (
    ensure_safe_destination,
    environment_snapshot,
    normalize_split,
    settings_fingerprint,
    sha256_file,
    slugify,
)
from .validation_audit import stage_load_validation_audit

if TYPE_CHECKING:
    from .dataset import Dataset


def export_semantic_masks(
    dataset: "Dataset",
    *,
    destination: str | Path | None,
    name: str | None,
    splits: Iterable[str] | None,
    visualize: bool,
    visualize_kwargs: Mapping[str, Any],
    visualize_kwargs_description: Mapping[str, Any],
    progress: bool,
    dry_run: bool,
) -> "Dataset":
    """Publish polygon annotations as paired binary foreground masks."""

    if dataset.task is not Task.SEGMENT:
        raise DatasetValidationError(
            ValidationIssue(
                "Semantic-mask export requires a segmentation dataset",
                value=dataset.task.value,
                expected="task='segment'",
            )
        )
    selected = {normalize_split(split) for split in splits} if splits else set(dataset.splits)
    missing_splits = selected - set(dataset.splits)
    if missing_splits:
        raise ValueError(
            f"Unknown semantic-mask splits {sorted(missing_splits)}; available splits are {dataset.splits}"
        )
    samples = [sample for sample in dataset._samples if sample.split in selected]
    if not samples:
        raise DatasetValidationError("No images selected for semantic-mask export")
    missing_geometry = [
        annotation.source_id
        for sample in samples
        for annotation in sample.annotations
        if not annotation.polygon and annotation.rle is None
    ]
    if missing_geometry:
        raise DatasetValidationError(
            ValidationIssue(
                "Semantic-mask export requires mask geometry for every annotation",
                value=missing_geometry[:10],
                expected="polygon, polygon-with-holes, multipart polygons, or RLE",
            )
        )
    _assert_unique_mask_paths(samples)
    group_validation, group_report = audit_split_groups(
        dataset,
        exported_splits=selected,
    )
    print_split_group_audit(group_report)

    settings = {
        "format": "semantic_masks",
        "splits": sorted(selected),
        "mask_encoding": {"background": 0, "foreground": 255},
        "class_handling": "foreground_union",
        "polygon_rasterization": {
            "source_fill_rule": "even_odd",
            "postprocessing": "none",
        },
        "layout": "<split>/images and <split>/masks/0",
        "visualize": visualize,
        "visualize_kwargs": dict(visualize_kwargs_description),
    }
    fingerprint = settings_fingerprint(settings)
    final_name = slugify(name or f"{dataset.name}__semantic-masks__{fingerprint}")
    final_destination = (
        filesystem_path(destination).resolve()
        if destination is not None
        else (dataset.location.parent / final_name).resolve()
    )
    ensure_safe_destination(dataset.location, final_destination)
    print(f"\nsemantic-mask export: {final_name}")
    print(f"Destination: {final_destination}")
    print(f"Images: {len(samples)} | splits: {sorted(selected)}")
    if dry_run:
        print("Dry run complete; no semantic-mask dataset was published.")
        return dataset

    final_destination.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{final_destination.name}.tmp-",
            dir=final_destination.parent,
        )
    )
    records: list[dict[str, Any]] = []
    output_samples: list[Sample] = []
    output_masks: dict[Path, Path] = {}
    warnings = list(dataset.warnings)
    try:
        reports = staging / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        write_split_group_audit(reports, group_report)
        load_validation, _ = stage_load_validation_audit(
            dataset._validation_audit,
            dataset._validation_audit_visualization,
            reports,
        )
        iterator = tqdm(samples, desc="Exporting semantic masks", unit="image", disable=not progress)
        for sample in iterator:
            image_output = staging / sample.split / "images" / sample.relative_path
            mask_relative = sample.relative_path.with_suffix(".png")
            mask_output = staging / sample.split / "masks" / "0" / mask_relative
            image_output.parent.mkdir(parents=True, exist_ok=True)
            mask_output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sample.image_path, image_output)

            mask_array = rasterize_annotations(
                sample.annotations,
                width=sample.width,
                height=sample.height,
            ).astype(bool)
            mask = Image.fromarray(mask_array.astype(np.uint8) * 255, mode="L")
            has_foreground = bool(mask_array.any())
            mask.save(mask_output, format="PNG", optimize=False)
            record = _provenance_record(
                dataset,
                sample,
                image_output,
                mask_output,
                staging,
                settings,
                has_foreground=has_foreground,
            )
            label_fn = visualize_kwargs.get("label_fn")
            if label_fn is not None:
                display_label = label_fn(image_output)
                if display_label is not None and not isinstance(display_label, str):
                    raise TypeError("label_fn must return a string or None")
                record["display_label"] = display_label
            records.append(record)
            output_samples.append(
                Sample(
                    image_path=image_output,
                    relative_path=sample.relative_path,
                    split=sample.split,
                    width=sample.width,
                    height=sample.height,
                    annotations=list(sample.annotations),
                    source_sha256=record["output_image_sha256"],
                    provenance=record,
                )
            )
            output_masks[image_output] = mask_output

        _validate_semantic_tree(staging, records)
        audits = dict(dataset._manifest.get("audits") or {})
        audits.update(collect_report_payloads(reports))
        if group_validation.get("status") == "not_applicable":
            audits.pop("split_group_audit", None)
        prune_report_directory(reports)
        report_visualize_kwargs = dict(visualize_kwargs)
        baseline_state = dataset_report_state(dataset)
        candidate_state = report_state_from_samples(
            root=staging,
            name=final_name,
            task=Task.SEGMENT.value,
            format_name="semantic_masks",
            classes=dataset.classes,
            samples=output_samples,
            mask_paths=output_masks,
            details=records,
            # Source coverage is inherited from the operation that produced the
            # polygons, so a mask export reports it exactly like a YOLO export.
            coverage=audits.get("coverage.source_coverage"),
        )
        comparison = compare_dataset_states(
            baseline_state,
            candidate_state,
            destination=reports / "plots.png",
            visualize_kwargs=report_visualize_kwargs,
        )
        plot = comparison.plot
        visuals = ["reports/plots.png"] if plot is not None else []
        if load_validation.get("skipped_count", 0) or load_validation.get("fixed_count", 0):
            load_validation["report"] = (
                "reports/dataset-info.json#audits.load_validation_audit"
            )
            load_validation["visualization"] = None
            if isinstance(audits.get("load_validation_audit"), dict):
                audits["load_validation_audit"]["report"] = load_validation["report"]
                audits["load_validation_audit"]["visualization"] = None

        environment = environment_snapshot()
        try:
            from . import __version__
        except ImportError:
            __version__ = "unknown"
        history = [
            *(dataset._manifest.get("history") or []),
            {
                "operation": "export-semantic-masks",
                "settings": settings,
                "settings_fingerprint": fingerprint,
                "output_images": len(records),
                "output_masks": len(records),
                "duration_seconds": time.time() - started,
                "warnings": warnings,
                "visuals": visuals,
            },
        ]
        source_id = source_dataset_id(
            source_manifest=dataset._manifest,
            source_name=dataset.name,
            source_path=dataset.location,
            records=records,
        )
        dataset_id = stable_dataset_id(
            name=final_name,
            task=Task.SEGMENT.value,
            format_name="semantic_masks",
            classes=dataset.classes,
            records=records,
        )
        for record in records:
            record.setdefault("parent_dataset_id", source_id)
            record.setdefault("dataset_id", dataset_id)
        write_lineage(lineage_path(staging), records)
        source_info = {
            "schema": "dataset-fixer-source",
            "schema_version": DATASET_INFO_SCHEMA,
            "id": source_id,
            "path": str(dataset.location),
            "name": dataset.name,
            "format": dataset.format,
            "task": dataset.task.value,
            "fingerprint": settings_fingerprint(
                sorted((record["parent_sha256"], record["original_sha256"]) for record in records)
            ),
            "classes": dataset.classes,
            "splits": list(dataset.splits),
            "state": {
                "images": len(dataset._samples),
                "splits": {
                    split: sum(sample.split == split for sample in dataset._samples)
                    for split in dataset.splits
                },
            },
        }
        write_json(source_info_path(staging), source_info)
        manifest = {
            "schema": "dataset-fixer-dataset-info",
            **({"synthetic": dataset.manifest["synthetic"]}
               if "synthetic" in dataset.manifest else {}),
            "schema_version": DATASET_INFO_SCHEMA,
            "dataset_id": dataset_id,
            "name": final_name,
            "location": str(final_destination),
            "task": Task.SEGMENT.value,
            "format": "semantic_masks",
            "splits": sorted(selected),
            "split_summary": split_image_summary(records),
            "classes": dataset.classes,
            "original_classes": dataset.classes,
            "mask_encoding": settings["mask_encoding"],
            "class_handling": "foreground_union",
            "layout": {
                "images": "<split>/images/<relative image path>",
                "masks": "<split>/masks/0/<matching relative stem>.png",
            },
            "settings": settings,
            "settings_fingerprint": fingerprint,
            "history": history,
            "source_dataset": {
                "id": source_id,
                "name": dataset.name,
                "path": str(dataset.location),
                "format": dataset.format,
                "task": dataset.task.value,
                "classes": dataset.classes,
                "splits": list(dataset.splits),
                "source_dataset": dataset._manifest.get("source_dataset"),
            },
            "dataset_fixer": {
                "version": __version__,
                "commit": environment["dataset_fixer_git"]["commit"],
                "dirty": environment["dataset_fixer_git"]["dirty"],
            },
            "environment": environment,
            "warnings": warnings,
            "visuals": visuals,
            "lineage": {
                "path": "reports/lineage.json.gz",
                "schema_version": LINEAGE_SCHEMA,
                "records": len(records),
            },
            "audits": audits,
            "validation": {
                "passed": True,
                "images": len(records),
                "masks": len(records),
                "allowed_mask_values": [0, 255],
                "split_group_isolation": group_validation,
                "load_validation": load_validation,
            },
        }
        write_json(dataset_info_path(staging), manifest)
        os.replace(staging, final_destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    from .dataset import Dataset

    result = Dataset.open(final_destination, progress=progress)
    print(f"\nCreated {result.name}")
    print(f"Location: {result.location}")
    print(f"Images/masks: {len(records)}/{len(records)}")
    return result


def _assert_unique_mask_paths(samples: list["Sample"]) -> None:
    seen: dict[tuple[str, str], Path] = {}
    collisions: list[dict[str, str]] = []
    for sample in samples:
        mask_path = sample.relative_path.with_suffix(".png").as_posix()
        key = sample.split, mask_path.casefold()
        previous = seen.get(key)
        if previous is not None:
            collisions.append(
                {
                    "mask": f"{sample.split}/masks/0/{mask_path}",
                    "first_image": str(previous),
                    "second_image": str(sample.image_path),
                }
            )
        else:
            seen[key] = sample.image_path
    if collisions:
        raise DatasetValidationError(
            ValidationIssue(
                "Multiple images resolve to the same semantic-mask path",
                value=collisions[:10],
                expected="unique relative image stems within each split",
            )
        )


def _provenance_record(
    dataset: "Dataset",
    sample: "Sample",
    image_output: Path,
    mask_output: Path,
    staging: Path,
    settings: dict[str, Any],
    *,
    has_foreground: bool,
) -> dict[str, Any]:
    immediate_sha = sample.source_sha256 or sha256_file(sample.image_path)
    parent = sample.provenance or {}
    inherited = {
        key: parent[key]
        for key in (
            "crop",
            "zoom",
            "scale",
            "tile_index",
            "tile_mode",
            "background_source",
            "source_annotation_indices",
            "crop_coordinate_space",
            "source_context",
            "transformed_view_size",
            "crop_transform_seed",
            "crop_transform_attempt",
            "crop_pipeline",
            "crop_albumentations_applied",
            "valid_pixel_fraction",
            "validity_result",
            "crop_transform_warnings",
            "lossy_clipping",
            "split_group",
            "display_label",
            "synthetic",
            "sample_metadata",
            "annotation_metadata",
        )
        if key in parent
    }
    return {
        "output_image": str(image_output.relative_to(staging)),
        "output_mask": str(mask_output.relative_to(staging)),
        "output_image_sha256": sha256_file(image_output),
        "output_mask_sha256": sha256_file(mask_output),
        "output_split": sample.split,
        "output_annotation_count": len(sample.annotations),
        "output_has_labels": has_foreground,
        "source_annotation_ids": [a.source_id for a in sample.annotations if a.source_id is not None],
        "parent_dataset": parent.get("dataset_name") or dataset.name,
        "parent_location": parent.get("dataset_location") or str(dataset.location),
        "parent_image": str(sample.image_path),
        "parent_sha256": immediate_sha,
        "original_dataset": parent.get("original_dataset") or parent.get("parent_dataset") or dataset.name,
        "original_image": parent.get("original_image") or parent.get("parent_image") or str(sample.image_path),
        "original_sha256": parent.get("original_sha256") or immediate_sha,
        "operation": "export-semantic-masks",
        "format": "semantic_masks",
        "mask_encoding": {"background": 0, "foreground": 255},
        "original_classes": dataset.classes,
        **inherited,
        "transformation_chain": [
            *(parent.get("transformation_chain") or []),
            {
                "operation": "export-semantic-masks",
                "settings_fingerprint": settings_fingerprint(settings),
                "settings": settings,
            },
        ],
    }


def _validate_semantic_tree(staging: Path, records: list[dict[str, Any]]) -> None:
    seen_images: set[str] = set()
    seen_masks: set[str] = set()
    for record in records:
        image_path = staging / record["output_image"]
        mask_path = staging / record["output_mask"]
        if record["output_image"] in seen_images:
            raise DatasetValidationError(f"Duplicate output image: {record['output_image']}")
        seen_images.add(record["output_image"])
        if record["output_mask"] in seen_masks:
            raise DatasetValidationError(f"Duplicate output mask: {record['output_mask']}")
        seen_masks.add(record["output_mask"])
        if not image_path.is_file() or not mask_path.is_file():
            raise DatasetValidationError(f"Missing semantic image/mask pair for {image_path}")
        if sha256_file(image_path) != record["parent_sha256"]:
            raise DatasetValidationError(
                f"Semantic export changed source image bytes: {image_path}"
            )
        with Image.open(image_path) as image, Image.open(mask_path) as mask:
            if image.size != mask.size:
                raise DatasetValidationError(
                    f"Semantic mask dimensions {mask.size} do not match image dimensions {image.size}: {mask_path}"
                )
            if mask.mode != "L":
                raise DatasetValidationError(f"Semantic mask must be single-channel L mode: {mask_path}")
            values = set(mask.getdata())
            if not values <= {0, 255}:
                raise DatasetValidationError(
                    f"Semantic mask contains values outside 0/255: {mask_path}: {sorted(values)[:10]}"
                )
    actual_masks = {
        str(path.relative_to(staging))
        for path in staging.glob("*/masks/0/**/*.png")
        if path.is_file()
    }
    if actual_masks != seen_masks:
        raise DatasetValidationError(
            ValidationIssue(
                "Semantic-mask output contains orphan or missing masks",
                value={
                    "unexpected": sorted(actual_masks - seen_masks),
                    "missing": sorted(seen_masks - actual_masks),
                },
            )
        )
    actual_images = {
        str(path.relative_to(staging))
        for split_root in staging.iterdir()
        if split_root.is_dir() and (split_root / "images").is_dir()
        for path in (split_root / "images").rglob("*")
        if path.is_file()
    }
    if actual_images != seen_images:
        raise DatasetValidationError(
            ValidationIssue(
                "Semantic-mask output contains orphan or missing images",
                value={
                    "unexpected": sorted(actual_images - seen_images),
                    "missing": sorted(seen_images - actual_images),
                },
            )
        )
