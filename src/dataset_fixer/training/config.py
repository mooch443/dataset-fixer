# dataset-fixer
# Copyright (c) 2026 Tristan Walter
# SPDX-License-Identifier: AGPL-3.0-only
# See ADDITIONAL-TERMS.txt for the terms under section 7.

"""Small configuration objects shared by native training adapters."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

from .._display import Printable


class ModelTypes(str, Enum):
    YOLO = "ultralytics"
    RFDETR = "rfdetr"
    NNUNET = "nnunet"
    ID = "id"


@dataclass(frozen=True)
class TrainingConfig(Printable):
    """None-valued training options use native defaults; backend_options is the escape hatch.

    backend_options accepts native training arguments plus ``native_callbacks``
    and ``trainer`` (a native trainer class). Common options take precedence;
    conflicting native aliases are rejected rather than silently overridden.

    Parameters:
        resolution: Input size in pixels, or the long edge for aspect-preserving RF-DETR modes. RF-DETR checks divisibility
            by patch size times window count before preparing the dataset and
            suggests nearby valid sizes. Leave unset for the model default.
        epochs: Total epochs, including completed epochs for explicit resume.
        batch_size: Native batch size.
        device: Native device name, such as cpu or cuda:0.
        workers: Data-loader/preprocessing worker count; zero loads synchronously.
        seed: Reproducibility seed.
        output_dir: New run directory; defaults to a unique local cache folder.
        backend_options: Native options, callbacks, and custom trainer settings.
        extra_samples: Optional training-only image and label pairs for any task.
            Supply a list of (image, label) paths, a JSON file with pairs
            relative to its directory, a root containing images/ and labels/,
            or a mapping of images and labels directories. To separate pools,
            map positive and negative to individual sources. Use an empty label
            file or an explicit null label for a verified background image.
            Use task-matched YOLO rows for boxes, polygons, pose or points.
            For semantic mask datasets use binary PNGs or null backgrounds.
            For identification both pools need text files with the true
            training identity. Mark difficult impostors as negative.
            For RF-DETR with CPU augmentation, add target_index
            to a labeled record to retain that zero-based YOLO annotation
            during augmentation. Alternatively supply image, label and xyxy
            (background target pixels). Label all real objects in the image. Add source_wh and crop_xyxy together
            to blend a crop onto a random annotated training image at source scale.
        extra_repeats: Copies per extra in the training pool, default one.
        extra_positive_fraction: Fraction of all epoch draws for extra labeled
            images, e.g. 0.05 for 5%. Setting either fraction switches from
            fixed repeats to sampling. An omitted share then means zero.
        extra_negative_fraction: Fraction for extra backgrounds and tracked
            false positives, including tracked frames containing other animals.
            Both fractions must sum to less than one. For nnU-Net these are
            case probabilities within the native patch budget.
        augmentation_samples: Paired startup preview count; zero disables automatic grids.
    """
    resolution: int | None = None
    epochs: int | None = None
    batch_size: int | None = None
    device: str | None = None
    workers: int = 4
    seed: int = 7
    output_dir: str | Path | None = None
    backend_options: Mapping[str, Any] = field(default_factory=dict)
    augmentation_samples: int = 12
    extra_samples: str | Path | list | tuple | Mapping[str, Any] | None = field(default=None, repr=False)
    extra_repeats: int = 1
    extra_positive_fraction: float | None = None
    extra_negative_fraction: float | None = None

    def __post_init__(self):
        if type(self.extra_repeats) is not int or self.extra_repeats < 1:
            raise ValueError("extra_repeats must be a positive integer")
        if self.extra_samples is None and self.extra_repeats != 1:
            raise ValueError("extra_repeats requires extra_samples")
        shares = (self.extra_positive_fraction, self.extra_negative_fraction)
        if shares != (None, None):
            if self.extra_samples is None or self.extra_repeats != 1:
                raise ValueError("Extra fractions require extra_samples and extra_repeats=1")
            if any(type(x) not in (int, float) or not 0 <= x < 1 for x in shares if x is not None):
                raise ValueError("Extra fractions must be numbers in [0, 1)")
            if sum(x or 0 for x in shares) >= 1:
                raise ValueError("Extra fractions must sum to less than one")
        if not isinstance(self.backend_options, Mapping):
            options = self.backend_options
            hint = ""
            if isinstance(options, tuple) and len(options) == 1 and isinstance(options[0], Mapping):
                hint = " Remove the trailing comma after the dictionary in the options assignment."
            raise TypeError(f"backend_options must be a mapping, got {type(options).__name__}.{hint}")
        if isinstance(self.augmentation_samples, bool) or not isinstance(self.augmentation_samples, int) or self.augmentation_samples < 0:
            raise ValueError("augmentation_samples must be a non-negative integer")
        for name in ("resolution", "epochs", "batch_size"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.workers, bool) or not isinstance(self.workers, int) or self.workers < 0:
            raise ValueError("workers must be a non-negative integer")


@dataclass(frozen=True)
class CheckpointConfig(Printable):
    """Keep best/latest locally; publish each completed epoch by default.

    Parameters:
        backup_dir: Optional persistent filesystem destination. For example,
            ``gdrive:backups`` stores ``<run>/model.zip`` and ``latest.json`` in
            the backups folder of mounted My Drive.
        every_n_epochs: Regular publication/backup interval in completed epochs;
            a new best may also trigger immediate publication.
        upload_timeout: Seconds to await confirmed W&B artifact completion.
        final_attempts: Publication attempts during each finish() call.
        keep_wandb_versions: Retain this many confirmed checkpoint bundles per
            run after replacement is safe; None preserves all versions.
        wandb_contents: 'best' uploads optimizer-free best weights; 'full' also
            uploads resumable state. Automatic W&B run continuation and filesystem
            backups always retain full state.
        wandb_upload: 'interval' uploads at every_n_epochs; 'best' uploads each
            newly selected best immediately. RF-DETR detection uploads full recovery
            state only at session close. In 'best' mode either mAP or F1 improvement
            triggers a configured filesystem backup, as does session close.
    """
    backup_dir: str | Path | None = None
    every_n_epochs: int = 1
    upload_timeout: int = 600
    final_attempts: int = 3
    keep_wandb_versions: int | None = 1
    wandb_contents: str = "best"
    wandb_upload: str = "interval"

    def __post_init__(self):
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1
               for v in (self.every_n_epochs, self.upload_timeout, self.final_attempts)):
            raise ValueError("Checkpoint intervals, timeouts, and attempts must be positive")
        if self.keep_wandb_versions is not None and (
            isinstance(self.keep_wandb_versions, bool)
            or not isinstance(self.keep_wandb_versions, int)
            or self.keep_wandb_versions < 1
        ):
            raise ValueError("keep_wandb_versions must be a positive integer or None")
        if self.wandb_contents not in ("best", "full"):
            raise ValueError("wandb_contents must be 'best' or 'full'")
        if self.wandb_upload not in ("interval", "best"):
            raise ValueError("wandb_upload must be 'interval' or 'best'")


@dataclass(frozen=True)
class WandbConfig(Printable):
    """Use an existing run or create one with SDK defaults; login stays with the caller.

    Parameters:
        project: Project for a new run.
        entity: Optional W&B team/account.
        name: Optional run display name.
        run: Existing run to adopt explicitly, instead of creating one.
        init: Additional wandb.init() options.
    """
    project: str | None = None
    entity: str | None = None
    name: str | None = None
    run: Any = None
    init: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Checkpoints(Printable):
    """Only completed checkpoint writes may be supplied to the publisher.

    Parameters:
        best: Selected model weights.
        latest: Full optimizer/scheduler state for continuation.
        epoch: Zero-based last completed epoch.
        metric: Native selection metric name.
        value: Native best selection score.
        files: Additional completed files keyed by archive-relative names.
    """
    best: Path | None = None
    latest: Path | None = None
    epoch: int | None = None
    metric: str | None = None
    value: float | None = None
    files: Mapping[str, Path] = field(default_factory=dict)


class CheckpointProvider(Protocol):
    """Override native selection by returning completed native checkpoint files."""
    config: CheckpointConfig

    def checkpoints(self, trainer: Any, defaults: Checkpoints) -> Checkpoints:
        """Select completed files.

        Parameters:
            trainer: Native backend trainer.
            defaults: Files selected by the native checkpoint writer.
        """
        ...


@dataclass(frozen=True)
class TrainingEvent(Printable):
    """Shared callback event. ``trainer`` also exposes backend-native controls.

    Parameters:
        name: train_start, epoch_end, checkpoint_saved, train_end, or error.
        trainer: Native trainer when available.
        epoch: Zero-based epoch when available.
        metrics: Native metric values.
        checkpoints: Completed immutable checkpoint snapshots, when available.
        error: Original exception for an error event.
    """
    name: str
    trainer: Any = None
    epoch: int | None = None
    metrics: Mapping[str, Any] = field(default_factory=dict)
    checkpoints: Checkpoints | None = None
    error: BaseException | None = None


TrainingCallback = Callable[[TrainingEvent], None]
