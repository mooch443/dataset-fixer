# dataset-fixer
# Copyright (c) 2026 Tristan Walter
# SPDX-License-Identifier: AGPL-3.0-only
# See ADDITIONAL-TERMS.txt for the terms under section 7.

"""Unified training with native backend implementations and shared lifecycle."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from ..dataset import Dataset
    from ..model import Model

from .config import (ModelTypes, TrainingConfig, CheckpointConfig, CheckpointProvider,
                     Checkpoints, WandbConfig, TrainingEvent, TrainingCallback)
from .session import TrainingResult, TrainingSession


def train(dataset: Dataset | str | Path, *, type: ModelTypes | str | None = None, version: int | None = None,
          s: str | None = None, model_type: str | None = None, weights: str | Path | Model | None = None,
          backbone: Any = None, config: TrainingConfig | None = None, augmentations: Any = None,
          checkpointing: CheckpointConfig | CheckpointProvider | None = None, wandb: WandbConfig | bool | None = None,
          callbacks: Sequence[TrainingCallback] = ()) -> TrainingResult:
    """Start fresh training and finalize publication before returning.

    Use TrainingSession(resume=source) and session.train() for recovery or
    an explicit session to include later evaluation in the same publication.

    Parameters:
        dataset: Validated Dataset or a source accepted by Dataset.open().
        type: Native model family; inferred from weights, otherwise YOLO.
        version: Installed YOLO architecture generation, or nnU-Net version 2.
        s: Native model size. With RF-DETR Small detection weights, use ``s="m"`` to initialize Medium.
        model_type: Explicit task override; None infers validated annotations.
        weights: Local or ``gdrive:`` checkpoint, model bundle, W&B run, or
            Model initializing a fresh optimizer.
        backbone: Identity encoder name or registered custom model instance.
        config: Shared training settings and advanced native backend options.
        augmentations: Pass a list of Albumentations transforms to YOLO, RF-DETR
            (CPU augmentation) or identification. Use None for native defaults.
            YOLO also accepts an options dictionary with an augmentations list
            and settings like mosaic. RF-DETR accepts a dictionary of transform
            names and parameters. nnU-Net accepts a callable that customizes its
            pipeline. Pass the same value to Dataset.visualize() for a preview.
        checkpointing: Checkpoint settings or custom provider.
        wandb: Tracking configuration. False disables logging.
        callbacks: Additional handlers receiving shared TrainingEvent objects.

    Returns:
        Selected best weights, resumable state, model, and evaluation methods.
    """
    with TrainingSession(checkpointing=checkpointing, wandb=wandb, callbacks=callbacks) as session:
        return session.train(dataset, type=type, version=version, s=s, model_type=model_type,
                             weights=weights, backbone=backbone, config=config, augmentations=augmentations)


def _train(dataset, selection, config, augmentations, checkpointing, wandb, callbacks, session):
    from .backends import ADAPTERS, prepare_data
    result = session._register(dataset, selection, config, checkpointing=checkpointing, wandb=wandb, callbacks=callbacks)
    result.metadata["extra_sampling"] = {
        "extra_samples_enabled": config.extra_samples is not None,
        "extra_repeats": config.extra_repeats,
        "extra_positive_fraction": config.extra_positive_fraction,
        "extra_negative_fraction": config.extra_negative_fraction,
    }
    try:
        prepared = prepare_data(result)
        if selection.family == ModelTypes.ID:
            from ..id.training import train_identity
            result._identity_protocol = selection.metadata["protocol"]
            train_identity(result, prepared, augmentations)
        else:
            from .preview import publish_augmentation_preview
            publish_augmentation_preview(result, augmentations)
            ADAPTERS[selection.family](result, prepared, augmentations)
        from ..comparison.inference import _clear_accelerator_memory
        _clear_accelerator_memory(config.device)
        if result.best_weights is None:
            raise RuntimeError("Trainer produced no best checkpoint; available recovery weights will still be published")
        if selection.family == ModelTypes.ID:
            from ..id.monitoring import publish_reference_attention
            publish_reference_attention(result)
        return result
    except BaseException as error:
        result._record_error(error)
        try:
            result._emit("error", error=error)
        except Exception:
            pass  # preserve the original training error; session still finalizes
        raise


__all__ = ["train", "ModelTypes", "TrainingConfig", "CheckpointConfig", "CheckpointProvider", "Checkpoints",
           "WandbConfig", "TrainingEvent", "TrainingCallback", "TrainingSession", "TrainingResult"]
