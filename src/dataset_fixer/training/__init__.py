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
          resume: str | Path | Model | None = None, backbone: Any = None, config: TrainingConfig | None = None, augmentations: Any = None,
          checkpointing: CheckpointConfig | CheckpointProvider | None = None, wandb: WandbConfig | bool | None = None,
          callbacks: Sequence[TrainingCallback] = (), session: TrainingSession | None = None) -> TrainingResult:
    """Train using a native backend and return selected weights and evaluation APIs.

    ``model_type=None`` infers the task from Dataset metadata. ``weights`` starts
    a new run; ``resume`` requires optimizer state and continues training. Pass
    a TrainingSession to include later evaluation in the same publication and
    cleanup lifecycle. Without one, training finalizes before returning.

    Parameters:
        dataset: Validated Dataset or a source accepted by Dataset.open().
        type: Native model family; inferred from weights, otherwise YOLO.
        version: Installed YOLO architecture generation, or nnU-Net version 2.
        s: Installed native model size/variant selector.
        model_type: Explicit task override; None infers validated annotations.
        weights: Local or ``gdrive:`` checkpoint, model bundle, W&B run, or
            Model initializing a fresh optimizer.
        resume: Full-state checkpoint or bundle from the same supported sources,
            for example ``gdrive:backups/run/model.zip``. A W&B run reference selects its
            newest retained full checkpoint. Omit weights when resuming.
        backbone: Identity encoder name or registered custom model instance.
        config: Shared training settings and advanced native backend options.
        augmentations: Pass a list of Albumentations transforms to YOLO, RF-DETR
            (CPU augmentation) or identification. Use None for native defaults.
            YOLO also accepts an options dictionary with an augmentations list
            and settings like mosaic. RF-DETR accepts a dictionary of transform
            names and parameters. nnU-Net accepts a callable that customizes its
            pipeline. Pass the same value to Dataset.visualize() for a preview.
        checkpointing: Checkpoint settings/provider overriding session defaults.
        wandb: Override session defaults. With no override, a W&B resume
            continues the source run and publishes full checkpoints. False disables logging.
        callbacks: Additional handlers receiving shared TrainingEvent objects.
        session: Active managed context owning later evaluation and publication.

    Returns:
        Selected best weights, resumable state, model, and evaluation methods.
    """
    from ..dataset import Dataset
    from .selection import select
    protocol = None
    if type == "id" or getattr(getattr(dataset, "task", None), "value", None) == "id":
        from ..id.evaluation import Protocol
        protocol = dataset if isinstance(dataset, Protocol) else Protocol(dataset if isinstance(dataset, Dataset) else Dataset.open(dataset, format="identity_manifest"))
        dataset = protocol.training
        type = ModelTypes.ID
    if backbone is not None and type != ModelTypes.ID:
        raise ValueError("backbone is an identity-model option")
    if not isinstance(dataset, Dataset):
        dataset = Dataset.open(dataset)
    dataset.assert_trainable(backend=False)
    if not {"train", "val"} <= set(dataset.splits):
        raise ValueError("Training requires explicit train and validation splits")
    config = config or TrainingConfig()
    if type == ModelTypes.ID:
        from ..id.training import select_identity
        if version is not None or s is not None or model_type not in (None, "id"):
            raise ValueError("Identity models use backbone= instead of detector version/size/task selectors")
        selection = select_identity(dataset, backbone=backbone, weights=weights, resume=resume, config=config)
        selection.metadata["protocol"] = protocol
    else:
        selection = select(dataset, type=type, version=version, s=s, model_type=model_type,
                           weights=weights, resume=resume, config=config)
    from .augmentations import validate_augmentations
    validate_augmentations(selection.family, config, augmentations)
    if session is None:
        with TrainingSession() as owned:
            return _train(dataset, selection, config, augmentations, checkpointing, wandb, callbacks, owned)
    if not session.active:
        raise ValueError("Use TrainingSession in a with-block")
    return _train(dataset, selection, config, augmentations, checkpointing, wandb, callbacks, session)


def _train(dataset, selection, config, augmentations, checkpointing, wandb, callbacks, session):
    from .backends import ADAPTERS, prepare_data
    result = session._register(dataset, selection, config, checkpointing=checkpointing, wandb=wandb, callbacks=callbacks)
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
