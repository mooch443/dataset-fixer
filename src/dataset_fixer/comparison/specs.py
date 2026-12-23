# dataset-fixer
# Copyright (c) 2026 Tristan Walter
# SPDX-License-Identifier: AGPL-3.0-only
# See ADDITIONAL-TERMS.txt for the terms under section 7.

from __future__ import annotations

from typing import Any

from ..model import Model
from .types import ModelSpec


def parse_models(models: Any) -> list[ModelSpec]:
    """Adapt the same resolved models used for inference to comparison settings."""

    result: list[ModelSpec] = []
    for model in Model.load_many(models):
        overrides = model._prediction_settings()
        for field in ("path", "model_folder", "training_dataset", "resolution", "confidence", "postprocess"):
            overrides.pop(field, None)
        overrides.setdefault("inference", model.inference)
        result.append(
            ModelSpec(
                name=model.name,
                path=model.path,
                training_dataset=model.training_dataset,
                resolution=model.resolution or 480,
                confidence=model.confidence,
                postprocess=model.postprocess,
                inference_overrides=overrides,
                model=model,
            )
        )
    return result
