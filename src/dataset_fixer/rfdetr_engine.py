# dataset-fixer
# Copyright (c) 2026 Tristan Walter
# SPDX-License-Identifier: AGPL-3.0-only
# See ADDITIONAL-TERMS.txt for the terms under section 7.

"""Thin RF-DETR checkpoint and prediction adapters; shared records/rendering stay upstream."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np


class NotRFDETRCheckpoint(ValueError):
    """A file has no RF-DETR identity; another backend may support it."""


def checkpoint_metadata(path: Path, *, checkpoint: dict[str, Any] | None = None) -> dict[str, Any]:
    import torch
    saved = checkpoint
    if saved is None:
        try:
            saved = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:
            raise NotRFDETRCheckpoint(f"Cannot read RF-DETR checkpoint metadata: {path}") from exc
    if not isinstance(saved, dict):
        raise NotRFDETRCheckpoint(f"RF-DETR checkpoint metadata is missing: {path}. Load its dataset-fixer bundle instead.")
    raw_config = saved.get("model_config") or {}
    config = dict(raw_config) if isinstance(raw_config, dict) else {}
    args = saved.get("args") or {}
    args = args if isinstance(args, dict) else getattr(args, "__dict__", {})
    name = saved.get("model_name") or config.get("model_name")
    source = str(args.get("pretrain_weights") or path.name).lower().replace("_", "-")
    if not ("rfdetr_version" in saved or str(name).startswith("RFDETR") or "rf-detr" in source or "rfdetr" in source):
        raise NotRFDETRCheckpoint(f"Checkpoint has no RF-DETR identity: {path}")
    if not name:
        # The native release catalogue also identifies legacy run-file weights.
        try:
            from rfdetr.detr._checkpoint import _CHECKPOINT_MODEL_MAP_ENTRIES
        except ModuleNotFoundError:  # RF-DETR through 1.13 ships detr.py.
            from rfdetr.detr import _CHECKPOINT_MODEL_MAP_ENTRIES
        name = next((variant for key, variant in _CHECKPOINT_MODEL_MAP_ENTRIES if key in source), None)
    if not name:
        raise ValueError("RF-DETR checkpoint must identify its model variant")
    if not config:
        import rfdetr
        factory = getattr(rfdetr, name)._model_config_class
        config = factory().model_dump()
        for key, value in args.items():
            # RF-DETR strips model_config from the best checkpoint. In its
            # segmentation training args, num_select=None means use the variant default.
            if key == "num_select" and value is None:
                continue
            if key in factory.model_fields:
                config[key] = value
    # Legacy metadata may predate alignment of the fine-tuned prediction heads.
    state = saved.get("model") or {}
    if isinstance(state.get("_kp_active_mask"), torch.Tensor):
        config["num_keypoints_per_class"] = [int(n) for n in state["_kp_active_mask"].sum(dim=1).tolist()]
    if isinstance(state.get("class_embed.weight"), torch.Tensor):
        config["num_classes"] = int(state["class_embed.weight"].shape[0]) - 1
    task = "pose" if config.get("use_grouppose_keypoints") else "segment" if config.get("segmentation_head") else "detect"
    schema = {}
    if args.get("class_names"):
        schema["classes"] = {str(i): value for i, value in enumerate(args["class_names"])}
    counts = config.get("num_keypoints_per_class")
    if counts:
        schema["keypoint_counts"] = counts
        pairs = args.get("keypoint_flip_pairs") or []
        if pairs and len(set(counts)) == 1:
            flip = list(range(counts[0]))
            for i, j in zip(pairs[::2], pairs[1::2]):
                flip[i], flip[j] = j, i
            schema["flip_idx"] = flip
    return {"framework": "rfdetr", "task": task, "model_name": name, "model_config": config, "checkpoint_schema": schema,
            "class_names": args.get("class_names"), "epoch": saved.get("epoch"),
            "dataset_schema": saved.get("dataset_schema"), "training_config": args,
            "encoder_schedule": saved.get("encoder_schedule"), "decoder_schedule": saved.get("decoder_schedule")}


def resolution_overrides(config: dict, resolution: int | None) -> dict:
    if resolution is None:
        return {}
    patch = int(config["patch_size"])
    block = patch * int(config["num_windows"])
    if resolution <= 0 or resolution % block:
        lower = max(0, resolution // block * block)
        sizes = f"{lower} or {lower + block}" if lower else str(block)
        model = config.get("model_name") or "RF-DETR"
        raise ValueError(f"{model} resolution {resolution} must be divisible by {block} "
                         f"(patch size {patch} × {config['num_windows']} windows). Try {sizes} pixels.")
    changes = {"resolution": resolution}
    previous = config.get("resolution")
    pe = config.get("positional_encoding_size")
    # Preserve deliberately fixed PE grids; resize grids derived from resolution.
    if previous and (pe is None or pe == int(previous) // patch):
        changes["positional_encoding_size"] = resolution // patch
    return changes


def mps_autocast_enabled(requested: bool | None) -> bool:
    """Resolve the Metal policy before cache lookup, including on older PyTorch builds."""
    if requested is not None and not isinstance(requested, bool):
        raise ValueError("mps_autocast must be a boolean")
    if requested is False:
        return False
    import torch
    available = getattr(torch.amp.autocast_mode, "is_autocast_available", None)
    supported = available is not None and available("mps")
    if requested and not supported:
        raise ValueError("This PyTorch build does not support Metal autocast")
    return supported


def rectangular_strategy(requested, device, mps_autocast=None):
    """Resolve the rectangular runtime before looking up prediction caches."""
    if requested not in ("auto", "fixed", "dynamic"):
        raise ValueError("rectangular_inference must be auto, fixed or dynamic")
    if requested == "dynamic":
        return requested
    if requested == "auto" and device not in ("cuda", "mps"):
        return "dynamic"
    from rfdetr.config import ModelConfig
    from typing import get_args
    if tuple[int, int] not in get_args(ModelConfig.model_fields["resolution"].annotation):
        if requested == "fixed":
            raise ValueError("Fixed rectangular inference requires RF-DETR 1.14")
        return "dynamic"
    if requested == "auto" and device == "mps" and not mps_autocast_enabled(mps_autocast):
        return "dynamic"
    return "fixed"


class _RectangularSnapshots:
    """Bound the native snapshots to two padded shapes per model, resolution and device."""

    def __init__(self, path, overrides, dtype):
        from functools import lru_cache
        import rfdetr

        @lru_cache(maxsize=2)
        def snapshot(shape):
            source = rfdetr.from_checkpoint(str(path), **{**overrides, "resolution": shape})
            return source.inference(compile=False, dtype=dtype)

        self.snapshot = snapshot

    def predict(self, canvas, *, shape, **kwargs):
        return self.snapshot(shape).predict(canvas, shape=shape, **kwargs)


def predict_inputs(model, inputs, *, resolution, confidence, device, progress, backend, mps_autocast=None,
                   rectangular_inference="auto"):
    if backend != "native":
        raise ValueError("RF-DETR currently supports inference='native'")
    import rfdetr
    import torch
    device = str(torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu")))
    device_type = torch.device(device).type
    dtype = torch.float16 if device_type == "cuda" else torch.float32
    from tqdm.auto import tqdm
    from .comparison.types import Prediction
    strategy = rectangular_strategy(rectangular_inference, device_type, mps_autocast)
    fixed = strategy == "fixed"
    half_mps = device_type == "mps" and mps_autocast_enabled(mps_autocast)
    key = ("rfdetr", resolution, device, strategy, half_mps if fixed else False)
    native = model._runtime.get(key)
    resize = model._runtime.get(key + ("resize",))
    if native is None:
        metadata = checkpoint_metadata(model.path)
        overrides = resolution_overrides(metadata["model_config"], resolution)
        overrides["device"] = device
        mode = metadata["training_config"].get("resize_mode", "native")
        if mode != "native":
            from .training.rf_resize import AspectResize
            cfg = metadata["model_config"]
            resize = AspectResize(
                mode, resolution or cfg["resolution"], cfg["patch_size"] * cfg["num_windows"])
        if mode == "rectangular" and fixed:
            # Keep the trained PE grid. A tuple alone would derive a new rectangular grid.
            overrides.setdefault("positional_encoding_size", cfg.get("positional_encoding_size") or resize.edge // cfg["patch_size"])
            native = _RectangularSnapshots(model.path, overrides, torch.float16 if half_mps else dtype)
        else:
            native = rfdetr.from_checkpoint(str(model.path), **overrides)
        if mode != "rectangular":
            with torch.inference_mode():
                if hasattr(native, "inference"):
                    native = native.inference(compile=False, dtype=dtype)
                else:
                    # 1.8.3 needs this config to decode optimized pose outputs as keypoints.
                    native.model.model_config = native.model_config
                    native.optimize_for_inference(compile=False, dtype=dtype)
        model._runtime[key] = native
        if resize:
            model._runtime[key + ("resize",)] = resize
    rectangular = resize is not None and resize.mode == "rectangular"
    optimized = not rectangular or fixed
    if rectangular and half_mps:
        dtype = torch.float16
    use_amp = not optimized and dtype == torch.float16
    # Explicit FP32 must also suspend an enclosing caller's Metal autocast context.
    manage_amp = use_amp or (rectangular and device_type == "mps" and mps_autocast_enabled(None))
    task = model.task or checkpoint_metadata(model.path)["task"]
    output = {}
    for item in tqdm(inputs, desc="RF-DETR predictions", disable=not progress):
        # Keep the dynamic predictor's parameters in FP32. Autocast only its forward path.
        amp = torch.autocast(device_type, dtype=torch.float16, enabled=use_amp) if manage_amp else nullcontext()
        with torch.inference_mode(), amp:
            if resize:
                result, boxes = resize.predict(native, item.image_path, confidence)
            else:
                result = native.predict(str(item.image_path), threshold=confidence, include_source_image=False)
                boxes = result.data["xyxy"] if task == "pose" else result.xyxy
        objects = []
        scores = result.detection_confidence if task == "pose" else result.confidence
        for i, box in enumerate(boxes):
            if resize and (box[2] <= box[0] or box[3] <= box[1]):
                continue
            points = None
            polygons = None
            if task == "pose":
                points = [(float(x), float(y), float(c)) for (x, y), c in zip(result.xy[i], result.keypoint_confidence[i])]
            if task == "segment" and result.mask is not None:
                import cv2
                contours, _ = cv2.findContours(result.mask[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                polygons = [c.reshape(-1, 2).astype(float).tolist() for c in contours if len(c) >= 3]
            objects.append(Prediction(class_id=int(result.class_id[i]), score=float(scores[i]), bbox=tuple(map(float, box)),
                                      keypoints=points, polygons=polygons, polygon=max(polygons, key=len) if polygons else None,
                                      # Pose uncertainty fusion can legitimately amplify scores above 1.
                                      metadata={"backend": "rfdetr", "score_domain": "nonnegative" if task == "pose" else "probability"}))
        output[item.image_id] = objects
    return output, task, {"resolved_batch_size": 1, "backend": "rfdetr", "device": device,
                          "optimized_for_inference": optimized, "autocast": use_amp,
                          "inference_dtype": str(dtype).removeprefix("torch.")}
