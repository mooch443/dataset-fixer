# dataset-fixer
# Copyright (c) 2026 Tristan Walter
# SPDX-License-Identifier: AGPL-3.0-only
# See ADDITIONAL-TERMS.txt for the terms under section 7.

"""Validate native augmentation settings without backends' warn-and-skip fallbacks."""
from __future__ import annotations


def yolo_augmentations(value):
    from ultralytics.cfg import get_cfg
    options = dict(value) if isinstance(value, dict) else {"augmentations": value}
    get_cfg(overrides=options)
    return options


def validate_yolo_transforms(value):
    if value is None:
        return
    if not isinstance(value, (list, tuple)):
        raise ValueError("YOLO custom augmentations must be a list of Albumentations transforms")
    from ultralytics.data.augment import Albumentations
    native = Albumentations(transforms=value)
    if native.transform is None:
        raise ValueError("Invalid YOLO Albumentations configuration; the native backend would skip it")
    native.transform.strict = True


def _rfdetr_transform(node, *, weighted=False):
    """Translate a serialized Albumentations transform into one RF-DETR entry."""
    name = node["__class_fullname__"]
    params = {k: v for k, v in node.items() if k != "__class_fullname__"}
    if "transforms" in params:
        if name not in {"OneOf", "Sequential", "SomeOf"}:
            raise ValueError(f"Unsupported RF-DETR container {name!r}. Use OneOf, Sequential or SomeOf")
        params["transforms"] = [
            _rfdetr_transform(child, weighted=name == "OneOf") for child in params["transforms"]
        ]
        if name in {"OneOf", "Sequential"} and params["p"] != 1:
            if weighted:
                raise ValueError(f"RF-DETR cannot preserve a weighted {name} inside OneOf")
            # RF-DETR forces both containers to p=1. Gate the entire group,
            # keeping OneOf's relative child weights and Sequential's order.
            return {"SomeOf": {"n": 1, "p": params.pop("p"), "transforms": [{name: params}]}}
    return {name: params}


def rfdetr_augmentations(value, *, backend="cpu", flip_pairs=None):
    """Resolve the same native configuration for validation, preview and training."""
    if isinstance(value, dict) and "augmentations" in value:
        if extra := sorted(value.keys() - {"augmentations"}):
            raise ValueError(f"RF-DETR cannot use YOLO options {extra}. Pass only the Albumentations list "
                             "with augmentations=your_transforms")
        value = value["augmentations"]
    if isinstance(value, (list, tuple)):
        import albumentations as A
        if isinstance(value, tuple) and len(value) == 1 and isinstance(value[0], (list, dict)):
            raise ValueError("RF-DETR received a one-element tuple. Remove the trailing comma after "
                             "the augmentations assignment and pass the transform list directly")
        if backend != "cpu":
            raise ValueError("RF-DETR Albumentations lists require augmentation_backend='cpu'")
        entries = []
        for i, transform in enumerate(value):
            if not isinstance(transform, (A.BasicTransform, A.core.composition.BaseCompose)):
                raise ValueError(f"Expected an Albumentations transform at augmentations[{i}]")
            entries.append(_rfdetr_transform(A.to_dict(transform)["transform"]))
        # A mapping of names would discard repeated transforms.
        value = {"Sequential": {"transforms": entries}} if entries else {}
    validate_rfdetr_augmentations(value, flip_pairs=flip_pairs)
    return value


def validate_rfdetr_augmentations(value, *, flip_pairs=None):
    if value is None:
        return
    if not isinstance(value, dict):
        raise ValueError("RF-DETR expects an Albumentations list or a mapping of transform names to parameters")
    from rfdetr.datasets.transforms import ALBUMENTATIONS_CONTAINERS, AlbumentationsWrapper, _build_albu_transform
    from rfdetr.datasets._aug_utils import filter_keypoint_hflip_augmentations

    def reject(message, *args):
        raise ValueError(message % args)

    def check_containers(name, params):
        if name not in ALBUMENTATIONS_CONTAINERS:
            return
        if isinstance(params, list):
            params = {"transforms": params}
        if not isinstance(params, dict):
            return  # the native builder reports malformed parameters
        if name in {"OneOf", "Sequential"} and params.get("p", 1.0) != 1.0:
            raise ValueError(f"RF-DETR forces {name}.p=1.0; set probabilities on its children")
        for entry in params.get("transforms", []) if isinstance(params.get("transforms", []), list) else []:
            if isinstance(entry, dict) and len(entry) == 1:
                check_containers(*next(iter(entry.items())))

    filter_keypoint_hflip_augmentations(value, include_keypoints=flip_pairs == [], warn=reject)
    for name, params in value.items():
        check_containers(name, params)
        if name in ALBUMENTATIONS_CONTAINERS and isinstance(params, list):
            params = {"transforms": params}
        if not isinstance(params, dict):
            raise ValueError(f"Invalid RF-DETR augmentation {name!r}: expected a parameter dictionary")
        try:
            transform = _build_albu_transform(name, params)
            wrapper = AlbumentationsWrapper(transform, keypoint_flip_pairs=flip_pairs)
            wrapper.transform.strict = True
        except Exception as exc:
            raise ValueError(f"Invalid RF-DETR augmentation {name!r}: {exc}") from exc


def validate_augmentations(family, config, value):
    from .config import ModelTypes
    if family == ModelTypes.ID:
        from ..id.model import augmentation_pipeline
        augmentation_pipeline(value, seed=config.seed)
    elif family == ModelTypes.YOLO:
        from .backends import _yolo_options
        _yolo_options(config, value)
    elif family == ModelTypes.RFDETR:
        rfdetr_augmentations(value if value is not None else config.backend_options.get("aug_config"),
                              backend=config.backend_options.get("augmentation_backend", "cpu"))
    elif value is not None and not callable(value):
        raise ValueError("nnU-Net augmentations must be a callable customizing its native transform pipeline")
