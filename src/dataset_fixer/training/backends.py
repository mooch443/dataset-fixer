# dataset-fixer
# Copyright (c) 2026 Tristan Walter
# SPDX-License-Identifier: AGPL-3.0-only
# See ADDITIONAL-TERMS.txt for the terms under section 7.

"""Adapters delegate optimization and checkpoint selection to native trainers."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

from ..convert import Kind, prepare
from .config import Checkpoints, ModelTypes
from .selection import dataset_schema


def native_options(config, aliases):
    options = dict(config.backend_options)
    for public, native in aliases.items():
        value = getattr(config, public)
        if value is not None:
            if native in options and options[native] != value:
                raise ValueError(f"Conflicting {public} and backend_options[{native!r}]")
            options[native] = value
    return options


def prepare_data(result):
    selection, config = result.selection, result.config
    dataset = result.dataset
    if selection.family == ModelTypes.ID:
        if config.extra_samples is None:
            return None
        from ..id.training import identity_extras
        return identity_extras(dataset, config, protocol=selection.metadata["protocol"])
    if config.extra_samples is not None:
        from .extras import training_view
        dataset, targets, extra_names = training_view(
            dataset, config, selection, output_dir=getattr(result, "output_dir", None))
        if extra_names and (config.extra_positive_fraction is not None or config.extra_negative_fraction is not None):
            from .extras import EpochMix
            result._extra_mix = EpochMix(extra_names, config)
        if targets:
            if selection.family != ModelTypes.RFDETR or config.backend_options.get("augmentation_backend", "cpu") != "cpu":
                raise ValueError("Tracked hard samples require RF-DETR with CPU augmentations")
            result._hard_targets = (targets, set(extra_names))
    kind = Kind.YOLO_SEM if selection.task == "semantic_segment" else Kind.YOLO
    if selection.family == ModelTypes.RFDETR:
        kind = Kind.RFDETR
    if selection.family == ModelTypes.NNUNET:
        kind = Kind.NNUNET
    options = dict(workers=max(1, config.workers))
    if kind == Kind.NNUNET:
        planner = dict(selection.metadata.get("model") or {}).get("planner", selection.name)
        options.update(planner=config.backend_options.get("planner", planner), preprocess=True)
        # nnU-Net resolution is a preprocessing geometry, distinct from its native patch size.
        if config.resolution:
            options["input_size"] = config.resolution
    if kind in {Kind.NNUNET, Kind.YOLO_SEM} and dataset.format != "semantic_masks":
        dataset = dataset.export(destination=result.output_dir / "semantic-data", format="semantic_masks", visualize=False)
        if config.extra_samples is None:
            result.dataset = dataset
    prepared = prepare(dataset, kind, **options)
    result.prepared = prepared
    if prepared.data_yaml:
        result.auxiliary_files["data.yaml"] = prepared.data_yaml
    result.auxiliary_files["preparation.json"] = prepared.manifest
    return prepared


def _existing(path):
    return path if path.is_file() else None


def weights_checkpoint(source, family, destination):
    """Make a native initialization checkpoint, preserving weight values/dtypes."""
    import torch
    if destination.is_file():
        return destination
    if family == ModelTypes.NNUNET and source.suffix == ".safetensors":
        from nnunetv2.utilities.checkpoints import load_checkpoint_file, save_checkpoint_file, without_training_state
        saved = load_checkpoint_file(str(source), map_location="cpu")
        if saved.get("optimizer_state") is None and saved.get("grad_scaler_state") is None:
            return source
        destination.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint_file(without_training_state(saved), str(destination))
        return destination
    saved = torch.load(source, map_location="cpu", weights_only=False)
    training_keys = {
        ModelTypes.YOLO: ("optimizer", "scaler"),
        ModelTypes.RFDETR: ("optimizer", "optimizer_states", "lr_scheduler", "lr_schedulers",
                           "scaler", "native_amp_scaling_state", "amp_scaling_state"),
        ModelTypes.NNUNET: ("optimizer_state", "grad_scaler_state"),
        ModelTypes.ID: ("optimizer_states", "lr_schedulers", "native_amp_scaling_state"),
    }[family]
    if family == ModelTypes.RFDETR and saved.get("model") is not None:
        # Intermediate native winners can include a second EMA network in
        # Lightning callback state. Only the scored model belongs in a winner.
        training_keys += ("callbacks", "loops", "state_dict", "ema_model", "model_ema", "global_step")
    if not any(saved.get(key) is not None for key in training_keys):
        return source  # Native RF-DETR best weights are already stripped.
    for key in training_keys:
        saved.pop(key, None)
    # Native Ultralytics strip_optimizer also casts model weights to FP16.
    # This derived copy removes only training state and never edits the source.
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    try:
        torch.save(saved, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def _yolo_options(config, augmentations):
    """Resolve the same native settings for training and augmentation previews."""
    aliases = {"resolution": "imgsz", "epochs": "epochs", "batch_size": "batch", "device": "device", "workers": "workers", "seed": "seed"}
    options = native_options(config, aliases)
    managed = {"data", "project", "name", "exist_ok", "resume", "save", "save_dir"}
    for forbidden in managed:
        if forbidden in options:
            raise ValueError(f"{forbidden} is managed by dataset-fixer; use its public settings")
    if augmentations is not None:
        from .augmentations import yolo_augmentations
        overrides = yolo_augmentations(augmentations)
        if set(overrides) & (managed | set(aliases.values())):
            raise ValueError("Put training settings in TrainingConfig, not the augmentation configuration")
        options.update(overrides)
    from ultralytics.cfg import get_cfg
    from .augmentations import validate_yolo_transforms
    get_cfg(overrides={k: v for k, v in options.items() if k not in {"native_callbacks", "trainer"}})
    validate_yolo_transforms(options.get("augmentations"))
    return options


def train_yolo(result, prepared, augmentations):
    from ultralytics import YOLO
    selection, config = result.selection, result.config
    options = _yolo_options(config, augmentations)
    callbacks = options.pop("native_callbacks", {})
    trainer_class = options.pop("trainer", None)
    native = YOLO(str(selection.resume or selection.weights or selection.name))
    if mix := getattr(result, "_extra_mix", None):
        from .extras import mixed_yolo_trainer
        trainer_class = mixed_yolo_trainer(trainer_class or native.task_map[native.task]["trainer"], mix)
    from ..model import _normalize_prediction_task
    if _normalize_prediction_task(native.task) != selection.task:
        raise ValueError(f"Installed Ultralytics resolved task {native.task!r}, incompatible with {selection.task!r}")
    resolution = options.get("imgsz", native.overrides.get("imgsz", 640))
    stride = max(32, int(native.model.stride.max()))
    if not isinstance(resolution, int) or resolution < stride or resolution % stride:
        raise ValueError(f"YOLO resolution {resolution} must be a positive multiple of the model stride ({stride}); it will not be rounded")
    options["imgsz"] = resolution
    if selection.resume and resolution != native.overrides.get("imgsz", resolution):
        raise ValueError("Change resolution with weights=, not full-state resume")
    result._announce(resolution)
    def remove_native_wandb(trainer):
        # Native W&B integration finishes the shared run at train end, before
        # evaluation/publication. Keep ownership in TrainingSession instead.
        for functions in trainer.callbacks.values():
            functions[:] = [f for f in functions if f.__module__ != "ultralytics.utils.callbacks.wb"]
        if selection.resume and config.epochs is not None:
            # Native check_resume only accepts a limited override list. Explicit
            # epochs means the new total; all optimizer/scheduler state resumes.
            trainer.args.epochs = trainer.epochs = config.epochs
    native.add_callback("on_pretrain_routine_start", remove_native_wandb)
    def saved(trainer):
        if getattr(trainer, "rank", int(os.environ.get("RANK", "-1"))) not in {-1, 0}:
            return
        result.metadata["resolution"] = int(trainer.args.imgsz)
        result.metadata["training"] = vars(trainer.args)
        result._capture(trainer, Checkpoints(_existing(Path(trainer.best)), _existing(Path(trainer.last)),
                                           trainer.epoch, "fitness", float(trainer.best_fitness)), getattr(trainer, "metrics", {}))
    def epoch(trainer):
        result._emit("epoch_end", trainer=trainer, epoch=trainer.epoch, metrics=getattr(trainer, "metrics", {}))
    native.add_callback("on_model_save", saved)
    native.add_callback("on_fit_epoch_end", epoch)
    native.add_callback("on_train_start", lambda trainer: result._emit("train_start", trainer=trainer))
    for event, functions in callbacks.items():
        if event not in native.callbacks:
            raise ValueError(f"Unknown Ultralytics callback event: {event}")
        for function in functions if isinstance(functions, (list, tuple)) else [functions]:
            native.add_callback(event, function)
    # Prevent native integrations from creating a second run; metrics go to the adopted run.
    native.train(data=str(prepared.data_yaml), project=str(result.output_dir), name="native", exist_ok=False,
                 save_dir=str(result.output_dir / "native"), resume=str(selection.resume) if selection.resume else False,
                 save=True, trainer=trainer_class, **options)
    result._emit("train_end", trainer=native.trainer)


def _rf_options(values, fields):
    """Translate equivalent spellings before merging checkpoint and caller settings."""
    options = dict(values)
    schedule = dict(options.pop("lr_scheduler_kwargs", {}))
    for old, new in (("lr_min_factor", "min_factor"), ("lr_drop", "lr_drop")):
        if old in options:
            value = options.pop(old)
            if new in schedule and schedule[new] != value:
                raise ValueError(f"Conflicting {old} and lr_scheduler_kwargs[{new!r}]")
            schedule[new] = value
    if "lr_scheduler_kwargs" in fields:
        if schedule:
            options["lr_scheduler_kwargs"] = schedule
    else:
        if extra := schedule.keys() - {"min_factor", "lr_drop"}:
            raise ValueError(f"Unsupported RF-DETR scheduler options: {sorted(extra)}")
        for key, value in schedule.items():
            options["lr_min_factor" if key == "min_factor" else key] = value

    mode = options.get("multi_scale", True)
    padding = options.pop("do_random_resize_via_padding", None)
    if isinstance(mode, str):
        if mode not in {"off", "per-batch", "per-sample"}:
            raise ValueError(f"Unknown RF-DETR multi_scale mode: {mode}")
        if padding is not None and padding != (mode == "per-sample"):
            raise ValueError("Conflicting multi_scale and do_random_resize_via_padding")
        padding = mode == "per-sample"
    if "do_random_resize_via_padding" in fields:
        if isinstance(mode, str):
            options["multi_scale"] = mode != "off"
        if padding is not None:
            options["do_random_resize_via_padding"] = padding
    elif padding and mode is True:
        options["multi_scale"] = "per-sample"
    return options


def rfdetr_configs(selection, config, prepared, augmentations):
    import rfdetr
    from ..rfdetr_engine import checkpoint_metadata, resolution_overrides
    from rfdetr.datasets import infer_yolo_keypoint_schema
    from .rf_encoder import block_schedule
    if selection.weights or selection.resume:
        metadata = checkpoint_metadata(selection.weights or selection.resume)
        variant = getattr(rfdetr, metadata["model_name"])
        model_values = dict(metadata["model_config"])
        if selection.transfer_small_to_medium:
            if metadata["model_name"] != "RFDETRSmall" or model_values.get("dec_layers") != 3:
                raise ValueError("Expected RFDETRSmall weights with three decoder layers")
            variant = rfdetr.RFDETRMedium
            model_values["dec_layers"] = 4
        model_values.update(resolution_overrides(model_values, config.resolution))
        model_values["pretrain_weights"] = str(selection.weights or selection.resume)
    else:
        variant = getattr(rfdetr, selection.name)
        model_values = variant._model_config_class().model_dump()
        model_values.update(resolution_overrides(model_values, config.resolution))
    options = native_options(config, {"epochs": "epochs", "batch_size": "batch_size", "workers": "num_workers", "seed": "seed"})
    fields = variant._train_config_class.model_fields
    # Older checkpoints serialized this training loss weight in ModelConfig.
    # New RF-DETR rejects it there. Preserve the authoritative training value
    # and let an explicit fine-tuning option take precedence.
    if "cls_loss_coef" in model_values and "cls_loss_coef" not in variant._model_config_class.model_fields:
        legacy_coef = model_values.pop("cls_loss_coef")
        if selection.weights or selection.resume:
            options.setdefault("cls_loss_coef", metadata["training_config"].get("cls_loss_coef", legacy_coef))
    options = _rf_options(options, fields)
    saved_mode = metadata["training_config"].get("resize_mode", "native") if selection.resume else "native"
    mode = options.pop("resize_mode", saved_mode)
    if mode not in ("native", "letterbox", "rectangular"):
        raise ValueError("RF-DETR resize_mode must be native, letterbox or rectangular")
    if mode != saved_mode and selection.resume:
        raise ValueError("Change resize_mode with weights= instead of resume=")
    unknown = set(options) - set(fields) - {"model", "native_callbacks", "trainer", "trainer_options"}
    if unknown:
        raise ValueError(f"Unknown RF-DETR training options: {sorted(unknown)}")
    # Show native batch progress and ETA, including the initial sanity check.
    # Presentation uses this run's settings, not a resumed checkpoint's defaults.
    options.setdefault("progress_bar", None if options.get("trainer_options", {}).get("enable_progress_bar") is False else "tqdm")
    if selection.resume:
        saved_options = {key: value for key, value in _rf_options(metadata["training_config"], fields).items()
                         if key in fields
                         and key not in {"dataset_dir", "output_dir", "dataset_file", "wandb", "resume"}}
        options = {**saved_options, **options}
    if mode != "native":
        if selection.task not in {"detect", "pose"} or "scale_jitter" not in fields or "do_random_resize_via_padding" in fields:
            raise ValueError("Aspect-preserving resize_mode requires RF-DETR 1.13.2 or newer for detection or pose")
        if options.get("multi_scale") is False:
            options["multi_scale"] = "off"
        for key, value in dict(multi_scale="off", square_resize_div_64=False, scale_jitter=False,
                               augmentation_backend="cpu").items():
            if options.setdefault(key, value) != value:
                raise ValueError(f"resize_mode={mode!r} requires {key}={value!r}")
        options["resize_mode"] = mode
    model_options = dict(options.pop("model", {}))
    saved = None
    if selection.resume:
        saved = metadata.get("encoder_schedule") or {
            "freeze_encoder": model_values.get("freeze_encoder", False), "trainable_encoder_blocks": None}
    decoder_saved = None
    if selection.resume:
        decoder_saved = metadata.get("decoder_schedule") or {"freeze_decoder": False, "trainable_decoder_blocks": None}
    schedules = [s for part, previous in (("encoder", saved), ("decoder", decoder_saved))
                 if (s := block_schedule(part, model_options, previous)) is not None]
    if config.resolution is not None and model_options.get("resolution", config.resolution) != config.resolution:
        raise ValueError("Conflicting resolution and backend_options['model']['resolution']")
    if (selection.weights or selection.resume) and "pretrain_weights" in model_options:
        raise ValueError("Use weights= to select RF-DETR initialization")
    if selection.weights or selection.resume:
        for key, value in model_options.items():
            if key in {"device", "resolution", "positional_encoding_size", "full_step_cuda_graph", "freeze_encoder"}:
                continue
            if model_values.get(key) != value:
                raise ValueError(f"RF-DETR checkpoint architecture conflicts with model option {key!r}")
    if selection.resume and model_options.get("resolution", model_values["resolution"]) != model_values["resolution"]:
        raise ValueError("Change resolution with weights=, not full-state resume")
    model_values.update(resolution_overrides(model_values, model_options.get("resolution", model_values["resolution"])))
    model_values.update(model_options)
    resolution_overrides(model_values, model_values["resolution"])
    model_values["model_name"] = variant.__name__
    if config.device:
        import torch
        device = torch.device(config.device)
        model_values["device"] = config.device
        options["accelerator"] = "gpu" if device.type == "cuda" else device.type
        if device.index is not None:
            options["devices"] = [device.index]
    options.setdefault("checkpoint_interval", (config.epochs or 100) + 1)
    if "do_random_resize_via_padding" in fields:
        # Match the newer trainer's defaults without overriding resume state.
        options.setdefault("grad_accum_steps", 1)
        options.setdefault("log_per_class_metrics", False)
        if options.get("compute_val_loss", "auto") == "auto":
            options["compute_val_loss"] = bool(options.get("native_callbacks") or options.get("trainer"))
    if selection.task == "pose":
        if options.get("augmentation_backend", "cpu") != "cpu":
            raise ValueError("RF-DETR pose requires augmentation_backend='cpu'; other backends would discard keypoint handling")
        schema = infer_yolo_keypoint_schema(prepared.data_yaml)
        model_values.update(num_classes=len(schema.class_names), num_keypoints_per_class=schema.num_keypoints_per_class)
        pairs = schema.keypoint_flip_pairs
        if schema.flip_idx:
            if any(schema.flip_idx[j] != i for i, j in enumerate(schema.flip_idx)):
                raise ValueError("Pose flip_idx must return each landmark to itself after two flips")
            # RF-DETR disables horizontal flips for an empty list. A self-pair
            # encodes an explicitly declared identity permutation without swapping joints.
            pairs = pairs or [0, 0]
        options.update(class_names=schema.class_names, keypoint_flip_pairs=pairs,
                       keypoint_oks_sigmas=schema.keypoint_oks_sigmas, augmentation_backend="cpu")
    else:
        import yaml
        names = yaml.safe_load(prepared.data_yaml.read_text())["names"]
        options["class_names"] = list(names.values()) if isinstance(names, dict) else names
        model_values["num_classes"] = len(names)
    if augmentations is not None or "aug_config" in options:
        from .augmentations import rfdetr_augmentations
        options["aug_config"] = rfdetr_augmentations(
            augmentations if augmentations is not None else options["aug_config"],
            backend=options.get("augmentation_backend", "cpu"),
            flip_pairs=options.get("keypoint_flip_pairs") if selection.task == "pose" else None,
        )
    if (selection.weights or selection.resume) and metadata["model_config"].get("num_classes") != model_values["num_classes"]:
        raise ValueError("RF-DETR checkpoint class count differs from the dataset; implicit head replacement is disabled")
    mc = variant._model_config_class(**model_values)
    if mode != "native" and getattr(mc, "num_channels", 3) != 3:
        raise ValueError("Aspect-preserving resize_mode requires RGB images")
    # Native 1.14 defers normalization until after transfer for byte-valued
    # images. Float augmentations and mixed batches use its normal fallback.
    if ("uint8_transfer" in fields and not selection.resume
            and str(mc.device).split(":")[0] == "cuda"):
        options.setdefault("uint8_transfer", True)
    # A cold capture took several minutes on an A100. Reserve automatic capture
    # for long jobs at measured resolutions. Native Lightning checks the actual
    # device, optimizer, precision, callbacks and driver before capturing.
    if ("full_step_cuda_graph" in type(mc).model_fields and not selection.resume
            and "full_step_cuda_graph" not in model_options and selection.task == "detect"):
        import sys
        enabled = (
            sys.platform == "linux" and str(mc.device).split(":")[0] == "cuda"
            and mode == "native" and mc.resolution in (3008, 3840)
            and options.get("multi_scale") in (False, "off") and options.get("square_resize_div_64", True)
            and options.get("grad_accum_steps", 1) == 1 and not mc.cuda_graphs
            and (options.get("devices", 1) == 1 or
                 isinstance(options.get("devices"), list) and len(options["devices"]) == 1)
            and not options.get("trainer") and not options.get("trainer_options", {}).get("fast_dev_run")
            and prepared.split_statistics["train"]["images"] * options.get("epochs", fields["epochs"].default) >= 6000
        )
        mc = mc.model_copy(update={"full_step_cuda_graph": enabled})
    for schedule in schedules:
        if schedule.part == "encoder" and mc.backbone_lora:
            raise ValueError("Encoder scheduling is incompatible with backbone_lora")
        if schedule.delay and schedule.delay is not True:
            if model_options.get("full_step_cuda_graph") or mc.cuda_graphs:
                raise ValueError(f"Scheduled {schedule.part} unfreezing requires CUDA graphs to be disabled")
            if getattr(mc, "full_step_cuda_graph", False):
                mc = mc.model_copy(update={"full_step_cuda_graph": False})
    if schedules:
        options["native_callbacks"] = [*schedules, *options.get("native_callbacks", [])]
    return variant, mc, options


def rfdetr_train_config(variant, **values):
    if "resize_mode" in values:
        from .rf_resize import AspectPoseConfig, AspectTrainConfig
        from rfdetr.config import KeypointTrainConfig
        config = AspectPoseConfig if issubclass(variant._train_config_class, KeypointTrainConfig) else AspectTrainConfig
        return config(**values)
    return variant._train_config_class(**values)


def rfdetr_data_module(model_config, train_config, hard_targets=None, mix=None):
    """Adapt RF-DETR's private COCO evaluation input without changing source data."""
    from copy import copy
    from rfdetr import RFDETRDataModule

    class NativeData(RFDETRDataModule):
        def build_train_sampler(self, dataset):
            if mix is None:
                return super().build_train_sampler(dataset)
            from .extras import mixed_batches
            return mixed_batches(self, dataset, mix)

        def train_dataloader(self):
            if mix is None or hasattr(RFDETRDataModule, "build_train_sampler"):
                return super().train_dataloader()
            # RF-DETR before the native batch sampler hook.
            from .extras import replace_sampler
            loader = super().train_dataloader()
            return replace_sampler(loader, self.build_train_sampler(self._dataset_train).sampler)

        def setup(self, stage):
            super().setup(stage)
            for name in ("_dataset_train", "_dataset_val", "_dataset_test"):
                native = getattr(self, name, None)
                if native is not None and hasattr(train_config, "resize_mode"):
                    from .rf_resize import configure_dataset
                    configure_dataset(native, model_config, train_config)
                coco = getattr(native, "coco", None)
                if coco is None or 0 not in coco.anns:
                    continue
                # RF-DETR 1.8.3 numbers YOLO annotations from zero, which COCO
                # evaluation reserves for unmatched detections. Replace only
                # the native evaluation object; keep classes/image IDs intact.
                corrected = copy(coco)
                corrected.dataset = {**coco.dataset, "annotations": [
                    {**annotation, "id": index}
                    for index, annotation in enumerate(coco.dataset["annotations"], start=1)
                ]}
                corrected.createIndex()
                native.coco = corrected

            native = getattr(self, "_dataset_train", None)
            if native is not None and hard_targets:
                from .composite import TrackedTransform
                if not isinstance(native._transforms, TrackedTransform):
                    native._transforms = TrackedTransform(native, *hard_targets)

    return NativeData(model_config, train_config)


def _extend_small_decoder(module, state, prefix, *args):
    """Populate only Medium's additional block before the native strict load check."""
    source = prefix + "transformer.decoder.layers.2."
    target = prefix + "transformer.decoder.layers.3."
    if any(key.startswith(target) for key in state):
        raise ValueError("Small checkpoint already contains a fourth decoder layer")
    # load_state_dict copies into independent parameters in the destination model.
    state.update({target + key[len(source):]: value for key, value in state.items() if key.startswith(source)})


def train_rfdetr(result, prepared, augmentations):
    from rfdetr import RFDETRModelModule, build_trainer
    from rfdetr.models.weights import load_pretrain_weights
    from rfdetr.detr import RFDETR
    from pytorch_lightning.callbacks import Checkpoint, ModelCheckpoint
    from types import SimpleNamespace
    from rfdetr.utilities.reproducibility import seed_all
    from .rf_encoder import BlockSchedule, decoder_parameters
    seed_all(result.config.seed)
    variant, mc, options = rfdetr_configs(result.selection, result.config, prepared, augmentations)
    native_callbacks = options.pop("native_callbacks", [])
    trainer_factory = options.pop("trainer", None)
    trainer_options = options.pop("trainer_options", {})
    for forbidden in ("dataset_dir", "output_dir", "dataset_file", "wandb", "resume"):
        if forbidden in options:
            raise ValueError(f"{forbidden} is managed by dataset-fixer")
    options.setdefault("tensorboard", False)
    options.setdefault("run_test", False)
    tc = rfdetr_train_config(variant, dataset_dir=str(prepared.location), dataset_file="yolo", output_dir=str(result.output_dir / "native"),
                                     wandb=False, **options)
    result._announce(mc.resolution)
    result.metadata.update(model_name=variant.__name__, model_config=mc.model_dump(mode="json"), resolution=mc.resolution,
                           training=tc.model_dump(mode="json"))
    for callback in native_callbacks:
        if isinstance(callback, BlockSchedule):
            result.metadata[callback.state_key] = callback.plan
    # Download through the native resolver without allocating an inference model.
    RFDETR.maybe_download_pretrain_weights(SimpleNamespace(model_config=mc))
    transfer = result.selection.transfer_small_to_medium
    if transfer:
        # Defer initialization until the decoder hook is installed. No intermediate checkpoint.
        module = RFDETRModelModule(mc.model_copy(update={"pretrain_weights": None}), tc, load_encoder_weights=False)
    else:
        module = RFDETRModelModule(mc, tc)
    module.strict_loading = True
    if result.selection.weights:
        # Native pose initialization resets Gaussian parameters. Reload through
        # its canonical PE interpolation/remapping, rejecting every partial load.
        def require_all_weights(model, incompatible):
            if incompatible.missing_keys or incompatible.unexpected_keys:
                raise ValueError(f"Trained RF-DETR layers are incompatible: {incompatible}")
        decoder = module.model.register_load_state_dict_pre_hook(_extend_small_decoder) if transfer else None
        handle = module.model.register_load_state_dict_post_hook(require_all_weights)
        try:
            load_pretrain_weights(module.model, mc)
        finally:
            handle.remove()
            if decoder is not None:
                decoder.remove()
    data = rfdetr_data_module(mc, tc, getattr(result, "_hard_targets", None),
                              getattr(result, "_extra_mix", None))
    trainer = build_trainer(tc, mc, **trainer_options)
    if trainer_factory is not None:
        required_callbacks = list(trainer.callbacks)
        trainer = trainer_factory(trainer)
        for callback in required_callbacks:
            if callback not in trainer.callbacks:
                trainer.callbacks.append(callback)
    metric = {"pose": "val/keypoint_map_50_95", "segment": "val/segm_mAP_50_95", "detect": "val/mAP_50_95"}[result.selection.task]

    class Publish(Checkpoint):
        saved_step = 0

        def on_exception(self, trainer, pl_module, exception):
            # Lightning invokes this before teardown for Ctrl+C and SIGTERM.
            # Do not enter a distributed checkpoint barrier during shutdown.
            if (not isinstance(exception, (KeyboardInterrupt, SystemExit)) or trainer.world_size != 1
                    or trainer.global_step <= self.saved_step
                    or result.checkpoint_provider is not None):
                return
            import tempfile
            import warnings
            from dataclasses import replace
            try:
                with tempfile.TemporaryDirectory(dir=result.output_dir) as folder:
                    path = Path(folder) / "last.ckpt"
                    trainer.save_checkpoint(str(path))
                    result.resumable_checkpoint = result._snapshot(path)
                    result.checkpoints = replace(result.checkpoints, latest=result.resumable_checkpoint,
                                                 epoch=trainer.current_epoch, metric=metric)
            except Exception as error:
                warnings.warn(f"Interrupted checkpoint failed. Keeping the last complete snapshot: {error}")

        def on_validation_end(self, trainer, pl_module):
            if not trainer.is_global_zero or trainer.sanity_checking or result.selection.task != "detect":
                return
            score = trainer.callback_metrics.get("val/F1")
            if score is None or not math.isfinite(float(score)):
                return
            # A resumed W&B run can already own a better checkpoint from an earlier process.
            previous = result.best_f1
            if previous is not None and float(score) <= previous.selection_value:
                return
            if previous is None and result.wandb_run is not None:
                summary = result.wandb_run.summary
                if summary.get("best_f1_artifact") and float(score) <= summary["best_f1_value"]:
                    return
            from ..bundle import Outcome
            import torch
            # val/F1 follows validation_step: EMA-only in new RF-DETR, live
            # weights with eval_base_model=True and in legacy releases.
            state = None
            if not getattr(tc, "eval_base_model", True):
                ema = next((c for c in trainer.callbacks if hasattr(c, "get_ema_model_state_dict")), None)
                if ema is not None:
                    state = ema.get_ema_model_state_dict()
            if state is None:
                state = getattr(pl_module.model, "_orig_mod", pl_module.model).state_dict()
            path = Path(tc.output_dir) / "checkpoint_best_f1.pth"
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".partial")
            try:
                torch.save(dict(model=state, args=tc.model_dump(mode="json"), model_name=variant.__name__,
                                model_config=mc.model_dump(mode="json"), dataset_schema=dataset_schema(result.dataset),
                                epoch=trainer.current_epoch), temp)
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
            result.best_f1 = Outcome(checkpoint=path, selected_epoch=trainer.current_epoch,
                                     selection_metric="val/F1", selection_value=float(score))

        def on_save_checkpoint(self, trainer, pl_module, checkpoint):
            checkpoint.update(model_config=mc.model_dump(mode="json"), model_name=variant.__name__,
                              dataset_schema=dataset_schema(result.dataset), args=tc.model_dump(mode="json"))

        def on_train_start(self, trainer, pl_module):
            if trainer.is_global_zero:
                from ..wandb import _optional_logging, configure
                with _optional_logging(result.wandb_run) as run:
                    if run is not None:
                        configure(run, result._report_config(result.metadata, {}))
                result._emit("train_start", trainer=trainer)

        def on_train_epoch_end(self, trainer, pl_module):
            if trainer.is_global_zero:
                self.save(trainer)
                self.saved_step = trainer.global_step
                result._emit("epoch_end", trainer=trainer, epoch=trainer.current_epoch, metrics=result.metrics)

        def on_fit_end(self, trainer, pl_module):
            if trainer.is_global_zero:
                self.save(trainer, final=True)
                result._emit("train_end", trainer=trainer)

        def save(self, trainer, final=False):
            root = Path(tc.output_dir)
            best = _existing(root / "checkpoint_best_total.pth") if final else None
            native_best = next((c for c in trainer.callbacks if hasattr(c, "_best_ema")), None)
            regular_score = float(getattr(native_best, "best_model_score", 0) or 0)
            if getattr(native_best, "_smooth_alpha", 0) > 0:
                regular_score = float(native_best._best_raw_regular)
            ema_score = float(getattr(native_best, "_best_ema", 0))
            use_ema = ema_score > regular_score and (root / "checkpoint_best_ema.pth").is_file()
            if best is None and native_best is not None:
                best = _existing(root / ("checkpoint_best_ema.pth" if use_ema else "checkpoint_best_regular.pth"))
            best = best or _existing(root / "checkpoint_best_regular.pth")
            metrics = {k: float(v) for k, v in trainer.callback_metrics.items() if hasattr(v, "numel") and v.numel() == 1}
            backbone = getattr(trainer.lightning_module.model, "backbone", None)
            if backbone is not None and hasattr(backbone[0], "encoder"):
                encoder = backbone[0].encoder
                count = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
                metrics.update({"train/encoder_trainable_params": count, "train/encoder_frozen": int(count == 0)})
            if hasattr(getattr(trainer.lightning_module.model, "transformer", None), "decoder"):
                count = sum(p.numel() for p in decoder_parameters(trainer.lightning_module.model) if p.requires_grad)
                metrics.update({"train/decoder_trainable_params": count, "train/decoder_frozen": int(count == 0)})
            epoch = max(0, trainer.current_epoch - int(final))
            result._capture(trainer, Checkpoints(best, _existing(root / "last.ckpt"), epoch, metric,
                                               ema_score if use_ema else regular_score), metrics, final=final)
    # Always keep one native full-state writer after the custom best-weight
    # writer. RF-DETR omits its last.ckpt callback when checkpoint_interval=1.
    # Saving at train-epoch end also captures the updated best-callback state.
    class LatestCheckpoint(ModelCheckpoint):
        pass
    trainer.callbacks = [c for c in trainer.callbacks if not (isinstance(c, ModelCheckpoint) and c.filename == "last")]
    latest = LatestCheckpoint(dirpath=tc.output_dir, filename="last", every_n_epochs=1,
                             save_top_k=1, save_on_train_epoch_end=True, enable_version_counter=False,
                             auto_insert_metric_name=False)
    trainer.callbacks.extend([*native_callbacks, latest, Publish()])
    trainer.fit(module, datamodule=data, ckpt_path=str(result.selection.resume) if result.selection.resume else None)


def train_nnunet(result, prepared, augmentations, *, preview=None):
    import torch
    from ..nnunet_engine import checkpoint_path, load_checkpoint
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    config, selection = result.config, result.selection
    options = native_options(config, {"epochs": "num_epochs", "batch_size": "batch_size"})
    if selection.resume:
        saved_options = dict(selection.metadata.get("model", {}).get("training", {}))
        if "epochs" in saved_options:
            saved_options["num_epochs"] = saved_options.pop("epochs")
        options = {**saved_options, **options}
    for forbidden in ("disable_checkpointing", "output_folder", "output_folder_base", "log_file", "current_epoch", "local_rank", "device"):
        if forbidden in options:
            raise ValueError(f"{forbidden} is managed by dataset-fixer; use its public settings or a CheckpointProvider")
    base = options.pop("trainer", nnUNetTrainer)
    native_callbacks = options.pop("native_callbacks", {})
    if set(native_callbacks) - {"on_train_start", "on_epoch_end", "on_train_end"}:
        raise ValueError("nnU-Net native_callbacks supports on_train_start, on_epoch_end, and on_train_end; use a trainer subclass for other hooks")
    if augmentations is not None and not callable(augmentations):
        raise TypeError("nnU-Net augmentations must be a callable customizing its native transform pipeline")
    fold = options.pop("fold", 0)
    if fold != 0:
        raise ValueError("Dataset splits are preserved as nnU-Net fold 0; other folds would resplit the supplied validation set")
    configuration = options.pop("configuration", "2d")
    plans_name = options.pop("plans", None)
    options.pop("planner", None)
    environment = dict(prepared.backend["environment"])
    environment["nnUNet_wandb_enabled"] = "0"
    environment["nnUNet_n_proc_DA"] = str(config.workers)
    preprocessed = Path(environment["nnUNet_preprocessed"]) / prepared.backend["dataset_name"]
    plans_files = [preprocessed / f"{plans_name}.json"] if plans_name else list(preprocessed.glob("*Plans*.json"))
    if len(plans_files) != 1:
        raise ValueError("Select one nnU-Net plans identifier through backend_options['plans']")
    plans = json.loads(plans_files[0].read_text())
    if "batch_size" in options:
        plans["configurations"][configuration]["batch_size"] = options.pop("batch_size")
    plans["continue_training"] = bool(selection.resume)
    dataset_json = json.loads(prepared.paths["dataset_json"].read_text())
    if selection.weights or selection.resume:
        parent = Path(selection.metadata["model_folder"])
        previous = json.loads((parent / "plans.json").read_text())
        if previous["configurations"][configuration]["architecture"] != plans["configurations"][configuration]["architecture"]:
            raise ValueError("nnU-Net plans changed the network architecture; these weights cannot initialize it")
        previous_dataset = json.loads((parent / "dataset.json").read_text())
        if previous_dataset["labels"] != dataset_json["labels"] or previous_dataset["channel_names"] != dataset_json["channel_names"]:
            raise ValueError("nnU-Net class/channel schema differs from the dataset")
    class ManagedTrainer(base):
        def get_dataloaders(self):
            train, val = super().get_dataloaders()
            if mix := getattr(result, "_extra_mix", None):
                # Native construction warms up the workers. Restart them so no
                # prefetched patches from the old distribution enter training.
                loader = train.generator if hasattr(train, "generator") else train.data_loader
                loader.sampling_probabilities = mix.probabilities(loader.indices)
                if hasattr(train, "restart"):
                    train.restart()
            return train, val

        def get_training_transforms(self, *args, **kwargs):
            transforms = super().get_training_transforms(*args, **kwargs)
            return augmentations(transforms) if augmentations is not None else transforms

        def on_train_start(self):
            super().on_train_start()
            result._emit("train_start", trainer=self)
            for function in native_callbacks.get("on_train_start", ()):
                function(self)

        def on_train_end(self):
            super().on_train_end()
            for function in native_callbacks.get("on_train_end", ()):
                function(self)

        def on_epoch_end(self):
            epoch = self.current_epoch
            super().on_epoch_end()
            # Last epoch also needs resumable state before native cleanup removes latest.
            self.current_epoch = epoch
            try:
                self.save_checkpoint(str(Path(self.output_folder) / "checkpoint_latest.pth"))
            finally:
                self.current_epoch = epoch + 1
            if self.local_rank == 0:
                root = Path(self.output_folder)
                metrics = {"val/dice_ema": float(self._best_ema)}
                result._capture(self, Checkpoints(_existing(checkpoint_path(root / "checkpoint_best.pth")),
                                                _existing(checkpoint_path(root / "checkpoint_latest.pth")), epoch,
                                                "val/dice_ema", float(self._best_ema)), metrics)
                result._emit("epoch_end", trainer=self, epoch=epoch, metrics=metrics)
            for function in native_callbacks.get("on_epoch_end", ()):
                function(self)

    # The checkpoint's inference architecture is the user's native trainer;
    # the lifecycle wrapper itself must never leak into portable checkpoints.
    ManagedTrainer.__name__ = base.__name__

    # Native trainer resolves module-level paths, so assign instance folders immediately after construction.
    old_environment = {key: os.environ.get(key) for key in environment}
    os.environ.update(environment)
    try:
        import random
        import numpy as np
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        trainer = ManagedTrainer(plans, configuration, fold, dataset_json, device=torch.device(config.device or ("cuda" if torch.cuda.is_available() else "cpu")))
        trainer.preprocessed_dataset_folder_base = str(preprocessed)
        trainer.preprocessed_dataset_folder = str(preprocessed / trainer.configuration_manager.data_identifier)
        trainer.output_folder_base = str(result.output_dir / "native")
        trainer.output_folder = str(Path(trainer.output_folder_base) / f"fold_{fold}")
        Path(trainer.output_folder).mkdir(parents=True, exist_ok=True)
        trainer.log_file = str(Path(trainer.output_folder) / "training.log")
        trainer.num_epochs = config.epochs or trainer.num_epochs
        trainer.save_every = 1
        for key, value in options.items():
            if not hasattr(trainer, key) or key.startswith("_"):
                raise ValueError(f"Unknown nnU-Net trainer option: {key}")
            setattr(trainer, key, value)
        result.metadata.update(model_folder=trainer.output_folder_base, fold=fold, folds=[fold], configuration=configuration,
                               resolution=config.resolution, planner=prepared.backend["planner"],
                               training={**options, "epochs": trainer.num_epochs, "batch_size": trainer.configuration_manager.batch_size, "initial_lr": trainer.initial_lr})
        if preview is not None:
            trainer._set_batch_size_and_oversample()
            return preview(trainer)
        result._announce(config.resolution or tuple(trainer.configuration_manager.patch_size))
        if selection.resume:
            trainer.load_checkpoint(str(selection.resume))
        elif selection.weights:
            trainer.initialize()
            state = load_checkpoint(selection.weights)
            raw = getattr(trainer.network, "_orig_mod", trainer.network)
            raw.load_state_dict(state["network_weights"], strict=True)
        trainer.run_training()
        result._emit("train_end", trainer=trainer)
    finally:
        for key, value in old_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


ADAPTERS = {ModelTypes.YOLO: train_yolo, ModelTypes.RFDETR: train_rfdetr, ModelTypes.NNUNET: train_nnunet}
