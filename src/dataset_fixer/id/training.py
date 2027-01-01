# dataset-fixer
# Copyright (c) 2026 Tristan Walter
# SPDX-License-Identifier: AGPL-3.0-only
# See ADDITIONAL-TERMS.txt for the terms under section 7.

"""Lightning adapters; optimization and checkpoint state stay with Lightning."""
from __future__ import annotations

from pathlib import Path
from contextlib import nullcontext
import time
import warnings

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset as TorchDataset, DataLoader, WeightedRandomSampler, Sampler
from lightning.pytorch import LightningModule, LightningDataModule, Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint

from ..training.config import ModelTypes, Checkpoints, TrainingConfig
from ..training.selection import Selection
from .data import index_of, balanced_rows
from .model import (backbone_name, build_backbone, augmentation_pipeline, preprocess,
                    load_checkpoint, validate_preprocessing, seed_augmentations)


class _IdentityModule(LightningModule):
    def __init__(self, identity, *, pretrained=True, instance=None, resolution=None):
        super().__init__()
        self.identity = dict(identity)
        for key, value in dict(loss="subcenter_arcface", sub_centers=3, freeze_backbone=False,
                               lr=1e-3, weight_decay=1e-4, validation_sampling="fixed").items():
            self.identity.setdefault(key, value)
        self.encoder, features, prep = build_backbone(identity["backbone"], pretrained=pretrained, instance=instance,
            resolution=resolution or identity.get("preprocessing", {}).get("resolution"))
        self.identity["preprocessing"] = validate_preprocessing(identity.get("preprocessing", prep))
        dim = identity.get("embedding_dim", 256)
        self.projection = torch.nn.Linear(features, dim) if dim else torch.nn.Identity()
        self.identity["embedding_dim"] = dim
        dim = dim or features
        if identity.get("freeze_backbone", False):
            self.encoder.requires_grad_(False)
        loss = identity.get("loss", "subcenter_arcface")
        if loss == "cross_entropy":
            self.head = torch.nn.Linear(dim, len(identity["identities"]))
            self.criterion = torch.nn.CrossEntropyLoss()
        elif loss == "subcenter_arcface":
            from pytorch_metric_learning.losses import SubCenterArcFaceLoss
            self.head = SubCenterArcFaceLoss(num_classes=len(identity["identities"]), embedding_size=dim,
                                            sub_centers=identity.get("sub_centers", 3))
            self.criterion = None
        else:
            raise ValueError("loss must be subcenter_arcface or cross_entropy")

    def forward(self, images):
        features = self.encoder(images)
        if not isinstance(features, torch.Tensor) or features.ndim != 2:
            raise ValueError("Backbones/custom models must return an N×D feature tensor")
        return torch.nn.functional.normalize(self.projection(features), dim=1)

    def train(self, mode=True):
        super().train(mode)
        if self.identity.get("freeze_backbone"):
            self.encoder.eval()
        return self

    def _step(self, batch, stage):
        images, labels = batch[:2]
        embeddings = self(images)
        loss = self.criterion(self.head(embeddings), labels) if self.criterion is not None else self.head(embeddings, labels)
        self.log(f"{stage}_loss", loss, on_step=False, on_epoch=True, batch_size=len(labels))
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.AdamW((p for p in self.parameters() if p.requires_grad),
                                lr=self.identity.get("lr", 1e-3), weight_decay=self.identity.get("weight_decay", 1e-4))

    def on_save_checkpoint(self, checkpoint):
        checkpoint["identity"] = self.identity

    def on_train_epoch_start(self):
        # Rebuild epoch-local sampling/transforms reproducibly, including after resume.
        seed_everything(self.identity.get("seed", 7)+self.current_epoch, workers=True, verbose=False)
        self.trainer.datamodule.train_data.epoch = self.current_epoch
        self.trainer.datamodule.batch_sampler.epoch = self.current_epoch


class _Pixels(TorchDataset):
    def __init__(self, index, preprocessing, labels, augmentations=None, *, training=False, seed=7, source_ids=None, profile=False):
        self.index, self.preprocessing, self.labels = index, preprocessing, labels
        self.training, self.seed, self.epoch = training, seed, 0
        self.source_ids = source_ids
        self.profile = torch.profiler.record_function if profile else nullcontext
        self.transform, self.serialized = augmentation_pipeline(augmentations, seed=seed) if training else (None, None)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, key):
        # Include draw ordinal so repeated images get fresh, reproducible augmentation.
        if isinstance(key, tuple):
            position, draw, epoch = key
        else:
            position, draw, epoch = key, key, self.epoch
        with self.profile("id/source_lookup"):
            sample = self.index[position]
        with self.profile("id/read_image"):
            image = sample.image_ref.read()
        if self.transform is not None:
            with self.profile("id/augment"):
                seed_augmentations(self.transform, (self.seed + epoch*1_000_003 + draw) % (2**32))
                image = self.transform(image=image)["image"]
        with self.profile("id/preprocess"):
            tensor = preprocess(image, self.preprocessing)
        source_id = position if self.source_ids is None else int(self.source_ids[position])
        return tensor, self.labels[sample.identity_id], source_id


def identity_extras(dataset, config, *, protocol=None):
    """Both pools require known identities. An impostor still needs its true class."""
    from ..training.extras import _sources
    from ..io import _image_size
    from ..utils import sha256_file
    from .data import SampleIndex

    index = index_of(dataset)
    known = set(index.where(split="train").frame.identity_id.dropna())
    # The protocol's training view excludes test and reserved identities.
    full = index_of(protocol.data).frame if protocol is not None else index.frame
    excluded = (full.split != "train") | ~full.identity_id.isin(known)
    held = {sha256_file(Path(path)) for path in full.loc[excluded, "path"].unique()}
    shares = (config.extra_positive_fraction, config.extra_negative_fraction)
    rows = []
    for group, image, label, metadata in _sources(config):
        if metadata or label is None or (identity := label.read_text().strip()) not in known:
            raise ValueError("ID extras require a label file containing one known training identity")
        if sha256_file(image) in held:
            raise ValueError(f"Extra sample duplicates a held-out image: {image}")
        width, height = _image_size(image)
        rows.extend([dict(path=str(image), width=width, height=height, identity_id=identity,
                          extra_pool=group or "positive", split="train")] * config.extra_repeats)
    if not rows:
        raise ValueError("extra_samples contains no images")
    frame = pd.DataFrame(rows)
    if shares != (None, None):
        for kind, share in zip(("positive", "negative"), shares):
            if share and not frame.extra_pool.eq(kind).any():
                raise ValueError(f"No {kind} extra samples for requested fraction")
            if not share:
                frame = frame[frame.extra_pool != kind]
    return SampleIndex(pd.concat([index.frame, frame], ignore_index=True), names=index.names,
                       sampling=index.sampling, _qualified=True)


class _DiverseBatches(Sampler):
    """Spread weighted identity shares, then diversify their clips and tracklets.

    Reorder a bounded metadata-only lookahead; never discard or replace a draw.
    Without explicit caps, repeated groups fill batches when diversity runs out.
    """
    def __init__(self, index, batch_size, seed, *, profile=False, config=None):
        self.index, self.batch_size, self.seed, self.epoch = index, batch_size, seed, 0
        self.profile = torch.profiler.record_function if profile else nullcontext
        self.mix = None
        original = index
        if config is not None and config.extra_samples is not None:
            from ..training.extras import EpochSampler
            kinds = index.frame.extra_pool
            original = index.take(np.flatnonzero(kinds.isna()))
            pools = [np.flatnonzero(kinds == k).tolist() for k in ("positive", "negative")]
            fractions = (config.extra_positive_fraction, config.extra_negative_fraction)
            base = index.sampling.get("samples_per_epoch") or len(original)
            shares = None if fractions == (None, None) else tuple(f or 0 for f in fractions)
            # Originals are a leading block. Keep their weighted draw, then
            # diversify the combined stream using the normal ID batch caps.
            self.mix = EpochSampler((range(-base, 0), *pools), shares, seed, batch_size)
        self.weights = torch.as_tensor(original.weights(), dtype=torch.double)
        self.requested_workload = index.sampling.get("samples_per_epoch") or len(original)
        if self.mix is not None:
            self.requested_workload += sum(self.mix.counts[1:])
        self.workload = ((self.requested_workload + batch_size - 1) // batch_size) * batch_size
        self.caps = index.sampling.get("max_per_batch", {})
        self.keys = {}
        for field in dict.fromkeys(["clip_id", "tracklet_id", "identity_id", *self.caps]):
            columns = [field]
            complete = index.frame[columns].notna().all(axis=1).to_numpy()
            if complete.any():
                codes = pd.factorize(pd.MultiIndex.from_frame(index.frame[columns]))[0]
                codes[~complete] = -1
                self.keys[field] = codes

    def __len__(self):
        if self.caps:
            raise TypeError("Batch count depends on sampled groups when max_per_batch is set")
        return (self.workload + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        epoch = self.epoch
        generator = torch.Generator().manual_seed(self.seed+epoch)
        sampler = WeightedRandomSampler(self.weights, self.workload, replacement=True, generator=generator)
        from itertools import islice
        if self.mix is not None:
            self.mix.set_epoch(epoch)
            originals = iter(sampler)
            sampler = (next(originals) if i < 0 else i for i in self.mix)
        draws = enumerate(sampler)
        pending = []
        while True:
            with self.profile("id/sampling"):
                pending.extend((row, draw, epoch) for draw, row in islice(draws, self.batch_size*8-len(pending)))
                if not pending:
                    return
                positions = np.array([key[0] for key in pending])
                fields = {}
                for field, values in self.keys.items():
                    unique, inverse = np.unique(values[positions], return_inverse=True)
                    fields[field] = inverse, np.zeros(len(unique), dtype=int), np.bincount(inverse), values[positions] >= 0
                available = np.ones(len(pending), dtype=bool)
                batch = []
                for _ in range(self.batch_size):
                    eligible = available.copy()
                    novelty, reuse, remaining = np.zeros((3, len(pending)), dtype=int)
                    identity_share = np.zeros(len(pending))
                    for field, (inverse, counts, frequency, valid) in fields.items():
                        used = counts[inverse]
                        if field in ("clip_id", "tracklet_id"):
                            novelty += valid & (used == 0)
                            reuse += np.where(valid, used, 0)
                            remaining += np.where(valid, frequency[inverse], 0)
                        elif field == "identity_id":
                            # Spread each identity's pending draws proportionally.
                            # Clip novelty alone can exhaust identities with many
                            # clips, leaving low-coverage identities at the tail.
                            identity_share = (used + 1) / (used + frequency[inverse])
                        if field in self.caps:
                            eligible &= used < self.caps[field]
                    if not eligible.any():
                        break
                    # Consume larger pending groups on ties so repeated draws are
                    # spread over batches instead of accumulating at epoch end.
                    candidates = np.flatnonzero(eligible)
                    # Select the lexicographic minimum without sorting the entire
                    # lookahead. Stable candidate order preserves the final tie-break.
                    for scores, reduce in ((identity_share, np.min), (novelty, np.max),
                                           (reuse, np.min), (remaining, np.max)):
                        values = scores[candidates]
                        candidates = candidates[values == reduce(values)]
                        if len(candidates) == 1:
                            break
                    selected = int(candidates[0])
                    batch.append(pending[selected])
                    available[selected] = False
                    for inverse, counts, frequency, valid in fields.values():
                        if valid[selected]:
                            counts[inverse[selected]] += 1
                            frequency[inverse[selected]] -= 1
                pending = [key for key, keep in zip(pending, available) if keep]
            yield batch

    # Exact length is deliberately unspecified with caps; iterating the sampler
    # solely to count batches would duplicate a potentially huge epoch draw.


def _initialize_worker(worker_id):
    from lightning.fabric.utilities.seed import pl_worker_init_function
    import cv2
    pl_worker_init_function(worker_id)
    cv2.setNumThreads(0)  # DataLoader processes own CPU parallelism, not OpenCV.


class _IdentityDataModule(LightningDataModule):
    def __init__(self, dataset, module, config, augmentations, *, prepared=None):
        super().__init__()
        index = prepared if prepared is not None else index_of(dataset)
        labels = {label: i for i, label in enumerate(module.identity["identities"])}
        train = index.where(split="train")
        train = train.take(np.flatnonzero(train.frame.identity_id.notna()))
        validation = index.where(split="val")
        validation = validation.take(np.flatnonzero(validation.frame.identity_id.isin(labels)))
        self.validation_total = len(validation)
        profile = bool(config.backend_options.get("trainer", {}).get("profiler"))
        # Count underlying files/NPZ rows, not repeated metadata records or crops.
        self.coverage = {}
        source_ids = {}
        source_pools = []
        for split, records in (("train", train), ("val", validation)):
            codes, sources = pd.factorize(pd.MultiIndex.from_frame(records.frame[["path", "array", "row"]]))
            source_ids[split] = codes
            self.coverage[split] = np.zeros(len(sources), dtype=bool)
            source_pools.append(sources)
        # The combined percentage counts a source once even if both splits
        # reference it. Split bars retain their own eligible denominators.
        combined, sources = pd.factorize(source_pools[0].append(source_pools[1]))
        self.coverage_total = len(sources)
        self.coverage_source_ids = dict(zip(self.coverage,
            np.split(combined, [len(source_pools[0])])))
        limit = module.identity.get("validation_samples")
        self.validation_sampling = module.identity.get("validation_sampling", "fixed")
        if self.validation_sampling not in {"fixed", "cycle"}:
            raise ValueError("validation_sampling must be fixed or cycle")
        self._validation_order = None
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise ValueError("validation_samples must be a positive integer or None (all validation images)")
            if limit < validation.frame.identity_id.nunique():
                raise ValueError("validation_samples must cover every validation identity")
            if self.validation_sampling == "cycle" and limit < len(validation):
                self._validation_index, self._validation_source_ids = validation, source_ids["val"]
                # Cycle each identity independently: short identities repeat while
                # long ones advance, keeping every epoch's identity shares balanced.
                self._validation_order = [rows[np.asarray(balanced_rows(validation.take(rows), len(rows), config.seed))]
                    for rows in validation.frame.groupby("identity_id", observed=True, sort=True).indices.values()]
            selected = balanced_rows(validation, limit, config.seed)
            validation = validation.take(selected)
            source_ids["val"] = source_ids["val"][selected]
        self.train_data = _Pixels(train, module.identity["preprocessing"], labels, augmentations,
                                  training=True, seed=config.seed, source_ids=source_ids["train"], profile=profile)
        self.val_data = _Pixels(validation, module.identity["preprocessing"], labels, source_ids=source_ids["val"], profile=profile)
        self._cycle_validation(0)
        self.config = config
        self.batch_sampler = _DiverseBatches(train, config.batch_size or 64, config.seed, profile=profile, config=config)
        if self.batch_sampler.workload != self.batch_sampler.requested_workload:
            print(f"⚠ ID epoch workload rounded from {self.batch_sampler.requested_workload:,} "
                  f"to {self.batch_sampler.workload:,} samples for batch size {self.batch_sampler.batch_size}. "
                  "Extra samples use the same weighted sampler; explicit batch caps still apply.", flush=True)

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        if isinstance(batch, torch.Tensor):  # Lightning's model-summary example
            return super().transfer_batch_to_device(batch, device, dataloader_idx)
        # Keep coverage metadata on the CPU; do not synchronize the GPU per batch.
        return (*super().transfer_batch_to_device(batch[:2], device, dataloader_idx), batch[2])

    def mark_seen(self, split, source_ids):
        self.coverage[split][source_ids.numpy()] = True

    def state_dict(self):
        return {split: {"total": len(seen), "seen": torch.from_numpy(np.packbits(seen))}
                for split, seen in self.coverage.items()}

    def load_state_dict(self, state_dict):
        for split, seen in self.coverage.items():
            saved = state_dict[split]
            if saved["total"] != len(seen):
                raise ValueError(f"Coverage resume requires the same {split} source pool")
            seen[:] = np.unpackbits(saved["seen"].cpu().numpy(), count=len(seen)).astype(bool)

    def train_dataloader(self):
        # Lightning starts prefetch during setup_data, before on_train_epoch_start.
        # Stamp the sampler before creating the iterator (also after full resume).
        self.batch_sampler.epoch = self.trainer.current_epoch
        self.train_data.epoch = self.trainer.current_epoch
        options = dict(num_workers=self.config.workers, persistent_workers=False, worker_init_fn=_initialize_worker,
                       pin_memory=self.trainer.strategy.root_device.type == "cuda")
        if self.config.workers:
            options["prefetch_factor"] = 2
        return DataLoader(self.train_data, batch_sampler=self.batch_sampler, **options)

    def val_dataloader(self):
        self._cycle_validation(self.trainer.current_epoch)
        return DataLoader(self.val_data, batch_size=self.config.batch_size or 64, num_workers=self.config.workers,
                          worker_init_fn=_initialize_worker,
                          pin_memory=self.trainer.strategy.root_device.type == "cuda")

    def _cycle_validation(self, epoch):
        if self._validation_order is None:
            return
        positions = np.arange(epoch * len(self.val_data), (epoch + 1) * len(self.val_data))
        selected = np.empty(len(positions), dtype=int)
        groups = len(self._validation_order)
        for group, rows in enumerate(self._validation_order):
            mask = positions % groups == group
            selected[mask] = rows[(positions[mask] // groups) % len(rows)]
        self.val_data.index = self._validation_index.take(selected)
        self.val_data.source_ids = self._validation_source_ids[selected]


class _TrainingBridge(ModelCheckpoint):
    """Use Lightning's writer, then forward completed files to the shared session."""
    def __init__(self, result):
        super().__init__(dirpath=result.output_dir / "checkpoints", filename="best-{epoch:03d}",
                         monitor="val_loss", mode="min", save_top_k=1, save_last=True,
                         save_on_train_epoch_end=True)
        self.result = result

    def load_state_dict(self, state_dict):
        # Lightning otherwise drops best-score history when the output folder
        # changes. Copy the previous best into this run before restoring it.
        import shutil
        state = dict(state_dict)
        if state.get("best_model_path"):
            source = self.result.selection.metadata.get("resume_best") or state["best_model_path"]
            source = Path(source)
            if not source.is_file():
                raise ValueError("Full resume requires the previous best checkpoint; use a full-state bundle or preserve the original checkpoint folder")
            self.result.best_epoch = load_checkpoint(source).get("epoch")
            self.result.best_value = float(state["best_model_score"])
            target = Path(self.dirpath) / "previous-best.ckpt"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            state.update(dirpath=self.dirpath, best_model_path=str(target), kth_best_model_path=str(target),
                         best_k_models={str(target): state["best_model_score"]}, last_model_path="")
        super().load_state_dict(state)

    def on_train_start(self, trainer, pl_module):
        super().on_train_start(trainer, pl_module)
        print("ID setup complete; starting training batches", flush=True)
        self.result._emit("train_start", trainer=trainer)

    def on_sanity_check_start(self, trainer, pl_module):
        print("ID validation sanity check: loading the first batches", flush=True)

    def on_sanity_check_end(self, trainer, pl_module):
        print("ID validation sanity check complete", flush=True)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        if not trainer.is_global_zero:
            return
        trainer.datamodule.mark_seen("train", batch[2])
        now = time.monotonic()
        interval = trainer.log_every_n_steps
        report = (batch_idx == 0 or batch_idx + 1 == trainer.num_training_batches or
                  (interval > 0 and ((batch_idx + 1) % interval == 0 or now - self.last_progress >= 15)))
        if not report:
            return
        self.last_progress = now
        from ..wandb import _optional_logging
        with _optional_logging(self.result.wandb_run) as run:
            if run is not None:
                run.log({
                    "progress/global_step": trainer.global_step,
                    "progress/epoch": trainer.current_epoch,
                    "progress/batch": batch_idx + 1,
                    # Lightning divides callback loss by the accumulation factor.
                    "train/batch_loss": float(outputs["loss"].detach()) * trainer.accumulate_grad_batches,
                    "train/batch_size": len(batch[1]),
                    "train/batch_identities": int(batch[1].unique().numel()),
                })

    def on_train_epoch_start(self, trainer, pl_module):
        self.epoch_started = self.last_progress = time.monotonic()

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if trainer.is_global_zero and not trainer.sanity_checking:
            trainer.datamodule.mark_seen("val", batch[2])

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)
        if not trainer.is_global_zero:
            return
        from .monitoring import monitor_epoch, coverage_epoch
        metrics = {key.replace("train_", "train/").replace("val_", "val/"): float(value)
                   for key, value in trainer.callback_metrics.items()}
        metrics["optim/lr"] = trainer.optimizers[0].param_groups[0]["lr"]
        metrics["time/epoch_seconds"] = time.monotonic()-self.epoch_started
        started = time.monotonic()
        metrics.update(coverage_epoch(self.result, trainer.datamodule, trainer.current_epoch))
        metrics.update(monitor_epoch(self.result, pl_module, trainer.current_epoch))
        metrics["time/monitor_seconds"] = time.monotonic()-started
        self.result._capture(trainer, Checkpoints(Path(self.best_model_path) if self.best_model_path else None,
            Path(self.last_model_path) if self.last_model_path else None, trainer.current_epoch, "val/loss",
            float(self.best_model_score) if self.best_model_score is not None else None), metrics)
        self.result._emit("epoch_end", trainer=trainer, epoch=trainer.current_epoch, metrics=metrics)

    def on_train_end(self, trainer, pl_module):
        super().on_train_end(trainer, pl_module)
        self.result._emit("train_end", trainer=trainer, epoch=trainer.current_epoch)


def select_identity(dataset, *, backbone=None, weights=None, resume=None, config=None):
    from ..model_sources import resolve_model_source
    config = config or TrainingConfig()
    if weights is not None and resume is not None:
        raise ValueError("Use weights for initialization or resume for continuation, not both")
    options = dict(config.backend_options)
    source, meta, provenance = weights if weights is not None else resume, {}, {}
    path, resume_best = None, None
    if source is not None:
        resolved = resolve_model_source(source, progress=False, for_resume=resume is not None)
        path = resolved.path
        if resolved.options.get("kind") != "id":
            raise ValueError("ID initialization requires an identity checkpoint or a registered custom model")
        if resume is not None:
            latest = (resolved.manifest.get("model") or {}).get("latest_checkpoint")
            if latest:
                resume_best = path
                candidate = path.parent / latest
                if not candidate.is_file():
                    candidates = list(path.parent.parent.rglob(latest))
                    candidate = candidates[0] if len(candidates) == 1 else candidate
                path = candidate
        saved = load_checkpoint(path)
        meta = dict(saved["identity"])
        if resume is not None and not saved.get("optimizer_states"):
            raise ValueError("This checkpoint has no optimizer state; use weights= or publish wandb_contents='full'")
        provenance = dict(source=resolved.source)
        if backbone is not None and backbone_name(backbone) != meta["backbone"]:
            raise ValueError("Backbone override is incompatible with initialization checkpoint")
        for key in ("embedding_dim", "preprocessing"):
            if key in options and options[key] != meta.get(key):
                raise ValueError(f"{key} override is incompatible with initialization checkpoint")
        if config.resolution is not None and config.resolution != meta["preprocessing"]["resolution"]:
            raise ValueError("Resolution override is incompatible with checkpoint preprocessing")
    name = meta.get("backbone") or (backbone_name(backbone) if backbone is not None else "resnet18")
    metadata = {"identity": meta, "resume_best": resume_best, "instance": backbone if backbone is not None and not isinstance(backbone, str) else None}
    return Selection(ModelTypes.ID, "id", name, path if weights is not None else None,
                     path if resume is not None else None, metadata, provenance,
                     meta.get("preprocessing", {}).get("resolution") or config.resolution)


def train_identity(result, prepared, augmentations):
    config, selection = result.config, result.selection
    seed_everything(config.seed, workers=True)
    allowed = {"embedding_dim", "loss", "sub_centers", "freeze_backbone", "lr", "weight_decay", "pretrained", "preprocessing", "trainer",
               "embedding_samples", "embedding_method", "validation_samples", "validation_sampling", "reference_attention"}
    unknown = set(config.backend_options)-allowed
    if unknown:
        raise ValueError(f"Unsupported ID backend options: {sorted(unknown)}; Lightning options belong under trainer")
    index = prepared if prepared is not None else index_of(result.dataset)
    labels = sorted(index.frame.loc[(index.frame.split == "train") & index.frame.identity_id.notna(), "identity_id"].unique())
    saved_meta = {"validation_sampling": "fixed", **selection.metadata.get("identity", {})}
    options = dict(config.backend_options)
    print("Initializing ID encoder and dataset fingerprint", flush=True)
    identity = {**saved_meta, **{k: v for k, v in options.items() if k not in {"trainer", "pretrained"}},
                "framework": "id", "backbone": selection.name, "identities": labels,
                "augmentation_rng": "shared_stream_v2",
                "sampling": {**index.sampling, "batch_order": "diverse_v3"}, "seed": config.seed, "batch_size": config.batch_size or 64,
                "training_fingerprint": index.fingerprint,
                "training_clips": sorted(index.frame.loc[index.frame.split == "train", "clip_id"].dropna().unique().tolist())}
    module = _IdentityModule(identity, pretrained=options.get("pretrained", True) and selection.weights is None and selection.resume is None,
                             instance=selection.metadata.get("instance"), resolution=config.resolution)
    if config.resolution is not None:
        module.identity["preprocessing"]["resolution"] = config.resolution
    size = module.identity["preprocessing"]["resolution"]
    module.example_input_array = torch.zeros(1, 3, size, size)
    if augmentations is None and selection.resume:
        augmentations = saved_meta.get("augmentations")
    _, serialized = augmentation_pipeline(augmentations, seed=config.seed)
    module.identity["augmentations"] = serialized
    if selection.weights:
        saved = load_checkpoint(selection.weights)
        state = {key: value for key, value in saved["state_dict"].items() if key.startswith(("encoder.", "projection."))}
        incompatible = module.load_state_dict(state, strict=False)
        if incompatible.unexpected_keys or any(not k.startswith("head.") for k in incompatible.missing_keys):
            raise ValueError("Initialization checkpoint is incompatible with encoder/projection")
    if selection.resume:
        for key in ("backbone", "identities", "sampling", "seed", "batch_size", "training_fingerprint", "embedding_dim", "loss", "augmentations", "augmentation_rng", "validation_samples", "validation_sampling", "freeze_backbone", "lr", "weight_decay", "sub_centers"):
            if saved_meta.get(key) != module.identity.get(key):
                raise ValueError(f"Resume requires the same {key}; use weights= for a new run")
    result.metadata.update(identity=module.identity, resolution=module.identity["preprocessing"]["resolution"],
                           training={"loss": module.identity.get("loss", "subcenter_arcface"), "unlabeled_excluded": int(index.frame.identity_id.isna().sum())})
    result._announce(module.identity["preprocessing"]["resolution"])
    from ..training.preview import publish_augmentation_preview
    started = time.monotonic()
    if config.augmentation_samples:
        print(f"Preparing augmentation grid ({config.augmentation_samples} samples)", flush=True)
    publish_augmentation_preview(result, serialized)
    if config.augmentation_samples:
        print(f"Augmentation grid ready ({time.monotonic() - started:.1f}s)", flush=True)
    started = time.monotonic()
    print("Preparing ID sampling and validation subset", flush=True)
    data = _IdentityDataModule(result.dataset, module, config, serialized, prepared=prepared)
    result.metadata["training"].update(validation_samples=len(data.val_data), validation_total=data.validation_total,
        validation_sampling=data.validation_sampling,
        requested_samples_per_epoch=data.batch_sampler.requested_workload,
        effective_samples_per_epoch=data.batch_sampler.workload)
    print(f"ID epoch: {data.batch_sampler.workload:,} training images; "
          f"{len(data.val_data):,}/{data.validation_total:,} validation images ({data.validation_sampling}) "
          f"(prepared in {time.monotonic() - started:.1f}s)", flush=True)
    from .monitoring import prepare_monitor
    started = time.monotonic()
    print("Selecting fixed embedding-monitor cohort", flush=True)
    prepare_monitor(result)
    print(f"Embedding-monitor cohort ready ({time.monotonic() - started:.1f}s)", flush=True)
    trainer_options = dict(options.get("trainer", {}))
    managed = {"logger", "enable_checkpointing", "default_root_dir", "max_epochs", "use_distributed_sampler", "reload_dataloaders_every_n_epochs"}
    if managed & trainer_options.keys():
        raise ValueError(f"Lightning options managed by dataset-fixer: {sorted(managed & trainer_options.keys())}")
    device = config.device or "cpu"
    accelerator = "gpu" if device.startswith("cuda") else device
    devices = [int(device.split(":")[1])] if ":" in device else 1
    trainer_options.setdefault("accelerator", accelerator)
    trainer_options.setdefault("devices", devices)
    if trainer_options["devices"] != 1 and trainer_options["devices"] != devices:
        raise ValueError("Identity sampling currently supports one device per run")
    bridge = _TrainingBridge(result)
    native_callbacks = list(trainer_options.pop("callbacks", None) or [])
    # Let Lightning select its native Rich/tqdm display and model summary.
    trainer = Trainer(max_epochs=config.epochs or 30, default_root_dir=result.output_dir, logger=False,
                      callbacks=[bridge, *native_callbacks], use_distributed_sampler=False, reload_dataloaders_every_n_epochs=1,
                      **trainer_options)
    print("Starting Lightning fit: device setup, model summary, then validation sanity check", flush=True)
    # Lightning still constructs PyTorch's deprecated LeafSpec (upstream #21326).
    # Scope this compatibility filter to fit; keep other FutureWarnings visible.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning,
            message=r"`isinstance\(treespec, LeafSpec\)` is deprecated,.*",
            module=r"lightning\.pytorch\.utilities\._pytree$")
        # Epoch reloads above deliberately recreate workers before prefetch.
        warnings.filterwarnings("ignore", category=UserWarning,
            message=r"Consider setting `persistent_workers=True` in '(train|val)_dataloader' to speed up the dataloader worker initialization\.",
            module=r"lightning\.pytorch\.trainer\.connectors\.data_connector$")
        trainer.fit(module, datamodule=data, ckpt_path=str(selection.resume) if selection.resume else None)
