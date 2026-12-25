# dataset-fixer
# Copyright (c) 2026 Tristan Walter
# SPDX-License-Identifier: AGPL-3.0-only
# See ADDITIONAL-TERMS.txt for the terms under section 7.

"""Training lifecycle and confirmed publication, independent of native trainers."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
import traceback
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from ..dataset import Dataset
    from ..id.evaluation import Protocol
    from ..model import Model

from .._display import Printable
from ..bundle import Config, Outcome, create
from ..geometry import Geometry
from ..model_sources import is_wandb_reference, normalize_wandb_run
from ..sources import (
    _atomic_json, cache_root, filesystem_path, in_colab,
    sha256_progress, validate_drive_destination, verified_copy,
)
from ..utils import to_jsonable
from ..wandb import _optional_logging, _run_available
from .config import (CheckpointConfig, CheckpointProvider, Checkpoints, ModelTypes,
                     TrainingCallback, TrainingConfig, TrainingEvent, WandbConfig)
from .selection import dataset_schema


def _tag_training_device(run, trainer):
    # Lightning resolves automatic selection on its strategy. YOLO and nnU-Net
    # expose the selected torch.device directly on the trainer.
    with _optional_logging(run) as active:
        if active is None:
            return
        device = getattr(getattr(trainer, "strategy", None), "root_device", None)
        if device is None:
            device = getattr(trainer, "device", None)
        backend = str(device).lower().split(":", 1)[0]
        tag = {"mps": "metal", "metal": "metal", "cuda": "cuda", "cpu": "cpu"}.get(backend)
        if tag:
            existing = tuple(getattr(active, "tags", ()) or ())
            tags = tuple(t for t in existing if t not in {"metal", "cuda", "cpu"}) + (tag,)
            if tags != existing:
                active.tags = tags


def _rfdetr_wandb_aliases(metrics, task):
    # RF-DETR uses mask matching for segment precision/recall, but its
    # unprefixed mAP always measures boxes, even on segment and pose runs.
    matching = "M" if task == "segment" else "B"
    names = {
        "val/mAP_50": "metrics/mAP50(B)",
        "val/mAP_50_95": "metrics/mAP50-95(B)",
        "val/segm_mAP_50": "metrics/mAP50(M)",
        "val/segm_mAP_50_95": "metrics/mAP50-95(M)",
        "val/keypoint_map_50": "metrics/mAP50(P)",
        "val/keypoint_map_50_95": "metrics/mAP50-95(P)",
        "val/precision": f"metrics/precision({matching})",
        "val/recall": f"metrics/recall({matching})",
    }
    return {alias: metrics[key] for key, alias in names.items() if key in metrics}


@dataclass
class TrainingResult(Printable):
    """Training outputs; normally created by train(), not constructed directly.

    Parameters:
        dataset: Evaluation dataset with the original held-out split.
        selection: Resolved native model and parent provenance.
        config: Effective shared training settings.
        output_dir: Local run directory.
        session: Owning lifecycle manager.
        checkpoint_config: Publication and backup policy.
        checkpoint_provider: Optional custom completed-file selector.
        callbacks: Shared event handlers.
        wandb_run: Explicit run receiving artifacts and metrics.
        owns_run: Whether this result created the W&B run.

    Attributes:
        best_weights: Stable snapshot of the selected model weights.
        resumable_checkpoint: Stable full-state checkpoint.
        bundle: Most recently created model bundle.
        wandb_bundle: W&B publication bundle; optimizer-free best weights by default.
        metrics: Training and evaluation metrics.
        metadata: Native model/training configuration.
        auxiliary_files: Completed report files included in publication.
        checkpoints: Most recently captured checkpoint event.
        error: Original traceback, if training or evaluation failed.
        uploaded_digest: Last confirmed W&B bundle checksum.
        copied_digest: Last verified filesystem backup checksum.
        retained_digest: Last confirmed bundle whose W&B retention was applied.
        finished: Whether checkpoint publication and run finalization completed.
        best_epoch: Epoch at which the selected metric improved.
        best_value: Selected native metric value.
        prepared: Reusable prepared dataset.
        best_f1: Independently selected RF-DETR validation F1 weights and score.
        _winner_uploads: Epoch and score of each confirmed standalone upload.
        _winner_cleanup: Confirmed standalone digests awaiting cleanup.
        _model: Lazily loaded prediction model.
        _uploaded_best: Native best selection last confirmed in W&B.
        _persisted_digest: Bundle checksum recorded after successful final publication
            to W&B or a backup directory, used to verify that disconnecting is safe.
    """
    dataset: Any
    selection: Any
    config: Any
    output_dir: Path
    session: Any = field(repr=False)
    checkpoint_config: CheckpointConfig = field(default_factory=CheckpointConfig)
    checkpoint_provider: Any = field(default=None, repr=False)
    callbacks: tuple = field(default_factory=tuple, repr=False)
    wandb_run: Any = field(default=None, repr=False)
    owns_run: bool = False
    best_weights: Path | None = None
    resumable_checkpoint: Path | None = None
    bundle: Any = None
    wandb_bundle: Any = None
    metrics: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    auxiliary_files: dict = field(default_factory=dict)
    checkpoints: Checkpoints = field(default_factory=Checkpoints)
    error: str | None = None
    uploaded_digest: str | None = None
    copied_digest: str | None = None
    retained_digest: str | None = None
    finished: bool = False
    best_epoch: int | None = None
    best_value: float | None = None
    prepared: Any = field(default=None, repr=False)
    best_f1: Outcome | None = None
    _winner_uploads: dict = field(default_factory=dict, repr=False)
    _winner_cleanup: dict = field(default_factory=dict, repr=False)
    _model: Any = field(default=None, repr=False)
    _uploaded_best: Any = field(default=None, repr=False)
    _persisted_digest: str | None = field(default=None, repr=False)

    def _display_items(self):
        # Keep artifact paths visible without dumping trainer settings or a traceback.
        for key in ("selection", "output_dir", "best_weights", "resumable_checkpoint",
                    "best_epoch", "best_value", "bundle", "finished"):
            yield key, getattr(self, key)
        if self.error:
            yield "error", "See result.error for the traceback"

    @property
    def _best_selection(self):
        if self.best_weights is None:
            return None
        # Native finalizers may rename or strip the same best checkpoint.
        # Its selection metric/epoch identifies improvements without treating
        # serialization-only changes as a new best. Custom providers without
        # scores fall back to their immutable snapshot identity.
        return ((self.checkpoints.metric, self.best_epoch, self.best_value)
                if self.best_value is not None else (self.best_weights,))

    @property
    def _best_upload_pending(self):
        return (_run_available(self.wandb_run)
                and (self.checkpoint_config.wandb_upload == "best" or self.checkpoints.metric == "val/mAP_50_95")
                and self._best_selection is not None and self._best_selection != self._uploaded_best)

    def _publish_winner(self, role, best):
        """Publish a weights-only winner independently of recovery state."""
        from ..wandb import _log_model_artifact, _prune_checkpoint_artifacts, _set_summary
        from .backends import weights_checkpoint
        run, options = self.wandb_run, self.checkpoint_config
        if not best or not best.checkpoint or not _run_available(run):
            return True
        key = (best.selected_epoch, best.selection_value)
        prefix = f"best_{role}"
        pointer = f"{prefix}_artifact"
        if self._winner_uploads.get(role) != key:
            try:
                previous = run.summary.get(f"{prefix}_value")
                if run.summary.get(pointer) and previous is not None and best.selection_value <= previous:
                    return True
                config, _ = self._bundle_inputs()
                model = dict(config.model, checkpoint=best.checkpoint.name, latest_checkpoint=None, selection_role="best")
                if role == "map":
                    for field_name in ("best_f1_checkpoint", "best_f1_epoch", "best_f1_value"):
                        model.pop(field_name, None)
                with tempfile.TemporaryDirectory(dir=self.output_dir) as folder:
                    path = weights_checkpoint(best.checkpoint, self.selection.family, Path(folder) / best.checkpoint.name)
                    outcome = replace(best, checkpoint=path)
                    bundle = create(replace(config, model=model, files={}), outcome, destination=Path(folder), progress=False)
                    print(f"Uploading {prefix} {best.selection_value:.4f} (epoch {best.selected_epoch}) to W&B", flush=True)
                    item = _log_model_artifact(run, bundle, outcome, options.upload_timeout, suffix=f"-{role}")
                    values = {pointer: item.qualified_name, f"{prefix}_epoch": best.selected_epoch,
                              f"{prefix}_value": best.selection_value}
                    if role == "map":
                        values["best_model_artifact"] = item.qualified_name
                    _set_summary(run, values)
                    self._winner_uploads[role] = key
                    if options.keep_wandb_versions is not None:
                        self._winner_cleanup[role] = bundle.sha256
            except Exception as exc:
                warnings.warn(f"{prefix} upload failed. Retained {best.checkpoint} for retry: {exc}", RuntimeWarning)
                return False
        if role in self._winner_cleanup:
            try:
                _prune_checkpoint_artifacts(run, sha256=self._winner_cleanup[role], keep_versions=options.keep_wandb_versions,
                                            timeout=options.upload_timeout, suffix=f"-{role}", summary_key=pointer)
                del self._winner_cleanup[role]
            except Exception as exc:
                warnings.warn(f"{prefix} checkpoint cleanup will retry: {exc}", RuntimeWarning)
        return True

    def _announce(self, resolution):
        source = self.selection.resume or self.selection.weights or "native pretrained/default"
        print(f"Training {self.selection.name}: task={self.selection.task}, resolution={resolution}, initialization={source}", flush=True)

    @property
    def retention_pending(self) -> bool:
        """Whether confirmed W&B checkpoints still need old-version cleanup."""
        return bool(self.checkpoint_config.keep_wandb_versions is not None
                    and _run_available(self.wandb_run) and self.wandb_bundle is not None
                    and (self.best_weights is not None or self.resumable_checkpoint is not None)
                    and self.uploaded_digest == self.wandb_bundle.sha256
                    and self.retained_digest != self.wandb_bundle.sha256)

    @property
    def model(self):
        if self.best_weights is None:
            raise RuntimeError("No best checkpoint was produced")
        if self._model is None:
            from ..model import Model
            options = dict(kind=self.selection.family.value, task=self.selection.task,
                           model_type=self.selection.name.removesuffix(".pt"), resolution=self.metadata.get("resolution", self.config.resolution),
                           device=self.config.device, name=self.output_dir.name, workers=max(1, self.config.workers))
            path = self.best_weights
            if self.selection.family == ModelTypes.NNUNET:
                path = self.best_weights.parent.parent
                options.update(folds=(self.best_weights.parent.name.removeprefix("fold_"),), checkpoint=self.best_weights.name)
            self._model = Model(path, **options)
            gallery = getattr(self, "_identity_gallery", None)
            if gallery is not None:
                from ..id.model import fingerprint
                if gallery.model_fingerprint == fingerprint(self._model):
                    self._model._runtime["gallery"] = gallery
        return self._model

    def _emit(self, name, *, trainer=None, epoch=None, metrics=None, checkpoints=None, error=None):
        if name == "train_start":
            _tag_training_device(self.wandb_run, trainer)
        event = TrainingEvent(name, trainer, epoch, metrics or {}, checkpoints, error)
        for callback in self.callbacks:
            callback(event)

    def _retire_snapshots(self):
        retained = {path.relative_to(self.output_dir / "snapshots").parts[0]
                    for path in (self.best_weights, self.resumable_checkpoint) if path}
        for directory in ("snapshots", "upload-weights"):
            for folder in (self.output_dir / directory).glob("*"):
                if folder.name not in retained:
                    shutil.rmtree(folder)

    def _snapshot(self, path):
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint provider returned an incomplete write: {path}")
        digest = sha256_progress(path, progress=False)
        relative = Path(f"fold_{self.metadata.get('fold', 0)}") / path.name if self.selection.family == ModelTypes.NNUNET else Path(path.name)
        snapshot = self.output_dir / "snapshots" / digest / relative
        if not snapshot.exists():
            verified_copy(path, snapshot)
        if self.selection.family == ModelTypes.NNUNET:
            for key in ("plans.json", "dataset.json"):
                verified_copy(Path(self.metadata["model_folder"]) / key, snapshot.parent.parent / key)
        return snapshot

    def _capture(self, trainer, checkpoints, metrics=None, *, final=False):
        """Called strictly after native writers. Immutable snapshots survive stripping."""
        if self.checkpoint_provider is not None:
            checkpoints = self.checkpoint_provider.checkpoints(trainer, checkpoints)
        paths = {role: filesystem_path(path) for role, path in (("best", checkpoints.best), ("latest", checkpoints.latest)) if path is not None}
        frozen = {}
        for role, path in paths.items():
            frozen[role] = self._snapshot(path)
        previous_selection = self._best_selection
        previous_best = self.best_weights
        self.best_weights = frozen.get("best", self.best_weights)
        if self.best_weights and (self.best_epoch is None or self.best_value != checkpoints.value
                                  or (checkpoints.value is None and previous_best != self.best_weights)):
            self.best_epoch, self.best_value = checkpoints.epoch, checkpoints.value
        self.resumable_checkpoint = frozen.get("latest", self.resumable_checkpoint)
        self.checkpoints = replace(checkpoints, best=self.best_weights, latest=self.resumable_checkpoint)
        self._model = None
        current = to_jsonable(metrics or {})
        self.metrics.update(current)
        with _optional_logging(self.wandb_run) as run:
            if run is not None and current:
                aliases = {}
                if self.selection.family == ModelTypes.RFDETR:
                    aliases = _rfdetr_wandb_aliases(current, self.selection.task)
                    # Colab displays Lightning bars as widgets outside W&B console capture.
                    if not final and checkpoints.epoch is not None:
                        total = getattr(trainer, "max_epochs", None) or self.config.epochs
                        epoch = str(checkpoints.epoch + 1) + (f"/{total}" if total else "")
                        values = {**aliases, **{k: v for k, v in current.items() if k in ("train/loss", "val/loss")}}
                        scores = "  ".join(f"{key.removeprefix('metrics/')}={value:.4g}"
                                           for key, value in values.items() if isinstance(value, (float, int)))
                        print(f"RF-DETR epoch {epoch} complete  {scores}".rstrip(), flush=True)
                run.log({"epoch": checkpoints.epoch, **aliases, **current})
        self.auxiliary_files.update(checkpoints.files)
        self._emit("checkpoint_saved", trainer=trainer, epoch=checkpoints.epoch, checkpoints=self.checkpoints, metrics=self.metrics)
        options = self.checkpoint_config
        scheduled = checkpoints.epoch is not None and (checkpoints.epoch + 1) % options.every_n_epochs == 0
        if checkpoints.metric == "val/mAP_50_95":
            improved = self._best_selection != previous_selection or (
                self.best_f1 is not None and self.best_f1.selected_epoch == checkpoints.epoch
            )
            scheduled = improved or (scheduled and options.wandb_upload == "interval")
        if final or self._best_upload_pending or scheduled:
            self._publish()
        else:
            self._publish_winner("f1", self.best_f1)
            if checkpoints.metric == "val/mAP_50_95":
                self._retire_snapshots()

    def evaluate(self, *, samples=32, plots=6, split="val", rejection=None):
        """Bounded evaluation through the existing comparison and rendering APIs.

        Parameters:
            samples: Maximum detection evaluation images; ID uses its complete fixed cohort.
            plots: Maximum prediction examples; zero disables the example grid.
            split: Held-out dataset split, defaulting to validation.
            rejection: Optional identity-gallery rejection calibration.
        """
        if self.selection.family == ModelTypes.ID:
            from ..id.evaluation import evaluate
            from ..id.monitoring import evaluation_progress
            protocol = self._identity_protocol
            with evaluation_progress(self, split) as on_progress:
                report = evaluate(self.model, protocol.queries[split], gallery=self._enrollment(on_progress=on_progress),
                                  rejection=rejection, split=split, novel_identities=protocol.novel_identities[split],
                                  unknown_identities=protocol.unknown_identities[split],
                                  destination=self.output_dir / "evaluation" / split, limitations=protocol.limitations,
                                  plots=plots, _on_progress=on_progress)
            self.metrics[f"evaluation/{split}"] = to_jsonable(report.ranking.to_dict(orient="records"))
            for path in report.location.rglob("*"):
                if path.is_file():
                    self.auxiliary_files[f"evaluation/{split}/{path.relative_to(report.location).as_posix()}"] = path
            with _optional_logging(self.wandb_run) as run:
                if run is not None:
                    run.summary.update({f"evaluation/{split}": self.metrics[f"evaluation/{split}"]})
            self.finished = False
            return report
        if rejection is not None:
            raise ValueError("rejection is only supported for identity models")
        try:
            cohort = self.dataset.sample(samples, split=split, seed=self.config.seed)
            result = self.model.compare(cohort, split=split, destination=self.output_dir / "evaluation", save_prediction_plots=False)
            self.metrics["evaluation"] = to_jsonable(result.ranking.to_dict(orient="records"))
            if plots:
                figure = self.output_dir / "predictions.png"
                self.model.visualize(cohort, split=split, samples=plots, destination=figure)
                self.auxiliary_files["evaluation/predictions.png"] = figure
            report = self.output_dir / "evaluation.json"
            _atomic_json(report, self.metrics["evaluation"])
            self.auxiliary_files["evaluation/metrics.json"] = report
            return result
        except BaseException as exc:
            self._record_error(exc)
            raise

    def _enrollment(self, *, on_progress=None):
        from ..id.model import fingerprint, runtime
        from ..id.gallery import Gallery
        from ..id.evaluation import RejectionCalibration
        from .preview import _preview_seed
        # Enrollment may run inside a checkpoint callback. Loading the selected
        # model must not consume the live trainer's random stream or keep a
        # second encoder on its accelerator.
        with _preview_seed(self.config.seed):
            model = self.model
            gallery = getattr(self, "_identity_gallery", None)
            if gallery is None or gallery.model_fingerprint != fingerprint(model):
                callback = (lambda stage, completed, total: on_progress("enrollment", completed, total)) if on_progress else None
                previous_device = next(runtime(model).parameters()).device
                try:
                    gallery = model.enroll(self._identity_protocol, _on_progress=callback)
                finally:
                    runtime(model).to(previous_device)
                folder = self.output_dir / "enrollment" / gallery.fingerprint
                path = folder / "gallery.npz"
                if not path.is_file():
                    from ..writer import staged_directory
                    with staged_directory(folder) as staging:
                        gallery.save(staging / "gallery.npz", copy_images=True)
                        gallery.summary.to_csv(staging / "enrollment.csv", index=False)
                gallery = Gallery.load(path)
                self.auxiliary_files.update({"identity/gallery.npz": path,
                    "identity/gallery.references": folder / "gallery.references",
                    "identity/enrollment.csv": folder / "enrollment.csv"})
                self._identity_gallery = gallery
            model._runtime["gallery"] = gallery
        calibration = self.auxiliary_files.get("identity/rejection.json")
        if calibration is not None:
            saved = RejectionCalibration.load(calibration)
            if (saved.model_fingerprint, saved.gallery_fingerprint) != (gallery.model_fingerprint, gallery.fingerprint):
                # Keep the original file locally, but never ship a stale threshold.
                self.auxiliary_files.pop("identity/rejection.json")
        return gallery

    def calibrate(self, *, target_fpir=0.01):
        """Calibrate rejection using only reserved unknown validation queries.

        Parameters:
            target_fpir: Maximum requested false-positive identification rate.
        """
        if self.selection.family != ModelTypes.ID:
            raise ValueError("calibrate() currently requires an identity model")
        from ..id.evaluation import calibrate
        protocol = self._identity_protocol
        calibration = calibrate(self.model, protocol.queries["val"], gallery=self._enrollment(),
                                unknown_identities=protocol.unknown_identities["val"], target_fpir=target_fpir)
        self.auxiliary_files["identity/rejection.json"] = calibration.save(self.output_dir / "rejection.json")
        self.finished = False
        return calibration

    def _record_error(self, error):
        if self.error is not None:
            return  # Preserve and report the original failure once, including during __exit__.
        self.error = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        # Colab may stop the kernel in finish() before Python can display the
        # re-raised exception. Emit it while the notebook and W&B capture are live.
        print(f"Training session failed; available checkpoints will still be published.\n{self.error}",
              file=sys.stderr, flush=True)
        report = self.output_dir / "failure.txt"
        report.write_text(self.error)
        self.auxiliary_files["failure.txt"] = report
        with _optional_logging(self.wandb_run) as run:
            if run is not None:
                run.summary.update({"session_failed": True, "failure_type": type(error).__name__,
                    "failure_message": str(error)[:1000] or type(error).__name__, "failure_report": "failure.txt"})

    def _report_config(self, model_meta, files):
        return Config(name=self.output_dir.name, framework=self.selection.family.value, task=self.selection.task,
            geometry=Geometry.create(input_size=self.metadata.get("resolution", self.config.resolution)),
            dataset=self.prepared or {"dataset_source": self.dataset._source_name, "classes": dataset_schema(self.dataset)["classes"]},
            model=model_meta, training={**self.metadata.get("training", {}), **{k: v for k, v in {"epochs": self.config.epochs, "batch_size": self.config.batch_size, "seed": self.config.seed}.items() if v is not None}},
            run={"id": getattr(self.wandb_run, "id", None)}, files=files)

    def _bundle_inputs(self, *, resumable=True, recovery_only=False):
        has_checkpoint = self.best_weights is not None or self.resumable_checkpoint is not None
        files = {**self.auxiliary_files, "training.json": self.output_dir / "training.json"}
        selected = None if recovery_only else self.best_weights
        latest = self.resumable_checkpoint if resumable else None
        if selected and (not resumable or (self.checkpoints.metric == "val/mAP_50_95" and selected != latest)):
            from .backends import weights_checkpoint
            digest = sha256_progress(selected, progress=False)
            selected = weights_checkpoint(selected, self.selection.family,
                                          self.output_dir / "upload-weights" / digest / selected.name)
        if self.selection.family == ModelTypes.NNUNET and has_checkpoint:
            # Preserve the official folder layout without duplicating checkpoint bytes.
            chosen = self.best_weights or self.resumable_checkpoint
            fold = chosen.parent.name
            for name in ("plans.json", "dataset.json"):
                files[f"model/{name}"] = chosen.parent.parent / name
            if selected:
                files[f"model/{fold}/{selected.name}"] = selected
            if latest:
                files[f"model/{fold}/{latest.name}"] = latest
            outcome_path = None
        else:
            outcome_path = selected
            if latest and latest != selected:
                files[f"weights/{latest.name}"] = latest
        model_meta = {**self.metadata, "model_name": self.selection.name.removesuffix(".pt"), "dataset_schema": dataset_schema(self.dataset),
                      "checkpoint": (selected or latest).name if has_checkpoint else None, "latest_checkpoint": latest.name if latest else None,
                      "selection_role": "best" if selected else "latest" if latest else "none", "parent": self.selection.provenance}
        if self.best_f1 and resumable and not recovery_only:
            target = self.best_f1.checkpoint
            files[f"weights/{target.name}"] = target
            model_meta.update(best_f1_checkpoint=target.name, best_f1_epoch=self.best_f1.selected_epoch,
                              best_f1_value=self.best_f1.selection_value)
        bundle_config = self._report_config(model_meta, files)
        outcome = Outcome(checkpoint=outcome_path, metrics=self.metrics, selected_epoch=self.best_epoch,
                          selection_metric=self.checkpoints.metric, selection_value=self.checkpoints.value)
        return bundle_config, outcome

    def _publish(self, *, final=False):
        has_checkpoint = self.best_weights is not None or self.resumable_checkpoint is not None
        if not has_checkpoint and self.error is None:
            return False
        winners_safe = self._publish_winner("f1", self.best_f1)
        separate_map = (self.checkpoints.metric == "val/mAP_50_95"
                        and self.resumable_checkpoint is not None and self.checkpoint_config.wandb_contents == "full")
        if separate_map:
            winner = Outcome(checkpoint=self.best_weights, selected_epoch=self.best_epoch,
                             selection_metric=self.checkpoints.metric, selection_value=self.best_value)
            winners_safe = self._publish_winner("map", winner) and winners_safe
        report = self.output_dir / "training.json"
        _atomic_json(report, {"model": self.selection.name, "task": self.selection.task, "metrics": self.metrics,
                              "epoch": self.checkpoints.epoch, "failed": self.error is not None})
        try:
            if self.selection.family == ModelTypes.ID and self.best_weights is not None:
                self._enrollment()
            self.bundle_config, outcome = self._bundle_inputs()
            self.bundle = create(self.bundle_config, outcome, destination=self.output_dir / "bundles", progress=False)
        except Exception as exc:
            warnings.warn(f"Could not bundle checkpoints; local snapshots remain at {self.output_dir}: {exc}")
            return False
        digest = self.bundle.sha256
        if self.checkpoint_config.backup_dir and self.copied_digest != digest:
            try:
                destination = filesystem_path(self.checkpoint_config.backup_dir) / self.output_dir.name / "model.zip"
                verified_copy(self.bundle.path, destination)
                _atomic_json(destination.parent / "latest.json", {"bundle": destination.name, "sha256": digest})
                self.copied_digest = digest
            except Exception as exc:
                warnings.warn(f"Checkpoint backup failed: {exc}")
        # Only session.finish() publishes RF-DETR detection recovery state.
        # Native fit completion may still be followed by evaluation or an error.
        defer_recovery = not final and self.checkpoints.metric == "val/mAP_50_95" and (
            separate_map or self.best_weights is None
        )
        if defer_recovery and _run_available(self.wandb_run):
            from ..wandb import configure
            configure(self.wandb_run, self.bundle_config)
            if winners_safe:
                self._uploaded_best = self._best_selection
        elif _run_available(self.wandb_run) and (final or self.checkpoint_config.wandb_upload == "interval" or self._best_upload_pending):
            from ..wandb import configure, upload
            previous_upload = self.wandb_bundle
            self.wandb_bundle = None
            try:
                upload_config, upload_outcome = self.bundle_config, outcome
                self.wandb_bundle = self.bundle
                # Until a best checkpoint exists, publish full recovery state.
                if separate_map:
                    # Keep the large optimizer state in the recovery artifact alone.
                    upload_config, upload_outcome = self._bundle_inputs(recovery_only=True)
                    self.wandb_bundle = create(upload_config, upload_outcome, destination=self.output_dir / "bundles", progress=False)
                elif self.checkpoint_config.wandb_contents == "best" and self.best_weights:
                    self.wandb_bundle = None
                    upload_config, upload_outcome = self._bundle_inputs(resumable=False)
                    self.wandb_bundle = create(upload_config, upload_outcome, destination=self.output_dir / "bundles", progress=False)
                if self.uploaded_digest == self.wandb_bundle.sha256:
                    self.wandb_bundle = (previous_upload if previous_upload and previous_upload.sha256 == self.uploaded_digest
                                         else replace(self.wandb_bundle, uploaded=True))
                else:
                    configure(self.wandb_run, upload_config)
                    published = upload(self.wandb_run, self.wandb_bundle, upload_outcome if self.best_weights else None,
                                       artifact=True, timeout=self.checkpoint_config.upload_timeout)
                    if published.uploaded:
                        self.uploaded_digest = published.sha256
                        self.wandb_bundle = published
                        if published.path == self.bundle.path:
                            self.bundle = published
                        if self.best_weights and self.selection.family == ModelTypes.NNUNET:
                            self.wandb_run.summary["best_model_artifact"] = self.wandb_run.summary["checkpoint_artifact"]
                if winners_safe and self.uploaded_digest == self.wandb_bundle.sha256:
                    self._uploaded_best = self._best_selection
            except Exception as exc:
                warnings.warn(f"Checkpoint upload failed: {exc}")
        safe = (has_checkpoint and (defer_recovery or not _run_available(self.wandb_run) or (
                    self.wandb_bundle is not None and self.uploaded_digest == self.wandb_bundle.sha256))
                and (not self.checkpoint_config.backup_dir or self.copied_digest == digest))
        if safe:
            if self.retention_pending:
                from ..wandb import _prune_checkpoint_artifacts
                try:
                    _prune_checkpoint_artifacts(self.wandb_run, sha256=self.uploaded_digest,
                                                keep_versions=self.checkpoint_config.keep_wandb_versions,
                                                timeout=self.checkpoint_config.upload_timeout)
                    self.retained_digest = self.uploaded_digest
                except Exception as exc:
                    warnings.warn(f"W&B checkpoint cleanup failed: {exc}. New checkpoints are safe; "
                                  "cleanup will retry on publication or session.finish().", RuntimeWarning)
            # Keep immutable files during publication, then retire superseded
            # local copies. Long Colab runs must not accumulate two models/epoch.
            self._retire_snapshots()
            bundles = {self.bundle.path}
            if self.wandb_bundle is not None:
                bundles.add(self.wandb_bundle.path)
            for bundle_path in (self.output_dir / "bundles").glob("*.zip"):
                if bundle_path not in bundles:
                    bundle_path.unlink()
            gallery_path = self.auxiliary_files.get("identity/gallery.npz")
            if gallery_path is not None:
                for folder in (self.output_dir / "enrollment").iterdir():
                    if folder != gallery_path.parent:
                        shutil.rmtree(folder)
        return safe and winners_safe


class TrainingSession(Printable):
    """Own publication and finalization around short train/evaluate commands.

    Per-call train() overrides take precedence over session defaults. A session
    keeps unsuccessful publications retryable with finish(), including after
    leaving its context. Disconnect requires a configured persistent destination.

    Parameters:
        resume: Full checkpoint, bundle, Model or W&B run reference for one
            training call. A run reference selects its latest full checkpoint
            and continues the same W&B history unless tracking is overridden.
        checkpointing: Default CheckpointConfig or custom CheckpointProvider.
        wandb: Default WandbConfig. None continues the source run for W&B
            resumes only. False disables managed logging.
        callbacks: Shared event handlers supplemented by per-train callbacks.
        disconnect: False, or 'after_safe' to disconnect Colab after publication.
        disconnect_delay: Seconds to leave Colab connected after safety checks.
    """
    def __init__(self, *, resume: str | Path | Model | None = None, checkpointing=None, wandb=None, callbacks=(), disconnect=False, disconnect_delay=30):
        if disconnect not in {False, "after_safe"}:
            raise ValueError("disconnect must be False or 'after_safe'")
        if disconnect_delay < 0:
            raise ValueError("disconnect_delay cannot be negative")
        self.resume = resume
        self.checkpointing = checkpointing
        self.wandb = wandb
        self.callbacks = tuple(callbacks)
        self.disconnect = disconnect
        self.disconnect_delay = disconnect_delay
        self.results = []
        self.active = False
        self.disconnected = False

    def __enter__(self):
        self.active = True
        return self

    def __exit__(self, exc_type, error, tb):
        if error is not None:
            for result in self.results:
                result._record_error(error)
        try:
            self.finish()
        except Exception as failure:
            if error is None:
                raise
            warnings.warn(f"Final publication is incomplete; runtime kept connected: {failure}")
        finally:
            self.active = False
        return False

    def train(self, dataset: Dataset | Protocol | str | Path, *, type: ModelTypes | str | None = None, version: int | None = None,
              s: str | None = None, model_type: str | None = None, weights: str | Path | Model | None = None,
              backbone: Any = None, config: TrainingConfig | None = None, augmentations: Any = None,
              checkpointing: CheckpointConfig | CheckpointProvider | None = None, wandb: WandbConfig | bool | None = None,
              callbacks: Sequence[TrainingCallback] = ()) -> TrainingResult:
        """Train in this active session. A recovery session accepts one training call.

        Set resume on TrainingSession to continue the optimizer and scheduler.
        Omit weights when resuming. Use a fresh session for independent runs.

        Parameters:
            dataset: Validated Dataset, identity Protocol or a source accepted by Dataset.open().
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
            checkpointing: Checkpoint settings/provider overriding session defaults.
            wandb: Override session defaults. With no override, a W&B resume
                continues the source run and publishes full checkpoints. False disables logging.
            callbacks: Additional handlers receiving shared TrainingEvent objects.

        Returns:
            Selected best weights, resumable state, model, and evaluation methods.
        """
        from . import _train
        if not self.active:
            raise ValueError("Use TrainingSession in a with-block")
        if self.resume is not None:
            if self.results:
                raise ValueError("A recovery session can resume only once. Open a new TrainingSession.")
            if weights is not None:
                raise ValueError("Choose either TrainingSession(resume=...) or train(weights=...).")
        from ..dataset import Dataset
        from .selection import select
        protocol = None
        resume = self.resume
        if type is None and not isinstance(dataset, (Dataset, str, Path)):
            from ..id.evaluation import Protocol
            if isinstance(dataset, Protocol):
                type = ModelTypes.ID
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
        return _train(dataset, selection, config, augmentations, checkpointing, wandb, callbacks, self)

    def _register(self, dataset, selection, config, *, checkpointing=None, wandb=None, callbacks=()):
        import uuid
        chosen = checkpointing if checkpointing is not None else self.checkpointing
        provider = None
        if chosen is False:
            raise ValueError("Training requires checkpoints; supply a CheckpointProvider to customize them")
        if chosen is None:
            settings = CheckpointConfig(wandb_upload="best") if selection.family == ModelTypes.ID else CheckpointConfig()
        elif isinstance(chosen, CheckpointConfig):
            settings = chosen
        else:
            provider, settings = chosen, chosen.config
        selected_wandb = wandb if wandb is not None else self.wandb
        source = selection.provenance.get("source")
        auto_resume = (selected_wandb is None and selection.resume is not None
                       and isinstance(source, str) and is_wandb_reference(source))
        if auto_resume:
            entity, project, run_id = normalize_wandb_run(source).split("/")
            selected_wandb = WandbConfig(entity=entity, project=project,
                                         init={"id": run_id, "resume": "must"})
            # A best-only replacement could prune the only recovery checkpoint.
            settings = replace(settings, wandb_contents="full")
        folder = filesystem_path(settings.backup_dir) if settings.backup_dir else None
        output = filesystem_path(config.output_dir) if config.output_dir else cache_root() / "training" / f"{selection.family.name.lower()}-{uuid.uuid4().hex[:10]}"
        output = output.resolve()
        validate_drive_destination(output)
        if folder is not None:
            validate_drive_destination(folder)
        output.mkdir(parents=True, exist_ok=False)
        run, owns = None, False
        if selected_wandb not in (None, False):
            if not isinstance(selected_wandb, WandbConfig):
                raise TypeError("wandb must be WandbConfig or False")
            run = selected_wandb.run
            if run is None:
                try:
                    import wandb as sdk
                    if _run_available(sdk.run):
                        if not auto_resume or (sdk.run.entity, sdk.run.project, sdk.run.id) != (entity, project, run_id):
                            raise ValueError("An active W&B run exists; pass WandbConfig(run=wandb.run) to adopt it explicitly")
                        run = sdk.run
                    else:
                        options = dict(selected_wandb.init)
                        options.update(project=selected_wandb.project, entity=selected_wandb.entity, dir=str(output))
                        if not auto_resume:
                            options["name"] = selected_wandb.name or output.name
                        print("Initializing W&B run", flush=True)
                        run, owns = sdk.init(**options), True
                        if auto_resume and (not run.resumed or (run.entity, run.project, run.id) != (entity, project, run_id)):
                            run.finish(exit_code=1)
                            raise RuntimeError("The W&B SDK did not resume the requested run")
                    print("W&B run ready", flush=True)
                except Exception as error:
                    if auto_resume:
                        raise RuntimeError(f"Could not resume {source}. Set wandb=False for local training "
                                           "or pass a WandbConfig to override the destination.") from error
                    warnings.warn(f"W&B initialization unavailable; training continues locally: {error}")
        result = TrainingResult(dataset, selection, config, output, self, settings, provider,
                                (*self.callbacks, *callbacks), run, owns)
        self.results.append(result)
        if folder is not None:
            print(f"Checking checkpoint backup directory: {folder}", flush=True)
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=folder) as probe:
                probe.write(b"dataset-fixer backup probe")
                probe.flush()
                os.fsync(probe.fileno())
            print("Checkpoint backup directory is writable", flush=True)
        if self.disconnect and not _run_available(run) and not settings.backup_dir:
            warnings.warn("Automatic disconnect disabled: no active W&B run or persistent backup destination.")
            self.disconnect = False
        return result

    def finish(self):
        """Retry pending publications; only disconnect once every run is safe."""
        all_safe = bool(self.results)
        all_persisted = bool(self.results)
        failures = []
        for result in self.results:
            if result.finished and not result.retention_pending and not result._winner_cleanup:
                all_persisted &= bool(result.bundle and result._persisted_digest == result.bundle.sha256)
                continue
            safe = False
            for attempt in range(result.checkpoint_config.final_attempts):
                try:
                    safe = result._publish(final=True)
                except Exception as failure:
                    warnings.warn(f"Publication failed for {result.output_dir}: {failure}")
                if (safe and not result.retention_pending and not result._winner_cleanup) or (result.best_weights is None and result.resumable_checkpoint is None):
                    break
            all_safe = all_safe and safe
            persisted = bool(safe and (result.checkpoint_config.backup_dir or _run_available(result.wandb_run)))
            if persisted:
                result._persisted_digest = result.bundle.sha256
            all_persisted &= persisted
            if safe:
                try:
                    if not result.finished and _run_available(result.wandb_run) and (result.owns_run or self.disconnect):
                        result.wandb_run.finish(exit_code=1 if result.error else 0)
                    result.finished = True
                    result._model = None
                except Exception as failure:
                    all_safe = False
                    failures.append(f"W&B finalization failed for {result.output_dir}: {failure}")
            elif result.best_weights is not None or result.resumable_checkpoint is not None:
                failures.append(f"Snapshots retained at {result.output_dir}")
            elif _run_available(result.wandb_run) and result.owns_run:
                try:
                    result.wandb_run.finish(exit_code=1)
                except Exception as failure:
                    failures.append(f"W&B finalization failed for {result.output_dir}: {failure}")
        if failures:
            raise RuntimeError("Publication incomplete; " + "; ".join(failures) + ". Retry session.finish().")
        if self.disconnect and all_safe and not all_persisted:
            warnings.warn("Automatic disconnect skipped: updated results are only stored locally.")
        if self.disconnect and all_safe and all_persisted and not self.disconnected and in_colab():
            from google.colab import runtime
            status = "Session failed; checkpoints and failure reports confirmed safe." if any(r.error for r in self.results) else "Checkpoints confirmed safe."
            print(f"{status} Disconnecting in {self.disconnect_delay} seconds.", flush=True)
            time.sleep(self.disconnect_delay)
            runtime.unassign()
            self.disconnected = True
        return all_safe
