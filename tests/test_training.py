from __future__ import annotations

import io
import json
import shutil
import sys
import warnings
import zipfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from dataclasses import replace

import pytest
import torch
import yaml

import dataset_fixer as df
from dataset_fixer.training.selection import select
from dataset_fixer.training.backends import prepare_data, rfdetr_configs, rfdetr_data_module
from dataset_fixer.training.session import verified_copy
from conftest import make_yolo_dataset


@pytest.fixture(autouse=True)
def training_cache(tmp_path, monkeypatch):
    monkeypatch.setattr("dataset_fixer.convert.cache_root", lambda: tmp_path / "cache")
    monkeypatch.setattr("dataset_fixer.training.session.cache_root", lambda: tmp_path / "cache")


@pytest.fixture
def pose(tmp_path):
    keypoints = " ".join(f"{0.25 + i * .06} 0.5 2" for i in range(8))
    root = make_yolo_dataset(tmp_path / "pose", task="pose", names=["wolf"],
        train_rows=[f"0 0.5 0.5 0.8 0.8 {keypoints}"], val_rows=[f"0 0.5 0.5 0.8 0.8 {keypoints}"],
        extra={"kpt_shape": [8, 3], "flip_idx": [0, 3, 2, 1, 4, 5, 6, 7]})
    from PIL import Image, ImageDraw
    for path in root.rglob("*.jpg"):
        with Image.open(path) as image:
            drawing = ImageDraw.Draw(image)
            drawing.ellipse((20, 35, 140, 85), fill=(170, 150, 80))
            drawing.line([(40, 60), (112, 60)], fill="white", width=2)
            image.save(path)
    return df.Dataset.open(root, progress=False)


def test_yolo_inference_uses_installed_catalogue(pose, monkeypatch):
    from ultralytics.utils import downloads
    monkeypatch.setattr(downloads, "GITHUB_ASSETS_NAMES", {"yolo26s-pose.pt", "yolo99z-pose.pt", "yolo26s.pt"})
    assert select(pose, type=df.ModelTypes.YOLO, version=26, s="s").name == "yolo26s-pose.pt"
    assert select(pose, type=df.ModelTypes.YOLO, version=99, s="z").name == "yolo99z-pose.pt"
    with pytest.raises(ValueError, match="no pretrained"):
        select(pose, type=df.ModelTypes.YOLO, version=88)
    with pytest.raises(ValueError, match="incompatible"):
        select(pose, model_type="detect")
    with pytest.raises(ValueError, match="does not support"):
        select(pose, type=df.ModelTypes.NNUNET)


def test_polygon_and_mask_tasks_remain_distinct(tmp_path):
    root = make_yolo_dataset(tmp_path / "polygons", task="segment", names=["island"],
        train_rows=["0 .2 .2 .8 .2 .8 .8 .2 .8"], val_rows=["0 .2 .2 .8 .2 .8 .8 .2 .8"])
    polygons = df.Dataset.open(root, progress=False)
    assert select(polygons, version=26, s="n").name == "yolo26n-seg.pt"
    assert select(polygons, type=df.ModelTypes.NNUNET).task == "semantic_segment"
    masks = polygons.export(destination=tmp_path / "masks", format="semantic_masks", visualize=False, progress=False)
    assert select(masks, version=26, s="n").name == "yolo26n-sem.pt"
    with pytest.raises(ValueError, match="does not support"):
        select(masks, type=df.ModelTypes.RFDETR)
    with pytest.raises(ValueError, match="incompatible"):
        select(masks, model_type="segment")


class Artifact:
    def __init__(self, name, type, metadata):
        self.name, self.type, self.metadata = name, type, metadata
        self.files, self.waited, self.fail = {}, False, False
        self.qualified_name = f"team/project/{name}:v3"
        self.url = "https://wandb.ai/team/project/artifacts/model/test/v3"
        self.digest = "digest"
        self.state, self.aliases, self.deleted, self.owner = "PENDING", [], False, None

    def download(self, root):
        Path(root).mkdir(parents=True, exist_ok=True)
        for name, content in self.files.items():
            (Path(root) / name).write_bytes(content)

    def verify(self, root):
        assert all((Path(root) / name).read_bytes() == value for name, value in self.files.items())

    def add_file(self, path, name):
        self.files[name] = Path(path).read_bytes()

    def wait(self, timeout):
        if self.fail:
            raise TimeoutError("upload timeout")
        if self.owner:
            for artifact in self.owner.artifacts:
                if (artifact is not self and "latest" in artifact.aliases
                    and artifact.qualified_name.rsplit(":", 1)[0] == self.qualified_name.rsplit(":", 1)[0]):
                    artifact.aliases.remove("latest")
            self.owner.events.append(("confirmed", self.qualified_name))
        self.state, self.aliases = "COMMITTED", ["latest"]
        self.waited = True
        return self

    def delete(self, delete_aliases=False):
        assert not delete_aliases
        if self.owner.fail_delete or self.aliases:
            raise PermissionError("artifact deletion refused")
        self.owner.events.append(("deleted", self.qualified_name))
        self.deleted = True


class Config(dict):
    def update(self, values, **_):
        super().update(values)


class Run:
    id, project, entity = "test", "project", "team"
    def __init__(self):
        self.summary, self.config, self.tags, self.artifacts = {}, Config(), (), []
        self.settings = SimpleNamespace(mode="online")
        self.fail, self.closed = False, False
        self.fail_delete, self.events = False, []
    def log_artifact(self, artifact, aliases):
        artifact.fail = self.fail
        artifact.owner = self
        artifact.qualified_name = f"{self.entity}/{self.project}/{artifact.name}:v{len(self.artifacts) + 3}"
        self.artifacts.append(artifact)
        return artifact
    def logged_artifacts(self):
        return (artifact for artifact in self.artifacts if not artifact.deleted)
    def finish(self, **kwargs):
        self.closed = True
    def log(self, *args, **kwargs):
        pass


@pytest.fixture
def run(monkeypatch):
    value = Run()
    import wandb
    monkeypatch.setattr(wandb, "Artifact", Artifact)
    def get_artifact(reference, type="model"):
        return next(artifact for artifact in value.artifacts
                    if artifact.qualified_name == reference and artifact.type == type and not artifact.deleted)
    monkeypatch.setattr(wandb, "Api", lambda **_: SimpleNamespace(run=lambda _: value, artifact=get_artifact))
    return value


def job(pose, tmp_path, run=None, **session_options):
    session = df.TrainingSession(**session_options)
    config = df.TrainingConfig(output_dir=tmp_path / "output", resolution=96, epochs=2, workers=0)
    selection = select(pose, type=df.ModelTypes.RFDETR, config=config)
    result = session._register(pose, selection, config, wandb=df.WandbConfig(run=run) if run else False)
    return session, result


def checkpoints(tmp_path, epoch=0):
    from rfdetr.config import RFDETRKeypointPreviewConfig
    mc = RFDETRKeypointPreviewConfig(resolution=96, model_name="RFDETRKeypointPreview", num_classes=1, num_keypoints_per_class=[8])
    best, latest = tmp_path / "best.pth", tmp_path / "last.ckpt"
    payload = {"model": {"weight": torch.ones(1)}, "epoch": epoch, "model_name": "RFDETRKeypointPreview", "model_config": mc.model_dump(), "args": {"class_names": ["wolf"]}}
    torch.save(payload, best)
    torch.save({**payload, "optimizer_states": [{"state": {"lr": .01}}]}, latest)
    return df.Checkpoints(best, latest, epoch, "val/keypoint_map_50_95", .7)


@pytest.mark.parametrize("task", ["detect", "segment", "pose"])
def test_rfdetr_wandb_uses_yolo_validation_names(pose, tmp_path, run, task, capsys):
    _, result = job(pose, tmp_path, run, checkpointing=df.CheckpointConfig(every_n_epochs=5))
    result.selection = replace(result.selection, task=task)
    history = []
    run.log = history.append
    metrics = {"val/mAP_50": .7, "val/mAP_50_95": .5, "val/mAP_75": .6,
               "val/precision": .8, "val/recall": .9, "val/ema_mAP_50": .75}
    aliases = {"metrics/mAP50(B)": .7, "metrics/mAP50-95(B)": .5}
    if task == "segment":
        metrics.update({"val/segm_mAP_50": .4, "val/segm_mAP_50_95": .3})
        aliases.update({"metrics/mAP50(M)": .4, "metrics/mAP50-95(M)": .3,
                        "metrics/precision(M)": .8, "metrics/recall(M)": .9})
    else:
        aliases.update({"metrics/precision(B)": .8, "metrics/recall(B)": .9})
    if task == "pose":
        metrics.update({"val/keypoint_map_50": .6, "val/keypoint_map_50_95": .2})
        aliases.update({"metrics/mAP50(P)": .6, "metrics/mAP50-95(P)": .2})

    result._capture(None, df.Checkpoints(epoch=0), metrics)
    result._capture(None, df.Checkpoints(epoch=1), {"train/loss": .1})

    output = capsys.readouterr().out
    assert "RF-DETR epoch 1/2 complete" in output and "mAP50-95(B)=0.5" in output
    assert "RF-DETR epoch 2/2 complete  train/loss=0.1" in output
    assert history == [{"epoch": 0, **metrics, **aliases}, {"epoch": 1, "train/loss": .1}]
    assert result.metrics == {**metrics, "train/loss": .1}


def test_drive_backup_can_be_loaded_and_resumed(pose, tmp_path, monkeypatch):
    root = tmp_path / "My Drive"
    root.mkdir()
    monkeypatch.setenv("DATASET_FIXER_GDRIVE_DIR", str(root))
    session, result = job(pose, tmp_path, checkpointing=df.CheckpointConfig(backup_dir="gdrive:backups"))
    result._capture(None, checkpoints(tmp_path))
    session.finish()
    folder = root / "backups" / result.output_dir.name
    assert (folder / "model.zip").read_bytes() == result.bundle.path.read_bytes()
    assert json.loads((folder / "latest.json").read_text()) == {
        "bundle": "model.zip", "sha256": result.bundle.sha256,
    }
    ref = f"gdrive:backups/{result.output_dir.name}/model.zip"
    model = df.Model(ref)
    assert model.source_key == ref
    assert df.Model(ref + "/best").path == model.path
    assert df.Model(ref + "/last").path.name == "last.ckpt"
    with pytest.raises(FileNotFoundError, match="best F1"):
        df.Model(ref + "/best_f1")
    assert model.kind == "rfdetr" and model.task == "pose"
    assert select(pose, weights=ref).weights == model.path
    assert select(pose, resume=ref).resume.name == "last.ckpt"
    assert select(pose, resume=model).resume == select(pose, resume=ref).resume


def test_confirmed_upload_backup_bundle_and_warm_start(pose, tmp_path, run):
    session, result = job(pose, tmp_path, run, checkpointing=df.CheckpointConfig(backup_dir=tmp_path / "drive"))
    result._capture(None, checkpoints(tmp_path))
    assert result.uploaded_digest == result.wandb_bundle.sha256
    assert result.copied_digest == result.bundle.sha256 != result.uploaded_digest
    assert run.artifacts[-1].waited
    assert run.summary["best_model_artifact"].endswith(":v3")
    with zipfile.ZipFile(result.wandb_bundle.path) as archive:
        assert "weights/last.ckpt" not in archive.namelist()
        saved = torch.load(io.BytesIO(archive.read("weights/best.pth")), weights_only=False)
        assert torch.equal(saved["model"]["weight"], torch.ones(1))
    assert result.wandb_bundle.size < result.bundle.size
    assert select(pose, weights=result.wandb_bundle.path, config=df.TrainingConfig(resolution=192)).weights
    with pytest.raises(ValueError, match="RFDETRKeypointPreview.*2544 or 2568"):
        select(pose, weights=result.wandb_bundle.path, config=df.TrainingConfig(resolution=2560))
    with pytest.raises(ValueError, match="optimizer state"):
        select(pose, resume=result.wandb_bundle.path)
    backup = tmp_path / "drive" / result.output_dir.name / "model.zip"
    assert backup.read_bytes() == result.bundle.path.read_bytes()
    loaded = df.Model.load_many(result.bundle.path)[0]
    assert loaded.kind == "rfdetr" and loaded.task == "pose"
    selected = select(pose, weights=result.bundle.path, config=df.TrainingConfig(resolution=192))
    assert selected.weights and selected.resume is None
    assert selected.provenance["sha256"]
    resumed = select(pose, resume=result.bundle.path, config=df.TrainingConfig(resolution=96))
    assert resumed.resume.name == "last.ckpt"
    from dataset_fixer.model_sources import _validate_checkpoint
    resumed.resume.write_bytes(b"corrupt latest checkpoint")
    with pytest.raises(df.DatasetValidationError, match="SHA-256"):
        _validate_checkpoint(resumed.resume, resumed.metadata, progress=False)
    with pytest.raises(ValueError, match="optimizer"):
        select(pose, resume=result.best_weights)


@pytest.mark.parametrize("backup", [False, True])
def test_finished_logger_allows_local_reports_and_only_disconnects_after_backup(pose, tmp_path, run, monkeypatch, backup):
    session, result = job(pose, tmp_path, run, checkpointing=df.CheckpointConfig(
        backup_dir=tmp_path / "drive" if backup else None), disconnect_delay=0)
    result._capture(None, checkpoints(tmp_path))
    assert session.finish()
    run._is_finished = True
    artifact_count = len(run.artifacts)
    report = result.output_dir / "evaluation.json"
    report.write_text('{"rank1": 0.9}')
    result.auxiliary_files["evaluation/metrics.json"] = report
    result.finished = False
    session.disconnect = "after_safe"
    calls = []
    monkeypatch.setattr("dataset_fixer.training.session.in_colab", lambda: True)
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(runtime=SimpleNamespace(unassign=lambda: calls.append(True))))
    assert session.finish() and session.finish()
    assert len(run.artifacts) == artifact_count
    assert calls == ([True] if backup else [])
    with zipfile.ZipFile(result.bundle.path) as archive:
        assert archive.read("evaluation/metrics.json") == report.read_bytes()
    if backup:
        assert result.copied_digest == result.bundle.sha256
        assert (tmp_path / "drive" / result.output_dir.name / "model.zip").read_bytes() == result.bundle.path.read_bytes()


def test_timeout_keeps_backup_and_runtime_then_retry(pose, tmp_path, run, monkeypatch):
    session, result = job(pose, tmp_path, run, checkpointing=df.CheckpointConfig(backup_dir=tmp_path / "drive", final_attempts=1), disconnect="after_safe", disconnect_delay=0)
    calls = []
    monkeypatch.setattr("dataset_fixer.training.session.in_colab", lambda: True)
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(runtime=SimpleNamespace(unassign=lambda: calls.append(True))))
    run.fail = True
    with pytest.warns(RuntimeWarning):
        result._capture(None, checkpoints(tmp_path))
    assert result.copied_digest and result.uploaded_digest is None
    with pytest.warns(RuntimeWarning), pytest.raises(RuntimeError, match="Publication incomplete"):
        session.finish()
    assert calls == [] and not run.closed
    run.fail = False
    assert session.finish()
    assert calls == [True] and run.closed


@pytest.mark.parametrize("keep,remaining", [(1, 1), (2, 2), (None, 3)])
def test_wandb_retention_keeps_best_and_resume_after_confirmation(pose, tmp_path, run, keep, remaining):
    _, result = job(pose, tmp_path, run, checkpointing=df.CheckpointConfig(keep_wandb_versions=keep, wandb_contents="full"))
    result._capture(None, checkpoints(tmp_path))
    best = result.best_weights
    for epoch in (1, 2):
        result._capture(None, replace(checkpoints(tmp_path, epoch), best=best))
    assert len(list(run.logged_artifacts())) == remaining
    assert not result.retention_pending
    for index, (event, _) in enumerate(run.events):
        if event == "deleted":
            assert sum(name == "confirmed" for name, _ in run.events[:index]) >= 2
    with zipfile.ZipFile(io.BytesIO(next(iter(run.artifacts[-1].files.values())))) as archive:
        best = torch.load(io.BytesIO(archive.read("weights/best.pth")), weights_only=False)
        latest = torch.load(io.BytesIO(archive.read("weights/last.ckpt")), weights_only=False)
        assert best["epoch"] == 0 and latest["epoch"] == 2
        assert latest["optimizer_states"]


def test_wandb_retention_waits_for_upload_and_verified_backup(pose, tmp_path, run, monkeypatch):
    session, result = job(pose, tmp_path, run, checkpointing=df.CheckpointConfig(backup_dir=tmp_path / "drive"))
    result._capture(None, checkpoints(tmp_path))
    first = run.artifacts[-1]
    run.fail = True
    with pytest.warns(RuntimeWarning, match="upload failed"):
        result._capture(None, checkpoints(tmp_path, 1))
    assert not first.deleted
    run.fail = False
    def fail_backup(source, destination):
        if tmp_path / "drive" in destination.parents:
            raise OSError("Drive unavailable")
        verified_copy(source, destination)
    monkeypatch.setattr("dataset_fixer.training.session.verified_copy", fail_backup)
    with pytest.warns(UserWarning, match="backup failed"):
        result._capture(None, checkpoints(tmp_path, 2))
    assert not first.deleted and result.uploaded_digest == result.wandb_bundle.sha256
    monkeypatch.setattr("dataset_fixer.training.session.verified_copy", verified_copy)
    assert session.finish()
    assert first.deleted and not result.retention_pending


def test_wandb_cleanup_retry_preserves_confirmed_upload_and_disconnect(pose, tmp_path, run, monkeypatch):
    session, result = job(pose, tmp_path, run, checkpointing=df.CheckpointConfig(final_attempts=1),
                          disconnect="after_safe", disconnect_delay=0)
    calls = []
    monkeypatch.setattr("dataset_fixer.training.session.in_colab", lambda: True)
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(runtime=SimpleNamespace(unassign=lambda: calls.append(True))))
    result._capture(None, checkpoints(tmp_path))
    first = run.artifacts[-1]
    run.fail_delete = True
    with pytest.warns(RuntimeWarning, match="cleanup failed"):
        result._capture(None, checkpoints(tmp_path, 1))
    assert result.uploaded_digest == result.wandb_bundle.sha256 and result.retention_pending and not first.deleted
    with pytest.warns(RuntimeWarning, match="cleanup failed"):
        assert session.finish()
    assert calls == [True] and run.closed and result.finished
    run.fail_delete = False
    assert session.finish()
    assert first.deleted and not result.retention_pending and len(run.artifacts) == 2 and calls == [True]
    assert result.wandb_bundle.uploaded


def test_wandb_retention_is_scoped_numeric_and_checksum_verified(run):
    from dataset_fixer.wandb import _prune_checkpoint_artifacts
    def add(reference, *, type="model", metadata=None, state="COMMITTED"):
        artifact = Artifact("unused", type, metadata or {"sha256": "verified", "bundle_file": "model.zip"})
        artifact.qualified_name, artifact.state, artifact.owner = reference, state, run
        run.artifacts.append(artifact)
        return artifact
    old = [add(f"team/project/model-test:v{version}") for version in (2, 9, 3, 10)]
    untouched = [add("team/project/model-test:v11"), add("team/project/model-other:v1"),
                 add("elsewhere/project/model-test:v1"), add("team/project/model-test:v1", type="dataset"),
                 add("team/project/model-test:v4", metadata={"bundle_file": "custom.zip"}),
                 add("team/project/model-test:v5", state="PENDING")]
    run.summary["checkpoint_artifact"] = old[-1].qualified_name
    with pytest.raises(RuntimeError, match="checksum"):
        _prune_checkpoint_artifacts(run, sha256="incorrect", keep_versions=2, timeout=10)
    assert not any(a.deleted for a in run.artifacts)
    _prune_checkpoint_artifacts(run, sha256="verified", keep_versions=2, timeout=10)
    assert [a.deleted for a in old] == [True, False, True, False]
    assert not any(a.deleted for a in untouched)
    run.summary["checkpoint_artifact"] = "team/project/model-other:v1"
    with pytest.raises(ValueError, match="belong"):
        _prune_checkpoint_artifacts(run, sha256="verified", keep_versions=1, timeout=10)


def test_wandb_retention_preserves_manual_aliases(pose, tmp_path, run):
    session, result = job(pose, tmp_path, run)
    result._capture(None, checkpoints(tmp_path))
    first = run.artifacts[-1]
    first.aliases.append("pinned")
    with pytest.warns(RuntimeWarning, match="cleanup failed"):
        result._capture(None, checkpoints(tmp_path, 1))
    assert not first.deleted and first.aliases == ["pinned"]
    first.aliases.clear()
    assert session.finish() and first.deleted
    assert len(run.artifacts) == 2


@pytest.mark.parametrize("keep", [0, -1, True, 1.5, "1"])
def test_checkpoint_retention_rejects_invalid_counts(keep):
    with pytest.raises(ValueError, match="keep_wandb_versions"):
        df.CheckpointConfig(keep_wandb_versions=keep)


@pytest.mark.parametrize("contents", ["latest", "none", False, None])
def test_checkpoint_rejects_invalid_wandb_contents(contents):
    with pytest.raises(ValueError, match="wandb_contents"):
        df.CheckpointConfig(wandb_contents=contents)


@pytest.mark.parametrize("mode", ["epoch", "all", False, None])
def test_checkpoint_rejects_invalid_wandb_upload_mode(mode):
    with pytest.raises(ValueError, match="wandb_upload"):
        df.CheckpointConfig(wandb_upload=mode)


@pytest.mark.parametrize("contents", ["best", "full"])
def test_best_upload_skips_plateaus_keeps_backups_and_final_reports(pose, tmp_path, run, contents):
    session, result = job(pose, tmp_path, run, checkpointing=df.CheckpointConfig(
        backup_dir=tmp_path / "drive", wandb_upload="best", wandb_contents=contents))
    result._capture(None, checkpoints(tmp_path))
    selected = result.best_weights
    first_upload, first_backup = result.uploaded_digest, result.copied_digest
    result._capture(None, replace(checkpoints(tmp_path, 1), best=selected), {"train/loss": 0.4})
    assert len(run.artifacts) == 1 and result.uploaded_digest == first_upload
    assert result.copied_digest != first_backup and result.copied_digest == result.bundle.sha256
    backup = tmp_path / "drive" / result.output_dir.name / "model.zip"
    with zipfile.ZipFile(backup) as archive:
        best = torch.load(io.BytesIO(archive.read("weights/best.pth")), weights_only=False)
        latest = torch.load(io.BytesIO(archive.read("weights/last.ckpt")), weights_only=False)
        assert best["epoch"] == 0 and latest["epoch"] == 1
    improved = replace(checkpoints(tmp_path, 2), value=0.8)
    result._capture(None, improved)
    assert len(run.artifacts) == 2 and run.artifacts[0].deleted
    renamed = tmp_path / "final-best.pth"
    torch.save(torch.load(result.best_weights, weights_only=False), renamed)
    result._capture(None, replace(checkpoints(tmp_path, 3), best=renamed, value=0.8), final=True)
    assert len(run.artifacts) == 2  # Renaming/stripping does not improve the metric.
    report = tmp_path / "evaluation.json"
    report.write_text('{"map": 0.8}')
    result.auxiliary_files["evaluation/metrics.json"] = report
    assert session.finish()
    assert len(run.artifacts) == 3 and run.artifacts[1].deleted
    with zipfile.ZipFile(result.wandb_bundle.path) as archive:
        assert archive.read("evaluation/metrics.json") == report.read_bytes()
    assert session.finish() and len(run.artifacts) == 3


def test_best_upload_is_immediate_and_retries_between_intervals(pose, tmp_path, run):
    _, result = job(pose, tmp_path, run, checkpointing=df.CheckpointConfig(
        every_n_epochs=5, wandb_upload="best", backup_dir=tmp_path / "drive"))
    run.fail = True
    with pytest.warns(RuntimeWarning, match="upload failed"):
        result._capture(None, checkpoints(tmp_path))
    selected = result.best_weights
    assert len(run.artifacts) == 1 and result.uploaded_digest is None
    run.fail = False
    result._capture(None, replace(checkpoints(tmp_path, 1), best=selected))
    assert len(run.artifacts) == 2 and result.wandb_bundle.uploaded
    result._capture(None, replace(checkpoints(tmp_path, 2), best=selected))
    assert len(run.artifacts) == 2
    result._capture(None, replace(checkpoints(tmp_path, 3), value=0.8))
    assert len(run.artifacts) == 3


def test_best_upload_without_selected_best_waits_until_final_recovery(pose, tmp_path, run):
    session, result = job(pose, tmp_path, run, checkpointing=df.CheckpointConfig(
        wandb_upload="best", backup_dir=tmp_path / "drive"))
    result._capture(None, replace(checkpoints(tmp_path), best=None))
    assert not run.artifacts and result.copied_digest == result.bundle.sha256
    result._record_error(RuntimeError("failed before best selection"))
    assert session.finish() and len(run.artifacts) == 1
    with zipfile.ZipFile(result.wandb_bundle.path) as archive:
        assert "failure.txt" in archive.namelist() and "weights/last.ckpt" in archive.namelist()


def test_best_upload_custom_provider_without_metric_uses_snapshot(pose, tmp_path, run):
    _, result = job(pose, tmp_path, run, checkpointing=df.CheckpointConfig(wandb_upload="best"))
    result._capture(None, replace(checkpoints(tmp_path), value=None))
    selected = result.best_weights
    result._capture(None, replace(checkpoints(tmp_path, 1), best=selected, value=None))
    assert len(run.artifacts) == 1
    result._capture(None, replace(checkpoints(tmp_path, 2), value=None))
    assert len(run.artifacts) == 2 and result.best_epoch == 2


@pytest.mark.parametrize("family,model_key,state_keys", [
    (df.ModelTypes.YOLO, "model", ("optimizer", "scaler")),
    (df.ModelTypes.RFDETR, "model", ("optimizer_states", "lr_schedulers", "callbacks", "loops", "state_dict")),
    (df.ModelTypes.NNUNET, "network_weights", ("optimizer_state", "grad_scaler_state")),
])
def test_weights_checkpoint_preserves_parameters_and_original_state(tmp_path, family, model_key, state_keys):
    from dataset_fixer.training.backends import weights_checkpoint
    source, destination = tmp_path / "original.pt", tmp_path / "upload" / "best.pt"
    weight = torch.tensor([0.123456789, 1.23456789], dtype=torch.float64)
    saved = {model_key: {"weight": weight}, "epoch": 17, "model_config": {"resolution": 1536},
             **{key: {"state": torch.ones(1024)} for key in state_keys}}
    torch.save(saved, source)
    original = source.read_bytes()
    assert weights_checkpoint(source, family, destination) == destination
    stripped = torch.load(destination, weights_only=False)
    assert all(key not in stripped for key in state_keys)
    assert stripped["epoch"] == 17 and stripped["model_config"] == saved["model_config"]
    assert stripped[model_key]["weight"].dtype == weight.dtype
    assert torch.equal(stripped[model_key]["weight"], weight)
    assert source.read_bytes() == original and destination.stat().st_size < source.stat().st_size
    assert weights_checkpoint(destination, family, tmp_path / "unnecessary.pt") == destination


def test_weights_bundle_failure_preserves_previous_upload_and_retry(pose, tmp_path, run, monkeypatch):
    from dataset_fixer.training.backends import weights_checkpoint
    session, result = job(pose, tmp_path, run, checkpointing=df.CheckpointConfig(backup_dir=tmp_path / "drive", final_attempts=1))
    result._capture(None, checkpoints(tmp_path))
    first = run.artifacts[-1]
    def fail(*args):
        raise OSError("cannot create upload weights")
    monkeypatch.setattr("dataset_fixer.training.backends.weights_checkpoint", fail)
    with pytest.warns(UserWarning, match="upload failed"):
        result._capture(None, checkpoints(tmp_path, 1))
    assert result.copied_digest == result.bundle.sha256
    assert result.wandb_bundle is None and not first.deleted
    with pytest.warns(UserWarning), pytest.raises(RuntimeError, match="Publication incomplete"):
        session.finish()
    monkeypatch.setattr("dataset_fixer.training.backends.weights_checkpoint", weights_checkpoint)
    assert session.finish() and first.deleted


def test_before_best_weights_available_uploads_recovery_checkpoint(pose, tmp_path, run):
    _, result = job(pose, tmp_path, run)
    result._capture(None, replace(checkpoints(tmp_path), best=None))
    assert result.wandb_bundle.sha256 == result.bundle.sha256 == result.uploaded_digest
    with zipfile.ZipFile(result.wandb_bundle.path) as archive:
        saved = torch.load(io.BytesIO(archive.read("weights/last.ckpt")), weights_only=False)
        assert saved["optimizer_states"]
    assert "best_model_artifact" not in run.summary


def test_verified_copy_retains_previous_on_corruption(tmp_path, monkeypatch):
    source, destination = tmp_path / "new", tmp_path / "old"
    source.write_bytes(b"new weights")
    destination.write_bytes(b"old weights")
    monkeypatch.setattr(shutil, "copyfile", lambda _, target: Path(target).write_bytes(b"corrupt"))
    with pytest.raises(OSError, match="verification"):
        verified_copy(source, destination)
    assert destination.read_bytes() == b"old weights"


@pytest.mark.parametrize("failure", [ValueError, KeyboardInterrupt])
def test_session_finalizes_on_error_and_preserves_original(pose, tmp_path, run, failure, monkeypatch, capsys):
    session, result = job(pose, tmp_path, run, disconnect="after_safe", disconnect_delay=0)
    events = []
    monkeypatch.setattr("dataset_fixer.training.session.in_colab", lambda: True)

    def close(exit_code):
        assert run.summary["failure_type"] == failure.__name__
        assert "evaluation failed" in capsys.readouterr().err
        events.append(("finished", exit_code))
        run.closed = True

    def disconnect():
        assert events == [("finished", 1)]
        assert "Session failed; checkpoints and failure reports confirmed safe" in capsys.readouterr().out
        events.append(("disconnected", None))

    monkeypatch.setattr(run, "finish", close)
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(runtime=SimpleNamespace(unassign=disconnect)))
    with pytest.raises(failure, match="evaluation failed"):
        with session:
            result._capture(None, checkpoints(tmp_path))
            raise failure("evaluation failed")
    assert result.finished and session.disconnected
    assert events == [("finished", 1), ("disconnected", None)]
    assert run.summary["session_failed"] and run.summary["failure_message"] == "evaluation failed"
    with zipfile.ZipFile(result.bundle.path) as archive:
        assert "failure.txt" in archive.namelist()
        assert "evaluation failed" in archive.read("failure.txt").decode()
    original = result.error
    result._record_error(RuntimeError("later cleanup failure"))
    assert result.error == original
    assert "later cleanup failure" not in capsys.readouterr().err


@pytest.mark.parametrize("preview", [False, True])
def test_rfdetr_resolution_fails_before_preparing_data(pose, tmp_path, monkeypatch, preview):
    monkeypatch.setattr("dataset_fixer.training.backends.prepare_data", lambda *_: pytest.fail("prepared invalid input"))
    out = tmp_path / "invalid-size"
    config = df.TrainingConfig(resolution=2560, output_dir=out, augmentation_samples=0)
    command = pose.visualize if preview else lambda **kwargs: df.train(pose, **kwargs)
    with pytest.raises(ValueError, match=r"RFDETRKeypointPreview resolution 2560.*divisible by 24.*2544 or 2568"):
        command(type=df.ModelTypes.RFDETR, config=config)
    assert not out.exists()


def test_rfdetr_resolution_uses_selected_variant(tmp_path):
    root = make_yolo_dataset(tmp_path / "polygons", task="segment", names=["island"],
        train_rows=["0 .2 .2 .8 .2 .8 .8 .2 .8"], val_rows=["0 .2 .2 .8 .2 .8 .8 .2 .8"])
    data = df.Dataset.open(root, progress=False)
    with pytest.raises(ValueError, match="RFDETRSegMedium.*2544 or 2568"):
        select(data, type="rfdetr", s="m", config=df.TrainingConfig(resolution=2560))
    with pytest.raises(ValueError, match="RFDETRSegNano.*2556 or 2568"):
        select(data, type="rfdetr", s="n", config=df.TrainingConfig(backend_options={"model": {"resolution": 2560}}))
    assert select(data, type="rfdetr", s="m", config=df.TrainingConfig(resolution=2568)).name == "RFDETRSegMedium"


def test_resolution_validation_and_pe_resize():
    from dataset_fixer.rfdetr_engine import resolution_overrides
    config = {"patch_size": 12, "num_windows": 2, "resolution": 576, "positional_encoding_size": 48}
    assert resolution_overrides(config, 1296) == {"resolution": 1296, "positional_encoding_size": 108}
    with pytest.raises(ValueError, match="divisible"):
        resolution_overrides(config, 1280)
    assert resolution_overrides({**config, "positional_encoding_size": 37}, 1296) == {"resolution": 1296}


def test_real_rfdetr_data_and_augmentation(pose, tmp_path):
    from rfdetr import RFDETRDataModule
    session, result = job(pose, tmp_path)
    prepared = prepare_data(result)
    variant, mc, options = rfdetr_configs(result.selection, result.config, prepared, {})
    tc = variant._train_config_class(dataset_dir=str(prepared.location), dataset_file="yolo", **options)
    assert tc.keypoint_flip_pairs == [1, 3]
    data = RFDETRDataModule(mc, tc)
    data.setup("fit")
    images, targets = next(iter(data.val_dataloader()))
    assert targets[0]["keypoints"].shape == (1, 8, 3)
    assert images.tensors.shape[-1] == 96
    output = tmp_path / "augmentation.png"
    pose.visualize(augmentations={"HorizontalFlip": {"p": 1}}, type=df.ModelTypes.RFDETR, config=replace(result.config, resolution=384),
                             samples=1, destination=output, show=False)
    assert output.stat().st_size > 1000
    shutil.copyfile(output, "/tmp/dataset-fixer-native-augmentation.png")


@pytest.mark.parametrize("annotation_ids", [(0, 1), (9, 17), ()])
def test_rfdetr_evaluation_ids_leave_source_data_unchanged(pose, tmp_path, monkeypatch, annotation_ids):
    from rfdetr.datasets import yolo
    original_samples, original_metadata = deepcopy((pose._samples, pose._metadata))
    original_files = {p: p.read_bytes() for p in pose.location.rglob("*") if p.is_file()}
    _, result = job(pose, tmp_path)
    prepared = prepare_data(result)
    prepared_files = {p: p.read_bytes() for p in prepared.location.rglob("*") if p.is_file()}
    variant, mc, options = rfdetr_configs(result.selection, result.config, prepared, {})
    tc = variant._train_config_class(dataset_dir=str(prepared.location), dataset_file="yolo", **options)
    build_coco = yolo._build_coco_api_from_samples
    originals = []
    def capture(*args, **kwargs):
        coco = build_coco(*args, **kwargs)
        annotation = coco.dataset["annotations"][0]
        coco.dataset["annotations"] = [{**annotation, "id": i} for i in annotation_ids]
        coco.createIndex()
        originals.append((coco, deepcopy(coco.dataset)))
        return coco
    monkeypatch.setattr(yolo, "_build_coco_api_from_samples", capture)
    data = rfdetr_data_module(mc, tc)
    for stage in ("fit", "validate", "test", "predict", "fit", "test"):
        data.setup(stage)
    assert len(originals) == 3  # Repeated setup neither reloads nor renumbers.
    for native, (original, before) in zip((data._dataset_train, data._dataset_val, data._dataset_test), originals):
        assert original.dataset == before
        expected_ids = list(range(1, len(annotation_ids) + 1)) if 0 in annotation_ids else list(annotation_ids)
        assert list(native.coco.anns) == expected_ids
        expected = {**before, "annotations": [
            {**ann, "id": i} for ann, i in zip(before["annotations"], expected_ids)
        ]}
        assert native.coco.dataset == expected
        assert all(native.coco.anns[ann["id"]] is ann for ann in native.coco.imgToAnns[0])
        assert (native.coco is original) == (0 not in annotation_ids)
    assert pose._samples == original_samples and pose._metadata == original_metadata
    assert {p: p.read_bytes() for p in pose.location.rglob("*") if p.is_file()} == original_files
    assert {p: p.read_bytes() for p in prepared.location.rglob("*") if p.is_file()} == prepared_files


def test_rfdetr_keypoint_metric_counts_first_annotation(pose, tmp_path):
    from rfdetr.training.callbacks.coco_eval import COCOEvalCallback
    _, result = job(pose, tmp_path)
    prepared = prepare_data(result)
    variant, mc, options = rfdetr_configs(result.selection, result.config, prepared, {})
    tc = variant._train_config_class(dataset_dir=str(prepared.location), dataset_file="yolo", **options)
    data = rfdetr_data_module(mc, tc)
    data.setup("fit")
    data.setup("test")
    callback = COCOEvalCallback(keypoint_oks_sigmas=[0.1] * 8)
    for split in ("train", "val", "val_ema", "test"):
        native = getattr(data, f"_dataset_{split.removesuffix('_ema')}")
        annotation, = native.coco.dataset["annotations"]
        assert annotation["id"] > 0
        assert annotation["category_id"] == annotation["image_id"] == 0
        x, y, w, h = annotation["bbox"]
        predictions = {annotation["image_id"]: {
            "boxes": torch.tensor([[x, y, x + w, y + h]]),
            "labels": torch.tensor([annotation["category_id"]]),
            "scores": torch.ones(1),
            "keypoints": torch.tensor(annotation["keypoints"]).reshape(1, 8, 3),
        }}
        metric = callback._get_or_create_keypoint_oks_metric(SimpleNamespace(datamodule=data), split)
        metric.update(predictions)
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Found annotation id 0.*")
            scores = metric.compute()
        assert scores["map"] == pytest.approx(1.0)
        assert scores["mar"] == pytest.approx(1.0)


def test_rfdetr_config_conflicts_do_not_silently_change_training():
    from dataset_fixer.training.backends import _rf_options
    for fields in ({"do_random_resize_via_padding"}, {"lr_scheduler_kwargs"}):
        with pytest.raises(ValueError, match="Conflicting lr_min_factor"):
            _rf_options({"lr_min_factor": .1, "lr_scheduler_kwargs": {"min_factor": .05}}, fields)
        with pytest.raises(ValueError, match="Conflicting multi_scale"):
            _rf_options({"multi_scale": "off", "do_random_resize_via_padding": True}, fields)


@pytest.mark.parametrize("schedule", [{"lr_min_factor": 0.05}, {"lr_scheduler_kwargs": {"min_factor": 0.05}}])
def test_rfdetr_detection_finetuning_defaults(tmp_path, schedule):
    data = df.Dataset.open(make_yolo_dataset(tmp_path / "animals", task="detect"), progress=False)
    options = dict(lr=3e-5, lr_encoder=1e-5, warmup_epochs=3, lr_scheduler="cosine", **schedule)
    config = df.TrainingConfig(resolution=3008, batch_size=4, epochs=50, backend_options=options)
    selection = select(data, type=df.ModelTypes.RFDETR, s="s", config=config)
    prepared = SimpleNamespace(data_yaml=data.location / "data.yaml")
    variant, mc, values = rfdetr_configs(selection, config, prepared, None)
    tc = variant._train_config_class(dataset_dir=str(data.location), dataset_file="yolo", **values)
    assert mc.resolution == 3008 and tc.epochs == 50 and tc.batch_size == 4
    assert (tc.lr, tc.lr_encoder, tc.warmup_epochs, tc.lr_scheduler) == (3e-5, 1e-5, 3, "cosine")
    assert tc.grad_accum_steps == 1 and not tc.log_per_class_metrics
    assert tc.expanded_scales and tc.use_ema
    if hasattr(tc, "lr_scheduler_kwargs"):
        assert tc.lr_scheduler_kwargs["min_factor"] == 0.05
        assert tc.multi_scale == "per-batch" and tc.compute_val_loss == "auto"
    else:
        assert tc.lr_min_factor == 0.05
        assert tc.multi_scale and not tc.do_random_resize_via_padding and not tc.compute_val_loss


@pytest.mark.parametrize("scale", [
    {"multi_scale": True, "do_random_resize_via_padding": True},
    {"multi_scale": "per-sample"},
])
def test_rfdetr_native_augmentation_options_override_defaults(pose, tmp_path, scale):
    _, result = job(pose, tmp_path)
    prepared = prepare_data(result)
    flags = {**scale, "expanded_scales": False, "use_ema": False, "lr_encoder": 5e-5,
             "grad_accum_steps": 4, "log_per_class_metrics": True}
    config = replace(result.config, backend_options=flags)
    variant, _, options = rfdetr_configs(result.selection, config, prepared, {})
    native = variant._train_config_class(dataset_dir=str(prepared.location), dataset_file="yolo", **options)
    if hasattr(native, "do_random_resize_via_padding"):
        assert native.multi_scale and native.do_random_resize_via_padding
    else:
        assert native.multi_scale == "per-sample"
    for key in ("expanded_scales", "use_ema", "lr_encoder", "grad_accum_steps", "log_per_class_metrics"):
        assert getattr(native, key) == flags[key]
    with pytest.raises(ValueError, match="Unknown RF-DETR training options.*mosaic"):
        rfdetr_configs(result.selection, replace(config, backend_options={"mosaic": 1.0}), prepared, {})


@pytest.mark.parametrize("backend_options,expected", [
    ({}, "TQDMProgressBar"),
    ({"progress_bar": "rich"}, "RichProgressBar"),
    ({"progress_bar": None}, None),
    ({"progress_bar": False}, None),
    ({"trainer_options": {"enable_progress_bar": False}}, None),
])
@pytest.mark.parametrize("resume", [False, True])
def test_rfdetr_native_progress_default_and_overrides(pose, tmp_path, backend_options, expected, resume):
    from rfdetr import build_trainer
    _, result = job(pose, tmp_path)
    config = replace(result.config, device="cpu", backend_options=backend_options)
    selection = result.selection
    if resume:
        path = checkpoints(tmp_path).latest
        saved = torch.load(path, weights_only=False)
        saved["args"]["progress_bar"] = None  # Older checkpoints inherited the silent default.
        torch.save(saved, path)
        selection = select(pose, resume=path, config=config)
    prepared = prepare_data(result)
    variant, mc, options = rfdetr_configs(selection, config, prepared, {})
    trainer_options = options.pop("trainer_options", {})
    tc = variant._train_config_class(dataset_dir=str(prepared.location), dataset_file="yolo",
                                    output_dir=str(tmp_path / "native"), wandb=False, tensorboard=False, **options)
    trainer = build_trainer(tc, mc, **trainer_options)
    progress = trainer.progress_bar_callback
    if expected is None:
        assert progress is None
    else:
        from pytorch_lightning import callbacks
        assert isinstance(progress, getattr(callbacks, expected))


@pytest.mark.parametrize("augmentations", [
    {"mosaic": 1.0},
    {"Mosaik": {}},
    {"HorizontalFlip": {"p": 2.0}},
    {"HorizontalFlip": {"probability": 0.5}},
    {"OneOf": {"transforms": [{"Blur": {"typo": 3}}]}},
    {"OneOf": {"p": 0.2, "transforms": [{"Blur": {"p": 1}}]}},
    {"SomeOf": {"transforms": ["Blur"]}},
])
@pytest.mark.parametrize("preview", [False, True])
def test_rfdetr_invalid_augmentations_fail_before_preparation(pose, monkeypatch, augmentations, preview):
    monkeypatch.setattr("dataset_fixer.training.backends.prepare_data", lambda *_: pytest.fail("prepared invalid options"))
    command = pose.visualize if preview else lambda **kwargs: df.train(pose, **kwargs)
    with pytest.raises(ValueError):
        command(type=df.ModelTypes.RFDETR, augmentations=augmentations,
                config=df.TrainingConfig(resolution=96))


def test_augmentation_validation_covers_native_option_routes(pose, monkeypatch):
    from dataset_fixer.training.augmentations import validate_augmentations
    monkeypatch.setattr("dataset_fixer.training.backends.prepare_data", lambda *_: pytest.fail("prepared invalid options"))
    with pytest.raises(ValueError, match="mosaic"):
        df.train(pose, type=df.ModelTypes.RFDETR,
                 config=df.TrainingConfig(backend_options={"aug_config": {"mosaic": 0}}))
    with pytest.raises(ValueError, match="nnU-Net augmentations"):
        validate_augmentations(df.ModelTypes.NNUNET, df.TrainingConfig(), {"mosaic": 0})
    with pytest.raises(ValueError, match="mosaic"):
        df.train(pose, augmentations={"mosaic": 2.0})
    with pytest.raises(ValueError, match="Albumentations"):
        df.train(pose, augmentations={"augmentations": ["Blur"]})
    with pytest.raises(SyntaxError, match="mosaik"):
        df.train(pose, config=df.TrainingConfig(backend_options={"mosaik": 0}))


def test_shared_albumentations_keep_order_weights_and_group_probabilities(pose, tmp_path):
    import albumentations as A
    from rfdetr.datasets.transforms import AlbumentationsWrapper
    from dataset_fixer.training.backends import _yolo_options

    transforms = [
        A.Affine(rotate=(-180, 180), p=1),
        A.HorizontalFlip(p=0.5),
        A.OneOf([A.RandomGamma(p=0.2), A.ColorJitter(p=0.8)], p=0.6),
        A.OneOf([A.GaussianBlur(p=1), A.GaussNoise(p=1)], p=0.25),
    ]
    original = [A.to_dict(t) for t in transforms]
    _, result = job(pose, tmp_path)
    assert _yolo_options(result.config, transforms)["augmentations"] == transforms
    prepared = prepare_data(result)
    variant, _, options = rfdetr_configs(result.selection, result.config, prepared, transforms)
    native = variant._train_config_class(dataset_dir=str(prepared.location), dataset_file="yolo", **options)
    wrapper, = AlbumentationsWrapper.from_config(native.aug_config, keypoint_flip_pairs=native.keypoint_flip_pairs)
    sequence, = wrapper.transform.transforms
    affine, flip, light, sensor = sequence.transforms
    assert affine.rotate == (-180, 180) and flip.p == 0.5
    assert (light.p, sensor.p) == (0.6, 0.25)
    for group, weights in ((light, [0.2, 0.8]), (sensor, [0.5, 0.5])):
        choice, = group.transforms
        assert isinstance(choice, A.OneOf) and choice.transforms_ps == weights
    assert [A.to_dict(t) for t in transforms] == original
    output = tmp_path / "shared.png"
    pose.visualize(augmentations=transforms, type=df.ModelTypes.RFDETR, config=result.config,
                   samples=1, destination=output, show=False)
    assert output.stat().st_size > 1000


def test_rfdetr_shared_augmentation_settings():
    import albumentations as A
    from dataset_fixer.training.augmentations import rfdetr_augmentations
    transforms = [A.HorizontalFlip(p=1)]
    assert rfdetr_augmentations(None) is None
    assert rfdetr_augmentations([]) == {}
    assert rfdetr_augmentations({"augmentations": transforms}) == rfdetr_augmentations(transforms)
    with pytest.raises(ValueError, match="YOLO options.*close_mosaic.*mosaic"):
        rfdetr_augmentations({"augmentations": transforms, "mosaic": 1, "close_mosaic": 20})
    with pytest.raises(ValueError, match="no keypoint flip pairs"):
        rfdetr_augmentations(transforms, flip_pairs=[])
    with pytest.raises(ValueError, match="augmentation_backend='cpu'"):
        rfdetr_augmentations(transforms, backend="gpu")
    with pytest.raises(ValueError, match="Albumentations transform"):
        rfdetr_augmentations(["Blur"])
    with pytest.raises(ValueError, match="trailing comma"):
        rfdetr_augmentations((transforms,))


def test_rfdetr_nested_valid_config_and_missing_flip_metadata(pose, tmp_path):
    _, result = job(pose, tmp_path)
    prepared = prepare_data(result)
    aug = {"HorizontalFlip": {"p": 0.5}, "OneOf": [{"Blur": {"p": 0.3}}, {"GaussianBlur": {"p": 0.7}}]}
    _, _, options = rfdetr_configs(result.selection, result.config, prepared, aug)
    assert options["aug_config"] == aug
    from dataset_fixer.training.augmentations import validate_rfdetr_augmentations
    with pytest.raises(ValueError, match="no keypoint flip pairs"):
        validate_rfdetr_augmentations(aug, flip_pairs=[])
    with pytest.raises(ValueError, match="augmentation_backend='cpu'"):
        rfdetr_configs(result.selection, replace(result.config, backend_options={"augmentation_backend": "gpu"}), prepared, aug)


def test_yolo_rejects_already_constructed_transform_with_ignored_parameters(pose):
    import albumentations as A
    with pytest.warns(UserWarning, match="not valid"):
        transform = A.Blur(typo=3)
    with pytest.raises(ValueError, match="typo"):
        df.train(pose, augmentations={"mosaic": 0, "augmentations": [transform]})


def test_roboflow_download_is_cached_and_source_layout_normalized(pose, tmp_path, monkeypatch):
    calls = []
    class Version:
        def download(self, format, location):
            calls.append(location)
            assert not Path(location).exists()
            shutil.copytree(pose.location, location)
            yaml_path = Path(location) / "data.yaml"
            content = yaml.safe_load(yaml_path.read_text())
            content.pop("path", None)
            content.update(train="../train/images", val="../val/images")
            yaml_path.write_text(yaml.safe_dump(content))
    client = SimpleNamespace(workspace=lambda _: SimpleNamespace(project=lambda _: SimpleNamespace(version=lambda _: Version())))
    monkeypatch.setitem(sys.modules, "roboflow", SimpleNamespace(Roboflow=lambda **_: client))
    first = df.Dataset.open("roboflow:workspace/project/5", progress=False)
    second = df.Dataset.open("roboflow:workspace/project/5", progress=False)
    assert first.classes == second.classes == {0: "wolf"}
    assert len(calls) == 1
    image = next((first.location / "train").rglob("*.jpg"))
    image.unlink()
    df.Dataset.open("roboflow:workspace/project/5", progress=False)
    assert len(calls) == 2
    image = next((first.location / "train").rglob("*.jpg"))
    image.write_bytes(b"x" * image.stat().st_size)
    recovered = df.Dataset.open("roboflow:workspace/project/5", progress=False)
    assert len(calls) == 3 and recovered._metadata.flip_idx == pose._metadata.flip_idx


def test_train_announces_model_and_callbacks(pose, tmp_path, monkeypatch, capsys):
    from dataset_fixer.training.backends import ADAPTERS
    events = []
    def fake(result, prepared, augmentations):
        result._announce(result.config.resolution)
        result._emit("train_start")
        result._capture(None, checkpoints(tmp_path))
        result._emit("train_end")
    monkeypatch.setitem(ADAPTERS, df.ModelTypes.RFDETR, fake)
    result = df.train(pose, type=df.ModelTypes.RFDETR, config=df.TrainingConfig(output_dir=tmp_path / "training", resolution=96),
                      callbacks=[lambda event: events.append(event.name)])
    assert result.finished and result.bundle
    assert events == ["train_start", "checkpoint_saved", "train_end"]
    assert "RFDETRKeypointPreview: task=pose, resolution=96" in capsys.readouterr().out


@pytest.mark.parametrize("interval", [1, 10])
@pytest.mark.parametrize("upload", ["interval", "best"])
@pytest.mark.parametrize("detect", [False, True])
def test_real_lightning_adapter_keeps_resumable_current_epoch(pose, tmp_path, monkeypatch, run, interval, upload, detect):
    import pytorch_lightning as pl
    import rfdetr
    from pytorch_lightning.callbacks import ModelCheckpoint
    from rfdetr.training.callbacks.best_model import BestModelCallback
    scores = (.5, .5, .6) if upload == "best" else (.5, .6)
    states = {}
    metric = "val/keypoint_map_50_95"
    if detect:
        pose = df.Dataset.open(make_yolo_dataset(tmp_path / "detect", task="detect"), progress=False)
        scores = (.5, .5, .6, .55)
        metric = "val/mAP_50_95"
    class Tiny(pl.LightningModule):
        def __init__(self, mc, tc):
            super().__init__()
            self.model_config, self.train_config = mc, tc
            self.model = torch.nn.Linear(1, 1)
        def training_step(self, batch, batch_idx):
            return self.model(batch).square().mean()
        def validation_step(self, batch, batch_idx):
            self.log(metric, torch.tensor(scores[self.current_epoch]))
            if detect:
                states[self.current_epoch] = self.model.weight.detach().clone()
                self.log("val/F1", torch.tensor((.4, .9, .7, .5)[self.current_epoch]))
        def configure_optimizers(self):
            return torch.optim.Adam(self.parameters(), lr=.01)
    class Data(pl.LightningDataModule):
        def __init__(self, *args):
            super().__init__()
        def train_dataloader(self):
            return torch.utils.data.DataLoader(torch.ones(2, 1), batch_size=1)
        def val_dataloader(self):
            return self.train_dataloader()
    def build(tc, mc, **kwargs):
        last = ModelCheckpoint(dirpath=tc.output_dir, filename="last", save_top_k=1, enable_version_counter=False)
        best = BestModelCallback(tc.output_dir, monitor_regular=metric, run_test=False)
        return pl.Trainer(accelerator="cpu", devices=1, max_epochs=len(scores), callbacks=[last, best], logger=False,
                          enable_progress_bar=False, enable_model_summary=False, num_sanity_val_steps=0)
    monkeypatch.setattr(rfdetr, "RFDETRModelModule", Tiny)
    monkeypatch.setattr(rfdetr, "RFDETRDataModule", Data)
    monkeypatch.setattr(rfdetr, "build_trainer", build)
    cfg = df.TrainingConfig(output_dir=tmp_path / "native-training", epochs=len(scores), resolution=96, workers=0,
                            backend_options={"model": {"pretrain_weights": None}, "checkpoint_interval": interval})
    full = not detect or interval == 10
    options = df.CheckpointConfig(wandb_contents="full" if full else "best", wandb_upload=upload,
                                  every_n_epochs=10 if detect else 1, backup_dir=tmp_path / "drive" if detect else None)
    backups = []
    def observe(event):
        if event.name == "train_start":
            assert run.config["freeze_encoder"] is False
            assert run.config["trainable_encoder_blocks"] == "all"
            assert run.config["resolution"] == 96
            assert run.config["extra_samples_enabled"] is False
        if detect and event.name == "epoch_end":
            assert len(list(cfg.output_dir.glob("snapshots/*/last.ckpt"))) == 1
        if detect and event.name in ("epoch_end", "train_end"):
            assert not any(a.metadata.get("latest_checkpoint") for a in run.artifacts)
            if event.name == "epoch_end":
                with zipfile.ZipFile(tmp_path / "drive/native-training/model.zip") as archive:
                    backups.append(torch.load(io.BytesIO(archive.read("weights/last.ckpt")), weights_only=False)["epoch"])
    with df.TrainingSession(checkpointing=options, wandb=df.WandbConfig(run=run)) as session:
        result = session.train(pose, type=df.ModelTypes.RFDETR, config=cfg, callbacks=[observe])
        if detect:
            assert not any(a.metadata.get("latest_checkpoint") for a in run.artifacts)
    if detect:
        assert backups == [0, 1, 2, 2]
        assert sum(bool(a.metadata.get("latest_checkpoint")) for a in run.artifacts) == int(full)
        assert run.summary["best_f1_epoch"] == 1
        assert run.summary["best_map_epoch"] == 2
        assert run.summary["best_f1_value"] == pytest.approx(.9)
        assert [a.deleted for a in run.artifacts if a.name == "model-test-f1"] == [True, False]
        assert len(list(run.logged_artifacts())) == (3 if full else 2)
        for artifact in run.logged_artifacts():
            with zipfile.ZipFile(io.BytesIO(next(iter(artifact.files.values())))) as archive:
                members = [name for name in archive.namelist() if name.startswith("weights/")]
                assert len(members) == 1
                saved = torch.load(io.BytesIO(archive.read(members[0])), weights_only=False)
                if full and artifact.name == "model-test":
                    assert saved["optimizer_states"]
                else:
                    assert not {"optimizer_states", "lr_schedulers", "callbacks", "loops"} & saved.keys()
        for base in (str(result.bundle.path), "wandb:team/project/test", "https://wandb.ai/team/project/runs/test/overview",
                     "https://forge.coreweave.com/wandb/team/project/runs/test"):
            has_last = full or base == str(result.bundle.path)
            for suffix, epoch in (("", 2), ("/best", 2), ("/best_f1", 1), ("/last", 3)):
                if suffix == "/last" and not has_last:
                    with pytest.raises(ValueError, match="wandb_contents"):
                        df.Model(base + suffix)
                    continue
                model = df.Model(base + suffix)
                path = select(pose, weights=model).weights
                saved = torch.load(path, weights_only=False)
                weight = saved["state_dict"]["model.weight"] if suffix == "/last" else saved["model"]["weight"]
                assert torch.equal(weight, states[epoch])
            if has_last:
                assert select(pose, resume=base + "/last").resume.name == "last.ckpt"
            with pytest.raises(ValueError, match="weights="):
                select(pose, resume=base + "/best_f1")
        return
    assert len(run.artifacts) >= 2
    for epoch, artifact in zip((0, len(scores) - 1), run.artifacts[:2]):
        with zipfile.ZipFile(io.BytesIO(next(iter(artifact.files.values())))) as zipped:
            latest = torch.load(io.BytesIO(zipped.read("weights/last.ckpt")), weights_only=False)
            best = torch.load(io.BytesIO(zipped.read("weights/checkpoint_best_regular.pth")), weights_only=False)
            assert latest["epoch"] == best["epoch"] == epoch
            assert latest["optimizer_states"]
            assert latest["dataset_schema"]["kpt_shape"] == [8, 3]
    assert result.best_weights.name == "checkpoint_best_total.pth"


def test_native_yolo_one_epoch(pose, tmp_path, run):
    import albumentations as A
    from ultralytics import YOLO
    from ultralytics.data.augment import Albumentations
    torch.set_num_threads(1)
    initial = tmp_path / "initial.pt"
    native = YOLO("yolo26n-pose.yaml")
    native.save(initial)
    augmentations = {"mosaic": 0.0, "mixup": 0.0, "augmentations": [A.Blur(p=1.0)]}
    applied = []
    def observe(event):
        if event.name == "train_start":
            custom = next(t for t in event.trainer.train_loader.dataset.transforms.transforms
                          if isinstance(t, Albumentations))
            applied.append((event.trainer.args.mosaic, event.trainer.args.mixup,
                            custom.transform.transforms[0].p))
    result = df.train(pose, weights=initial, augmentations=augmentations, callbacks=[observe], wandb=df.WandbConfig(run=run),
        config=df.TrainingConfig(output_dir=tmp_path / "yolo-training",
        epochs=1, resolution=64, batch_size=1, workers=0, device="cpu", backend_options={"amp": False, "plots": False, "val": True, "nbs": 1, "warmup_epochs": 0}))
    assert applied == [(0.0, 0.0, 1.0)]
    assert result.best_weights.is_file() and result.resumable_checkpoint.is_file()
    assert torch.load(result.resumable_checkpoint, weights_only=False)["optimizer"] is not None
    assert result.model.kind == "ultralytics"
    starts = []
    def started(event):
        if event.name == "train_start":
            starts.append((event.trainer.start_epoch, len(event.trainer.optimizer.state)))
    with pytest.raises(ValueError, match="optimizer state"):
        select(pose, resume=result.wandb_bundle.path)
    warmed = df.train(pose, weights=result.wandb_bundle.path, callbacks=[started], config=replace(result.config,
                      output_dir=tmp_path / "warm-start", resolution=96))
    assert starts == [(0, 0)] and warmed.best_weights.is_file()
    assert warmed.selection.provenance["sha256"]
    with pytest.raises(ValueError, match="Change resolution"):
        select(pose, resume=result.bundle.path, config=df.TrainingConfig(resolution=96))
    starts.clear()
    with df.TrainingSession(resume=result.bundle.path) as session:
        resumed = session.train(pose, callbacks=[started], config=replace(result.config,
                          output_dir=tmp_path / "resumed", epochs=2))
    assert starts[0][0] == 1 and starts[0][1] > 0 and resumed.best_weights.is_file()
    pose.visualize(augmentations={"mosaic": 0.0}, type=df.ModelTypes.YOLO, version=26, s="n",
                            config=df.TrainingConfig(resolution=64, workers=0), samples=1,
                            destination=tmp_path / "yolo-augmentation.png", show=False)
    shutil.copyfile(tmp_path / "yolo-augmentation.png", "/tmp/dataset-fixer-yolo-augmentation.png")


@pytest.mark.parametrize("mosaic,rect,effective", [(1.0, False, 1.0), (0.0, False, 0.0), (1.0, True, 0.0)])
def test_yolo_preview_combines_native_and_custom_transforms(pose, tmp_path, monkeypatch, mosaic, rect, effective):
    import albumentations as A
    from ultralytics.data import build
    from ultralytics.data.augment import Albumentations, Mosaic
    original = build.build_yolo_dataset
    seen = []
    def capture(*args, **kwargs):
        native = original(*args, **kwargs)
        seen.append(native)
        return native
    monkeypatch.setattr(build, "build_yolo_dataset", capture)
    output = tmp_path / "native-augmentations.png"
    pose.visualize(augmentations={"mosaic": mosaic, "augmentations": [A.Blur(p=1.0)]},
        type=df.ModelTypes.YOLO, version=26, s="n", samples=1, show=False, destination=output,
        config=df.TrainingConfig(workers=0, backend_options={"rect": rect, "imgsz": 96, "batch": 1}))
    native = seen[0]
    assert native.imgsz == 96 and native.rect == rect
    stages = native.transforms.transforms
    assert next(t for t in stages[0].transforms if isinstance(t, Mosaic)).p == effective
    transforms = next(t for t in stages if isinstance(t, Albumentations)).transform.transforms
    assert len(transforms) == 1 and isinstance(transforms[0], A.Blur) and transforms[0].p == 1.0
    assert output.stat().st_size > 1000
    shutil.copyfile(output, f"/tmp/dataset-fixer-yolo-native-mosaic-{mosaic}-rect-{rect}.png")


def test_yolo_augmentation_defaults_and_explicit_disable():
    from ultralytics.cfg import DEFAULT_CFG_DICT, get_cfg
    from ultralytics.data.augment import Albumentations
    from dataset_fixer.training.backends import _yolo_options
    defaults = get_cfg(overrides=_yolo_options(df.TrainingConfig(), {}))
    assert defaults.mosaic == DEFAULT_CFG_DICT["mosaic"]
    assert Albumentations().transform.transforms
    disabled = get_cfg(overrides=_yolo_options(df.TrainingConfig(), {"mosaic": 0.0, "augmentations": []}))
    assert disabled.mosaic == 0.0 and Albumentations(transforms=disabled.augmentations).transform.transforms == []
    with pytest.raises(ValueError, match="Conflicting resolution"):
        _yolo_options(df.TrainingConfig(resolution=64, backend_options={"imgsz": 96}), {})
    with pytest.raises(ValueError, match="TrainingConfig"):
        _yolo_options(df.TrainingConfig(), {"seed": 42})
    with pytest.raises(SyntaxError, match="not a valid YOLO argument"):
        _yolo_options(df.TrainingConfig(), {"mosaik": 1.0})


@pytest.mark.parametrize("semantic", [False, True])
def test_yolo_augmented_masks_use_native_dataset_builder(tmp_path, semantic):
    import albumentations as A
    root = make_yolo_dataset(tmp_path / "polygons", task="segment", names=["island"], size=(64, 64),
        train_rows=["0 .2 .2 .8 .2 .8 .8 .2 .8"], val_rows=["0 .2 .2 .8 .2 .8 .8 .2 .8"])
    data = df.Dataset.open(root, progress=False)
    if semantic:
        data = data.export(destination=tmp_path / "masks", format="semantic_masks", visualize=False, progress=False)
    output = tmp_path / "mask-augmentation.png"
    data.visualize(augmentations={"mosaic": 1.0, "augmentations": [A.Blur(p=1.0)]},
        type=df.ModelTypes.YOLO, version=26, s="n", config=df.TrainingConfig(resolution=64, workers=0),
        samples=1, show=False, destination=output)
    assert output.stat().st_size > 1000
    shutil.copyfile(output, f"/tmp/dataset-fixer-yolo-mask-semantic-{semantic}.png")


def test_native_nnunet_one_epoch(tmp_path, monkeypatch, run):
    import os
    monkeypatch.setenv("PATH", str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("nnUNet_compile", "false")
    torch.set_num_threads(1)
    root = make_yolo_dataset(tmp_path / "segmentation", task="segment", names=["island"], size=(64, 64),
        train_rows=["0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8"], val_rows=["0 0.2 0.2 0.8 0.2 0.8 0.8 0.2 0.8"])
    data = df.Dataset.open(root, task="segment", progress=False).export(destination=tmp_path / "semantic", format="semantic_masks", visualize=False, progress=False)
    result = df.train(data, type=df.ModelTypes.NNUNET, wandb=df.WandbConfig(run=run), config=df.TrainingConfig(output_dir=tmp_path / "nnunet-training",
        epochs=1, resolution=64, batch_size=1, workers=0, device="cpu",
        backend_options={"num_iterations_per_epoch": 1, "num_val_iterations_per_epoch": 1}))
    assert result.best_weights.is_file() and result.resumable_checkpoint.is_file()
    from dataset_fixer.nnunet_engine import load_checkpoint
    saved = load_checkpoint(result.resumable_checkpoint)
    assert select(data, resume=result.bundle.path).resume.name == result.resumable_checkpoint.name
    assert saved["optimizer_state"] and saved["trainer_name"] == "nnUNetTrainer"
    assert result.model.kind == "nnunet"
    assert json.loads((result.output_dir / "native/plans.json").read_text())["configurations"]["2d"]["batch_size"] == 1
    loaded = df.Model.load_many(result.bundle.path)[0]
    assert loaded.kind == "nnunet"
    assert select(data, weights=result.bundle.path).family == df.ModelTypes.NNUNET
    assert select(data, weights=result.wandb_bundle.path).family == df.ModelTypes.NNUNET
    with pytest.raises(ValueError, match="optimizer state"):
        select(data, resume=result.wandb_bundle.path)
    assert select(data, weights=result.best_weights).name == "nnUNetPlannerResEncM"
    data.visualize(type=df.ModelTypes.NNUNET, config=result.config, samples=1,
                             destination=tmp_path / "nnunet-augmentation.png", show=False)
    shutil.copyfile(tmp_path / "nnunet-augmentation.png", "/tmp/dataset-fixer-nnunet-augmentation.png")


def test_rfdetr_predictions_use_existing_eval_and_renderer(pose, tmp_path, monkeypatch):
    import numpy as np
    import rfdetr
    session, result = job(pose, tmp_path)
    result._capture(None, checkpoints(tmp_path))
    def predict(path, **kwargs):
        assert torch.is_inference_mode_enabled()
        return SimpleNamespace(data={"xyxy": np.array([[16, 12, 144, 108]])},
            detection_confidence=np.array([2.73]), class_id=np.array([0]),
            xy=np.array([[[160 * (.25 + i * .06), 60] for i in range(8)]]),
            keypoint_confidence=np.ones((1, 8)))
    optimized = []
    native = SimpleNamespace(model=SimpleNamespace(), model_config=SimpleNamespace(use_grouppose_keypoints=True),
                             predict=predict, optimize_for_inference=lambda **kwargs: optimized.append(kwargs))
    monkeypatch.setattr(rfdetr, "from_checkpoint", lambda *args, **kwargs: native)
    evaluated = result.evaluate(samples=1, plots=1)
    assert len(optimized) == 1
    assert native.model.model_config is native.model_config
    assert len(evaluated.ranking) == 1
    assert result.metrics["evaluation"]
    assert (result.output_dir / "predictions.png").is_file()
    shutil.copyfile(result.output_dir / "predictions.png", "/tmp/dataset-fixer-training-predictions.png")


@pytest.mark.parametrize("contents", ["best", "full"])
def test_wandb_artifact_source_round_trip(pose, tmp_path, run, monkeypatch, contents):
    import wandb
    session, result = job(pose, tmp_path, run, checkpointing=df.CheckpointConfig(wandb_contents=contents))
    result._capture(None, checkpoints(tmp_path))
    artifact = run.artifacts[-1]
    def download(root):
        Path(root).mkdir(parents=True, exist_ok=True)
        for name, content in artifact.files.items():
            (Path(root) / name).write_bytes(content)
    artifact.download = download
    verified = []
    def verify(root):
        actual = {p.relative_to(root).as_posix(): p.read_bytes() for p in Path(root).rglob("*") if p.is_file()}
        assert actual == artifact.files
        verified.append(root)
    artifact.verify = verify
    monkeypatch.setattr(wandb, "Api", lambda: SimpleNamespace(run=lambda _: run, artifact=lambda _: artifact))
    for _ in range(2):
        resolved = select(pose, weights="wandb:team/project/test", config=df.TrainingConfig(resolution=192))
        assert resolved.weights.name == result.best_weights.name and resolved.resume is None
        assert resolved.provenance["name"] == artifact.qualified_name
        assert resolved.provenance["digest"] == artifact.digest
    assert len(verified) == 2
    # Historical artifacts have no recovery marker. Inspect the verified ZIP.
    artifact.metadata.pop("latest_checkpoint")
    if contents == "full":
        assert select(pose, resume="wandb:team/project/test").resume.name == "last.ckpt"
    else:
        with pytest.raises(ValueError, match="wandb_contents='full'"):
            select(pose, resume="wandb:team/project/test")


def test_custom_checkpoint_provider_and_no_checkpoint_disconnect(pose, tmp_path, monkeypatch):
    calls = []
    class Provider:
        config = df.CheckpointConfig()
        def checkpoints(self, trainer, defaults):
            calls.append(defaults)
            return defaults
    session, result = job(pose, tmp_path, checkpointing=Provider())
    assert not session.finish()
    result._capture(None, checkpoints(tmp_path))
    assert len(calls) == 1
    assert session.finish()


def test_nnunet_rejects_incompatible_plans_before_loading(tmp_path, monkeypatch):
    from dataset_fixer.training.backends import train_nnunet
    parent = tmp_path / "parent"
    parent.mkdir()
    (parent / "plans.json").write_text(json.dumps({"configurations": {"2d": {"architecture": {"name": "old"}}}}))
    preprocessed = tmp_path / "preprocessed" / "Dataset001_test"
    preprocessed.mkdir(parents=True)
    (preprocessed / "testPlans.json").write_text(json.dumps({"configurations": {"2d": {"architecture": {"name": "new"}}}}))
    dataset_json = tmp_path / "dataset.json"
    dataset_json.write_text('{}')
    prepared = SimpleNamespace(backend={"environment": {"nnUNet_preprocessed": str(preprocessed.parent)}, "dataset_name": preprocessed.name},
                               paths={"dataset_json": dataset_json})
    selection = SimpleNamespace(weights=parent / "best.pth", resume=None, metadata={"model_folder": str(parent)})
    result = SimpleNamespace(config=df.TrainingConfig(), selection=selection)
    with pytest.raises(ValueError, match="architecture"):
        train_nnunet(result, prepared, None)


def test_backup_failure_does_not_block_upload_or_other_runs(pose, tmp_path, run, monkeypatch):
    session, result = job(pose, tmp_path, run, checkpointing=df.CheckpointConfig(backup_dir=tmp_path / "drive", final_attempts=1))
    def fail_backup(source, destination):
        if tmp_path / "drive" in destination.parents:
            raise OSError("Drive unavailable")
        verified_copy(source, destination)
    monkeypatch.setattr("dataset_fixer.training.session.verified_copy", fail_backup)
    with pytest.warns(UserWarning, match="backup failed"):
        result._capture(None, checkpoints(tmp_path))
    assert result.uploaded_digest and result.copied_digest is None
    other = session._register(pose, result.selection, replace(result.config, output_dir=tmp_path / "other"),
                             checkpointing=df.CheckpointConfig())
    other._capture(None, checkpoints(tmp_path))
    with pytest.warns(UserWarning), pytest.raises(RuntimeError, match="Publication incomplete"):
        session.finish()
    assert other.finished and not result.finished
    monkeypatch.setattr("dataset_fixer.training.session.verified_copy", verified_copy)
    assert session.finish()
    result._capture(None, checkpoints(tmp_path, epoch=1))
    assert len(list((tmp_path / "drive" / result.output_dir.name).glob("*.zip"))) == 1
    assert set((result.output_dir / "bundles").glob("*.zip")) == {result.bundle.path, result.wandb_bundle.path}


@pytest.mark.parametrize("num_select", [None, 42])
def test_stripped_rf_segmentation_checkpoint_uses_native_prediction_count(tmp_path, num_select):
    from rfdetr import RFDETRSegNano
    from dataset_fixer.rfdetr_engine import checkpoint_metadata

    path = tmp_path / "checkpoint_best_total.pth"
    torch.save({"model_name": "RFDETRSegNano", "args": {"num_select": num_select}}, path)
    metadata = checkpoint_metadata(path)
    factory = RFDETRSegNano._model_config_class
    restored = factory(**metadata["model_config"])
    assert metadata["task"] == "segment"
    assert restored.num_select == (factory().num_select if num_select is None else num_select)


def test_legacy_rf_metadata_and_native_positional_interpolation(pose, tmp_path):
    from dataset_fixer.rfdetr_engine import checkpoint_metadata
    from rfdetr.models.weights import interpolate_position_embeddings
    path = tmp_path / "checkpoint_best_total.pth"
    torch.save({"model": {"class_embed.weight": torch.zeros(2, 256), "_kp_active_mask": torch.ones(1, 8)},
                "args": SimpleNamespace(pretrain_weights="rf-detr-keypoint-preview.pth", class_names=["wolf"], resolution=96)}, path)
    selected = select(pose, weights=path)
    assert selected.task == "pose" and selected.name == "RFDETRKeypointPreview"
    metadata = checkpoint_metadata(path)
    assert metadata["model_config"]["num_keypoints_per_class"] == [8]
    key = "backbone.embeddings.position_embeddings"
    state = {key: torch.arange(65 * 4, dtype=torch.float32).reshape(1, 65, 4), "trained_head": torch.ones(2, 4)}
    class_token = state[key][:, :1].clone()
    interpolate_position_embeddings(state, 16)
    assert state[key].shape == (1, 257, 4)
    assert torch.equal(state[key][:, :1], class_token) and torch.equal(state["trained_head"], torch.ones(2, 4))


def test_failure_before_first_checkpoint_uploads_report_without_disconnect(pose, tmp_path, run, monkeypatch):
    session, result = job(pose, tmp_path, run, disconnect="after_safe", disconnect_delay=0)
    calls = []
    monkeypatch.setattr("dataset_fixer.training.session.in_colab", lambda: True)
    monkeypatch.setitem(sys.modules, "google.colab", SimpleNamespace(runtime=SimpleNamespace(unassign=lambda: calls.append(True))))
    with pytest.raises(RuntimeError, match="failed before epoch"):
        with session:
            raise RuntimeError("failed before epoch")
    assert not calls and result.best_weights is None and run.artifacts[-1].waited
    with zipfile.ZipFile(result.bundle.path) as archive:
        assert "failed before epoch" in archive.read("failure.txt").decode()


@pytest.mark.parametrize("override", [None, 2.5])
def test_old_rfdetr_small_loss_weight_in_model_config(tmp_path, override):
    import rfdetr
    data = df.Dataset.open(make_yolo_dataset(tmp_path / "animals", task="detect"), progress=False)
    model = rfdetr.RFDETRSmall._model_config_class(resolution=2560, num_classes=2).model_dump()
    model["cls_loss_coef"] = 1.0
    path = tmp_path / "old.pth"
    torch.save({"model_name": "RFDETRSmall", "model_config": model, "args": {"cls_loss_coef": 1.5}}, path)
    options = {} if override is None else {"cls_loss_coef": override}
    config = df.TrainingConfig(resolution=3008, backend_options=options)
    selection = select(data, weights=path, config=config)
    variant, mc, values = rfdetr_configs(selection, config, SimpleNamespace(data_yaml=data.location / "data.yaml"), None)
    tc = variant._train_config_class(dataset_dir=str(data.location), dataset_file="yolo", **values)
    assert mc.resolution == 3008
    if "cls_loss_coef" not in type(mc).model_fields:
        assert tc.cls_loss_coef == (1.5 if override is None else override)
    else:
        assert mc.cls_loss_coef == 1.0


@pytest.mark.parametrize("reference", [
    "wandb:team/project/test",
    "https://wandb.ai/team/project/runs/test/overview?foo=bar#chart",
    "https://forge.coreweave.com/wandb/team/project/runs/test",
])
def test_wandb_resume_selects_newest_full_with_stale_summary(pose, tmp_path, run, monkeypatch, reference):
    import wandb
    _, result = job(pose, tmp_path, run, checkpointing=df.CheckpointConfig(
        keep_wandb_versions=None, wandb_contents="full"))
    for epoch in (0, 1):
        result._capture(None, checkpoints(tmp_path, epoch))
    best, latest = run.artifacts
    latest.qualified_name = "team/project/model-test:v10"
    run.summary.update(best_model_artifact=best.qualified_name, checkpoint_artifact=best.qualified_name)
    run.artifacts.reverse()
    for artifact in (latest, best):
        assert artifact.metadata["latest_checkpoint"]

    def lookup(path):
        assert path == "team/project/test"
        return run

    def fetch(ref):
        return next(a for a in run.artifacts if a.qualified_name == ref)

    monkeypatch.setattr(wandb, "Api", lambda: SimpleNamespace(run=lookup, artifact=fetch))
    with pytest.raises(FileNotFoundError, match="best F1"):
        df.Model(reference.split("/overview")[0] + "/best_f1")
    loaded = df.Model(reference)
    for source in (reference, loaded):
        fresh = select(pose, weights=source)
        continued = select(pose, resume=source)
        assert fresh.provenance["name"] == best.qualified_name
        assert continued.provenance["name"] == latest.qualified_name
        assert fresh.weights.name == "best.pth" and continued.resume.name == "last.ckpt"
        assert torch.load(continued.resume, weights_only=False)["epoch"] == 1
    latest.metadata["latest_checkpoint"] = False
    assert select(pose, resume=reference).provenance["name"] == best.qualified_name
    best.metadata["latest_checkpoint"] = False
    with pytest.raises(ValueError, match="wandb_contents='full'"):
        select(pose, resume=reference)


def test_auto_resume_wandb_session_publishes_full_checkpoint(pose, tmp_path, run, monkeypatch):
    import wandb
    calls = []
    run.resumed = True
    monkeypatch.setattr(wandb, "run", None)
    monkeypatch.setattr(wandb, "init", lambda **options: calls.append(options) or run)
    base = select(pose, type=df.ModelTypes.RFDETR)
    checkpoints(tmp_path)  # The startup preview reads the selected recovery file before fit.
    selected = replace(base, resume=tmp_path / "last.ckpt", provenance={"source": "wandb:team/project/test"})
    backups = df.CheckpointConfig(backup_dir=tmp_path / "backups", keep_wandb_versions=None)
    config = df.TrainingConfig(output_dir=tmp_path / "continued", resolution=96, epochs=3)
    from dataset_fixer.training.backends import ADAPTERS
    resolutions = []
    def resolve(dataset, **kwargs):
        resolutions.append(kwargs["resume"])
        return selected
    def fit(result, prepared, augmentations):
        result._capture(None, checkpoints(tmp_path, 1))
    # Bind the lazy preview import to the real selector before stubbing session recovery.
    monkeypatch.setattr("dataset_fixer.training.preview.select", select)
    monkeypatch.setattr("dataset_fixer.training.selection.select", resolve)
    monkeypatch.setitem(ADAPTERS, df.ModelTypes.RFDETR, fit)
    source = selected.provenance["source"]
    with df.TrainingSession(resume=source, checkpointing=backups) as session:
        with pytest.raises(ValueError, match="weights"):
            session.train(pose, weights="other.pt")
        result = session.train(pose, config=config)
        with pytest.raises(ValueError, match="only once"):
            session.train(pose, config=config)
        assert resolutions == [source]
        assert calls == [dict(entity="team", project="project", id="test", resume="must", dir=str(config.output_dir))]
        assert result.owns_run and result.wandb_run is run
        assert result.checkpoint_config == replace(backups, wandb_contents="full")
        assert backups.wandb_contents == "best"
        with zipfile.ZipFile(io.BytesIO(next(iter(run.artifacts[-1].files.values())))) as archive:
            assert "weights/last.ckpt" in archive.namelist()
    assert run.closed


def test_auto_resume_wandb_overrides_and_local_sources(pose, tmp_path, run, monkeypatch):
    import wandb
    monkeypatch.setattr(wandb, "init", lambda **kw: pytest.fail("unexpected initialization"))
    selection = replace(select(pose, type=df.ModelTypes.RFDETR), resume=tmp_path / "last.ckpt",
                        provenance={"source": "wandb:team/project/test"})
    tracking = df.WandbConfig(run=run)
    def register(name, selected=selection, default=None, override=None):
        config = df.TrainingConfig(output_dir=tmp_path / name, resolution=96)
        return df.TrainingSession(wandb=default)._register(pose, selected, config, wandb=override)
    assert register("session-off", default=False).wandb_run is None
    assert register("session-run", default=tracking).wandb_run is run
    assert register("call-off", default=tracking, override=False).wandb_run is None
    assert register("call-run", default=False, override=tracking).wandb_run is run
    assert register("fresh", replace(selection, weights=selection.resume, resume=None)).wandb_run is None
    for i, source in enumerate(["gdrive:backup/model.zip", str(tmp_path / "model.zip")]):
        assert register(f"local-{i}", replace(selection, provenance={"source": source})).wandb_run is None
    monkeypatch.setattr(wandb, "run", run)
    adopted = register("active")
    assert adopted.wandb_run is run and not adopted.owns_run
    run.id = "different"
    with pytest.raises(RuntimeError, match="Could not resume"):
        register("other-active")
    assert not run.closed


def test_auto_resume_wandb_does_not_fall_back_to_new_run(pose, tmp_path, run, monkeypatch):
    import wandb
    monkeypatch.setattr(wandb, "run", None)
    monkeypatch.setattr(wandb, "init", lambda **options: run)
    run.resumed = False
    selection = replace(select(pose, type=df.ModelTypes.RFDETR), resume=tmp_path / "last.ckpt",
                        provenance={"source": "wandb:team/project/test"})
    with pytest.raises(RuntimeError, match="Could not resume.*wandb=False"):
        df.TrainingSession()._register(pose, selection, df.TrainingConfig(output_dir=tmp_path / "failed"))
    assert run.closed and not run.artifacts

def test_session_owns_recovery(pose):
    session = df.TrainingSession(resume="last.ckpt")
    with pytest.raises(ValueError, match="with-block"):
        session.train(pose)
    with pytest.raises(TypeError, match="resume"):
        df.train(pose, resume="last.ckpt")
    with pytest.raises(TypeError, match="session"):
        df.train(pose, session=session)
    with pytest.raises(TypeError, match="resume"):
        session.train(pose, resume="last.ckpt")


def test_backend_options_must_be_a_mapping():
    with pytest.raises(TypeError, match="backend_options.*tuple.*trailing comma"):
        df.TrainingConfig(backend_options=({"lr_scheduler": "cosine"},))
    with pytest.raises(TypeError, match="backend_options.*list"):
        df.TrainingConfig(backend_options=[])


def test_small_to_medium_detection_transfer(tmp_path):
    import rfdetr
    data = df.Dataset.open(make_yolo_dataset(tmp_path / "animals", task="detect"), progress=False)
    path = tmp_path / "small.pth"
    model = rfdetr.RFDETRSmall._model_config_class(resolution=3008, num_classes=2).model_dump()
    torch.save({"model_name": "RFDETRSmall", "model_config": model, "optimizer_states": [{}]}, path)
    config = df.TrainingConfig(resolution=3840)
    for source in (path, df.Model(path)):
        selection = select(data, weights=source, s="m", config=config)
        assert selection.name == "RFDETRMedium" and selection.transfer_small_to_medium
        assert selection.weights == path and selection.resume is None
        variant, mc, _ = rfdetr_configs(selection, config, SimpleNamespace(data_yaml=data.location / "data.yaml"), None)
        assert variant is rfdetr.RFDETRMedium
        assert (mc.dec_layers, mc.resolution, mc.positional_encoding_size) == (4, 3840, 240)
        assert select(data, weights=source).name == "RFDETRSmall"
        with pytest.raises(ValueError, match="architecture"):
            select(data, weights=source, s="n")
    with pytest.raises(ValueError, match="architecture"):
        select(data, resume=path, s="m")


def test_small_to_medium_decoder_copies_only_last_layer():
    from dataset_fixer.training.backends import _extend_small_decoder
    model = torch.nn.Module()
    model.transformer = torch.nn.Module()
    model.transformer.decoder = torch.nn.Module()
    layers = model.transformer.decoder.layers = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(4))
    state = {k: v.clone() for k, v in model.state_dict().items() if ".layers.3." not in k}
    model.register_load_state_dict_pre_hook(_extend_small_decoder)
    model.load_state_dict(state, strict=True)
    for left, right in zip(layers[2].parameters(), layers[3].parameters()):
        assert torch.equal(left, right) and left.data_ptr() != right.data_ptr()
    with pytest.raises(ValueError, match="fourth decoder"):
        model.load_state_dict(model.state_dict())
    del state["transformer.decoder.layers.2.weight"]
    with pytest.raises(RuntimeError, match="Missing key"):
        model.load_state_dict(state, strict=True)
