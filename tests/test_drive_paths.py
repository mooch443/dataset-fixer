"""Mounted Google Drive references, exercised entirely on temporary files."""

from pathlib import Path
import shutil

import pytest
from PIL import Image

from dataset_fixer import Dataset, Geometry, Model, PredictionCache, sources
from dataset_fixer.bundle import Config, Outcome, create
from dataset_fixer.id.model import input_index
from dataset_fixer.model import normalize_model_inputs
from conftest import make_yolo_dataset


@pytest.fixture
def drive(tmp_path, monkeypatch):
    folder = tmp_path / "My Drive"
    folder.mkdir()
    monkeypatch.setenv("DATASET_FIXER_GDRIVE_DIR", str(folder))
    return folder


def test_unmounted_drive_never_creates_directories(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "missing"
    monkeypatch.setenv("DATASET_FIXER_GDRIVE_DIR", str(root))
    with pytest.raises(FileNotFoundError, match="DATASET_FIXER_GDRIVE_DIR"):
        Model("gdrive:models/run.zip")
    with pytest.raises(FileNotFoundError, match="Mount Drive"):
        PredictionCache("gdrive:cache")
    assert not root.exists() and not Path("gdrive:cache").exists()


@pytest.mark.parametrize("reference", [
    "gdrive:", "gdrive:/", "gdrive:../animal.pt", "gdrive:models/../../animal.pt",
    "gdrive:https://drive.google.com/file/d/example/view",
])
def test_drive_requires_relative_path(drive, reference):
    with pytest.raises(ValueError, match="Drive-relative"):
        Model(reference)


def test_drive_rejects_redirects_outside_root(drive, tmp_path):
    (drive / "elsewhere").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="inside"):
        Dataset.open("gdrive:elsewhere/data.zip")


def test_drive_dataset_round_trip(drive):
    data = make_yolo_dataset(drive / "orchard", task="detect", extra={
        "path": "gdrive:orchard", "train": "gdrive:orchard/train/images",
    })
    dataset = Dataset.open("gdrive:orchard", progress=False)
    assert dataset.location == data and dataset._source_name == "orchard"
    archive = shutil.make_archive(str(drive / "orchard"), "zip", data)
    opened = Dataset.open("gdrive:orchard.zip", progress=False)
    assert opened._source_name == Path(archive).name and opened.classes == dataset.classes
    saved = dataset.export(destination="gdrive:exports/v1", visualize=False, progress=False)
    assert saved.location == drive / "exports/v1"
    assert Dataset.open("gdrive:/exports/v1", progress=False).splits == dataset.splits
    saved.visualize(samples=1, columns=1, destination="gdrive:labels.png", show=False)
    with Image.open(drive / "labels.png") as image:
        assert image.width > 100 and image.height > 100
    inputs, _, _ = normalize_model_inputs("gdrive:orchard/train/images", split=None)
    identity_inputs = input_index("gdrive:orchard/train/images", split=None)
    assert len(inputs) == len(identity_inputs) == 2
    assert {row.image_path for row in inputs} == set(data.rglob("train_*.jpg"))
    assert PredictionCache("gdrive:cache").location == drive / "cache"


def test_drive_model_preserves_metadata_and_disambiguates_wandb(drive):
    folder = drive / "wandb.ai" / "team"
    folder.mkdir(parents=True)
    (folder / "best.pt").write_bytes(b"selected-weights")
    (folder / "best.json").write_text('{"task":"pose","geometry":{"input_size":[96,96]}}')
    model = Model("gdrive:wandb.ai/team/best.pt", source_dataset_zip="gdrive:animals.zip")
    assert model.path == folder / "best.pt"
    assert model.task == "pose" and model.resolution == 96
    assert model.wandb is None
    assert model.source_dataset_zip == "animals.zip"


def test_colab_uses_mounted_my_drive_and_preserves_checkpoint_context(tmp_path, monkeypatch):
    monkeypatch.delenv("DATASET_FIXER_GDRIVE_DIR", raising=False)
    mount = tmp_path / "drive"
    monkeypatch.setattr(sources, "_COLAB_DRIVE", mount)
    monkeypatch.setattr(sources, "in_colab", lambda: True)
    root = mount / "MyDrive"
    (root / "weights").mkdir(parents=True)
    checkpoint = root / "weights" / "best.pt"
    checkpoint.write_bytes(b"selected-weights")
    (root / "args.yaml").write_text("task: pose\n")
    model = Model("gdrive:weights/best.pt")
    assert model.path == checkpoint and model.task == "pose"
    config = Config(name="demo", framework="ultralytics", task="pose",
                    geometry=Geometry.create(input_size=96), dataset={})
    result = create(config, Outcome(checkpoint="gdrive:weights/best.pt"),
                    destination="gdrive:models/demo.zip", progress=False)
    assert result.path == root / "models/demo.zip"
    loaded = Model("gdrive:models/demo.zip")
    assert loaded.path.read_bytes() == checkpoint.read_bytes()
    assert not loaded.path.is_relative_to(root)
    assert loaded.task == "pose" and loaded.resolution == 96


def test_bundle_verification_failure_never_publishes_corrupt_zip(drive, monkeypatch):
    (drive / "best.pt").write_bytes(b"selected-weights")
    config = Config(name="demo", framework="ultralytics", task="detect",
                    geometry=Geometry.create(input_size=96), dataset={})
    monkeypatch.setattr(shutil, "copyfile", lambda _, dst: Path(dst).write_bytes(b"corrupt"))
    with pytest.raises(OSError, match="verification failed"):
        create(config, Outcome(checkpoint="gdrive:best.pt"), destination="gdrive:models/run.zip", progress=False)
    assert not list((drive / "models").iterdir())
