import json
from types import SimpleNamespace
import pytest
from PIL import Image
import dataset_fixer as df
from dataset_fixer.training.backends import prepare_data
from conftest import detect_dataset


@pytest.fixture
def prepare(tmp_path, detect_dataset, monkeypatch):
    monkeypatch.setattr("dataset_fixer.convert.cache_root", lambda: tmp_path / "cache")
    ds = df.Dataset.open(detect_dataset, progress=False)

    def run(source=None, repeats=1, family=df.ModelTypes.RFDETR):
        cfg = df.TrainingConfig(extra_samples=source, extra_repeats=repeats)
        result = SimpleNamespace(selection=SimpleNamespace(family=family, task="detect"),
                                 config=cfg, dataset=ds, auxiliary_files={})
        prepared = prepare_data(result)
        assert len(ds._samples) == 6, "preparation mutated the real dataset"
        return prepared
    return run


@pytest.mark.parametrize("family", [df.ModelTypes.RFDETR, df.ModelTypes.YOLO])
def test_training_only_extras(prepare, tmp_path, family):
    """Negative pairs and ordinary labels enter only the prepared train split."""
    folder = tmp_path / "extra"
    images, labels = folder / "images", folder / "labels"
    images.mkdir(parents=True)
    labels.mkdir()
    for name in ("reef", "sand"):
        Image.new("RGB", (160, 120), name == "reef" and "pink" or "tan").save(images / (name + ".jpg"))
    label = labels / "reef.txt"
    label.write_text("0 .5 .5 .1 .1")
    (labels / "sand.txt").touch()
    base = prepare(family=family)
    a = prepare(folder, family=family)
    assert a.split_statistics["train"]["images"] == 6 and a.split_statistics["train"]["instances"] == 6
    assert a.split_statistics["val"] == base.split_statistics["val"]
    assert prepare(folder, family=family).reused
    label.write_text("1 .5 .5 .1 .1")
    assert prepare(folder, family=family).location != a.location
    pairs = [(images / "reef.jpg", label), (images / "sand.jpg", None)]
    b = prepare(pairs, 2, family)
    assert b.split_statistics["train"]["images"] == 8
    assert sum(not p.read_text() for p in (b.location / "train/labels").rglob("*.txt")) == 2
    assert prepare(pairs, 1, family).location != b.location
    manifest = folder / "samples.json"
    manifest.write_text(json.dumps([["images/reef.jpg", "labels/reef.txt"], ["images/sand.jpg", None]]))
    assert prepare(manifest, 2, family).location == b.location
    assert prepare({"images": images, "labels": labels}, family=family).split_statistics == a.split_statistics
    assert base.split_statistics["train"]["images"] == 4


def test_reject_accidental_negatives(prepare, tmp_path, detect_dataset):
    """Missing labels, invalid classes and copies of validation images must fail."""
    image = tmp_path / "branch.png"
    Image.new("RGB", (160, 120), "tan").save(image)
    label = tmp_path / "lost.txt"
    with pytest.raises(FileNotFoundError):
        prepare([(image, label)])
    label.write_text("4 .5 .5 .1 .1")
    with pytest.raises(ValueError):
        prepare([(image, label)])
    image.write_bytes((detect_dataset / "val/images/val_0.jpg").read_bytes())
    with pytest.raises(ValueError, match="held-out"):
        prepare([(image, None)])
    with pytest.raises(ValueError):
        prepare([], 0)
