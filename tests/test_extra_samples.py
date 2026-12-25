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


@pytest.mark.parametrize("labeled", [False, True])
def test_native_hard_targets(detect_dataset, tmp_path, monkeypatch, labeled):
    from rfdetr.config import RFDETRSmallConfig, TrainConfig
    from dataset_fixer.training.backends import rfdetr_data_module
    from dataset_fixer.training.composite import TrackedTransform

    monkeypatch.setattr("dataset_fixer.convert.cache_root", lambda: tmp_path / "cache")
    ds = df.Dataset.open(detect_dataset, progress=False)
    Image.new("RGB", (40, 30), "red").save(tmp_path / "patch.png")
    records = [dict(image="patch.png", label=None, xyxy=[8, 6, 32, 24])]
    Image.new("RGB", (40, 30), "green").save(tmp_path / "crop.png")
    records.append(dict(records[0], image="crop.png", source_wh=[160, 120], crop_xyxy=[10, 5, 50, 35]))
    if labeled:
        (tmp_path / "animals.txt").write_text("1 0.1 0.1 0.1 0.1\n")
        for record in records:
            record["label"] = "animals.txt"
    path = tmp_path / "samples.json"
    path.write_text(json.dumps(records))
    result = SimpleNamespace(selection=SimpleNamespace(family=df.ModelTypes.RFDETR, task="detect"),
                             config=df.TrainingConfig(extra_samples=path, extra_repeats=3),
                             dataset=ds, auxiliary_files={})
    prepared = prepare_data(result)
    mc = RFDETRSmallConfig(resolution=96, num_classes=2)
    tc = TrainConfig(dataset_dir=str(prepared.location), dataset_file="yolo", num_workers=0,
                     batch_size=2, multi_scale=False, scale_jitter=False, aug_config={"HorizontalFlip": {"p": 1.0}})
    data = rfdetr_data_module(mc, tc, result._hard_targets)
    data.setup("fit")
    data.setup("fit")
    train = data._dataset_train
    wrapper = train._transforms
    assert isinstance(wrapper, TrackedTransform)
    assert len(wrapper.targets) == 6 and len(wrapper.backgrounds) == 4
    assert not isinstance(data._dataset_val._transforms, TrackedTransform)
    assert len(data._dataset_val) == 2
    for key, spec in wrapper.targets.items():
        pixels, target = train[train.ids.index(key)]
        assert pixels.shape == (3, 96, 96)
        assert target["image_id"].item() == key
        assert (target["labels"] >= 0).all()
        if labeled:
            assert 1 in target["labels"].tolist()
            assert len(target["labels"]) >= 1 + bool(spec.source_wh)
        else:
            assert bool(len(target["labels"])) == bool(spec.source_wh)
        assert all(len(target[name]) == len(target["labels"]) for name in ("boxes", "area", "iscrowd"))
    original = wrapper.transform
    attempts = []
    def discard_once(image, target):
        attempts.append(1)
        if len(attempts) == 1:
            target["labels"] = target["labels"][:-1]
            return image, target
        return original(image, target)
    wrapper.transform = discard_once
    _, target = train[train.ids.index(key)]
    assert len(attempts) == 2 and (target["labels"] >= 0).all()


def test_branch_scale_and_overlap():
    from dataset_fixer.training.composite import _paste

    base = Image.new("RGB", (320, 240), "blue")
    patch = Image.new("RGB", (50, 30), "red")
    assert _paste(base, (0, 0, 20, 10), patch, (160, 120), [[0, 0, 320, 240]]) is None
    image, (x, y, r, b), _ = _paste(base, (10, 5, 30, 15), patch, (160, 120), [[0, 0, 80, 240]])
    assert x >= 80 and (r-x, b-y) == (40, 20)
    assert image.getpixel((int(x+10), int(y+10)))[0] > 200
    assert image.crop((0, 0, 80, 240)).tobytes() == base.crop((0, 0, 80, 240)).tobytes()


def test_hard_negative_metadata_checks(prepare, tmp_path):
    image = tmp_path / "branch.png"
    Image.new("RGB", (40, 30), "red").save(image)
    row = dict(image=image, label=None, xyxy=[1, 2, 20, 24])
    for change in (dict(xyxy=[1, 2, 41, 5]), dict(source_wh=[160, 120]),
                   dict(source_wh=[160, 120], crop_xyxy=[1, 2, 43, 32])):
        with pytest.raises(ValueError):
            prepare([{**row, **change}])
    with pytest.raises(ValueError, match="RF-DETR"):
        prepare([row], family=df.ModelTypes.YOLO)


@pytest.mark.parametrize("mode", ["native", "letterbox", "rectangular"])
def test_startup_previews_with_repeated_hard_samples(mode, detect_dataset, tmp_path, monkeypatch):
    import albumentations as A
    from dataset_fixer.training.preview import publish_augmentation_preview
    from dataset_fixer.training.selection import select

    monkeypatch.setattr("dataset_fixer.convert.cache_root", lambda: tmp_path / "cache")
    ds = df.Dataset.open(detect_dataset, progress=False)
    frame, crop = tmp_path / "frame.png", tmp_path / "crop.png"
    Image.new("RGB", (160, 120), "tan").save(frame)
    Image.new("RGB", (40, 30), "green").save(crop)
    extras = [dict(image=frame, label=None, xyxy=[8, 6, 32, 24]),
              dict(image=crop, label=None, xyxy=[8, 6, 32, 24], source_wh=[160, 120], crop_xyxy=[10, 5, 50, 35])]
    from rfdetr.config import TrainConfig
    options = dict(resize_mode=mode, multi_scale=False, scale_jitter=False)
    if "uint8_transfer" in TrainConfig.model_fields:
        options["uint8_transfer"] = True
    cfg = df.TrainingConfig(extra_samples=extras, extra_repeats=3, augmentation_samples=3,
                            resolution=288, workers=0, backend_options=options)
    label = tmp_path / "animal.txt"
    label.write_text("1 0.1 0.1 0.1 0.1\n")
    extras[1]["label"] = label
    logged = {}
    result = SimpleNamespace(selection=select(ds, type=df.ModelTypes.RFDETR, config=cfg), dataset=ds,
                             config=cfg, auxiliary_files={}, output_dir=tmp_path, wandb_run=SimpleNamespace(log=logged.update))
    prepared = prepare_data(result)
    publish_augmentation_preview(result, [A.HorizontalFlip(p=1)])
    assert set(logged) == {"training/augmentations", "training/hard_samples"}
    for key in logged:
        with Image.open(result.auxiliary_files[key + ".png"]) as grid:
            grid.verify()
    assert result.prepared is prepared and prepared.split_statistics["train"]["images"] == 10
    assert len(result._hard_targets[0]) == 6 and len(ds._samples) == 6
    if options.get("uint8_transfer"):
        import torch
        from dataset_fixer.training.backends import rfdetr_configs, rfdetr_train_config, rfdetr_data_module
        variant, mc, opts = rfdetr_configs(result.selection, cfg, prepared, [A.HorizontalFlip(p=1)])
        tc = rfdetr_train_config(variant, dataset_dir=str(prepared.location), dataset_file="yolo", **opts)
        data = rfdetr_data_module(mc, tc, result._hard_targets)
        data.setup("fit")
        items = [data._dataset_train[i] for i in range(10)]
        assert all(image.dtype == torch.uint8 for image, _ in items)
        batch = data._collate_fn(items)
        assert batch[0].tensors.dtype == torch.uint8
        images, targets = data.transfer_batch_to_device(batch, torch.device("cpu"), 0)
        assert images.tensors.dtype == torch.float32 and len(targets) == 10


def test_labeled_composite_geometry_and_validation(prepare, tmp_path):
    from dataset_fixer.training.composite import _paste

    base = Image.new("RGB", (320, 240), "blue")
    patch = Image.new("RGB", (80, 60), "red")
    # Animal near the feathered edge must remain opaque and properly scaled.
    result, box, animals = _paste(base, (30, 20, 40, 30), patch, (160, 120), [], [[16, 8, 24, 16]])
    x, y = box[:2]
    assert animals == [[x-28, y-24, x-12, y-8]]
    assert result.getpixel((int(x-27), int(y-23)))[0] > 200
    outside = [[0, 0, 10, 10]]
    assert _paste(base, (30, 20, 40, 30), patch, (160, 120), [], outside) is None
    image, label = tmp_path / "patch.png", tmp_path / "patch.txt"
    patch.save(image)
    label.write_text("0 .05 .05 .05 .05")
    with pytest.raises(ValueError, match="outside the largest composite patch"):
        prepare([dict(image=image, label=label, xyxy=[30, 20, 40, 30],
                      source_wh=[160, 120], crop_xyxy=[0, 0, 80, 60])])


@pytest.mark.parametrize("positive,negative", [
    (-.1, 0), (1, 0), (.7, .3), (0, True), (float("nan"), .1), (0, "0.3"),
])
def test_invalid_extra_fractions(positive, negative):
    with pytest.raises(ValueError, match="fractions"):
        df.TrainingConfig(extra_samples="extras", extra_positive_fraction=positive, extra_negative_fraction=negative)


def test_fraction_config_requires_sample_source_and_no_repeats():
    with pytest.raises(ValueError, match="extra_samples"):
        df.TrainingConfig(extra_positive_fraction=.05)
    with pytest.raises(ValueError, match="extra_repeats"):
        df.TrainingConfig(extra_samples="extras", extra_repeats=3, extra_negative_fraction=.03)


def test_fractional_draws_and_epoch_seed():
    from collections import Counter
    from dataset_fixer.training.extras import EpochSampler

    pools = (range(1080), range(1080, 1150), range(1150, 1160))
    sampler = EpochSampler(pools, (.05, .03), 19, 2)
    assert sampler.counts == (1080, 59, 35)
    first, second = list(sampler), list(sampler)
    assert first != second
    assert sorted(i for i in first if i < 1080) == list(pools[0])
    assert len(set(first).intersection(pools[1])) == 59
    assert set(Counter(i for i in first if i >= 1150).values()) == {3, 4}
    sampler.set_epoch(1)
    assert list(sampler) == second
    aligned = EpochSampler(pools, (.05, .03), 19, 6)
    assert aligned.counts == (1082, 59, 35)
    assert len(list(aligned)) == len(aligned) == 1176


def test_fractional_training_loader(tmp_path, detect_dataset, monkeypatch):
    from dataset_fixer.training.backends import rfdetr_data_module
    from rfdetr.config import RFDETRSmallConfig, TrainConfig

    monkeypatch.setattr("dataset_fixer.convert.cache_root", lambda: tmp_path / "cache")
    ds = df.Dataset.open(detect_dataset, progress=False)
    label = tmp_path / "animal.txt"
    label.write_text("1 .8 .8 .1 .1")
    files = [tmp_path / f"{i}.png" for i in range(5)]
    for i, file in enumerate(files):
        Image.new("RGB", (160, 120), (10, 20, i)).save(file)
    positive = [(file, label) for file in files[:-1]]
    negative = dict(image=files[-1], label=label, xyxy=[8, 6, 32, 24])

    def make(source, **options):
        result = SimpleNamespace(selection=SimpleNamespace(family=df.ModelTypes.RFDETR, task="detect"),
                                 dataset=ds, auxiliary_files={},
                                 config=df.TrainingConfig(extra_samples=source, **options))
        prepare_data(result)
        return result

    with pytest.raises(ValueError, match="No negative"):
        make(positive, extra_negative_fraction=.2)
    with pytest.raises(ValueError, match="Positive extras"):
        make({"positive": [negative]}, extra_positive_fraction=.2)
    only = make([*positive, negative], extra_negative_fraction=.2)
    assert only.prepared.split_statistics["train"]["images"] == 5
    assert set(only._extra_mix.names.values()) == {"negative"}
    for source in ([*positive, negative], {"positive": positive, "negative": [negative]}):
        run = make(source, extra_positive_fraction=.25, extra_negative_fraction=.25)
        mc = RFDETRSmallConfig(resolution=96, num_classes=2)
        tc = TrainConfig(dataset_dir=str(run.prepared.location), dataset_file="yolo",
                         batch_size=2, num_workers=0, grad_accum_steps=1, multi_scale=False)
        data = rfdetr_data_module(mc, tc, run._hard_targets, run._extra_mix)
        data.setup("fit")
        loader = data.train_dataloader()
        assert len(loader) == 4 and len(data._dataset_val) == 2
        batches = list(loader.batch_sampler)
        names = [data._dataset_train.ids[i] for batch in batches for i in batch]
        assert len(names) == 8 and len(set(names)) == 7
        assert sum(key in data._dataset_train._transforms.targets for key in names) == 2
    assert len(ds._samples) == 6


def test_yolo_fractional_epochs(tmp_path, detect_dataset, monkeypatch):
    from pathlib import Path
    from ultralytics.data.build import InfiniteDataLoader
    from dataset_fixer.training.extras import mixed_yolo_trainer

    monkeypatch.setattr("dataset_fixer.convert.cache_root", lambda: tmp_path / "cache")
    ds = df.Dataset.open(detect_dataset, progress=False)
    images = [tmp_path / f"extra-{i}.png" for i in range(4)]
    for i, image in enumerate(images):
        Image.new("RGB", (160, 120), (i, 80, 120)).save(image)
    label = tmp_path / "animal.txt"
    label.write_text("0 .5 .5 .25 .25")
    cfg = df.TrainingConfig(extra_samples=[(f, label) for f in images[:3]] + [(images[-1], None)],
                            extra_positive_fraction=.25, extra_negative_fraction=.25)
    result = SimpleNamespace(selection=SimpleNamespace(family=df.ModelTypes.YOLO, task="detect"),
                             config=cfg, dataset=ds, auxiliary_files={})
    root = prepare_data(result).location / "train/images"

    class Files(list):
        @property
        def im_files(self):
            return self

    class Trainer:
        args = SimpleNamespace(rect=False)

        def get_dataloader(self, dataset_path, batch_size, rank, mode):
            paths = Files(sorted(str(p) for p in Path(dataset_path).rglob("*") if p.is_file()))
            return InfiniteDataLoader(paths, batch_size=batch_size)

    loader = mixed_yolo_trainer(Trainer, result._extra_mix)().get_dataloader(root, 2)
    assert len(loader) == 4
    for _ in range(2):
        names = [Path(p).name for batch in loader for p in batch]
        assert len(names) == 8 and len(set(names)) == 7
        assert sum(name.startswith("extra-") for name in names) == 4
        assert sum(name.endswith("-3-0.png") for name in names) == 2


def test_positive_retains_selected_animal_after_reordering():
    import torch
    from dataset_fixer.training.composite import TrackedTarget, TrackedTransform

    attempts = []

    def transform(image, target):
        attempts.append(target["labels"].tolist())
        if len(attempts) == 1:  # Only the other shark survived.
            target["labels"] = target["labels"][1:]
        return image, target

    ds = SimpleNamespace(ids=[7], coco=SimpleNamespace(imgs={7: {"file_name": "a.jpg"}}),
                         _transforms=transform)
    box = (10., 10., 20., 20.)
    spec = TrackedTarget.parse({"target_index": 1, "image": "a.jpg"}, 50, 50,
                               [None, SimpleNamespace(bbox=box, class_id=0)])
    wrapper = TrackedTransform(ds, {"a.jpg": spec}, set())
    target = dict(image_id=torch.tensor(7), labels=torch.tensor([0, 0]),
                  boxes=torch.tensor([box, (30., 30., 40., 40.)]))
    _, out = wrapper(None, target)
    assert attempts == [[-1, 0], [-1, 0]]
    assert out["labels"].tolist() == target["labels"].tolist() == [0, 0]
    assert out["boxes"].equal(target["boxes"])
    wrapper.transform = lambda image, t: (image, dict(t, labels=t["labels"][1:]))
    with pytest.raises(ValueError, match="32 attempts"):
        wrapper(None, target)
    with pytest.raises(ValueError, match="uniquely"):
        wrapper(None, dict(target, boxes=torch.tensor([box, box])))


@pytest.mark.parametrize("index", [-1, 1, True, None])
def test_invalid_positive_index(prepare, tmp_path, index):
    image, label = tmp_path / "animal.png", tmp_path / "animal.txt"
    Image.new("RGB", (100, 100)).save(image)
    label.write_text("0 .25 .5 .1 .1\n")
    with pytest.raises(ValueError, match="target_index"):
        prepare([dict(image=image, label=label, target_index=index)])
