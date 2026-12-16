"""Verify the data examples offline. Regenerate the optional SAWIT fixture on demand."""

import argparse
from collections import Counter
from contextlib import chdir, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from PIL import Image

DOCS = Path(__file__).resolve().parent
EXAMPLES = DOCS / "examples" / "data"
FIGURES = DOCS / "public" / "figures" / "data"
ARCHIVE = DOCS / "public" / "data" / "animals.zip"
EXECUTIONS = Counter()
GROUPS = {
    "bird-a": ("Bird-01", "Bird-02"),
    "bird-b": ("Bird-10", "Bird-11"),
    "frog-a": ("Frog-01", "Frog-02"),
    "frog-b": ("Frog-05", "Frog-06"),
    "lizard-a": ("Liz-04", "Liz-05"),
    "lizard-b": ("Liz-33", "Liz-34"),
}


def refresh_data(cache):
    """Keep the upstream test frames in pairs and their YOLO annotations unchanged."""
    import yaml
    from dataset_fixer import Dataset, MarkerStyle
    from dataset_fixer.public_examples import (
        CLASS_NAMES, SAWIT_COMMIT, SAWIT_LICENSE, SAWIT_REPOSITORY, _download, _raw_url,
    )
    from dataset_fixer.utils import sha256_file
    from dataset_fixer.visualization import render_annotated_sample

    source = {
        "dataset": "SAWIT",
        "citation": "Nguyen et al. (2023), https://doi.org/10.1007/s11042-023-16673-3",
        "repository": SAWIT_REPOSITORY,
        "commit": SAWIT_COMMIT,
        "license": SAWIT_LICENSE,
        "selection": "Six example pairs from the test set. Folder names are tutorial groups.",
        "changes": "Images reduced to 640 pixels wide. Normalized YOLO labels unchanged.",
        "original_sha256": {},
    }
    root = Path("animals")
    root.mkdir()
    (root / "data.yaml").write_text(yaml.safe_dump({
        "name": "animals", "train": "train/images", "names": CLASS_NAMES[:3],
    }))
    _download(_raw_url("LICENSE"), cache / "UPSTREAM_LICENSE")
    license_text = (cache / "UPSTREAM_LICENSE").read_bytes()
    (root / "LICENSE").write_bytes(license_text)
    for group, frames in GROUPS.items():
        images = root / "train" / "images" / group
        labels = root / "train" / "labels" / group
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for frame in frames:
            photo = cache / "upstream" / "images" / f"IMG-{frame}.jpeg"
            label = cache / "upstream" / "labels" / f"IMG-{frame}.txt"
            _download(_raw_url(f"data/images/test/{photo.name}"), photo)
            _download(_raw_url(f"data/labels/YOLO_format/test/{label.name}"), label)
            for path in (photo, label):
                source["original_sha256"][path.name] = sha256_file(path)
            with Image.open(photo) as image:
                image.thumbnail((640, 640), Image.Resampling.LANCZOS)
                image.save(images / photo.name, quality=86, optimize=True)
            (labels / label.name).write_bytes(label.read_bytes())
    (root / "SOURCE.json").write_text(json.dumps(source, indent=2) + "\n")
    dataset = Dataset.open(root, progress=False, workers=1)
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    ARCHIVE.with_name("SAWIT-LICENSE.txt").write_bytes(license_text)
    with ZipFile(ARCHIVE, "w") as archive:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                archive.writestr(ZipInfo(path.as_posix()), path.read_bytes(), compress_type=ZIP_DEFLATED)

    # Render the official box on a full-resolution crop using the same painter as Dataset.visualize.
    hero = next(s for s in dataset._samples if s.image_path.name == "IMG-Bird-10.jpeg")
    FIGURES.mkdir(parents=True, exist_ok=True)
    with Image.open(cache / "upstream" / "images" / hero.image_path.name) as image:
        for annotated in (False, True):
            preview = render_annotated_sample(
                hero, dataset.task, dataset._metadata, image=image, resize_to=image.size,
                markers=MarkerStyle(color="#d5ff43", show_boxes=annotated, label_size=34),
                line_width=5, outline_width=5,
            )
            filename = "animal-annotated.jpg" if annotated else "animal.jpg"
            preview.crop((320, 150, 1280, 750)).save(FIGURES / filename, quality=92, optimize=True)


def run(name):
    source = EXAMPLES / f"{name}.py"
    print(f"Running {source.name}", flush=True)
    with redirect_stdout(StringIO()) as output:
        scope = run_path(str(source))
    expected = source.with_suffix(".txt")
    if expected.exists() and not EXECUTIONS[name]:
        assert output.getvalue() == expected.read_text(), f"Sample output changed for {name}"
    EXECUTIONS[name] += 1
    return scope


def check_plot(filename, expected_size, publish):
    def check_size(image, size):
        # Text trimming gives the overview one extra row on Linux vs macOS.
        tolerance = 1 if filename == "overview.png" else 0
        assert image.width == size[0] and abs(image.height - size[1]) <= tolerance, (filename, image.size, size)

    with Image.open(filename) as image:
        image.load()
        check_size(image, expected_size)
        low, high = image.convert("L").getextrema()
        assert high - low > 50, filename
        if publish is None:  # Additional input geometries have no published screenshots.
            return
        image = image.convert("RGB")
        image.thumbnail((1152, 1152), Image.Resampling.LANCZOS)
        if publish:
            image.save(FIGURES / filename, optimize=True)
        with Image.open(FIGURES / filename) as figure:
            check_size(figure, image.size)
            figure.verify()


def check_shared(task, publish=None):
    dataset = run("open")["dataset"]
    assert dataset.task.value == ("segment" if task == "semantic_masks" else task)
    assert dataset.splits == ("train",)
    if task == "detect":
        assert dataset.classes == {0: "frog", 1: "lizard", 2: "bird"}
        assert len(dataset._samples) == 12
        assert {
            (sample.image_path.parent.name, sample.image_path.name):
                [dataset.classes[box.class_id] for box in sample.annotations]
            for sample in dataset._samples
        } == {
            (group, f"IMG-{frame}.jpeg"): [group.split("-")[0]]
            for group, frames in GROUPS.items() for frame in frames
        }
    audit = run("validate")["audit"]
    assert audit["status"] == "passed"
    sample = run("inspect_samples")["sample"]
    assert sample.splits == ("train",)
    run("plot")
    check_plot("preview.png", (1828, 782), publish)
    run("report")
    overview_size = (1440, 1358)
    if task != "detect":
        # Exports already include a report. Dataset.report reuses it at its original size.
        with Image.open(dataset.location / "reports" / "plots.png") as report:
            overview_size = report.size
            assert report.width == 2400
    check_plot("overview.png", overview_size, publish)
    if task == "semantic_masks":
        assert dataset.format == "semantic_masks"
        return

    groups = run("split")["groups"]
    assert {g["split"] for g in groups.values()} == {"train", "val"}
    assert all(group["size"] == 2 for group in groups.values())
    step = run("tile")["step"]
    assert step["settings"]["tile_size"] == 256
    plan = run("dry_run")["planned"]
    assert [step["operation"] for step in plan.history[-2:]] == ["split", "tile"]
    assert not Path("animal-tiles").exists()
    balanced = run("balance")["balanced"]
    assert balanced.history[-1]["settings"]["target"] == 3
    run("customize")
    check_plot("detail.png", (1828, 746), publish)
    saved = run("export")["saved"]
    assert saved.training_ready and saved.data_yaml.is_file()
    assert len(saved.trace().samples) == 2 * len(groups)
    augmented = run("augment")["saved"]
    assert len(augmented.trace().samples) == 4 * len(groups)


def check(publish):
    from dataset_fixer import id, synthetic

    with ZipFile(ARCHIVE) as archive:
        archive.extractall()
    assert (Path("animals") / "LICENSE").read_bytes() == ARCHIVE.with_name("SAWIT-LICENSE.txt").read_bytes()
    for frame in ("animal.jpg", "animal-annotated.jpg"):
        with Image.open(FIGURES / frame) as image:
            assert image.size == (960, 600)
            image.verify()
    check_shared("detect", publish)
    pose = run("synthetic")["scenes"]
    assert pose.task.value == "pose"
    check_plot("pose.png", (1596, 974), publish)
    run("views")
    check_plot("segment.png", (1596, 938), publish)
    check_plot("polo.png", (1596, 938), publish)
    held_out = run("identity")["held_out"]
    assert set(held_out.splits) == {"train", "test"}
    assert id.stats(held_out, by="clip_id").clips.sum() == 3
    check_plot("crops.png", (1828, 790), publish)
    sampled = run("sampling")["balanced"]
    assert set(sampled.splits) == {"train", "val"}
    portable = run("export_identity")["portable"]
    assert len(list((portable.location / "images").glob("*.png"))) == id.stats(held_out).samples.sum()
    exports = run("formats")["exports"]
    assert exports["yolo"].data_yaml.is_file() and exports["semantic_masks"].mask_dirs
    masks = run("masks")["dataset"]
    assert masks.format == "semantic_masks"
    check_plot("masks.png", (1212, 782), publish)

    # Exercise the exact same snippets on other input geometries. Use small independent
    # clips as groups so the split and export examples cover both sides of each pair.
    for task in ("pose", "polo", "segment", "semantic_masks"):
        print(f"Testing {task}", flush=True)
        with TemporaryDirectory() as working, chdir(working):
            # This population has connected silhouettes representable by one YOLO
            # polygon each, so all four training frames can be augmented losslessly.
            scenes = synthetic.generate(
                task="segment" if task == "semantic_masks" else task,
                individuals=1, clips=2, frames_per_clip=2, size=(384, 288),
                seed=1, individual_scale=1.5, augmentations=[], progress=False,
            )
            with redirect_stdout(StringIO()):
                scenes.export(
                    destination="animals", format="semantic_masks" if task == "semantic_masks" else "yolo",
                    visualize=False, progress=False,
                )
            check_shared(task)
    missing = {path.stem for path in EXAMPLES.glob("*.py")} - EXECUTIONS.keys()
    assert not missing, f"Untested examples: {sorted(missing)}"
    print(f"Verified {len(EXECUTIONS)} examples in {EXECUTIONS.total()} runs "
          "across detection, segmentation, semantic masks, pose, POLO and ID.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-data", type=Path, metavar="CACHE",
                        help="Download the pinned SAWIT selection into CACHE and recreate animals.zip")
    parser.add_argument("--figures", action="store_true", help="Refresh the static guide figures")
    args = parser.parse_args()
    cache = args.refresh_data.resolve() if args.refresh_data else None
    with TemporaryDirectory(prefix="fixer-data-") as working, chdir(working):
        os.environ.update(DATASET_FIXER_CACHE_DIR=str(Path.cwd() / "cache"), NO_ALBUMENTATIONS_UPDATE="1")
        if cache:
            with TemporaryDirectory(dir=working) as staging, chdir(staging):
                refresh_data(cache)
        check(args.figures)


if __name__ == "__main__":
    main()
