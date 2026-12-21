"""Verify the data examples offline. Regenerate the optional SAWIT fixture on demand."""

import argparse
from collections import Counter
from contextlib import chdir, redirect_stdout
from io import StringIO
from functools import partial
import json
import os
import shutil
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from PIL import Image

import data_usage
from previews import record
from usage import RECIPES, script

DOCS = Path(__file__).resolve().parent
EXAMPLES = DOCS / "examples" / "data"
FIGURES = Path(os.environ.get("FIXER_DATA_FIGURES", DOCS / "public/figures/data")).resolve()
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
    from dataset_fixer.public_examples import (
        CLASS_NAMES, SAWIT_COMMIT, SAWIT_LICENSE, SAWIT_REPOSITORY, _download, _raw_url,
    )
    from dataset_fixer.utils import sha256_file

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
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    ARCHIVE.with_name("SAWIT-LICENSE.txt").write_bytes(license_text)
    with ZipFile(ARCHIVE, "w") as archive:
        for path in sorted(root.rglob("*")):
            if path.is_file():
                archive.writestr(ZipInfo(path.as_posix()), path.read_bytes(), compress_type=ZIP_DEFLATED)


def run(name):
    source = EXAMPLES / f"{name}.py"
    print(f"Running {source.name}", flush=True)
    output = StringIO()
    with redirect_stdout(StringIO()) as logs:
        # Keep printed results separate from progress logs. Capture stdout for
        # pprint and dry-run export so mixed print calls retain their order.
        capture_stdout = name == "dry_run" or "import pprint" in source.read_text()
        direct = {} if capture_stdout else {"print": partial(print, file=output)}
        scope = run_path(str(source), init_globals=direct)
    if not direct:
        output = logs
    expected = source.with_suffix(".txt")
    if not EXECUTIONS[name]:
        # Reports are shown as images instead of the terminal's local file paths.
        lines = [line for line in output.getvalue().splitlines() if not line.startswith("Visualization: ")]
        record(f"data/{name}", "\n".join(lines))
        if expected.exists():
            assert "\n".join(lines) == expected.read_text().rstrip(), f"Sample output changed for {name}"
    EXECUTIONS[name] += 1
    return scope


def check_scripts():
    """Only the public input archive is present when a reader starts a data script."""
    for name in sorted(RECIPES):
        if not name.startswith("data/"):
            continue
        print(f"Checking standalone {name}", flush=True)
        with TemporaryDirectory() as working, chdir(working):
            with ZipFile(ARCHIVE) as archive:
                archive.extractall()
            program = compile(script(name), f"{name}.py", "exec")
            with redirect_stdout(StringIO()):
                exec(program, {"__name__": "__main__"})


def check_plot(filename, expected_size, publish):
    def check_size(image, size):
        # Font metrics affect the trimmed height of native chart reports.
        tolerance = 4 if filename in ("overview.png", "comparison.png", "annotations.png") else 0
        if filename in ("duplicate.png", "repair.png"):
            # The audit title sets the width on hosts with a wide default font.
            assert abs(image.width - size[0]) <= 105 and abs(image.height - size[1]) <= 4, image.size
            return
        if size[0] in (596, 644):
            # A single column can widen to fit the task name (semantic masks).
            assert abs(image.width - size[0]) <= 60 and abs(image.height - size[1]) <= 6, image.size
            return
        assert image.width == size[0] and abs(image.height - size[1]) <= tolerance, (filename, image.size, size)

    with Image.open(filename) as image:
        image.load()
        check_size(image, expected_size)
        low, high = image.convert("L").getextrema()
        assert high - low > 50, filename
        if publish is None:  # Additional input geometries have no published screenshots.
            return
        image = image.convert("RGB")
        if filename.startswith("tiles-") or filename in ("segment.png", "polo.png", "duplicate.png"):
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
    validation = run("validate")
    assert validation["issue"].value == "val"
    assert validation["dataset"].splits == ("train",)
    sample = run("inspect_samples")["sample"]
    assert sample.splits == ("train",)
    assert dataset.filter(gt_annotated=True).manifest["view"]["n"] == len(dataset._samples)
    check_plot("selection.png", (596, 2266), publish)
    if task == "detect":
        # Capture the same in-memory chart a notebook displays, using the native renderer.
        from dataset_fixer import static_rendering
        display = static_rendering.display_chart
        try:
            static_rendering.display_chart = lambda chart, destination: static_rendering.save_chart(chart, "annotations.png")
            run("visualize")
        finally:
            static_rendering.display_chart = display
        check_plot("annotations.png", (1828, 3008), publish)
    else:
        run("visualize")
    run("plot")
    check_plot("preview.png", (596, 2266), publish)
    overview_size = (2400, 2126)
    if task != "detect":
        # Exports already include a report. Dataset.report reuses it at its original size.
        with Image.open(dataset.location / "reports" / "plots.png") as report:
            overview_size = report.size
            assert report.width == 2400
    check_plot("overview.png", overview_size, publish)
    if task == "semantic_masks":
        assert dataset.format == "semantic_masks"
        return

    reopened = run("sources")["reopened"]
    assert reopened.image_dirs == dataset.image_dirs and reopened.task == dataset.task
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
    check_plot("detail.png", (596, 2158), publish)
    saved = run("export")["saved"]
    assert saved.training_ready and saved.data_yaml.is_file()
    assert len(saved.trace().samples) == 2 * len(groups)
    duplicates = run("duplicates")
    assert "Byte-identical images" in duplicates["issue"].message
    clean = duplicates["clean"]
    assert clean.validation_audit["counts_by_category"] == {"Resolved cross-split duplicate": 1}
    assert "kept" in clean.warnings[0] and "excluded" in clean.warnings[0]
    assert (Path("overlap/train/images") / duplicates["photo"].name).is_file()
    assert len(clean.trace().samples) == len(saved.trace().samples)
    if task == "detect":
        assert duplicates["photo"].name == "IMG-Bird-10.jpeg"
        check_plot("duplicate.png", (948, 1090), publish)
    comparison = run("report")["comparison"]
    assert sum(comparison.splits.images_before) == sum(comparison.splits.images_after) == 2 * len(groups)
    if task == "detect":
        assert comparison.splits.set_index("split").images_after.to_dict() == {"train": 6, "val": 6}
        check_plot("comparison.png", (2400, 3504), publish)
    else:
        with Image.open("comparison.png") as image:
            assert image.width == 2400 and image.height >= 1200
            image.verify()
    augmented = run("augment")["saved"]
    assert len(augmented.trace().samples) == 4 * len(groups)
    check_plot("augment.png", (596, 1452), publish)


def check(publish):
    from dataset_fixer import id, synthetic

    with ZipFile(ARCHIVE) as archive:
        archive.extractall()
    assert (Path("animals") / "LICENSE").read_bytes() == ARCHIVE.with_name("SAWIT-LICENSE.txt").read_bytes()
    run("cover")
    if publish:
        FIGURES.mkdir(parents=True, exist_ok=True)
    for frame in ("animal.jpg", "animal-annotated.jpg"):
        if publish:
            shutil.copyfile(frame, FIGURES / frame)
        with Image.open(FIGURES / frame) as image:
            assert image.size == (960, 600)
            image.verify()
    check_shared("detect", publish)
    data_usage.check_trace(run)
    data_usage.check_shared(run, "detect")
    invalid = run("api_invalid")
    assert invalid["issue"].value == 99
    assert invalid["partial"].validation_audit["skipped_count"] == 1
    assert invalid["corrected"].validation_audit["status"] == "passed"
    repair = run("api_repair")
    assert "self-intersecting" in repair["issue"].message
    audit = repair["audit"]
    assert audit["fixed_count"] == 1 and audit["skipped_count"] == 0
    shutil.copyfile(audit["visualization"], "repair.png")
    check_plot("repair.png", (1804, 1126), publish)
    # The same on-disk label must still fail validation after in-memory repair.
    from dataset_fixer import Dataset
    skipped = Dataset.open(repair["root"], task="segment", errors="skip")
    assert skipped.validation_audit["skipped_count"] == 1
    assert not skipped._samples[0].annotations and repair["result"]._samples[0].annotations
    points = run("filter_tiles")
    assert len(points["tiles"].trace().tiles) == 24
    assert points["labeled"].manifest["view"]["n"] == 12
    assert all(sample.annotations for sample in points["sample"]._samples)
    check_plot("points.png", (596, 2266), publish)
    run("tiles")
    for task in ("detect", "segment", "pose", "polo"):
        tiles = Dataset.open(f"tiles-{task}")
        assert tiles.task.value == task
        assert len(tiles.trace().tiles) == (35 if task == "detect" else 16)
        check_plot(f"tiles-{task}.png", (1828, 746), publish)
    pose = run("synthetic")["scenes"]
    assert pose.task.value == "pose" and len(pose.trace().samples) == 12
    check_plot("pose.png", (788, 1908), publish)
    run("views")
    check_plot("segment.png", (1596, 938), publish)
    check_plot("polo.png", (1596, 938), publish)
    held_out = run("identity")["held_out"]
    assert set(held_out.splits) == {"train", "test"}
    assert id.stats(held_out, by="clip_id").clips.sum() == 3
    check_plot("crops.png", (596, 2290), publish)
    sampled = run("sampling")["balanced"]
    assert set(sampled.splits) == {"train", "val"}
    portable = run("export_identity")["portable"]
    assert len(list((portable.location / "images").glob("*.png"))) == id.stats(held_out).samples.sum()
    formats = run("formats")
    assert "cannot be represented as one YOLO polygon" in formats["issue"].message
    exports = formats["exports"]
    assert exports["yolo"].data_yaml.is_file() and exports["semantic_masks"].mask_dirs
    masks = run("masks")["dataset"]
    assert masks.format == "semantic_masks"
    check_plot("masks.png", (644, 1524), publish)

    data_usage.check(run)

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
            data_usage.check_shared(run, task)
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
        check_scripts()


if __name__ == "__main__":
    main()
