"""Connect the public dataset methods to the scripts executed by check_data."""
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory


EXPORT = ("data/export",)
USAGE = {
    "MarkerStyle": ("Zoom in and check the lime outlines against each animal.", "data/customize", ()),
    "Dataset.open": ("Find out which animals are labeled and how the photos are split.", "data/open", ()),
    "Dataset.trace": ("Find the original path of a bird photo after splitting.", "data/api_trace", EXPORT),
    "Dataset.update": ("Refresh the reports in a separate copy of the exported dataset.", "data/api_update", EXPORT),
    "Dataset.split": ("Keep both photos from each folder in the same split.", "data/split", ()),
    "Dataset.holdout": ("Reserve a complete clip to test identification on unseen frames.", "data/identity", ()),
    "Dataset.with_sampling": ("Draw 128 training crops per epoch while balancing individuals and clips.", "data/sampling", ()),
    "Dataset.limit_coverage": ("Limit one animal to a single training clip and check its validation coverage.", "data/api_coverage", ()),
    "Dataset.move_images_with_classes": ("Set aside the two bird folders to inspect them separately.", "data/api_move_class", ()),
    "Dataset.move_n_groups": ("Move one pair of training photos to validation.", "data/api_move_group", ()),
    "Dataset.remove_classes": ("Prepare a bird detector by removing the frog and lizard labels.", "data/api_birds", ()),
    "Dataset.rename_classes": ("Match a label list that uses uppercase names while retaining the class IDs.", "data/api_rename", ()),
    "Dataset.rebalance_classes": ("Keep three training images per class.", "data/balance", ()),
    "Dataset.rebalance_empty": ("Keep four bird photos and just one photo without birds.", "data/api_birds", ()),
    "Dataset.tile": ("Plan overlapping tiles and leave out tiles without animals.", "data/tile", ()),
    "Dataset.augment": ("Flip a copy of each photo, adjust its lighting and check that the box follows the bird.", "data/augment", ()),
    "Dataset.export": ("Save the grouped split and find its training configuration.", "data/export", ()),
    "Dataset.export_formats": ("Write polygons and foreground masks from the same three frames.", "data/formats", ()),
    "Dataset.report": ("Save a chart of the label counts alongside annotated photos.", "data/open", ()),
    "Dataset.compare": ("Verify that six photos moved to validation and none were lost.", "data/report", EXPORT),
    "Dataset.visualize": ("Check the labeled animals on all 12 training photos.", "data/visualize", ()),
    "Dataset.sample": ("Pick three labeled photos for a repeatable visual check.", "data/inspect_samples", ()),
    "Dataset.filter": ("Exclude photos without labels before choosing a sample.", "data/inspect_samples", ()),
    "Dataset.add": ("Combine two overlapping selections into four distinct photos for review.", "data/api_add", ()),
    "Dataset.assert_trainable": ("Check the exported splits before starting training.", "data/export", ()),
    "DatasetTrace.for_sample": ("Trace a validation photo by its filename.", "data/api_trace", EXPORT),
    "DatasetTrace.summary": ("Review the source folders and sample counts behind the split.", "data/api_trace", EXPORT),
    "Task.parse": ("Check whether the task named “boxes” matches the loaded labels.", "data/api_task", ()),
    "synthetic.generate": ("Generate three clips and check the head and tail markers.", "data/synthetic", ()),
    "synthetic.identity": ("Crop individual animals from video frames and reserve one clip for testing.", "data/identity", ()),
    "public_examples.download_sawit_examples": (
        "Download four full-resolution images per species from SAWIT and open the prepared split.",
        "external/download", (),
    ),
}


def check_classes(run, expected_birds, expected_negatives):
    review = run("api_move_class")["review"]
    assert sum(sample.split == "test" for sample in review._samples) == expected_birds
    result = run("api_birds")["saved"]
    assert result.classes == {0: "bird"}
    assert len(result._samples) == expected_birds + expected_negatives
    assert sum(not sample.annotations for sample in result._samples) == expected_negatives


def check_shared(run, task):
    import yaml

    selection = run("api_add")
    combined = [sample.image_path for sample in selection["review"]._samples]
    paths = [sample.image_path for name in ("first", "second") for sample in selection[name]._samples]
    assert combined == list(dict.fromkeys(paths))
    if task == "detect":
        assert len(combined) == 4
    task_check = run("api_task")
    assert (task_check["dataset"].task == task_check["expected"]) == (task == "detect")
    if task == "semantic_masks":
        return
    renamed = run("api_rename")
    assert renamed["standardized"].classes == {i: name.upper() for i, name in renamed["dataset"].classes.items()}
    planned = run("api_move_group")["planned"]
    assert [sample.split for sample in planned._samples].count("val") == 2
    updated = run("api_update")["updated"]
    assert updated.manifest_path.is_file() and updated.location == Path("animals-updated").resolve()
    if task == "detect":
        check_classes(run, 4, 1)
        return

    # The generated clips contain a single class. Give the two clips distinct
    # class IDs in a temporary training set to exercise the class-specific scripts
    # with real keypoints, polygons and point radii as well as boxes.
    from shutil import copytree
    source = Path("animals").resolve()
    with TemporaryDirectory() as working, chdir(working):
        copytree(source / "train", "animals/train")
        layout = yaml.safe_load((source / "data.yaml").read_text())
        layout["names"] = ["frog", "lizard", "bird"]
        for field in ("kpt_names", "skeleton", "radii"):
            if field in layout:
                layout[field] = {i: layout[field][0] for i in range(3)}
        Path("animals/data.yaml").write_text(yaml.safe_dump(layout))
        for label in Path("animals/train/labels/clip-0001").glob("*.txt"):
            label.write_text("2 " + label.read_text().split(" ", 1)[1])
        check_classes(run, 2, 0)


def check(run):
    counts = run("api_coverage")["counts"].set_index(["identity_id", "split"])
    assert counts.at[("individual-0000", "train"), "clips"] == 1
    assert counts.at[("individual-0001", "train"), "clips"] == 2
    assert counts.xs("val", level="split").clips.eq(1).all()


def check_trace(run):
    record = run("api_trace")["record"]
    assert record.output_image == "val/images/bird-b/IMG-Bird-10.jpeg"
    assert record.resolved_original_image == Path("animals/train/images/bird-b/IMG-Bird-10.jpeg").resolve()
