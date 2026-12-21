"""Connect the public dataset methods to the scripts executed by check_data."""
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory


EXPORT = ("data/export",)
USAGE = {
    "DatasetValidationError": ("Find the label that prevents a dataset from loading.", "data/api_invalid", ()),
    "PolygonRepairConfig": ("Repair a self-intersection in a bird outline and inspect the new mask.", "data/api_repair", ()),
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
    "Dataset.filter": ("Keep only tiles containing a POLO label before sampling.", "data/filter_tiles", ()),
    "Dataset.add": ("Combine two overlapping selections into four distinct photos for review.", "data/api_add", ()),
    "Dataset.assert_trainable": ("Find a missing validation split before starting training.", "data/validate", ()),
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

EXPLANATIONS = {
    "data/open": (
        "The [task](/api/dataset/#task) is `detect`. The [class IDs](/api/dataset/#classes) "
        "map to frog, lizard and bird. All 12 photos belong to the [training split](/api/dataset/#splits). "
        "The [report](/api/dataset/#report) saves their counts and labeled examples to `overview.png`."
    ),
    "data/validate": (
        "The first [structural check](/api/dataset/#assert_trainable-backend) fails because the sample has "
        "no validation photos. Restricting [required_splits](/api/dataset/#assert_trainable-required_splits) "
        "to `train` checks the existing photos only. [Create a validation split](/exploration/split/#keep-groups-together) "
        "before evaluating a model."
    ),
    "data/api_invalid": (
        "[`Dataset.open`](/api/dataset/#open) rejects class 99. [Skipping the bad label](/api/dataset/#open-errors) "
        "leaves the bird in the photo without an annotation. The loader cannot guess the species. "
        "Restoring the original row with class 2 lets the final check pass."
    ),
    "data/api_repair": (
        "The first [open](/api/dataset/#open) rejects the crossing marked in orange. "
        "[Polygon repair](/api/dataset/#open-polygon_repair) turns every outline into a mask, "
        "closes narrow gaps and traces new polygons in memory. Inspect the green edge before exporting. "
        "Try replacing `polygon_repair=PolygonRepairConfig()` with [`errors=\"skip\"`](/api/dataset/#open-errors) "
        "to keep the photo without its label. [Compare the outcomes](/loading/validation/#fix-a-crossed-polygon)."
    ),
    "data/customize": (
        "The [marker color](/api/markerstyle/#color) sets the lime outlines. "
        "[Zoom](/api/dataset/#visualize-zoom) centers each crop on an animal and "
        "[`context_fraction`](/api/dataset/#visualize-context_fraction) keeps some background in view."
    ),
    "data/api_trace": (
        "The [summary](/api/datasettrace/#summary) follows 12 photos from the export back to the source. "
        "The first [dataset record](/api/datasettracenode/) describes the export. "
        "The first [sample](/api/sampletrace/) records one photo’s history. "
        "[`for_sample`](/api/datasettrace/#for_sample) finds the bird that moved from training to validation."
    ),
    "data/api_update": (
        "The printed [manifest path](/api/dataset/#manifest_path) points inside `animals-updated`. "
        "The original `animals-split` directory stays intact."
    ),
    "data/split": (
        "[`group_by`](/api/dataset/#split-group_by) uses the parent folder as the group name. "
        "Without grouping, every folder appears in both splits. With grouping, none does. Both plans use the same [seed](/api/dataset/#split-seed)."
    ),
    "data/identity": (
        "[`synthetic.identity`](/api/synthetic/identity/) crops each animal in every frame. "
        "Holding out [one clip](/api/dataset/#holdout-clip_id) leaves eight training crops and four test crops "
        "per animal. The image shows three test crops."
    ),
    "data/sampling": (
        "Each individual has two training clips and one validation clip. "
        "[`samples_per_epoch`](/api/dataset/#with_sampling-samples_per_epoch) controls how many crops "
        "the trainer draws. The stored counts stay the same."
    ),
    "data/api_coverage": (
        "Only `individual-0000` drops from two training clips to one. "
        "The [counts](/api/id/stats/) show that all three individuals still have a validation clip."
    ),
    "data/api_move_class": (
        "Grouping by [folder](/api/dataset/#move_images_with_classes-group_by) keeps each pair together. "
        "The plan puts four bird photos in `test` and leaves eight photos in `train`."
    ),
    "data/api_move_group": (
        "Each [group](/api/dataset/#move_n_groups-group_by) is one folder, so moving one group "
        "leaves ten training photos and puts two in validation."
    ),
    "data/api_birds": (
        "[Removing classes](/api/dataset/#remove_classes) leaves eight photos without labels. "
        "The [20% limit](/api/dataset/#rebalance_empty-max_empty_fraction) keeps just one of them "
        "alongside the four labeled birds."
    ),
    "data/api_rename": (
        "The mapping changes only the names. The printed [class table](/api/dataset/#classes) "
        "still assigns IDs 0, 1 and 2 to `FROG`, `LIZARD` and `BIRD`."
    ),
    "data/balance": (
        "Each photo contains one species. A [target](/api/dataset/#rebalance_classes-target) "
        "of three photos per species leaves nine training photos."
    ),
    "data/tile": (
        "Adjacent 256-pixel tiles [overlap](/api/dataset/#tile-overlap) by 64 pixels. "
        "The status reads `pending export` because [export](/api/dataset/#export) writes the crops."
    ),
    "data/augment": (
        "Keeping the [originals](/api/dataset/#augment-include_original) and one transformed copy per photo "
        "gives 24 images. The box follows the bird across the horizontal flip."
    ),
    "data/export": (
        "The new [YAML file](/api/dataset/#data_yaml) points to the training and validation splits. "
        "[`assert_trainable`](/api/dataset/#assert_trainable) checks both splits with "
        "[backend checks disabled](/api/dataset/#assert_trainable-backend). The final `True` confirms readiness."
    ),
    "data/formats": (
        "A single YOLO polygon cannot represent this shape. [Allowing a lossy export](/api/dataset/#export_formats-allow_lossy) "
        "writes the simplified polygons and derives the [masks](/api/dataset/#mask_dirs) from them. "
        "For exact masks, [export them directly](/exploration/export/#write-a-dataset-locally)."
    ),
    "data/report": (
        "The [comparison](/api/datasetcomparisonresult/) shows training falling from 12 to six photos "
        "while validation gains six. Both totals are 12."
    ),
    "data/visualize": (
        "[`visualize`](/api/dataset/#visualize) draws each bounding box and class name over its photo. "
        "Check that each outline encloses the animal named above it."
    ),
    "data/filter_tiles": (
        "Keeping [background tiles](/api/dataset/#tile-negative_tiles) gives 24 crops. "
        "[Filtering for labels](/api/dataset/#filter-gt_annotated) leaves 12. "
        "Change `True` to `False` to inspect the other 12 for animals cut off at the edges."
    ),
    "data/inspect_samples": (
        "The fixed [seed](/api/dataset/#sample-seed) selects the same three each time. "
        "The printed [classes](/api/dataset/#classes) identify the labels used in the preview."
    ),
    "data/api_add": (
        "The two [samples](/api/dataset/#sample) share two photos. "
        "[`add`](/api/dataset/#add) keeps each photo once, so the result contains four images."
    ),
    "data/api_task": (
        "[`Task.parse`](/api/task/#parse) resolves `boxes` to `detect`. "
        "The printed `True` confirms the loaded [task](/api/dataset/#task) matches."
    ),
    "data/synthetic": (
        "The [trace](/api/datasettrace/#samples) counts all 12 frames. With [boxes hidden](/api/markerstyle/#show_boxes), "
        "follow each pink line from yellow head to cyan tail where the animals overlap in the lower frame."
    ),
    "external/download": (
        "The download prepares four images per species. Opening the fixed directory confirms "
        "both [splits](/api/dataset/#splits), `train` and `val`."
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
