# dataset-fixer

[![CI](https://github.com/mooch443/dataset-fixer/actions/workflows/ci.yml/badge.svg)](https://github.com/mooch443/dataset-fixer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **AI-generation disclosure:** This project is largely AI-generated. Its
> architecture, implementation, tests, and documentation were produced with
> substantial assistance from OpenAI's Codex under human direction and review.
> Users should independently validate behavior for their datasets and research
> workflows.

`dataset-fixer` loads YOLO or COCO datasets, validates them immediately, and
writes safe, reproducible YOLO derivatives for detection, segmentation, pose,
and POLO point-localization tasks.

The optional [`dataset_fixer.id` module](docs/identification.md) trains individual-identification models with lazy image/NPZ sources, clip/tracklet diversity policies, enrollment galleries, and calibrated unknown rejection. Install it with `pip install 'dataset-fixer[id]'`.

```python
from dataset_fixer import Dataset

dataset = Dataset.open("/datasets/orchard", task="polo")
split = dataset.split({"train": 0.75, "val": 0.25}, seed=42)
clean = split.remove_classes(["damaged"])
tiled = clean.tile(mode="coverage", tile_size=480)
exported = tiled.export(destination="/datasets/orchard_ready")

print(tiled)               # virtual pipeline; nothing has been written
print(exported.location)
print(exported.data_yaml)
```

`split()`, `move_images_with_classes()`, `move_n_groups()`, `remove_classes()`, `rebalance_classes()`, `rebalance_empty()`, `augment()`, and `tile()` are immutable
in-memory planning operations. Only `export()` writes files. Export validates
before atomic publication, records every effective setting and tool/environment
version, and maps each output image back to its parent and ultimate original in
the compressed `reports/lineage.json.gz` index.

## Unified training

`train()` uses native Ultralytics, RF-DETR, or nnU-Net trainers behind one
interface. The task is inferred from the validated dataset; incompatible task
overrides fail before training. Available YOLO versions/sizes come from the
installed Ultralytics model catalogue.

The RF-DETR adapter gives its private COCO evaluation annotations positive IDs
when its YOLO loader generates ID `0` (reserved by COCO for unmatched detections).
This protects pose validation and best-checkpoint selection without changing
source files, the caller's `Dataset` or metadata, class IDs, or image IDs.
YOLO and nnU-Net training do not use this adapter.

RF-DETR prediction and post-training evaluation automatically call native
`optimize_for_inference(compile=False)`, using FP16 on CUDA and FP32 on CPU or
explicitly selected MPS devices. Optimization is cached per model, resolution,
and device; predictions run with gradients disabled. The native inference copy
is optimized without JIT tracing startup costs, and training/checkpoint weights
remain unchanged. The adapter also supplies the model config to RF-DETR 1.8.3's
inference context so optimized pose outputs remain keypoints, not masks.
RF-DETR pose uncertainty fusion produces nonnegative ranking scores that can
exceed 1. Evaluation and prediction caches retain those native values and their
ordering; they are not clipped or treated as probabilities. Other prediction
outputs retain their probability validation, and negative/non-finite scores
remain invalid.

```python
import dataset_fixer as df

dataset = df.Dataset.open("/datasets/poses.zip")
result = df.train(dataset, type=df.ModelTypes.YOLO, version=26, s="s")
# Announces yolo26s-pose.pt for a pose dataset.
```

Use a managed session to include evaluation in the same W&B run and ensure
publication also runs after errors. `CheckpointConfig()` keeps best weights
and resumable latest state, and publishes after each epoch. A backup directory
adds a verified atomic filesystem copy. W&B is opt-in; login remains the
caller's responsibility.

```python
settings = df.TrainingConfig(resolution=1296, epochs=50, batch_size=14)
with df.TrainingSession(
    wandb=df.WandbConfig(project="wolf-poses"),
    checkpointing=df.CheckpointConfig(backup_dir="/content/drive/MyDrive/models"),
    disconnect="after_safe",  # optional, Colab only; default is False
) as session:
    result = df.train(dataset, type=df.ModelTypes.RFDETR, config=settings, session=session)
    evaluation = result.evaluate(samples=32, plots=6)
```

`result.model`, `result.best_weights`, `result.resumable_checkpoint`, and
`result.bundle` expose the local outputs; `result.wandb_bundle` is the upload.
Failed publication preserves local files
and keeps Colab connected; `session.finish()` retries without retraining.
Normal interruptions finalize too. Abrupt runtime loss can recover only
already-published epochs. Disconnect requires confirmation from every
configured persistent destination and waits 30 seconds before unassigning.
Training/evaluation failures print their original traceback before finalization
and disconnect. W&B's summary records `session_failed`, `failure_type`,
`failure_message`, and the bundled `failure.txt` report, so a safely uploaded
checkpoint is not mistaken for successful evaluation.

Checkpoint bundles already use lossless ZIP compression. W&B receives the best
weights without optimizer/scaler/scheduler state by default. These support
inference and `weights=` initialization, including a different compatible
resolution. Local bundles and configured filesystem backups keep both best
weights and the latest full state for `resume=`. Without a filesystem backup,
the default W&B upload supports a new run, not exact continuation after runtime
loss. Use `CheckpointConfig(wandb_contents="full")` to keep full resume state in
W&B too. Until a best checkpoint exists, W&B receives available recovery state.
Checkpoint copies retain the original weight values, precision, and model
metadata; native checkpoint files are never stripped in place.

To upload to W&B only when the native trainer selects a new best during training:

```python
checkpointing = df.CheckpointConfig(backup_dir=BACKUP_DIR, wandb_upload="best")
```

`wandb_contents="best"` controls the payload; `wandb_upload="best"` controls the
trigger. Full backups continue at `every_n_epochs` (default 1), and a new best
publishes immediately even between scheduled epochs. Failed best uploads remain
pending and retry. Finalization still publishes the final evaluation/error
report bundle, even when the best weights have not changed. The default
`wandb_upload="interval"` preserves periodic uploads.

`CheckpointConfig(keep_wandb_versions=1)` is the training default: after the
replacement is confirmed uploaded and any configured backup is verified, older
checkpoint artifacts from that same run are deleted. Set it to a larger count,
or `None` to preserve every version. Other runs/artifact collections and native
checkpoint files are not pruned. Artifacts with manually assigned/protected
aliases are preserved with a warning if W&B refuses deletion.

Cleanup failures do not invalidate a confirmed upload or block safe disconnect.
Cleanup is retried at subsequent publication and finalization; a later
`session.finish()` also retries it without uploading the same bundle again.
W&B storage reclamation follows its own artifact deletion/garbage-collection
schedule.

To initialize a **new** run from a finished run, use `weights=` with its W&B
run reference, bundle ZIP, or local checkpoint. It resets optimizer/scheduler
state and records the parent artifact and checksum. Resolution may change if
the architecture supports it (RF-DETR pose requires multiples of 24).
`resume=` is separate and requires optimizer state; it cannot be combined
with `weights=` or a resolution change.

```python
result = df.train(dataset, weights="wandb:entity/project/run-id",
                  config=df.TrainingConfig(resolution=1536, epochs=20))
```

The standard installation continues to include Ultralytics and nnU-Net.
Install `dataset-fixer[rfdetr,roboflow]` to add RF-DETR and Roboflow
downloads. `Dataset.open("roboflow:workspace/project/5")` downloads and validates
a pinned YOLO export, caches completed downloads, and retains pose metadata.

YOLO loading reads and validates images/labels in parallel (eight readers by
default; `workers=1` is sequential). Pixel decoding and EXIF orientation checks
are retained. Missing split paths from relocated exports, such as
`../train/images` or `/old/export/train/images`, fall back to the local split
suffix with a warning. Existing paths take precedence; ambiguous or missing
fallbacks still fail. The source YAML is not rewritten.

To resolve byte-identical images appearing in different splits, provide an
ordered hierarchy:

```python
dataset = df.Dataset.open(
    DATASET_SOURCE,
    workers=8,
    duplicate_splits=("train", "val", "test"),
)
```

This enables content hashing automatically and keeps each duplicate group in
the highest-priority split where it already exists. A validation/test conflict
without a training copy stays in validation. Rank all three splits once;
`valid` and `validation` are aliases for `val`. Copies within the winning split
are retained. Copies in other splits are excluded in memory and from subsequent
exports/training preparation. Source files stay intact. `dataset.warnings`
records every retained/excluded path and the priority; `dataset.validation_audit`
records the policy and fix count. Other validation errors still fail. With no
hierarchy, the existing strict validation behavior is unchanged.
Authentication uses `ROBOFLOW_API_KEY` from the environment or Colab Secrets,
or the SDK's existing authentication.

Keep augmentation configuration separate from run settings, then pass the
same object to `dataset.visualize()` and `train()`:

```python
augmentations = {"Affine": {"rotate": (-20, 20), "p": 0.5}}
dataset.visualize(augmentations=augmentations, type=df.ModelTypes.RFDETR,
                  config=settings, samples=3)
```

`dataset.visualize()` replaces the standalone augmentation-preview function.
Without model or training arguments it shows the original annotations. Supplying
`weights`, `augmentations`, `config`, or backend selectors enables paired native
augmented-image / training-target panels. `weights` accepts a W&B run reference,
a local checkpoint or model bundle, or an existing `df.Model`; it uses the same
resolver and download cache as model loading and training:

```python
style = df.MarkerStyle(
    radius=5, shape="circle", color="#ff00ff", fill=False,
    keypoint_colors={0: "cyan", "nose": "yellow"},
    show_boxes=False, show_keypoints=True, show_skeleton=True,
    show_labels=True, label_size=12,
)
dataset.visualize(
    weights=weights,  # "wandb:entity/project/run-id", "/models/best.pt", or df.Model
    augmentations=augmentations,
    config=settings,
    split="train", samples=6, seed=42, columns=2, panel_size=3,
    zoom=True, context_fraction=0.2, minimum_context=100,
    markers=style, line_width=2, outline_width=4, outline_alpha=0.9,
    label_fn=lambda path: path.stem,
)
```

All existing visualization arguments work in both modes, including `samples=None`,
`split=None`, label callbacks, output formats, and `show=False`. `split` selects
the source pool; preview mode applies the native **training** transforms to that
pool, including when selecting validation or test images. Mixing/mosaic stays
within that pool. Callbacks receive the original source image path (the anchor
image for mixed samples). `seed` controls sampling and augmentation, overriding
`config.seed` for this preview without changing the supplied config or caller's
random state. A checkpoint's input resolution is used when available and not
overridden in `config`. Model weights select the backend/geometry; previews do
not run predictions or update weights.

`MarkerStyle` is the single annotation style across datasets, predictions,
comparison reports, and augmentation previews. Pass the same object to other
`visualize(markers=style)` calls, or to report/export/tiling options with
`visualize_kwargs={"markers": style}`. Shapes are `"circle"`, `"square"`,
`"diamond"`, and `"cross"`; keypoint colours accept zero-based indices or names.
Marker radius and font size are measured after zoom/resize in contact sheets.
Skeletons use dataset metadata and omit invisible keypoints. Report renders
use the same style in their raster's pixel coordinates.

Previews use native augmented samples and dataset-fixer's existing renderer.
RF-DETR accepts its augmentation dictionary; YOLO accepts native augmentation
settings or an Albumentations transform list; nnU-Net accepts a callable
customizing its native transform pipeline. Backend-specific transforms are
not silently translated between libraries.

For YOLO, native controls and custom Albumentations transforms can share one
augmentation dictionary. Other native trainer options belong in
`TrainingConfig.backend_options`:

```python
import albumentations as A

AUG_CONFIG = {
    "mosaic": 1.0,          # 0.0 disables it
    "mixup": 0.0,
    "fliplr": 0.5,
    "close_mosaic": 10,     # disable mosaic/mixing for the last 10 epochs
    "augmentations": [A.Blur(p=0.1)],
}
settings = df.TrainingConfig(
    resolution=1280, epochs=50, batch_size=14,
    backend_options={"optimizer": "AdamW", "lr0": 1e-4, "cos_lr": True},
)
dataset.visualize(augmentations=AUG_CONFIG, type=df.ModelTypes.YOLO,
                  version=26, s="s", config=settings)
result = df.train(dataset, type=df.ModelTypes.YOLO, version=26, s="s",
                  config=settings, augmentations=AUG_CONFIG)
```

Omitted YOLO augmentation keys retain native defaults; `augmentations=None`
or an empty settings dictionary does not turn them off. A supplied
`"augmentations"` list replaces only YOLO's built-in Albumentations stage:
use `[]` to disable that stage. Mosaic, geometry, color and flip settings remain
independent. Native task restrictions still apply. Previews show the initial
dataset transform pipeline; epoch schedules such as `close_mosaic` and
trainer-side multi-scale resizing take effect during training.
If the same augmentation key appears in both dictionaries, `AUG_CONFIG` wins.

For RF-DETR, keep transform names such as `HorizontalFlip` in `AUG_CONFIG`;
native options such as `multi_scale`, `expanded_scales`,
`do_random_resize_via_padding`, `grad_accum_steps`, and `lr_encoder` go in
`backend_options`. The adapter defaults the three resize flags to `False`,
and explicit values override those defaults. YOLO-specific options such as
`mosaic` are rejected as unsupported RF-DETR training options.
Unknown augmentation names, invalid values, and ignored Albumentations
parameters (including nested transforms) raise errors in both preview and
training. RF-DETR's native warn-and-skip behavior is not used for user-provided
augmentation configurations. nnU-Net requires a callable transform customizer;
YOLO/RF-DETR dictionaries are rejected.

Optional `callbacks=[callback, ...]` receive `TrainingEvent` objects for
`train_start`, `epoch_end`, `checkpoint_saved`, `train_end`, and `error`.
They supplement default checkpointing. A custom `CheckpointProvider` supplies
`config: CheckpointConfig` and `checkpoints(trainer, defaults) -> Checkpoints`;
only fully written files may be returned. The shared publisher still verifies
and uploads them. Session defaults can be overridden per `train()` call.

`TrainingConfig.backend_options` passes advanced native settings. It also
accepts `native_callbacks` (Ultralytics event mapping or Lightning callback
list) and `trainer` (YOLO/nnU-Net trainer class; RF-DETR callable receiving the
fully configured native Trainer and returning a Trainer). RF-DETR additionally
accepts `model` and `trainer_options` dictionaries. Reserved lifecycle paths and
conflicting common/native options are rejected. nnU-Net uses semantic masks,
native planning, and verifies architecture compatibility before loading all
weights, including segmentation heads.

RF-DETR enables its native `tqdm` progress bar by default, showing training and
validation batches, elapsed time, and ETA. Set `backend_options={"progress_bar":
"rich"}` for Rich, or `{"progress_bar": None}` to disable it. The explicit
`trainer_options={"enable_progress_bar": False}` override is also respected.
Lightning's initial validation sanity check runs before training; RF-DETR's
validation table labels that check as epoch 1, while the progress bar identifies
it as a sanity check.

## Loading and validation

`Dataset.open()` accepts a dataset root, a YOLO `data.yaml`, or a COCO JSON/root.
Pass `task=` when the annotation geometry is ambiguous. POLO labels use
`class radius x y`; their YAML must also define one positive class-level radius
per class. Use `deep=True` to add SHA-256 duplicate detection across splits.

```python
dataset = Dataset.open("/datasets/orchard/data.yaml", task="pose", deep=True)
dataset.assert_trainable()  # also checks Ultralytics when it is installed
dataset.visualize(
    split="train",
    samples=12,
    seed=42,
    columns=3,
    panel_size=3,
    zoom=True,
    label_fn=lambda path: path.stem,  # return None to suppress an image title
    label_mode="middle",              # or "wrap" for two bounded lines
)
```

Validation errors identify the file, label row or COCO annotation, bad value,
expected schema, and suggested correction. To keep loading while omitting
recoverably bad records from the in-memory dataset, opt in explicitly:

```python
dataset = Dataset.open(
    "/datasets/orchard/data.yaml",
    task="segment",
    errors="skip",
)
print(*dataset.warnings, sep="\n")
```

The default is `errors="raise"`. With `errors="skip"`, recoverable bad images,
label rows, annotations, duplicate records, incompatible COCO split files,
missing split entries, orphan labels, and incomplete provenance are omitted
virtually and listed in `dataset.warnings`. An unusable class schema or a dataset
with no valid images still raises. Loading never changes the source.

For segmentation data, pass `polygon_repair=PolygonRepairConfig(...)` to
explicitly rasterize every polygon with an even-odd fill, apply a classical
closing to seal encoded bridge slits, and vectorize the result into connected
exterior polygons with explicit hole hierarchy. With the default
`polygon_repair=None`, no polygon geometry is changed. The cleaned mask is the
repair source of truth; multipart repairs become multiple polygon annotations
and semantic-mask export preserves their holes without another morphology pass.
YOLO export raises on
holes by default because its polygon rows have no hole hierarchy; pass
`allow_lossy="bridge-holes"` to open every hole through a 0.1-pixel corridor
and emit one valid, nearly equivalent YOLO ring, or pass `allow_lossy=True` only
when filling the holes is acceptable. Other validation errors remain strict,
and source labels are never changed.

The closing kernel defaults to 5 pixels and is configurable for wider encoded
bridges (it must be a positive odd integer):

```python
from dataset_fixer import Dataset, PolygonRepairConfig, Task

dataset = Dataset.open(
    "/path/to/yolo-seg",
    task=Task.SEGMENT,
    polygon_repair=PolygonRepairConfig(closing_kernel_px=9),
)
```

Every skipped or ignored load-validation failure is also counted in
`dataset.validation_audit`. Loading prints the total and renders at most four
examples in a compact grid, prioritizing readable images and invalid geometry
such as self-intersecting polygons. The grid is written outside the source
dataset and is carried into later exports as
`reports/load_validation_examples.png`, alongside the aggregate audit in
`reports/load_validation_audit.json`.

## Transformations

```python
resplit = dataset.split(
    {"train": 0.75, "val": 0.25},
    group_by=lambda path: path.parent.name,
    seed=42,
    visualize=True,
)

clean = resplit.remove_classes(["damaged"], visualize=True)
strict_clean = resplit.remove_classes(
    ["damaged"],
    drop_containing_images=True,
)
quarantined = resplit.move_images_with_classes(
    ["damaged"],
    to_split="test",
    group_by=lambda path: path.parent.name,
)
group_sampled = quarantined.move_n_groups(
    n=2,
    from_split="train",
    to_split="test",
    group_by=lambda path: path.parent.name,
    seed=42,
)
merged = resplit.remove_classes(["damaged"], merge_into="fruit")
renamed = resplit.rename_classes({"damaged": "blemished"})
grid = clean.tile(mode="grid", tile_size=480, overlap=0.2)
balanced = grid.rebalance_empty(0.20, splits=("train",), seed=42)
canonical = balanced.export(
    destination="/datasets/orchard_ready",
    splits=("train", "val"),
)
```

`rename_classes()` changes only class metadata; class IDs, annotation rows,
geometry, POLO radii, and pose metadata remain unchanged until the renamed
metadata is written by `export()`.

`remove_classes()` normally discards annotations belonging to the selected
classes. Pass `merge_into=` with a surviving class name or integer ID to retain
those annotations under that class; surviving class IDs are still compacted in
the exported dataset. Pass `drop_empty_images=True` to remove outputs with no
remaining annotations, or `drop_containing_images=True` to remove the complete
original image whenever it contains a selected class, including mixed-class
images. `drop_containing_images` and `merge_into` are mutually exclusive.

`move_images_with_classes()` moves each complete matching image, with all of
its annotations intact, to `to_split`. Its required `group_by=` callback makes
the move group-atomic: every image with the same group key follows a matching
image, even when that group mate is currently in another split. Use
`source_splits=` to restrict which images may trigger the move; it does not
restrict group expansion.

`move_n_groups()` deterministically samples exactly `n` group keys represented
in `from_split` and moves every member of each selected group to `to_split`.
Moving complete groups prevents a physical AOI, subject, or acquisition from
being split across evaluation partitions.

Albumentations is installed with `pip install dataset-fixer`; pass either a transform sequence,
an `A.Compose`, or an `A.to_dict()` result:

```python
import albumentations as A

augmented = dataset.augment(
    [
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.9, 1.1), rotate=(-10, 10), p=0.7),
        A.RandomBrightnessContrast(p=0.3),
    ],
    copies=2,
    splits=("train",),
    include_original=True,
    seed=42,
    visualize=True,
)
exported = augmented.export(destination="/datasets/orchard_augmented")
```

The package installs its own bounding-box and keypoint processors so annotation
rows cannot become detached from instances. Pose keypoints honor `flip_idx` on
horizontal flips. Segments and POLO radii are transformed through synchronized
masks. The exact serialized pipeline, per-image seed, applied transforms,
dropped annotations, and warnings are retained in the manifest, provenance, and
`reports/augmentation.json`. Validation rejects tensor/normalized image outputs
because exported datasets require RGB `uint8` images.

No output directory is created before the final call. A virtual dataset exposes
its projected classes, splits, settings, history, and pending operation names,
but `location` still identifies the immutable source, `data_yaml` is `None`, and
`training_ready` is false until export.

Grid tiling uses deterministic, fixed-size source windows; it does not randomly
crop, resize, or zoom. It clips boxes, polygons, and pose instances and requires
POLO circles to fit fully inside a crop. `negative_tiles` accepts `"all"`,
`"none"`, or a final output background fraction in `[0, 1)`, including
uncropped small images. Coverage tiling supports detection, segmentation, pose,
and POLO and provides notebook-derived random crop/zoom with per-object
appearance targets:

```python
coverage = dataset.tile(
    mode="coverage",
    tile_size=480,
    scale_range=(0.75, 1.25),
    target_appearances_per_object=5,
    sparse_appearances_per_object=1,
    background_ratio=0.10,
    # The predicate receives the final RGB background candidate. True keeps it.
    background_filter=lambda tile: tile.getbbox() is not None,
    # Shared with tiling previews and retained for later report titles.
    visualize_kwargs={
        "label_fn": lambda path: get_aoi(path),
        "line_width": 2,
    },
    seed=42,
)

exported = coverage.export(
    destination="/datasets/orchard_tiles",
    visualize=True,
    visualize_kwargs={
        "label_fn": lambda path: get_aoi(path),  # None suppresses the row title
        "line_width": 2,
        "outline_width": 4,
    },
)
```

With `visualize=True`, `export()` and `export_formats()` display the exact
saved `reports/plots.png` inline in a notebook. The same visualization options
are accepted by direct `dataset.visualize()` calls as named arguments.
The canonical report itself is also public:

```python
dataset.report()  # display the saved reports/plots.png
dataset.report(destination="dataset-overview.png", show=False)

comparison = baseline.compare(
    candidate,
    destination="dataset-comparison",
    visualize_kwargs={"line_width": 2, "outline_width": 4},
    show=False,
)
changed = comparison.images.loc[
    comparison.images["status"].ne("unchanged")
]
```

`Dataset.compare()` returns independent pandas tables in `overview`, `splits`,
`classes`, and `images`. Its `plots.png` is the canonical report published by
every dataset transaction: the transaction calls the same comparison function
with its source as the baseline and its generated dataset as the candidate.
The report includes per-dataset image-pixel distributions, image and annotated-
object counts by split, annotated/background composition, class counts, source
coverage and position distributions when available, and deterministic annotated
examples. Visualization callbacks and line styling are forwarded unchanged.
All public `visualize()` entry points share `samples`, `columns`, `seed`,
`panel_size`, `zoom`, `context_fraction`, `minimum_context`, `label_fn`,
`label_mode`, `line_width`, `outline_width`, `outline_alpha`, `markers`, `destination`,
and `show`. Visualizations use aligned, fixed-size letterboxed cards and return
`None`. `show=True` renders a static PNG in notebooks; `destination` accepts
PNG, JPEG, PDF, or SVG without enabling an interactive renderer.

Coverage crops can also sample a fresh Albumentations virtual camera view for
each output. The complete source image and synchronized annotations are
transformed first; crop selection happens afterward in transformed coordinates:

```python
coverage = dataset.tile(
    mode="coverage",
    tile_size=480,
    crop_transforms=A.Compose([
        A.Affine(scale=(1.0, 1.3), rotate=(-20, 20), p=1.0),
        A.RandomBrightnessContrast(p=0.3),
    ]),
    augment_val=True,   # needed when inspecting/using transformed val crops
    allow_lossy=True,
    errors="skip",      # reject rare non-exportable crop geometries and resample
    seed=42,
)
```

Resize, crop, and pad transforms are supported. Generated border pixels are
tracked separately and never accepted inside an output tile, even when a
transform requests reflection or fill. With `allow_lossy=False`, transformed
views or final crops that cut annotations are resampled. With `allow_lossy=True`,
representable geometry is clipped; disconnected segment results retain their
largest YOLO-representable polygon with an explicit warning. The intermediate
`allow_lossy="not_focal"` policy keeps the crop's focal annotation complete but
allows other annotations crossing its boundary to be clipped or dropped using
`min_area_ratio`. A clipped incidental annotation is written to that tile but
does not satisfy its own coverage target; it must still receive a complete
focal appearance. Small coverage
pass-through images are unchanged. When strict coverage cannot place a label
inside any square crop, its final fallback letterboxes the complete source into
one tile. This bypasses the requested crop scale only for the guarantee tile,
keeps every source annotation, and records
`coverage_relaxation="full_source_letterbox"` with `lossy_clipping=false`.
Tiling defaults to `errors="raise"`, whose
diagnostic includes the source image, annotation index, crop coordinates, and
the exact Shapely result and component types. Set `errors="skip"` to reject
those whole candidates instead: coverage mode resamples replacements, grid
mode omits the affected windows, and details are embedded in
`reports/dataset-info.json`.

Each produced training crop samples its own independently seeded full-source
virtual camera. Validation stays in the original orientation unless
`augment_val=True`; test is never transformed. This matters when previewing
validation with `visualize(split="val", ...)`. The exact transformed and
unchanged splits, along with per-candidate sampling statistics, are recorded in
the `audits` section of `reports/dataset-info.json`; it also audits the accepted crop count,
distinct seed count, and `fresh_seed_per_accepted_crop` invariant.

Set both appearance parameters to the same value to request a uniform count for
every object. `object_appearance_overrides={source_id: count}` overrides
individual annotations. `background_ratio=0.10` targets 10% annotation-free
images across the complete coverage output of each split, including copied
small images and newly generated crops. A per-split mapping can mix policies:
`{"train": 0.75, "test": None}` keeps train exact while test best-effort
targets its input empty-image fraction, and
`{"train": 0.75, "test": [0.25, 0.75]}` aims for 75% test backgrounds but
accepts any whole-image result from 25% through 75%. Exact targets and range
minimums raise when they cannot be met; best-effort targets do not. Wholly
empty source images and object-free regions of populated images share one
candidate pool. Every currently eligible source image is sampled with equal
probability, independent of whether it contains annotations; per-source caps
still apply. The exact counts by source type are recorded in the dataset
information report. IDEs can autocomplete the literal
choices for `mode`, `negative_tiles`, `errors`, tasks, splits, comparison
protocols, and inference backends; all coverage controls are explicit `tile()`
parameters. `background_filter` also applies to negative grid windows, copied
empty source images, ordinary background crops, and virtual-camera background
cropping paths. It runs after any applicable transforms, cropping, and final
resizing, never sees a positive tile, and receives an isolated RGB PIL image so
it cannot mutate output pixels. Absolute accepted/rejected counts, percentages,
per-source-path breakdowns, and the callback description are recorded in
`reports/dataset-info.json`.

Coverage tiling also audits what the output actually represents. Per-source
unioned spatial coverage, aggregate train/validation statistics, and label-hit
counts are stored under `audits` in `reports/dataset-info.json`. With
visualization enabled, the visual summaries are panels in the single
`reports/plots.png`. Virtual affine/projective crop
footprints are inverse-mapped into source coordinates before unioning; an
unsupported non-projective transform is reported explicitly and excluded from
exact aggregates.

After splitting, use `data.rebalance_classes(seed=42).export(destination="balanced")`
to keep every training image and sample additional images with replacement until
each class present in `train` matches the largest class. Export writes separate
copies with all annotations intact. Background images, validation and test stay
unchanged. Use `target="min"` to downsample or `target=500` for a fixed count.
The default is `splits=("train",)`. If you select multiple splits, each is
balanced independently.

An image counts once for each class it contains, regardless of instance count.
If every image of a rare class also contains the largest class, copying those
images would increase both counts. In cases like this where the requested
balance is impossible, the operation raises `ValueError`.

`rebalance_empty(max_empty_fraction=...)` deterministically downsamples empty
images without duplicating data. The cap is applied independently to each
selected split; non-selected splits are preserved. If the requested ratio would
require more empty images, the existing images are retained rather than copied.

Composition parameters always refer to the complete output of their operation:
coverage `background_ratio`, numeric grid `negative_tiles`, and
`rebalance_empty(max_empty_fraction=...)` all count pass-through images as well
as generated images. Geometric fractions such as `overlap`, `min_area_ratio`,
augmentation `min_visibility`, and SAHI overlap apply to windows or individual
annotations rather than dataset composition. Split weights accept either
fractions (`0.8/0.2`) or percentages (`80/20`) and are normalized; grouping and
explicit assignments can make the achieved split counts approximate.

When the latest split used `group_by`, every later export automatically audits
that physical group across the complete current dataset, even if `export(splits=...)`
publishes only a subset. Export fails if a group crosses train/validation/test
or if any image has lost its group provenance. Successful YOLO and semantic-mask
exports record per-split distinct-group counts and aggregate group-size
distributions in `reports/split_group_audit.json`; individual image paths and
group membership lists are intentionally omitted.

Visualization preferences are recorded on virtual operations and rendered
during export. Intermediate plan steps reuse their in-memory sample index and
are not reopened or revalidated. `export(progress=True)` shows progress and ETA
for copying, tiling, and the single complete staged-output validation performed
before atomic publication. Staged validation streams images, labels, and
provenance instead of constructing a second complete dataset index. The
validated index is transferred to the published result, so the final dataset is
not scanned a second time. Its destination must not exist and cannot contain,
equal, or be contained by the source.

Canonical exports use split-first layout:

```text
data.yaml
train/images/  train/labels/
val/images/    val/labels/
test/images/   test/labels/
```

For polygon segmentation datasets, `format="semantic_masks"` publishes binary
foreground-union masks for U-Net-style training and returns the same `Dataset`
type used for YOLO and COCO:

```python
masks = dataset.export(
    destination="/datasets/orchard_masks",
    format="semantic_masks",
)
print(masks.image_dirs["train"])
print(masks.mask_dirs["train"])

# The same artifact can be reopened in a later process or notebook.
masks = Dataset.open("/datasets/orchard_masks")
```

To publish the same segmentation pipeline in both formats, use
`export_formats`. It validates and writes YOLO first, then builds semantic masks
from that materialized result:

```python
exports = dataset.export_formats(
    {
        "yolo": "/datasets/orchard_yolo",
        "semantic_masks": "/datasets/orchard_masks",
    }
)
yolo = exports["yolo"]
masks = exports["semantic_masks"]
```

Both destinations are checked before writing starts and must be distinct,
non-nested paths. The ordinary single-format `export()` API remains unchanged.

Each original image is copied byte-for-byte to `<split>/images/`; its
single-channel PNG mask is written to `<split>/masks/0/` with matching nested
relative path and stem. Mask values are `0` for background and `255` for the
union of all polygons, intentionally discarding class and instance identity.
Semantic-mask exports contain no YOLO labels or `data.yaml`.

Official nnU-Net v2 models use the same model-first API for sampled
visualization or a complete comparison. Pass the trained-model directory that
contains `dataset.json`, `plans.json`, and `fold_*` subdirectories—not a
standalone checkpoint file:

```python
from dataset_fixer import Model

models = Model.load_many(
    {
        "resenc-capped": {
            "path": capped_fold_output.parent,
            "folds": (0,),
            "checkpoint": "checkpoint_best.pth",
            "upscale_factor": 2,
        },
        "resenc-l": {
            "path": large_fold_output.parent,
            "folds": (0,),
            "checkpoint": "checkpoint_best.pth",
            "upscale_factor": 1,
        },
    }
)

# Predict only eight sampled validation images and write a static comparison.
models.visualize(
    masks,
    split="val",
    samples=8,
    columns=1,
    destination="quick-comparison.png",
)

# Or predict and evaluate the complete validation split.
comparison = models.compare(
    masks,
    split="val",
)
```

Mixed YOLO segmentation and semantic-segmentation models use the same API.
For a semantic-mask dataset, YOLO polygons are automatically unioned into
binary foreground masks at the exported mask resolution, then every model
receives the same semantic Dice/IoU evaluation:

```python
models = Model.load_many({
    "yolo-seg": {
        "path": "/models/yolo-seg.pt",
        "task": "segment",
        "resolution": 640,
    },
    "nnunet": {
        "path": "/models/nnUNetTrainer__Plans__2d",
        "folds": (0,),
        "checkpoint": "checkpoint_best.pth",
    },
})

comparison = models.compare(
    masks,
    split="val",
    # None uses the held-out reference-object p10. This filters only the
    # area-filtered image-presence metrics; raw any-pixel values remain.
    min_connected_component_area=None,
    # The callback receives each evaluation image Path.
    group_by=lambda path: path.parent.name,
)
```

The report records each model's native task and applied projection. Same-type
collections continue through their native evaluator; incompatible mixtures
without an implemented common denominator fail with a validation error.
Image-level presence is reported both raw (any foreground pixel) and after
requiring an 8-connected predicted component at least as large as the resolved
minimum. The report heatmap includes presence precision, positive-image recall,
and empty-image specificity for both definitions. When
`min_connected_component_area=None`, the minimum is the p10 area of reference
objects in the active held-out cohort; a positive numeric value overrides it.
`group_by` is report-only: TP, FP, and FN are pooled within each returned group,
then group Dice is macro-averaged with equal group weight. It adds
`reports/grouped-metric-breakdown.png` and does not alter inference, the cohort,
or the primary ranking.

The sampled figure and the full comparison use the same renderer: each example
has one filename title and columns for Original, GT, and each shortened model
name. Model panels show masks only, with Dice and IoU beneath them. The
`columns` and `panel_size` control the grid. Datasets do
not expose model-loading or model-comparison methods; load models with
`Model.load_many(...)` and call `models.compare(masks, ...)`.

The standard installation includes the official nnU-Net backend. Comparison calls
`nnUNetv2_predict_from_modelfolder` for whole-image prediction and
`nnUNetv2_evaluate_folder` for every reported metric, verifies
that every model predicted the exact same image set, and ranks the official
foreground Dice/IoU results. Sliced (`inference="sahi"`) nnU-Net prediction
runs in process instead, against the same official preprocessing and
probability-conversion APIs. A model's `workers` setting is the CPU worker
count for preprocessing and probability conversion; it is not the neural
network batch size. With `batch_size=-1`, nnU-Net derives that from its plan,
caps the initial probe at 16 on an accelerator or 4 on CPU, and halves only on
a recognized out-of-memory error; a positive value sets the initial request.
The resolved batch size, retries, tile count, per-phase timings, device, and
execution engine are recorded in prediction and comparison manifests.
When `device` is omitted, nnU-Net execution uses
CUDA when available, then Apple MPS, and otherwise CPU. An explicit per-model
`device` remains unchanged. Each model receives inputs at its own configured
training-adapter scale. nnU-Net class probabilities are area-averaged back to
the original export resolution before `argmax`, so comparison does not depend
on an arbitrary nearest-neighbor sample from each high-resolution block. All
models are ranked against the same canonical masks; the report also retains
the official native-resolution score for each model. Aggregate metrics, finite
and total cohort support, paired Dice deltas, bounded worst cases, hashes, and
resolved settings live in `reports/result.json`; the two mandatory visual files
are `reports/plots.png` and `reports/comparison.png`. Canonical masks and
official per-case results remain only in the dataset-local cache. Set
`save_prediction_plots=True` when per-image annotated comparison grids are
wanted. For the attached official-training notebook, `path` is
`FOLD_OUTPUT.parent`, `folds=(FOLD,)`, `checkpoint=PREDICTION_CHECKPOINT`, and
the model configuration's `upscale_factor` is `UPSCALE_FACTOR`.

## Colab tutorials

Three end-to-end notebooks document the central workflows using official images
and YOLO labels downloaded from a pinned commit of the public MIT-licensed
[SAWIT dataset](https://github.com/dtnguyen0304/sawit):

- [Controlled, group-aware splitting](notebooks/01_controlled_splitting.ipynb)
  demonstrates `Dataset.split()` and physical-group isolation.
- [Task-aware tiling](notebooks/02_task_aware_tiling.ipynb) demonstrates regular
  detection grids and negative-tile policies.
- [Fixed-cohort model comparison](notebooks/03_fixed_cohort_model_comparison.ipynb)
  trains two small checkpoints and demonstrates cached `ModelCollection.compare()`.

Each notebook includes an “Open in Colab” badge, kernel-safe installation,
licensing notes, expected runtime, validation checks, and source provenance.
See the [notebook guide](notebooks/README.md) and the
[public-data downloader](examples/README.md).

## Unified model API

`Model` is the single loading and prediction interface. It detects official
nnU-Net trained-model folders from `dataset.json` and `plans.json`; model files
use the Ultralytics adapter. Resolution, nnU-Net folds/checkpoint/upscale, the
default device, and other adapter choices belong to the model and are reused by
prediction, visualization, and comparison:

```python
from dataset_fixer import Model

detector = Model(
    "/models/best.pt",
    name="detector",
    resolution=640,
    batch_size=-1,
)
predictions = detector.predict(
    "/data/example.jpg",
    confidence=0.25,
)
print(predictions.summary())
predictions.save("detector-predictions")

segmenter = Model(
    "/models/nnUNetTrainer_100epochs__nnUNetResEncUNetMPlans__2d",
    name="resenc-m",
    folds=(0,),
    checkpoint="checkpoint_best_mean_fg_dice.pth",
    upscale_factor=4,
    device="mps",
)
sample = masks.sample(n=50, split="val", seed=42)
mask_predictions = segmenter.predict(sample)
mask_predictions.visualize(
    zoom=True,             # crop to the annotation/prediction union
    outline_width=1.0,     # outlines only; image pixels are never filled
    outline_alpha=1.0,     # fully opaque by default
)
```

`Dataset.sample()` is a deterministic, zero-copy dataset view, so prediction
still uses the source dataset's verified cache. This also works across the
common instance/semantic boundary: an instance-segmentation model predicted
on a semantic-mask dataset returns its native polygons, while
`PredictionResult.visualize()` renders the original image, semantic reference,
and polygon prediction side by side. Use `output_task="semantic_segment"` only
when an explicit rasterized semantic projection is required.

Presence filters compose before sampling. Ground-truth presence is intrinsic
to the dataset. Prediction presence can take an explicit result, or
`model=segmenter` to resolve that model's normal prediction cache and run
inference only on a cache miss. `add()` forms an ordered unique union:

```python
validation_predictions = segmenter.predict(masks, split="val")
sample = (
    masks.filter(
        gt_annotated=True,
        predictions=validation_predictions,
        has_prediction=False,
    )
    .sample(n=5, split="val", seed=1335)
    .add(
        masks.filter(
            gt_annotated=False,
            predictions=validation_predictions,
            has_prediction=True,
        ).sample(n=5, split="val", seed=42)
    )
)
review = segmenter.predict(sample)
review.visualize(columns=1, panel_size=3, zoom=True)
```

The cache-or-infer shorthand is:

```python
false_positives = masks.filter(
    gt_annotated=False,
    has_prediction=True,
    model=segmenter,
    split="val",
)
```

`PredictionResult` preserves input ordering and stable image IDs. Object-style
models populate each record's `objects`; semantic models populate `mask`.
`by_id`, `masks`, `summary()`, and `save()` provide common inspection/export
utilities. Direct `Model.predict` defaults to native prediction. Configure a
model with `inference="sahi"` to opt it into tiled inference; no
availability-based selection or fallback is performed.

Video paths, sequences of video paths, and directories containing videos are
accepted by the same entry point:

```python
videos = model.predict(
    "/data/wolves.mp4",
    destination="/data/wolves-predictions",  # new or empty directory
    batch_size=8,
    markers=df.MarkerStyle(radius=3, shape="circle", show_boxes=False),
)
print(videos[0].video_path)  # annotated MP4
print(videos[0].csv_path)    # one row per object, numeric keypoint columns
```

Video inference delegates bounded batches of lossless decoded frames to the
same image predictors and verified cache. RF-DETR, YOLO, and nnU-Net retain
their supported tasks, device/threshold settings, native/SAHI capabilities,
and semantic projection options. `prediction_cache=False` avoids persisting
frame predictions; `cache_only=True` requires every batch to be cached. Frame
images are temporary and removed after prediction. `VideoPredictionResult`
contains artifact paths and per-video statistics instead of keeping all frames
or masks in memory. `ModelCollection.predict()` also accepts videos and writes
one output directory per model.

Each input produces an annotated H.264 MP4, a CSV, and an entry in
`manifest.json`. The displayed frame dimensions and timestamps are retained,
including rotation and variable frame timing; the first audio track is retained as AAC
stereo. No external FFmpeg executable is needed. Without `destination`, output
goes to a sibling `<source-stem>-predictions` directory. Existing nonempty
destinations are rejected, and failed requests never publish partial output.
Pass images and videos in separate requests.

CSV `frame` and `object_index` are zero-based; `timestamp_seconds` is elapsed
time from the first video frame. Coordinates are absolute displayed-frame pixels
(after applying the video's rotation).
Pose output has `keypoint_0_x`, `keypoint_0_y`,
`keypoint_0_confidence`, and corresponding columns for subsequent keypoints.
Class and keypoint names are recorded in the manifest when available from the
model. Keypoint columns include poses first encountered late in the clip.
Frames without detections have an `empty` row with blank object fields;
semantic models have one `semantic` row per frame containing foreground pixel
count and fraction. Instance polygons are stored in `polygons_json`.
`object_index` identifies detections within a frame; prediction does not track
identities across frames. Video overlays reuse the same `MarkerStyle` and
annotation renderer as dataset and prediction visualizations.

Direct prediction caching is enabled by default. Dataset inputs use the same
cache base as `Model.compare()`, so either operation can reuse compatible
predictions. Pass `prediction_cache=False` only when a result should not be
retained. For explicit placement or reuse across calls, construct
`PredictionCache("/cache/base")` and pass it as `prediction_cache=cache`.
`PredictionCache.for_dataset(dataset)` resolves the established
`<dataset>/.cache/evaluations` base, preserving the `predictions/`,
`semantic/`, and `metrics/` namespaces used by comparison. `PredictionResult`
records the verified cache status, key, namespace, and location in
`cache_info`.

`prediction_threshold` is task-aware. Semantic models apply it to genuine
foreground probabilities after full-image reconstruction; requesting that
operation from a backend that returns only hard class maps raises
`PredictionScoreUnavailableError`. The hard-mask cache is retained and remains
usable for unthresholded prediction. Instance-segmentation models retain their
scored polygons and apply the same setting as an object-score floor. Call
`ImagePrediction.foreground_score_map()` to rasterize those polygons lazily as
the maximum covering object score per pixel. This object-confidence projection
supports the common semantic evaluation space without pretending to be a
pixel-calibrated posterior or replacing the original instances.

Inference defaults to `batch_size=-1`. Ultralytics native inputs and SAHI
tiles are sent through the official prediction API in cohort-wide batches;
recognized CUDA/MPS out-of-memory failures halve only the failed batch and the
resolved size is reused. A positive batch size fixes the initial requested
size. Both automatic and explicit batches are capped at 128. Loaded weights
are retained per model and device until `model.unload()`.

Use `Model.load_many(...)` to normalize an ordered model collection once. The
collection accepts a dataset/export at operation time and exposes `predict`,
`compare`, and—for semantic-mask exports—the shared sampled `visualize` grid.

Source geometry uses an upper bound, not an exact-size requirement. Every
Ultralytics and nnU-Net prediction/evaluation path retains images whose height
and width are at most the model's `native_tile_size`. An image exceeding either
dimension raises by default. Pass `errors="skip"` to `predict()`, `compare()`,
or `visualize()` to omit only those oversized images. Prediction results record
the skipped inputs in `settings.source_size_policy`; comparisons use one common
filtered cohort for every model and record the same audit in the report.

## Cached model comparison

`ModelCollection.compare()` freezes one ordered evaluation cohort and requires every
model to predict exactly those images. It never takes a validation split from a
checkpoint or training configuration.

Comparison continues to cache automatically when `prediction_cache` is
omitted. Pass an explicit `PredictionCache` or cache-base path to redirect the
same layout, or `prediction_cache=False` to disable persistent prediction and
metric caching for that comparison run.

```python
models = Model.load_many(
    {
        "reference": {
            "path": "/models/reference.pt",
            "training_dataset": "/datasets/reference-training",
            "resolution": 480,
            "confidence": 0.50,
            "postprocess": 0.85,
        },
        "random-crops-2": {
            "path": "/models/crops-2.pt",
            "training_dataset": "/datasets/random-crops-2",
            "resolution": 480,
            "confidence": 0.50,
            "postprocess": 0.85,
        },
    }
)

comparison = models.compare(
    dataset,
    split="val",
    # Put the canonical hash and wrapped human-readable model identity on
    # separate lines. Use "hash" or "name" to show only one.
    model_identity="both",
)

# Every comparison reports all unordered model pairs automatically.

# SAHI belongs to each model specification, not the comparison call.
sliced_models = Model.load_many({
    "sahi-512": {
        "path": "/models/crops-2.pt",
        "inference": "sahi",
        "resolution": 640,
        "sahi_slice_height": 512,
        "sahi_slice_width": 512,
        "sahi_overlap": 0.2,
    },
})
sliced = sliced_models.compare(dataset, split="val")
```

Semantic prediction caches created before logical cache identities were stored
can be migrated once with
`models.compare(dataset, trust_legacy_cache=True)`. The opt-in requires an
exact model-name, case-ID, relative-path, metadata, and complete-mask match and
refuses ambiguous matches. A successful migration records the trust decision
under the current identity, so later calls should omit the option and reuse the
cache normally.

Model identity belongs to each `Model`, not the collection. `model.hash()`
returns a compact eight-character W&B run ID when one exists and otherwise
returns the first eight characters of the checkpoint/model-folder content
SHA-256. Human-readable W&B run IDs remain in `model.wandb`, which is the
normalized, openable run URL or `None`; `model.canonical_name` records the
readable checkpoint/run creation timestamp. Architecture,
prediction resolution, and training upscale remain separate model properties
and are rendered as coloured slugs. Local checkpoints can attach the same
provenance explicitly:

```python
model = Model(
    "/models/islands.pt",
    model_type="yolo26m-sem",
    resolution=1024,
    native_tile_size=512,
    upscale_factor=2,
    source_created_at="1786380390",  # Unix seconds are accepted
    wandb=(
        "wandb:max-planck-institute-for-animal-behavior/"
        "schools-segmentation/i9xve33c"
    ),
)

print(model.hash())           # i9xve33c
print(model.wandb)            # openable https://wandb.ai/.../runs/i9xve33c
print(model.canonical_name)   # 2026-08-10_16-46-30
```

The legacy `model.digest` content hash remains readable so existing caches can
be discovered and promoted, but new cache keys and reports write only the
canonical `model.hash()` identity. Collection-level `hashes` and `hash_for()`
were removed; select the model and call `model.hash()` directly.

`models.compare()` has no shared inference, resolution, threshold, protocol,
comparison-space, comparison-unit, or model-reference options. Each model
carries its own configuration, the dataset/task pair determines the canonical
metric space, and every unordered model pair is evaluated. A single-model run
has no pairwise statistics.
The report labels candidates as model variants only when their inference
systems match; otherwise it labels them as distinct systems automatically.

Native and sliced SAHI inference are supported for detection, instance
segmentation, pose, POLO, Ultralytics semantic segmentation, and nnU-Net.
Pose keypoints and POLO point/radius payloads are retained while duplicates are
merged, and dense semantic tiles are feather-blended as probabilities before a
single full-image argmax. Ultralytics tiles are submitted in bounded GPU
batches. nnU-Net sliced inference runs in process against nnU-Net's own Python
preprocessing and probability-conversion APIs: each fold's weights are loaded
once per run instead of once per tile, equally shaped tiles are grouped into
real network minibatches, and probabilities stay in memory instead of round
tripping through one PNG/NPZ pair per tile. Completed source images are
stitched and released as soon as their tiles finish. The canonical tile
manifest, overlap, mirroring TTA, upscale adapter, feathered probability
stitching, and argmax-after-stitch behavior are unchanged, and the official
evaluator CLI still produces every reported metric. All SAHI-only options use
the `sahi_` prefix; the removed unprefixed names and `inference="auto"` are
rejected. Install the complete runtime with:

```shell
pip install dataset-fixer
```

Predictions and completed per-model evaluations are cached independently in
`<dataset>/.cache/evaluations/`. Keys include the frozen cohort, checkpoint
bytes, backend, resolved model inference/SAHI settings, metric protocol, and relevant
dependency versions. Repeating the same comparison performs no inference or
evaluation; changing one model recomputes only that model. Caching is always
enabled and has no public switch.

Dataset ZIPs are accepted directly by the unchanged `Dataset.open()` API.
Both `Model(source, ...)` and `Model.load_many(...)` resolve local YOLO/RF-DETR
checkpoints (`.pt`, `.pth`, `.ckpt`), nnU-Net folders, portable bundle ZIPs,
`wandb:entity/project/run-id` references (also with `/runs/run-id`), and full W&B
run URLs. RF-DETR architecture, task, and input geometry come from checkpoint
metadata. Direct construction accepts device and resolution overrides:

```python
model = Model(BASE_WEIGHTS, device="mps")
dataset.visualize(weights=model, config=df.TrainingConfig(resolution=1296))
```

`Model.load_many()` also accepts model objects, sequences, and named mappings.
Drive inputs are copied to local Colab
storage, downloads and safe extraction are atomic, and unchanged inputs are
reused from the automatic cache. Standalone checkpoints with unproven training
geometry still load; configure only the missing values after resolving names:

```python
models = Model.load_many(MODEL_SOURCES)
models = models.configure({
    "standalone-yolox": {
        "task": "semantic",
        "native_tile_size": 128,
        "upscale_factor": 2,
        "inference": "sahi",
        "device": "cuda",
        "batch_size": -1,
    }
})
```

Training preparation and portable output use focused subpackages:

```python
from dataset_fixer.convert import Kind, prepare
from dataset_fixer.bundle import Config, Outcome, create
from dataset_fixer.wandb import configure, upload

prepared = prepare(
    dataset,
    Kind.YOLO_SEM,
    native_tile_size=128,
    upscale_factor=2,
    errors="skip",  # omit only images larger than 128x128
)
config = Config(
    name="islands-sem",
    framework="ultralytics",
    task="semantic",
    geometry=prepared.geometry,
    dataset=prepared,
)
configure(existing_run, config)  # never initializes or logs in
bundle = create(config, Outcome(checkpoint="runs/segment/train/weights/best.pt"))
bundle = upload(existing_run, bundle)  # local ZIP survives every outcome
```

YOLO preparations are published in a split-first layout:

```text
train/images/  train/labels/
valid/images/  valid/labels/
```

Their portable `data.yaml` keeps the Ultralytics `val` key but points it to
`valid/images`. It contains no absolute `path`, so it continues to resolve
relative to the YAML file after a cache move or atomic publication. YOLO
semantic masks are PNG files under the corresponding `labels` directory and
are selected with `masks_dir: labels`.

`prepare()` records exact interpolation and label mapping, requires an explicit
threshold for binary JPEG recovery, never derives polygons from semantic masks,
and content-addresses all generated data. Images at or below
`native_tile_size` are expected: they are retained and resized with their masks
to the configured training input size. Only an image exceeding either native
dimension is an error. The default `errors="raise"` aborts on that image;
`errors="skip"` omits it and records the omission in `preparation-skips.json`.
`bundle.create()` always creates the ZIP in local storage. Neither helper
uploads or copies a bundle to Google Drive.

The returned `ComparisonResult` reports factual state: the cohort fingerprint,
cohort verification, training overlap, provenance completeness, cache
verification, ranking, settings, and explicit limitations. Every evaluation
writes `reports/result.json`, `reports/plots.png`, and
`reports/comparison.png`. The comparison image uses a deterministic seeded
random sample of non-empty ground-truth cases. Pass
`save_prediction_plots=True` to add one annotated
`predictions/<image>.png` grid per source image, with at most two model panels
per row.

Comparison and calibration result tables are pandas `DataFrame` objects with a
stable `RangeIndex`. Use positional access with `.iloc`, keyed filtering with
`.loc`, or select columns directly:

```python
best = comparison.ranking.iloc[0]
scores = comparison.ranking[["model", "score", "ci_low", "ci_high"]]
cache_hits = comparison.ranking.loc[
    comparison.ranking["cache"].eq("hit"), ["model", "cache"]
]

calibrated = calibration.threshold_scores.loc[
    calibration.threshold_scores["is_candidate"],
    ["model", "prediction_threshold", "macro_dice"],
]
```

## Output and reproduction

Derived datasets contain `{split}/images`, `{split}/labels`, `data.yaml`, and a
compact `reports/` directory holding exactly four files.
`reports/dataset-info.json` holds the dataset ID,
settings, source path/ID/basic metadata, per-split total/labeled/background
image counts, validation, history, and operation audits; `reports/source.json`
is the immediate-source snapshot;
`reports/lineage.json.gz` maps every present output to its physical parent and
ultimate original; `reports/plots.png` summarizes the dataset as it is on disk.
Publication remains atomic.

`reports/plots.png` is generated from the transaction's physical baseline and
candidate through the same implementation as `Dataset.compare()`. It shows the
dataset name, task, format, classes, annotated/background composition, and four
deterministic examples for each available baseline and candidate split, using
task-aware annotation overlays or red semantic-mask overlays. The comparison
tables are available from public `Dataset.compare()` results; operation audits
remain structured in `dataset-info.json` instead of becoming report images.

Generated `data.yaml` files contain only relative split entries and metadata,
with no `path` key, so a dataset resolves correctly wherever it is moved or
mounted. Absolute physical locations remain recorded in
`reports/dataset-info.json` and `reports/source.json` for tracing.

The manifest records resolved defaults and callbacks, seeds, class mappings,
source fingerprints, package/setuptools-scm revision, dirty state, caller Git
revision, Python/platform/dependency versions, timings, warnings, audit paths,
and operation history. Each lineage record contains immediate-parent and
ultimate-original paths/hashes plus crop, scale, tile, class mapping, and
transformation-chain data.

Datasets can be traced after a move or remount using stable IDs and optional
path-prefix rewrites:

```python
trace = exported.trace(
    search_paths=["/mnt/datasets"],
    path_rewrites={"/old/datasets": "/mnt/datasets"},
)
print(trace.summary())
tile = trace.for_sample("train/images/example__tile-0001.jpg")
print(tile.original_image, tile.crop)
```

Generated datasets can be migrated to the current compact artifact schema
without changing image, label, or mask bytes. Omit `dest` for an atomic in-place
report update, or pass a string/`Path` to create an upgraded physical copy. The
upgrade also removes any legacy `path` key from `data.yaml`, making an older
dataset portable. `progress=True` (the default) reports copying, hashing and
indexing, report generation, and validation; pass `progress=False` to run
silently:

```python
updated = dataset.update()
copied = dataset.update(dest="/datasets/islands-current")
quiet = dataset.update(progress=False)
```

The intentionally small public API is:

- `Dataset.open`
- `Dataset.split`
- `Dataset.remove_classes`
- `Dataset.rename_classes`
- `Dataset.rebalance_classes`
- `Dataset.rebalance_empty`
- `Dataset.tile`
- `Dataset.augment`
- `Dataset.export`
- `Dataset.visualize`
- `Dataset.assert_trainable`
- `Dataset.trace`
- `Dataset.update`
- `Model`
- `Model.predict`
- `Model.compare`
- `Model.load_many`
- `ModelCollection.configure`
- `ModelCollection.predict`
- `ModelCollection.compare`
- `PredictionCache`

Operation-specific previews and audits are controlled with each method's
`visualize=` parameter. Consistency checks run automatically during loading.

## Development

Synthetic multi-individual scenes and identity crops are available through
`dataset_fixer.synthetic`. See the [API guide and notebook examples](docs/synthetic.md).

The GitHub Actions pipeline tests supported Python versions and the complete
runtime dependency set, builds the wheel and source distribution,
checks package metadata, and smoke-tests installation from the wheel.

## License

`dataset-fixer` is released under the [MIT License](LICENSE).
