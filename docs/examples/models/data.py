import dataset_fixer as df
from dataset_fixer import synthetic

task = "detect"
scene_task = {
    "semantic_segment": "segment",
    "id": "detect",
}.get(task, task)

scenes = synthetic.generate(
    task=scene_task,
    individuals=3,
    clips=4,
    frames_per_clip=3,
    size=(256, 192),
    seed=42,
    augmentations=[],
)

# Keep consecutive frames of the same clip together.
ratios = {
    "train": 0.5,
    "val": 0.5,
}

if task == "id":
    crops = synthetic.identity(scenes)
    dataset = crops.split(
        ratios,
        group_by="clip_id",
        classes_must_appear_in=("train", "val"),
    )
else:
    if scene_task == "segment":
        # A YOLO split needs one polygon per object. Approximate complex COCO masks first.
        scenes = scenes.export(
            destination="polygons",
            allow_lossy=True,
            visualize=False,
        )

    split = scenes.split(
        ratios,
        group_by=lambda path: path.parent.name,
        visualize=False,
    )

    dataset = split.export(
        destination="dataset",
        format="semantic_masks" if task == "semantic_segment" else "yolo",
        visualize=False,
    )

print(dataset)
