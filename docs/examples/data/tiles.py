from dataset_fixer import Dataset, synthetic

sources = {"detect": Dataset.open("animals")}
for task in ("segment", "pose", "polo"):
    scenes = synthetic.generate(
        task=task,
        individuals=3,
        clips=2,
        frames_per_clip=2,
        size=(384, 288),
        individual_scale=1.6,
        seed=7,
    )

    labels = scenes.export(
        destination=f"labels-{task}",
        format="yolo",
        allow_lossy=task == "segment",
        visualize=False,
    )

    sources[task] = Dataset.open(labels.data_yaml)

# %%
from dataset_fixer import Dataset, MarkerStyle

# Use the sample photos for boxes and the same clips for the other tasks.
for task, dataset in sources.items():
    plan = dataset.tile(
        tile_size=256,
        overlap=0.25,
        negative_tiles="none",
        visualize=False,
    )

    saved = plan.export(destination=f"tiles-{task}", visualize=False)
    tiles = Dataset.open(saved.data_yaml)
    print(task, len(tiles.trace().tiles), "tiles")
    tiles.visualize(
        samples=3,
        columns=3,
        seed=1458,
        label_fn=lambda path: path.stem,
        markers=MarkerStyle(
            show_labels=task == "detect",
            keypoint_colors={
                "head": "yellow",
                "tail": "cyan",
            },
        ),
        destination=f"tiles-{task}.png",
        show=False,
    )
