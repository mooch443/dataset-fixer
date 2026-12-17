from dataset_fixer import MarkerStyle, synthetic

scenes = synthetic.generate(
    task="pose",
    individuals=3,
    clips=3,
    frames_per_clip=4,
    size=(480, 320),
    individual_scale=1.4,
    seed=42,
)

print(scenes)
scenes.visualize(
    samples=2,
    columns=2,
    panel_size=4,
    markers=MarkerStyle(
        show_labels=False,
        keypoint_colors={
            "head": "yellow",
            "tail": "cyan",
        },
    ),
    destination="pose.png",
    show=False,
)
