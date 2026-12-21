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

print("Frames", len(scenes.trace().samples))
scenes.visualize(
    samples=2,
    columns=1,
    panel_size=4,
    zoom=True,
    markers=MarkerStyle(
        show_boxes=False,
        show_labels=False,
        keypoint_colors={
            "head": "yellow",
            "tail": "cyan",
        },
    ),
    destination="pose.png",
    show=False,
)
