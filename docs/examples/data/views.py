from dataset_fixer import MarkerStyle, synthetic

# Use the same scene settings to compare outlines with points and radii.
for task in ("segment", "polo"):
    scenes = synthetic.generate(
        task=task,
        individuals=3,
        clips=2,
        frames_per_clip=1,
        size=(384, 288),
        individual_scale=1.6,
        seed=7,
    )

    print(task, scenes.format, scenes.classes)
    scenes.visualize(
        samples=2,
        columns=2,
        panel_size=4,
        label_fn=lambda path: path.parent.name,
        markers=MarkerStyle(
            color="#d5ff43",
            shape="diamond",
            radius=4,
        ),
        destination=f"{task}.png",
        show=False,
    )
