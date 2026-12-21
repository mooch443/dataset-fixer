from dataset_fixer import Dataset, synthetic

scenes = synthetic.generate(
    task="segment",
    individuals=3,
    clips=1,
    frames_per_clip=3,
)

# Export the exact foreground union directly from the scene annotations.
scenes.export(
    destination="masks",
    format="semantic_masks",
    visualize=False,
)

dataset = Dataset.open("masks", deep=True)
print(dataset.format)
print(dataset.mask_dirs)
dataset.visualize(
    samples=2,
    columns=1,
    destination="masks.png",
    show=False,
)
