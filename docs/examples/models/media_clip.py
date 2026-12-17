from dataset_fixer import synthetic

clip = synthetic.generate(
    task="detect",
    individuals=3,
    clips=1,
    frames_per_clip=3,
    size=(256, 192),
    seed=42,
    augmentations=[],
)

video = clip.export_video(
    clip_id="clip-0000",
    fps=3,
    destination="animals.mp4",
    annotations=False,
    show=False,
    overwrite=False,
)

print(video)
