from dataset_fixer import synthetic

scenes = synthetic.generate(
    task="segment",
    individuals=3,
    clips=1,
    frames_per_clip=3,
)

# Both outputs use the polygons that YOLO can represent.
exports = scenes.export_formats(
    {
        "yolo": "polygons",
        "semantic_masks": "polygon-masks",
    },
    allow_lossy=True,
    visualize=False,
)

print(exports["yolo"].data_yaml)
print(exports["semantic_masks"].mask_dirs)
