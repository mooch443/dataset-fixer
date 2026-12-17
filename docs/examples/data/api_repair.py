from dataset_fixer import Dataset, PolygonRepairConfig, synthetic

scenes = synthetic.generate(
    task="segment",
    individuals=3,
    clips=1,
    frames_per_clip=3,
)

labels = scenes.export(
    destination="outlines",
    format="yolo",
    allow_lossy=True,
    visualize=False,
)

repair = PolygonRepairConfig(closing_kernel_px=3)
repaired = Dataset.open(labels.data_yaml, polygon_repair=repair)
print(repair)
print(repaired.validation_audit["status"])
