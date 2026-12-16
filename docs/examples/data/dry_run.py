from dataset_fixer import Dataset

dataset = Dataset.open("animals", workers=1, progress=False)
planned = dataset.split(
    {"train": 0.5, "val": 0.5},
    group_by=lambda path: path.parent.name,
    seed=3,
).tile(tile_size=256, overlap=0.25)

planned.export(destination="animal-tiles", dry_run=True, progress=False)
