from dataset_fixer import Dataset

dataset = Dataset.open("animals", workers=1, progress=False)
planned = dataset.split(
    {"train": 0.5, "val": 0.5},
    group_by=lambda path: path.parent.name,
    seed=3,
)

groups = planned.history[-1]["settings"]["resolved_groups"]
for name, group in sorted(groups.items()):
    print(name, group["split"], group["size"], "images")
