from pathlib import Path

from dataset_fixer import Dataset

dataset = Dataset.open("animals")
ratios = {
    "train": 0.5,
    "val": 0.5,
}

random = dataset.split(ratios, seed=3)
planned = dataset.split(ratios, group_by=lambda path: path.parent.name, seed=3)

for name, plan in [("By photo", random), ("By folder", planned)]:
    folders = {}
    groups = plan.history[-1]["settings"]["resolved_groups"]
    for group in groups.values():
        for image in group["images"]:
            folders.setdefault(Path(image).parent.name, set()).add(group["split"])
    shared = [folder for folder, splits in folders.items() if len(splits) > 1]
    print(name, "→", len(shared), "folders in both splits")

for name, group in sorted(groups.items()):
    print(name, group["split"], group["size"], "images")
