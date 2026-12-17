from dataset_fixer import Dataset

dataset = Dataset.open("animals")
planned = dataset.split(
    {
        "train": 0.5,
        "val": 0.5,
    },
    group_by=lambda path: path.parent.name,
    seed=3,
)

saved = planned.export(destination="animals-split")
saved.assert_trainable(backend=False)
print(saved.data_yaml)
print(saved.splits)
print("Ready to train", saved.training_ready)
