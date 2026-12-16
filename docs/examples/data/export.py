from dataset_fixer import Dataset

dataset = Dataset.open("animals", workers=1, progress=False)
planned = dataset.split(
    {"train": 0.5, "val": 0.5},
    group_by=lambda path: path.parent.name,
    seed=3, visualize=False,
)
saved = planned.export(destination="animals-split", visualize=False)
saved.assert_trainable(backend=False)
print(saved.data_yaml)
first = saved.trace().samples[0]
print(first.output_image, "came from", first.original_image)
