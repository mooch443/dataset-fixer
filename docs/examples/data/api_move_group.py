from dataset_fixer import Dataset

dataset = Dataset.open("animals")
planned = dataset.move_n_groups(
    n=1,
    from_split="train",
    to_split="val",
    group_by=lambda path: path.parent.name,
)

print(planned)
