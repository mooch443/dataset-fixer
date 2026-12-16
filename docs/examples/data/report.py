from dataset_fixer import Dataset

original = Dataset.open("animals")
split = Dataset.open("animals-split")
comparison = original.compare(split, destination="comparison.png")
print(comparison.splits[["split", "images_before", "images_after"]].to_string(index=False))
