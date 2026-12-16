from dataset_fixer import Dataset

dataset = Dataset.open("animals", workers=1, progress=False)
# Count each image once per class, regardless of how many boxes it contains.
balanced = dataset.rebalance_classes(target=3, splits=("train",), seed=7)
print(balanced)
