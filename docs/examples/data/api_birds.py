from dataset_fixer import Dataset

dataset = Dataset.open("animals")
birds = dataset.remove_classes(["frog", "lizard"])
# Keep some photos without birds so the detector sees negative examples.
balanced = birds.rebalance_empty(max_empty_fraction=0.2)
saved = balanced.export(destination="birds")
print(saved)
