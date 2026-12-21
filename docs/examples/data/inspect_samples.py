from pprint import pprint

from dataset_fixer import Dataset

dataset = Dataset.open("animals")
sample = dataset.sample(3, split="train", seed=53)
pprint(sample.classes, width=1)
sample.visualize(
    samples=3,
    columns=1,
    destination="selection.png",
)
