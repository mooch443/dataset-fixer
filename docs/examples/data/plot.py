from pprint import pprint

from dataset_fixer import Dataset

dataset = Dataset.open("animals")
pprint(dataset.classes, width=1)
dataset.visualize(
    samples=3,
    columns=3,
    seed=53,
    destination="preview.png",
    show=False,
)
