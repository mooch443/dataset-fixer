from pprint import pprint

from dataset_fixer import Dataset

dataset = Dataset.open("animals")
labeled = dataset.filter(gt_annotated=True, split="train")
sample = labeled.sample(3, split="train", seed=53)
pprint(sample.classes, width=1)
sample.visualize(
    samples=3,
    columns=3,
    destination="selection.png",
)
