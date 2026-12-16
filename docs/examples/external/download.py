from dataset_fixer import Dataset
from dataset_fixer.public_examples import download_sawit_examples

paths = download_sawit_examples("sawit", images_per_class=4)
dataset = Dataset.open(paths["fixed"])
print(dataset.splits)
