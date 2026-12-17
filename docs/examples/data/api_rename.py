from pprint import pprint

from dataset_fixer import Dataset

dataset = Dataset.open("animals")
names = {index: name.upper() for index, name in dataset.classes.items()}
standardized = dataset.rename_classes(names)
pprint(standardized.classes, width=1)
