from pprint import pprint

from dataset_fixer import Dataset

dataset = Dataset.open("animals")
print(dataset.task.value)
pprint(dataset.classes, width=1)
print(dataset.splits)
dataset.report(destination="overview.png")
