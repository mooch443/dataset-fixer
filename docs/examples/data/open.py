from dataset_fixer import Dataset

dataset = Dataset.open("animals")
print(dataset.task.value)
print(dataset.classes)
print(dataset.splits)
dataset.report(destination="overview.png")
