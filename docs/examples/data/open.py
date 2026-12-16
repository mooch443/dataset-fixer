from dataset_fixer import Dataset

dataset = Dataset.open("animals", workers=1, progress=False)
print(dataset.task.value)
print(dataset.classes)
print(dataset.splits)
