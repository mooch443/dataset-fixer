from dataset_fixer import Dataset

dataset = Dataset.open("animals")
print(dataset.data_yaml)
reopened = Dataset.open(dataset.data_yaml)
print(reopened.format)
print(reopened.image_dirs)
