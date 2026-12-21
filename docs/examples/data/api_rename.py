from dataset_fixer import Dataset

dataset = Dataset.open("animals")
names = {index: name.upper() for index, name in dataset.classes.items()}
standardized = dataset.rename_classes(names)
for index, old_name in dataset.classes.items():
    print(index, old_name, "→", standardized.classes[index])
