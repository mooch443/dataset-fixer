from dataset_fixer import Dataset

dataset = Dataset.open("animals", workers=1, progress=False)
path = dataset.report(destination="overview.png", width=1440, show=False)
print(path)
