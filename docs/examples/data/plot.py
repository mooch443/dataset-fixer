from dataset_fixer import Dataset

dataset = Dataset.open("animals")
print(dataset.classes)
dataset.visualize(
    samples=3, columns=3, seed=53,
    destination="preview.png", show=False,
)
