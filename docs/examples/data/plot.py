from dataset_fixer import Dataset

dataset = Dataset.open("animals", workers=1, progress=False)
dataset.visualize(
    samples=3, columns=3, seed=53,
    destination="preview.png", show=False,
)
