import albumentations as A
from dataset_fixer import Dataset

dataset = Dataset.open("animals", workers=1, progress=False)
augmented = dataset.augment(
    [A.HorizontalFlip(p=0.5), A.RandomBrightnessContrast(p=1.0)],
    splits=("train",), copies=1, include_original=True, seed=7,
    visualize=False,
)
saved = augmented.export(destination="augmented", visualize=False)
print(saved)
