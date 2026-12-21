import albumentations as A

from dataset_fixer import Dataset

dataset = Dataset.open("animals")
augmented = dataset.augment(
    [A.HorizontalFlip(p=1.0), A.RandomBrightnessContrast(p=1.0)],
    splits=("train",),
    copies=1,
    include_original=True,
    seed=7,
)

saved = augmented.export(destination="augmented")
print("Photos after augmentation", len(saved.trace().samples))
saved.visualize(
    samples=2,
    columns=1,
    seed=485,
    label_fn=lambda path: path.stem,
    destination="augment.png",
    show=False,
)
