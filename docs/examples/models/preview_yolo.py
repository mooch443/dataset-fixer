import albumentations as A
import dataset_fixer as df

dataset = df.Dataset.open("dataset")
options = {
    "augmentations": [A.Affine(rotate=(-180, 180), p=1)],
    "mosaic": 0.0,
    "fliplr": 0.0,
    "scale": 0.0,
    "translate": 0.0,
}
dataset.visualize(
    type=df.ModelTypes.YOLO,
    augmentations=options,
    config=df.TrainingConfig(resolution=288),
    samples=1,
    destination="yolo.png",
    show=False,
)
