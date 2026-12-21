import dataset_fixer as df

dataset = df.Dataset.open("dataset")
options = {
    "Affine": {
        "rotate": (-180, 180),
        "p": 1.0,
    },
}
dataset.visualize(
    type=df.ModelTypes.RFDETR,
    augmentations=options,
    config=df.TrainingConfig(resolution=288),
    samples=1,
    destination="rfdetr.png",
    show=False,
)
