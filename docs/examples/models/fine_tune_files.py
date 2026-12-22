import albumentations as A
import dataset_fixer as df

training_data = df.Dataset.open("dataset")
base = df.Model("animals-model.zip")
options = {}
if base.kind == "rfdetr" and base.task == "pose":
    # Let the only epoch qualify for the best checkpoint.
    options["skip_best_epochs"] = 0

transforms = [
    A.Affine(rotate=(-180, 180), p=1),
    A.OneOf([A.RandomGamma(p=1), A.ColorJitter(p=1)], p=0.6),
    A.OneOf([A.GaussianBlur(p=1), A.GaussNoise(p=1)], p=0.25),
]
settings = df.TrainingConfig(
    epochs=1,
    batch_size=2,
    resolution=288,
    device="cpu",
    output_dir="adapted",
    augmentation_samples=1,
    backend_options=options,
)

with df.TrainingSession() as session:
    adapted = df.train(
        training_data,
        weights=base,
        augmentations=transforms,
        config=settings,
        session=session,
    )

print("Selected checkpoint", adapted.best_weights.name)
print("New bundle", adapted.bundle.path)
