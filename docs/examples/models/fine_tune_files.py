import dataset_fixer as df

training_data = df.Dataset.open("dataset")
settings = df.TrainingConfig(
    epochs=1,
    batch_size=2,
    device="cpu",
    output_dir="adapted",
)

with df.TrainingSession() as session:
    adapted = df.train(
        training_data,
        weights="animals-model.zip",
        config=settings,
        session=session,
    )

print("Selected checkpoint", adapted.best_weights.name)
print("New bundle", adapted.bundle.path)
