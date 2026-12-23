options = {
    "num_iterations_per_epoch": 1,
    "num_val_iterations_per_epoch": 1,
}

with df.TrainingSession(checkpointing=checkpointing) as session:
    result = session.train(
        dataset,
        type=df.ModelTypes.NNUNET,
        version=2,
        s="m",
        config=replace(
            config,
            resolution=64,
            batch_size=1,
            backend_options=options,
        ),
    )

print(result.bundle.path)
