# Start from scratch and keep the CPU demonstration to one training batch.
options = {
    "model": {"pretrain_weights": None},
    "multi_scale": "off",
    "grad_accum_steps": 1,
    "trainer_options": {
        "limit_train_batches": 1,
        "num_sanity_val_steps": 0,
    },
}
if task == "pose":
    # Let the only epoch qualify for the best checkpoint.
    options["skip_best_epochs"] = 0

with df.TrainingSession(checkpointing=checkpointing) as session:
    result = df.train(
        dataset,
        type=df.ModelTypes.RFDETR,
        s="preview" if task == "pose" else "n",
        config=replace(config, resolution=288, backend_options=options),
        session=session,
    )

print(result.bundle.path)
