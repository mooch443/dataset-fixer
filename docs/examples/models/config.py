from dataclasses import replace

config = df.TrainingConfig(
    epochs=1, batch_size=2, resolution=96, device="cpu", workers=0,
    seed=7, output_dir="run", augmentation_samples=0,
)
checkpointing = df.CheckpointConfig(every_n_epochs=1)
