from dataclasses import replace
import dataset_fixer as df

config = df.TrainingConfig(
    epochs=1,
    batch_size=2,
    resolution=96,
    device="cpu",
    output_dir="run",
    augmentation_samples=0,
)

checkpointing = df.CheckpointConfig(every_n_epochs=1)

print(config)
print(checkpointing)
