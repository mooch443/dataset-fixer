from dataset_fixer import CheckpointConfig, Model

backup = CheckpointConfig(backup_dir="gdrive:backups", every_n_epochs=1)
trial = df.train(
    dataset,
    weights=result.best_weights,
    checkpointing=backup,
    config=replace(config, output_dir="field-test", backend_options=options),
)
print("Backup verified", trial.copied_digest == trial.bundle.sha256)
restored = Model("gdrive:backups/field-test/model.zip")
print(restored.kind, restored.task)
