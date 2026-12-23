from dataset_fixer import CheckpointConfig, TrainingSession, WandbConfig

tracking = WandbConfig(project="dataset-fixer-demo", name="animals")
backups = CheckpointConfig(wandb_contents="full")
with TrainingSession(wandb=tracking, checkpointing=backups) as session:
    print(session.wandb)
    print("Checkpoint contents", session.checkpointing.wandb_contents)
