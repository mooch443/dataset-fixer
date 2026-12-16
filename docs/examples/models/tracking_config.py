from dataset_fixer import TrainingSession, WandbConfig

tracking = WandbConfig(project="dataset-fixer-demo", name="animals")
with TrainingSession(wandb=tracking) as session:
    print(session.wandb)
