import wandb
from dataset_fixer import wandb as reporting

with wandb.init(project="dataset-fixer-demo", mode="offline") as run:
    published = reporting.upload(run, result.bundle, artifact=True)
    print("Upload confirmed", published.uploaded)
    print("Local ZIP available", published.path.is_file())
