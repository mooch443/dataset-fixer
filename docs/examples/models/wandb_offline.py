import json
import wandb
from dataset_fixer import wandb as reporting

with wandb.init(
    project="dataset-fixer-demo",
    mode="offline",
) as run:
    reporting.configure(run, {
        "framework": model.kind,
        "task": predictions.task,
    })

    run.log({"validation_images": len(predictions)})
    run_settings = dict(run.config)
    print(json.dumps(run_settings, indent=4))
    print("Validation images", len(predictions))
