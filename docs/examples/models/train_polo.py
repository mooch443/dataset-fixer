from ultralytics import YOLO, settings

# The POLO fork reads class radii directly from the exported dataset.
settings["wandb"] = False  # This fork's W&B callback expects box metrics.
native = YOLO("polov8n.yaml")
native.train(
    data=str(dataset.data_yaml),
    project="run",
    epochs=1,
    imgsz=96,
    batch=2,
    device="cpu",
    amp=False,
    plots=False,
    nbs=2,
    warmup_epochs=0,
)

model = df.Model(
    native.trainer.best,
    task="polo",
    resolution=96,
    device="cpu",
)

predictions = model.predict(dataset, split="val")

print(len(predictions), "frames", predictions.task)
