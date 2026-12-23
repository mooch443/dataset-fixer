from ultralytics import YOLO

# Initialize locally from the architecture, without downloading weights.
suffix = {
    "detect": "",
    "segment": "-seg",
    "semantic_segment": "-sem",
    "pose": "-pose",
}

YOLO(f"yolo26n{suffix[task]}.yaml").save("initial.pt")

options = {
    "amp": False,
    "plots": False,
    "nbs": 2,
    "warmup_epochs": 0,
}

with df.TrainingSession(checkpointing=checkpointing) as session:
    result = session.train(
        dataset,
        weights="initial.pt",
        config=replace(config, backend_options=options),
    )

print(result.bundle.path)
