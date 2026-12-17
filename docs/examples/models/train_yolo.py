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
    result = df.train(
        dataset,
        weights="initial.pt",
        session=session,
        config=replace(config, backend_options=options),
    )

print(result.bundle.path)
