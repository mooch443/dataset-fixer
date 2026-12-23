from dataset_fixer import id

protocol = id.Protocol(dataset, gallery_samples=2)

options = {
    "pretrained": False,
    "loss": "cross_entropy",
    "embedding_dim": 16,
}

with df.TrainingSession(checkpointing=checkpointing) as session:
    result = session.train(
        protocol,
        backbone="resnet18",
        augmentations=[],
        config=replace(config, backend_options=options),
    )

print(result.bundle.path)
