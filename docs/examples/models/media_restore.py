import json
from dataset_fixer import ModelInput, PredictionCache

source = reference if task == "segment" else dataset
masks = mask_predictions if task == "segment" else predictions
cache = PredictionCache.for_dataset(source)
key = masks.cache_info["key"]
folder = cache.entry(key, namespace="semantic")
identity = json.loads((folder / "raw-result/manifest.json").read_text())["identity"]
inputs = [
    ModelInput(
        row.image_id,
        row.image_path,
        row.width,
        row.height,
        row.relative_path,
    )
    for row in masks
]
restored = cache.load(
    key,
    namespace="semantic",
    identity=identity,
    inputs=inputs,
)

print("Restored images", restored.summary()["images"])
