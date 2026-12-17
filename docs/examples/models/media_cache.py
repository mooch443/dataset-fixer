from dataset_fixer import PredictionCache

cache = PredictionCache.for_dataset(dataset)
info = predictions.cache_info
folder = cache.entry(info["key"], namespace=info["namespace"])
print("Validation results", folder)
print(
    "Video frame cache",
    PredictionCache.package_default().namespace("predictions"),
)
