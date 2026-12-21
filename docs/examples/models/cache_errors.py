from dataset_fixer import PredictionCacheMissError

folder = "empty-cache"
try:
    model.predict(dataset, split="val", prediction_cache=folder, cache_only=True)
except PredictionCacheMissError as error:
    reason = error.reason
    print("Cache unavailable", reason)
    model.predict(dataset, split="val", prediction_cache=folder)

cached = model.predict(dataset, split="val", prediction_cache=folder, cache_only=True)
print("Images read from cache", len(cached))
