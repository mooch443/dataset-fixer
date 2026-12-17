from dataset_fixer import PredictionCacheMissError

try:
    model.predict(
        dataset,
        split="val",
        prediction_cache="empty-cache",
        cache_only=True,
    )
except PredictionCacheMissError as error:
    print("Cache unavailable", error.reason)
