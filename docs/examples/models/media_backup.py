backup = PredictionCache("review-cache")
saved = backup.save(
    key,
    restored,
    namespace="semantic",
    identity=identity,
    inputs=inputs,
)

print(saved.cache_info["location"])
