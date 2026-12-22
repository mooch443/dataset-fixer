# Require the predictions from the previous step. Missing entries raise an error.
cached = model.predict(dataset, split="val", cache_only=True)

# Compare two operating points of the same checkpoint on the full validation split.
models = df.Model.load_many({
    model.name: model,
    "strict": model,
})

models = models.configure({"strict": {"prediction_threshold": 0.65}})
comparison = models.compare(dataset, split="val", model_identity="name")
columns = ["rank", "model", "model_type", "score", "dice", "rank1"]
print(comparison.ranking.filter(items=columns).to_string(index=False))
