# Compare one checkpoint with two foreground cutoffs.
models = df.Model.load_many({
    "loose": model,
    "strict": model,
})

models = models.configure({
    "loose": {"prediction_threshold": 0.45},
    "strict": {"prediction_threshold": 0.65},
})

for name, batch in models.predict(dataset, split="val").items():
    print(name, sum(frame.count for frame in batch), "foreground pixels")

models.visualize(
    dataset,
    split="val",
    samples=1,
    destination="thresholds.png",
    show=False,
)
