predictions = model.predict(dataset, split="val")
summary = predictions.summary()
print(
    summary["images"],
    "images in",
    round(summary["inference_seconds"], 3),
    "seconds",
)
