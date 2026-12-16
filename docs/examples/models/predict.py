model = result.model
predictions = model.predict(dataset, split="val")
print(predictions.summary())

if task == "segment":
    # Keep vector predictions for comparison. Foreground plots need a mask reference.
    reference = dataset.export(destination="reference", format="semantic_masks", visualize=False)
    mask_predictions = model.predict(reference, split="val")
