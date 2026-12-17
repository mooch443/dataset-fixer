preview = mask_predictions if task == "segment" else predictions
preview.visualize(
    samples=1,
    panel_size=3 if task == "id" else 2,
    destination="predictions.png",
    show=False,
)
