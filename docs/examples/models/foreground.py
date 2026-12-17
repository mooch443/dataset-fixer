# Count pixels above the same cutoff in every validation image.
masks = predictions.as_semantic(prediction_threshold=0.5)
for record in masks:
    scores = record.foreground_score_map()
    print(
        record.image_id,
        record.count,
        "foreground pixels",
        "peak",
        scores.max(),
    )
