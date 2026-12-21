# Look at the scores before choosing a cutoff for a mask.
scores = predictions[0].foreground_score_map()
print("First frame", round(float(scores.min()), 3), "to", round(float(scores.max()), 3))
for threshold in (0.45, 0.65):
    masks = predictions.as_semantic(prediction_threshold=threshold)
    print(threshold, masks[0].count, "foreground pixels")
