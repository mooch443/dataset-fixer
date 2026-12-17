from dataclasses import replace
from dataset_fixer import PredictionScoreUnavailableError

scores = model.compare(dataset, split="val")
print(scores.ranking[["model", "dice"]].to_string(index=False))

# Keep only the class mask, as in an export without probabilities.
frame = replace(predictions[0], foreground_probability=None)
masks = replace(predictions, records=(frame,))

try:
    masks.as_semantic(prediction_threshold=0.75)
except PredictionScoreUnavailableError as error:
    print("Cannot change the threshold", error.reason)
