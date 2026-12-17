"""Check video and raw cache workflows against the current trained model."""
from pathlib import Path

TRAINED = ("models/data", "models/config", "models/train_yolo", "models/load")
PREDICTED = (*TRAINED, "models/predict")
MASKS = (*PREDICTED, "models/reference")
RESTORED = (*MASKS, "models/media_restore")

USAGE = {
    "PredictionCache": ("Keep a second copy of the validation masks for review.", "models/media_backup", RESTORED),
    "ModelInput": ("Match each saved mask to its original validation image.", "models/media_restore", MASKS),
    "Dataset.export_video": ("Save three consecutive frames for a one-second playback check.", "models/media_clip", ()),
    "VideoPredictionResult.summary": ("Check the frame count and locate the annotated video and CSV.", "models/media_video", (*TRAINED, "models/media_clip")),
    "PredictionCache.for_dataset": ("Locate the cached predictions for this validation split.", "models/media_cache", PREDICTED),
    "PredictionCache.package_default": ("Open the shared cache for video frames.", "models/media_cache", PREDICTED),
    "PredictionCache.entry": ("Find one prediction by its cache key.", "models/media_cache", PREDICTED),
    "PredictionCache.namespace": ("Locate all entries in the predictions namespace.", "models/media_cache", PREDICTED),
    "PredictionCache.load": ("Verify the validation photos against the saved masks before reusing them.", "models/media_restore", MASKS),
    "PredictionCache.save": ("Copy verified masks to a separate cache for review.", "models/media_backup", RESTORED),
    "PredictionCache.find_image_compatible": ("Reuse masks after a reviewer renumbers the same images.", "models/media_reuse", RESTORED),
}
TASKS = {key: "semantic_segment" for key in ("PredictionCache", "ModelInput", "PredictionCache.load", "PredictionCache.save", "PredictionCache.find_image_compatible")}


def check_model(run, scope, task):
    run("media_clip")
    run("media_video")
    recording = scope["recording"]
    assert recording.summary()["frames"] == 3
    assert recording[0].video_path.stat().st_size and recording[0].csv_path.stat().st_size
    run("media_cache")
    assert scope["folder"].is_dir()
    if task in ("segment", "semantic_segment"):
        run("media_restore")
        assert len(scope["restored"]) == len(scope["inputs"])
        run("media_backup")
        assert Path(scope["saved"].cache_info["location"]).is_dir()
        run("media_reuse")
        assert [row.image_id for row in scope["matches"]] == [row.image_id for row in scope["review"]]


EXPLANATIONS = {
    "models/media_clip": "At [three frames per second](/api/dataset/#export_video-fps), the three frames fill one second. "
                         "The MP4 omits annotation overlays so the model sees the original scene.",
    "models/media_video": "The [summary](/api/videopredictionresult/#summary) counts frames separately from detections. "
                          "The last line gives the review video and the CSV of predictions.",
    "models/media_cache": "The first path locates the [validation entry](/api/predictioncache/#entry) by key. "
                          "The second points to the shared predictions folder used for video frames.",
    "models/media_restore": "The [input records](/api/modelinput/) describe each image in order. "
                            "The count confirms that all six validation masks were restored.",
    "models/media_backup": "The printed [cache location](/api/predictioncache/#save) places the verified results "
                           "under `review-cache` with the original key.",
    "models/media_reuse": "The [compatible lookup](/api/predictioncache/#find_image_compatible) keeps the images "
                          "in order and returns predictions labeled `review-0` through `review-5`.",
}
