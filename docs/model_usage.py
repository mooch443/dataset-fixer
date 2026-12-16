"""Examples for API methods that use the trained model from the walkthrough."""

import shutil

CONFIGURED = ("models/data", "models/config")
TRAINED = (*CONFIGURED, "models/train_yolo")
LOADED = (*TRAINED, "models/load")
PREDICTED = (*LOADED, "models/predict")
COMPARED = (*PREDICTED, "models/compare")

USAGE = {
    "TrainingConfig": ("Limit a trial run to one epoch on the CPU.", "models/config", ()),
    "CheckpointConfig": ("Save the checkpoint at the end of the first epoch.", "models/config", ()),
    "TrainingSession": ("Train the detector and finish writing its checkpoint at the end of the block.", "models/train_yolo", CONFIGURED),
    "bundle.Config": ("Keep the dataset name and model geometry with the checkpoint.", "models/bundle", LOADED),
    "bundle.Outcome": ("Choose the checkpoint to package with the model settings.", "models/bundle", LOADED),
    "train": ("Train a small detector on two clips and reserve two more for validation.",
              "models/train_yolo", CONFIGURED),
    "CheckpointProvider.checkpoints": ("Try a checkpoint provider that adds your notes to the native files.",
                                       "models/provider", TRAINED),
    "TrainingSession.finish": ("Retry any pending writes before copying the final bundle.",
                               "models/finish", TRAINED),
    "TrainingResult.evaluate": ("Check the chosen checkpoint on two held-out photos.",
                                "models/evaluate", TRAINED),
    "Geometry.create": ("Find the scale needed to turn a 256-pixel tile into a 512-pixel model input.",
                        "models/geometry", ()),
    "Geometry.as_dict": ("Get the tile size, input size and scale in a form you can save as JSON.",
                         "models/geometry", ()),
    "Model": ("Inspect a local checkpoint before running inference.", "models/local", (*TRAINED, "models/save_local")),
    "Model.hash": ("Distinguish two checkpoints saved under the same name.",
                   "models/identity_card", LOADED),
    "Model.describe": ("Check the prediction task and resolution before processing the clips.",
                       "models/identity_card", LOADED),
    "Model.unload": ("Free the model after inference and keep its results for analysis.",
                     "models/release", PREDICTED),
    "Model.predict": ("Open a [saved bundle](/inference/models/#model-sources) and a [dataset folder](/api/dataset/#open-location) "
                      "with a validation split. Replace both paths to use your own files.",
                      "models/predict_files", (*TRAINED, "models/save_local")),
    "Model.compare": ("Score one checkpoint on the complete validation split.",
                      "models/single_compare", LOADED),
    "Model.visualize": ("Look for missed animals by comparing the labels in the middle panel with the predictions on the right.",
                        "models/single_preview", LOADED),
    "Model.load_many": ("Give the same checkpoint two names to compare two thresholds.",
                        "models/compare", PREDICTED),
    "ModelCollection.configure": ("Change only the threshold for the stricter of two models.",
                                  "models/compare", PREDICTED),
    "ModelCollection.compare": ("Rank both thresholds on exactly the same validation frames.",
                                "models/compare", PREDICTED),
    "ModelCollection.predict": ("Count the frames in which each model found an animal.",
                                "models/collection_predict", COMPARED),
    "ModelCollection.iter_predictions": ("Read one summary at a time and release each model before loading the next.",
                                         "models/stream", COMPARED),
    "ModelCollection.visualize": ("Compare the reference outlines with the two prediction panels, first the default cutoff and then 0.65.",
                                  "models/collection_preview", COMPARED),
    "ImagePrediction.foreground_score_map": ("Find the highest foreground score in each validation frame.",
                                             "models/foreground", PREDICTED),
    "PredictionResult.as_semantic": ("Combine the animal outlines and count the foreground pixels at a cutoff of 0.5.",
                                     "models/foreground", PREDICTED),
    "PredictionResult.save": ("Save the validation predictions and locate the manifest.",
                              "models/save_predictions", PREDICTED),
    "PredictionResult.summary": ("Check how many images were processed and how long prediction took.",
                                 "models/predict", LOADED),
    "PredictionResult.visualize": ("Inspect one saved prediction without repeating inference.",
                                   "models/plot", (*PREDICTED, "models/reference")),
    "calibrate_prediction_thresholds": ("Compare three foreground cutoffs while keeping frames from the same clip together.",
                                        "models/calibrate", (*PREDICTED, "models/reference")),
    "bounded_slug": ("Build a short filename from the model name and checkpoint hash.",
                     "models/identity_card", LOADED),
    "model_badges": ("Read the text and color for each label in the plot legend.", "models/labels", LOADED),
    "model_full_label": ("Include architecture and resolution in a results table.", "models/labels", LOADED),
    "model_label": ("Use a compact checkpoint label for the plot title.", "models/labels", LOADED),
    "model_presentation": ("Get a title and matching legend colors for a custom figure.",
                           "models/presentation", LOADED),
    "bundle.create": ("Package the weights with their input geometry and print the resulting checksum.",
                      "models/bundle", LOADED),
    "convert.prepare": ("Write the generated scenes as a training folder and locate the YAML file.",
                        "models/prepare", ("models/data",)),
    "wandb.configure": ("Record the model, task and validation count in a local offline run.",
                        "models/wandb_offline", PREDICTED),
    "WandbConfig": ("Set a project and run name for the next training session.", "models/tracking_config", ()),
    "wandb.upload": ("Test what happens to a local bundle when W&B cannot confirm publication.",
                     "models/upload", TRAINED),
}

TASKS = {
    "ImagePrediction.foreground_score_map": "segment",
    "PredictionResult.as_semantic": "segment",
    "ModelCollection.visualize": "semantic_segment",
    "calibrate_prediction_thresholds": "segment",
}


def check(run, scope, task, figures):
    from PIL import Image

    def plot(name):
        with Image.open(name) as image:
            assert image.format == "PNG"
            if task == "id":
                assert 576 <= image.width <= 760 and 860 <= image.height <= 1050, image.size
            else:
                # Each 3-inch panel occupies 576 pixels at the renderer's 2x scale.
                width = 576 * (4 if name == "thresholds.png" else 3)
                assert width <= image.width <= width + 256 and 700 <= image.height <= 920, image.size
            low, high = image.convert("L").getextrema()
            assert high - low > 50

    model = scope["model"]
    predictions = scope["predictions"]
    run("geometry")
    assert scope["geometry"].upscale_factor == 2
    run("identity_card")
    assert scope["details"]["hash"] == model.hash()
    run("labels")
    run("presentation")
    assert scope["legend"].label and scope["legend"].badges
    run("save_predictions")
    assert (scope["folder"] / "prediction-manifest.json").is_file()
    run("bundle")
    assert scope["archive"].path.is_file()
    run("single_compare")
    # Identification reports both crop-weighted and identity-weighted scores.
    assert len(scope["scores"].ranking) == (2 if task == "id" else 1)
    if task != "polo":
        run("provider")
        assert scope["selected"].files["notes.txt"].is_file()
        run("finish")
        assert scope["result"].finished
        run("reopen")
        assert scope["restored"].kind == model.kind
    run("single_preview")
    plot("validation.png")
    if task != "id":
        run("prepare")
        assert scope["prepared"].data_yaml.is_file()
        run("collection_predict")
        assert set(scope["by_name"]) == set(scope["models"].names)
        assert all(len(batch) == len(predictions) for batch in scope["by_name"].values())
        run("stream")
        assert not any(candidate.loaded for candidate in scope["models"])
    if task in ("segment", "semantic_segment"):
        run("foreground")
        assert all(record.mask.shape == (record.height, record.width) for record in scope["masks"])
    if task == "semantic_segment":
        run("collection_preview")
        plot("thresholds.png")
        if figures and model.kind == "ultralytics":
            figures.mkdir(exist_ok=True, parents=True)
            shutil.copyfile("thresholds.png", figures / "thresholds.png")
    if figures and task == "detect" and model.kind == "ultralytics":
        figures.mkdir(exist_ok=True, parents=True)
        shutil.copyfile("validation.png", figures / "validation.png")
    run("release")
    assert not model.loaded
