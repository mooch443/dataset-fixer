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
    "TrainingSession": ("Configure W&B tracking and full recovery checkpoints before training.", "models/tracking_config", ()),
    "bundle.Config": ("Keep the dataset name and model geometry with the checkpoint.", "models/bundle", LOADED),
    "bundle.Outcome": ("Choose the checkpoint to package with the model settings.", "models/bundle", LOADED),
    "train": ("Start a fresh run and verify the backup in a local example folder.",
              "models/drive_backup", (*TRAINED, "models/drive_setup")),
    "TrainingSession.train": ("Train a small detector on two clips and reserve two more for validation.",
              "models/train_yolo", CONFIGURED),
    "CheckpointProvider.checkpoints": ("Try a checkpoint provider that adds your notes to the native files.",
                                       "models/provider", TRAINED),
    "TrainingSession.finish": ("Retry any pending writes before copying the final bundle.",
                               "models/finish", TRAINED),
    "TrainingResult.evaluate": ("Check the chosen checkpoint on two held-out frames.",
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
    "ModelCollection.iter_predictions": ("Count images for one model at a time and release it before loading the next.",
                                         "models/stream", COMPARED),
    "ModelCollection.visualize": ("Check how much foreground survives a change in cutoff from 0.45 to 0.65.",
                                  "models/collection_preview", PREDICTED),
    "ImagePrediction.foreground_score_map": ("Check the range of foreground scores before applying a cutoff.",
                                             "models/foreground", PREDICTED),
    "PredictionResult.as_semantic": ("Count foreground pixels at two cutoffs without running inference again.",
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
    "ImagePrediction.foreground_score_map": "semantic_segment",
    "PredictionResult.as_semantic": "semantic_segment",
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


EXPLANATIONS = {
    "models/drive_backup": "The [backup](/api/checkpointconfig/#backup_dir) has the same digest as the local bundle. "
                           "Reopening it identifies an Ultralytics detection model. To restore the optimizer as well, "
                           "pass the ZIP to [`TrainingSession(resume=...)`](/api/trainingsession/#init-resume).",
    "models/config": "The first record shows a single [epoch](/api/trainingconfig/#epochs) with two images per batch. "
                     "The second sets the [checkpoint interval](/api/checkpointconfig/#every_n_epochs) to one epoch.",
    "models/train_yolo": "The YAML file initializes the detector locally. When the [session](/api/trainingsession/) "
                         "closes, the printed [bundle](/api/trainingresult/#bundle) path points to the trained model ZIP.",
    "models/bundle": "The [checkpoint](/api/bundle/outcome/#checkpoint) supplies the weights. "
                     "The printed archive includes its path, byte count and SHA-256 digest so you can verify a copy.",
    "models/provider": "The provider adds the notes to the [checkpoint files](/api/checkpoints/#files). "
                       "The two paths show that the best weights and the notes are both available.",
    "models/finish": "Once [finish](/api/trainingsession/#finish) returns, the printed ZIP is ready to copy.",
    "models/evaluate": "The [ranking](/api/comparisonresult/#ranking) scores the checkpoint on two validation frames. "
                       "The last line gives the folder containing the evaluation report.",
    "models/geometry": "Each side doubles from 256 to 512 pixels, so the [scale factor](/api/geometry/#upscale_factor) is 2.",
    "models/local": "The first line gives the [name](/api/model/#name) and [backend](/api/model/#kind). "
                    "Check the [architecture](/api/model/#model_type) and [task](/api/model/#task) on the second line "
                    "to confirm you opened the right [file](/api/model/#path).",
    "models/identity_card": "The [hash](/api/model/#hash) distinguishes this export from another run with the same name. "
                            "The remaining values show the task and input resolution.",
    "models/release": "After [unloading](/api/model/#unload), the first line reads `False`. "
                      "The second confirms that all six validation records remain available.",
    "models/predict_files": "The [summary](/api/predictionresult/#summary) counts images and detections separately. "
                            "Even an image with zero detections has an [image record](/api/imageprediction/).",
    "models/single_compare": "The single row in the [ranking](/api/comparisonresult/#ranking) gives the checkpoint’s "
                             "score across the validation split.",
    "models/single_preview": "The [saved image](/api/model/#visualize-destination) shows the original frame, "
                             "its labels and the model output from left to right.",
    "models/compare": "The [ranking labels](/api/modelcollection/#compare-model_identity) distinguish two thresholds "
                      "on the same [architecture](/api/model/#model_type). Equal scores mean that raising the cutoff "
                      "to 0.65 gave no gain.",
    "models/collection_predict": "Each [prediction batch](/api/predictionresult/) contributes one count per frame "
                                 "with a detection, even if several animals appear in it.",
    "models/stream": "Each line gives the model name and number of processed images. "
                     "The [unload option](/api/modelcollection/#iter_predictions-unload) frees each runtime in turn.",
    "models/collection_preview": "Compare the last two panels of the [saved figure](/api/modelcollection/#visualize-destination) "
                                 "to see which pixels disappear at the stricter cutoff.",
    "models/foreground": "Compare the [score range](/api/imageprediction/#foreground_score_map) with each "
                         "[cutoff](/api/predictionresult/#as_semantic-prediction_threshold). If the cutoff is above the maximum, "
                         "the mask is empty. Below the minimum, even the background becomes foreground.",
    "models/save_predictions": "The printed path locates the manifest in the [export folder](/api/predictionresult/#save-destination).",
    "models/predict": "The first value counts the six validation images. The second gives the "
                      "[inference time](/api/predictionresult/#summary) in seconds for the whole split.",
    "models/plot": "The [single sample](/api/predictionresult/#visualize-samples) comes from an existing prediction batch. "
                   "The figure lets you compare the reference labels and model output on that frame.",
    "models/calibrate": "Grouping by [clip folder](/api/calibrate_prediction_thresholds/#group_by) keeps adjacent frames "
                        "in the same fold. The printed mapping gives the recommended cutoff for each model.",
    "models/labels": "The [full label](/api/model_full_label/) adds architecture and resolution to the short title. "
                     "The remaining lines pair each badge with its display color.",
    "models/presentation": "The first line gives the [title](/api/modelpresentation/#label). "
                           "Each pair on the next line gives a badge and its color.",
    "models/prepare": "The printed [YAML path](/api/convert/prepare/) points the trainer to the exported images and labels.",
    "models/wandb_offline": "The [run configuration](/api/wandb/configure/#config) includes a model family derived from "
                            "the framework and task. The logged count covers all six validation frames.",
    "models/tracking_config": "The [project](/api/wandbconfig/#project) groups runs. The [display name](/api/wandbconfig/#name) "
                              "is `animals`. [Full checkpoints](/api/checkpointconfig/#wandb_contents) include the optimizer "
                              "state needed to [resume from W&B](/training/checkpoints/#resume-from-wb-or-drive).",
    "models/upload": "Offline mode leaves publication unconfirmed. The second line checks that the "
                     "[bundle](/api/trainingresult/#bundle) still exists locally.",
}
