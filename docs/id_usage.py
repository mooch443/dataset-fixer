"""ID examples use the same synthetic clips as the training walkthrough."""

from pathlib import Path
import shutil


def check(run, scope, figures):
    from PIL import Image

    run("id_crops")
    assert scope["counts"].samples.tolist() == [12, 12, 12]
    run("id_scores")
    scores = scope["scores"]
    gallery = scope["gallery"]
    assert scores.shape == (len(scope["predictions"]), len(gallery.identities))
    assert gallery.identities[scores[0].argmax()] == scope["predictions"][0].identity_id
    run("id_gallery")
    assert scope["restored"].fingerprint == gallery.fingerprint

    sizes = {
        "id_references": (1828, 1540),
        "id_attention": (1212, 910),
        "id_reference_attention": (1188, 2546),
        "id_markings": (828, 628),
    }
    for name, (width, height) in sizes.items():
        run(name)
        path = Path(name.replace("_", "-") + ".png")
        with Image.open(path) as image:
            low, high = image.convert("L").getextrema()
            assert image.format == "PNG" and high - low > 50
            # Captions use the rendering host's font metrics.
            assert abs(image.width - width) <= 24 and abs(image.height - height) <= 48, (path, image.size)
        if figures:
            figures.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, figures / path)
    assert scope["effects"].clip_id.nunique() >= 2

    run("id_open_set")
    assert "individual-0002" not in scope["reserved"].training.classes.values()
    run("id_encoder")
    run("id_train_open")
    run("id_calibrate")
    run("id_calibrate_model")
    assert scope["threshold"].threshold == scope["cutoff"].threshold
    run("id_rejection")
    matches, cutoff = scope["matches"], scope["restored_cutoff"]
    assert cutoff.unknown_queries == 6 and cutoff.achieved_fpir <= cutoff.target_fpir
    assert len(matches) == len(scope["predictions"])
    # A query may land near the threshold. Verify the decision made on its actual score.
    for match in matches:
        assert match.rejected == (match.similarity < cutoff.threshold)
        assert match.rejected == (match.identity_id is None)


_DATA = ("models/data",)
_SETUP = (*_DATA, "models/config")
_TRAINED = (*_SETUP, "models/train_id", "models/load")
_ENROLLED = (*_TRAINED, "models/predict_id")
_OPEN = (*_SETUP, "models/id_open_set", "models/id_encoder")
_OPEN_TRAINED = (*_OPEN, "models/id_train_open")
_CALIBRATED = (*_OPEN_TRAINED, "models/id_calibrate_model")

USAGE = {
    "id.Protocol": ("Select up to two reference images per animal before training.", "models/train_id", _SETUP),
    "id.from_dataset": ("Count the labeled boxes for each animal across the four clips.", "models/id_crops", _DATA),
    "id.stats": ("Check how many crops and clips each of the three animals contributes.", "models/id_crops", _DATA),
    "id.train": ("Train an encoder and select two reference crops per animal for enrollment.", "models/train_id", _SETUP),
    "Model.enroll": ("Match a validation crop against the animals in the training clips.", "models/predict_id", _TRAINED),
    "Model.embed": ("Compare the first validation crop with each enrolled animal.", "models/id_scores", _ENROLLED),
    "id.Gallery.scores": ("Print the first query’s best similarity to each animal.", "models/id_scores", _ENROLLED),
    "id.Gallery.save": ("Save the gallery with its reference crops so both can travel together.", "models/id_gallery", _ENROLLED),
    "id.Gallery.load": ("Reopen the saved gallery and check its reference counts.", "models/id_gallery", _ENROLLED),
    "id.Gallery.validate": ("Check that a saved gallery matches the encoder before using it.", "models/id_gallery", _ENROLLED),
    "id.Gallery.visualize": ("Inspect the two reference crops selected for each animal.", "models/id_references", _ENROLLED),
    "id.Gallery.visualize_attention": (
        "Compare each reference crop with its overlay. Red highlights areas that support this animal more than the others.",
        "models/id_reference_attention", _ENROLLED,
    ),
    "id.visualize_attention": (
        "Look for red patches that support the predicted match and blue patches that favor a rival.",
        "models/id_attention", _ENROLLED,
    ),
    "id.explain_markings": (
        "Blur the marked region in each clip to test whether it helps identify the animal.",
        "models/id_markings", _ENROLLED,
    ),
    "id.Protocol.open_set": (
        "Reserve the third animal for validation and verify that only two remain in training.",
        "models/id_open_set", _DATA,
    ),
    "id.register_backbone": (
        "Register a compact encoder that produces 16 features per crop for training.",
        "models/id_encoder", (),
    ),
    "id.default_augmentations": (
        "Train the custom encoder on augmented crops of the two known animals.",
        "models/id_train_open", _OPEN,
    ),
    "TrainingResult.calibrate": (
        "Use the reserved animal to choose a rejection threshold.", "models/id_calibrate", _OPEN_TRAINED,
    ),
    "Model.calibrate": (
        "Calibrate a specific gallery using the animal left out of training and enrollment.",
        "models/id_calibrate_model", _OPEN_TRAINED,
    ),
    "id.RejectionCalibration.save": (
        "Save the rejection threshold and try it on the validation queries.",
        "models/id_rejection", _CALIBRATED,
    ),
    "id.RejectionCalibration.load": (
        "Count how many validation queries the saved threshold rejects.",
        "models/id_rejection", _CALIBRATED,
    ),
    "id.RejectionCalibration.validate": (
        "Check the threshold against the encoder and gallery before applying it.",
        "models/id_rejection", _CALIBRATED,
    ),
}


EXPLANATIONS = {
    "models/train_id": "The [protocol](/api/id/protocol/) reserves up to two references per animal. "
                       "The printed ZIP contains the trained encoder for later enrollment.",
    "models/id_crops": "The [crop counts](/api/id/stats/) show that each animal appears in all four clips "
                       "and contributes twelve samples.",
    "models/predict_id": "The [gallery](/api/id/gallery/) holds the reference animals. In the first result, "
                         "[identity_id](/api/imageprediction/#identity_id) names the closest match.",
    "models/id_scores": "Each key names an [enrolled animal](/api/id/gallery/#identities). "
                        "The largest value identifies the closest match for the first query.",
    "models/id_gallery": "After [validation](/api/id/gallery/#validate), the summary shows how many candidates "
                         "each animal had and whether any fell short of the requested reference count.",
    "models/id_references": "The [three columns](/api/dataset/#visualize-columns) show six reference crops. "
                            "Check that both crops of each animal show useful identifying features.",
    "models/id_reference_attention": "Each [overlay](/api/id/gallery/#visualize_attention) highlights which areas "
                                     "of the reference crop help distinguish the animal from its rivals.",
    "models/id_attention": "The [two queries](/api/id/visualize_attention/#samples) show whether the match "
                           "depends on the animal’s markings or on the background.",
    "models/id_markings": "A positive [effect](/api/id/explain_markings/) means that blurring the marked patch "
                          "weakened the match in that clip. Negative values mean the match got stronger.",
    "models/id_open_set": "Only the first two animals appear in the training counts. The "
                          "[reserved animal](/api/id/protocol/#open_set-unknown_identities) supplies unknown queries.",
    "models/id_encoder": "Pooling collapses each feature map to one value. Flattening leaves the "
                         "[16 features](/api/id/register_backbone/#feature_dim) declared during registration.",
    "models/id_train_open": "The [default augmentations](/api/id/default_augmentations/) vary the training crops. "
                            "The printed ZIP stores the encoder trained on the two known animals.",
    "models/id_calibrate": "The first number counts six unknown queries. The second is the cutoff for the "
                           "[1% false identification target](/api/trainingresult/#calibrate-target_fpir). "
                           "Six queries are too few to establish that rate reliably.",
    "models/id_calibrate_model": "The printed threshold applies to this [gallery](/api/model/#calibrate-gallery) "
                                 "and encoder. Its 1% target concerns matches accepted for unknown animals.",
    "models/id_rejection": "The [saved threshold](/api/id/rejectioncalibration/#save) applies to every validation "
                           "query. The count includes known animals whose scores fell below it.",
}
