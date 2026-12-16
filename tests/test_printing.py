from __future__ import annotations

from importlib import import_module
from inspect import isclass
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.lib.pretty import pretty

import dataset_fixer as df
from dataset_fixer import bundle, id


def test_every_public_structure_has_a_display():
    # These classes already use a concise, domain-specific repr when printed.
    summaries = {
        df.ComparisonResult, df.DatasetComparisonResult, df.DatasetTrace,
        df.Model, df.ModelCollection, df.PredictionCache, df.SemanticComparisonResult,
    }
    root = Path(df.__file__).parent
    for path in root.rglob("__init__.py"):
        package = import_module(".".join(("dataset_fixer", *path.parent.relative_to(root).parts)))
        for name in package.__all__:
            cls = getattr(package, name)
            if not isclass(cls) or getattr(cls, "_is_protocol", False):
                continue
            if cls.__str__ is object.__str__:
                assert cls in summaries and cls.__repr__ is not object.__repr__, name


def test_print_sample_trace_keeps_provenance_and_relative_paths(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    original = tmp_path / "source" / "bird.jpeg"
    sample = df.SampleTrace(
        output_image="train/bird.jpeg", parent_image=str(original), original_image=str(original),
        resolved_parent_image=original, resolved_original_image=original, parent_sha256=None,
        original_sha256=None, tile_index=2, crop=(10, 20, 70, 80),
        transformation_chain=({"operation": "tile", "settings": {"tile_size": 60}},),
    )
    node = df.DatasetTraceNode("12", "source", original.parent, True, False, 1, "current")
    trace = df.DatasetTrace((node,), (sample,))
    print(trace)
    print(trace.for_sample("bird.jpeg"))
    text = capsys.readouterr().out
    assert "path=source" in text
    assert "SampleTrace(\n  output_image='train/bird.jpeg'," in text
    assert "resolved_original_image=Path('source/bird.jpeg')" in text
    assert "tile_index=2" in text
    assert "crop=(10, 20, 70, 80)" in text
    assert "'operation': 'tile'" in text
    assert str(tmp_path) not in text
    assert sample.original_image == str(original)


def test_training_display_avoids_runtime_objects_and_credentials():
    class Run:
        def __repr__(self):
            raise AssertionError("Training runtime should not be inspected")

    run = Run()
    session = df.TrainingSession(wandb=df.WandbConfig(run=run, project="birds"))
    assert "project='birds'" in str(session)
    assert "trainer=<Run>" in str(df.TrainingEvent("train_start", trainer=run))
    config = df.WandbConfig(init={
        "API_KEY": "private-key", "headers": {"authorization": "credential-value", "cookie": "private-cookie"},
        "auth": "private-auth",
        "url": "https://name:password@host/weights?token=private-token",
    })
    text = str(config)
    assert pretty(config) == text
    assert "<redacted>" in text and "https://host/weights" in text
    assert "private" not in text and "password" not in text and "credential-value" not in text
    weights = Path("snapshots/best.pt")
    archive = bundle.Bundle(Path("bird.zip"), 100, "abc", {}, ("weights/best.pt",))
    result = df.TrainingResult(
        None, None, df.TrainingConfig(), Path("run"), session,
        wandb_run=run, best_weights=weights, bundle=archive, finished=True,
    )
    session.results.append(result)
    assert "best_weights=Path('snapshots/best.pt')" in str(result)
    assert "path=Path('bird.zip')" in str(result)
    assert "finished=True" in str(result)
    assert result._model is None


def test_print_predictions_highlights_decisions_and_bounds_large_data():
    predictions = df.ImagePrediction(
        "id", Path("frame.png"), "frame.png", 4, 4,
        metadata={"embedding": list(range(10000)), "identity_id": "bird",
                  "similarity": 0.78, "rejected": False},
    )
    text = str(predictions)
    assert "identity_id='bird'" in text and "similarity=0.78" in text and "rejected=False" in text
    assert "embedding" not in text
    masks = df.ImagePrediction("mask", Path("frame.png"), "frame.png", 4, 4,
                               mask=np.ones((4, 4), dtype=np.uint8))
    assert "mask=ndarray(shape=(4, 4), dtype=uint8)" in str(masks)
    result = df.PredictionResult("animal", "id", "id", "torch", (predictions,) * 10000, 0.3)
    assert "len=10000" in str(result) and len(str(result)) < 500
    gallery = id.Gallery(np.ones((2, 1024)), ("alfa", "bravo"), ({}, {}), "model")
    assert "embeddings=ndarray(shape=(2, 1024), dtype=float32)" in str(gallery)
    scores = pd.DataFrame({"score": [0.7] * 1000})
    calibration = df.ThresholdCalibrationResult(Path("report"), {"animal": 0.5}, scores, scores, scores, scores)
    assert "threshold_scores=DataFrame(shape=(1000, 1))" in str(calibration)
