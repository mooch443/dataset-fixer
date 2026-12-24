"""Exercise the published model examples in an isolated CPU workspace."""

import argparse
from functools import partial
from io import StringIO
from contextlib import chdir
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from previews import record
from usage import RECIPES, backend, source as example_source


EXAMPLES = Path(__file__).resolve().parent / "examples" / "models"
POLO_COMMIT = "b2f995e1d15edcf30b546fd45e8d25d159d633e2"
TASKS = {
    "yolo": ("detect", "segment", "semantic_segment", "pose", "polo"),
    "rfdetr": ("detect", "segment", "pose"),
    "nnunet": ("semantic_segment",),
    "id": ("id",),
}


def check(family, task, figures):
    import torch
    from PIL import Image

    torch.manual_seed(7)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    scope = {}
    bindings = {}

    def run(name, *, share=True):
        source = EXAMPLES / f"{name}.py"
        print(f"Running {source.name} for {family}/{task}", flush=True)
        key = f"models/{name}"
        default_task, setup = RECIPES[key]
        # Check each published script in its own namespace. Share expensive trained
        # objects, but never let an unrelated example supply an undeclared name.
        published = (family, task) == (backend(key), default_task)
        if published:
            namespace = {}
            for step in setup:
                namespace.update(bindings[step])
        else:
            namespace = scope.copy()
        before = namespace.copy()
        # Capture the snippet's own prints, excluding training progress and dependencies.
        output = StringIO()
        namespace["print"] = partial(print, file=output)
        exec(compile(example_source(key, task), str(source), "exec"), namespace)
        del namespace["print"]
        if published:
            if name == "preview_rfdetr":
                assert "2560 must be divisible by 24" in output.getvalue() and "2544 or 2568" in output.getvalue()
            record(key, output.getvalue())
        bindings[key] = {k: v for k, v in namespace.items() if k not in before or v is not before[k]}
        if share:
            scope.update(bindings[key])
        if log := os.environ.get("FIXER_DOCS_COVERAGE"):
            with open(log, "a", encoding="utf-8") as stream:
                print(name, file=stream)
        return bindings[key]

    def check_grid(path, name, publish):
        with Image.open(path) as image:
            low, high = image.convert("L").getextrema()
            assert image.format == "PNG" and low < high
            assert 1152 <= image.width <= 1408 and 680 <= image.height <= 900, image.size
        if figures and publish:
            figures.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, figures / f"{name}.png")

    run("data")
    assert scope["task"] == task
    dataset = scope["dataset"]
    assert set(dataset.splits) == {"train", "val"}
    if task == "polo":
        run("train_polo")
        assert scope["native"].task == "locate" and scope["native"].trainer.best.is_file()
    else:
        if family in {"yolo", "rfdetr"}:
            run(f"preview_{family}", share=False)
            check_grid(f"{family}.png", family, task == "pose")
        run("config")
        run(f"train_{family}")
        result = scope["result"]
        assert result.best_weights.is_file()
        assert result.resumable_checkpoint.is_file()
        assert result.bundle.path.is_file() and result.finished
        def check_fine_tuning(tuned):
            assert tuned.finished and tuned.bundle.path.is_file()
            assert tuned.output_dir != result.output_dir and result.bundle.path.is_file()
            assert tuned.selection.weights.is_file() and tuned.selection.resume is None
            assert tuned.selection.family == result.selection.family and tuned.selection.task == task

        # These examples open their own sessions. Keep the original session
        # paired with its result for subsequent evaluation and publication.
        check_fine_tuning(run("fine_tune", share=False)["tuned"])
        run("checkpoints")
        run("save_local")
        if family in {"yolo", "rfdetr"}:
            adapted = run("fine_tune_files", share=False)["adapted"]
            check_fine_tuning(adapted)
            grid = adapted.auxiliary_files["training/augmentations.png"]
            check_grid(grid, "shared", family == "yolo" and task == "detect")
        if family == "yolo":
            run("local")
            assert scope["model"].kind == "ultralytics"
            assert scope["model"].task == task
            assert scope["model"].model_type == result.model.model_type == f"yolo26n{scope['suffix'][task]}"
        run("load")
        assert scope["model"].name
        run("predict_id" if family == "id" else "predict")
        run("reference")
    predictions = scope["predictions"]
    assert predictions.task == task and len(predictions) > 0
    assert predictions.model_kind == ("ultralytics" if family == "yolo" else family)
    if family == "id":
        from id_usage import check as check_id
        check_id(run, scope, figures)
    else:
        from media_usage import check_model
        check_model(run, scope, task)
    run("plot")
    if task in ("segment", "semantic_segment"):
        assert all(record.reference_mask_path for record in scope["preview"])
    with Image.open("predictions.png") as image:
        image.load()
        low, high = image.convert("L").getextrema()
        assert image.format == "PNG" and low < high
        # One row at 2x scale. Font metrics affect the model heading and label widths.
        if task == "id":
            assert 576 <= image.width <= 760 and 860 <= image.height <= 1050, image.size
        else:
            assert 1152 <= image.width <= 1408 and 580 <= image.height <= 690, image.size
    if task != "polo":
        run("evaluate")
        report = scope["report"]
        assert not report.ranking.empty and report.cohort_verified
    if task != "id":
        run("compare")
        assert len(scope["cached"]) == len(predictions)
        comparison = scope["comparison"]
        assert len(comparison.ranking) == 2 and comparison.cohort_verified
        if family == "yolo" and task == "detect":
            assert set(comparison.ranking["model_type"]) == {scope["model"].model_type}
    if task in ("segment", "semantic_segment"):
        run("calibrate")
        assert scope["calibration"].recommendations[scope["model"].name] in (0.25, 0.5, 0.75)
    if task == "semantic_segment":
        semantic = run("semantic_scores", share=False)
        assert semantic["scores"].cohort_verified
        assert semantic["reason"] == "missing-probability-maps"
        assert len(semantic["updated"]) == len(predictions)
    run("wandb_offline")
    assert scope["run"].config["task"] == task
    from model_usage import check
    check(run, scope, task, figures)
    if family == "yolo" and task == "detect":
        run("events")
        recovered = run("cache_errors", share=False)
        assert recovered["reason"] == "missing" and len(recovered["cached"]) == len(predictions)
        run("predict_files")
        assert scope["predictions"].task == task and len(scope["predictions"]) == len(predictions)
        run("tracking_config")
        # Exercise the same recovery call with the full local bundle, without a remote write.
        recovery = run("resume_wandb", share=False)
        assert recovery["start_training"] is False and recovery["config"].epochs == 20
        continued = recovery["continue_run"]("animals-model.zip", scope["df"].TrainingConfig(epochs=2))
        assert continued.finished and continued.bundle.path.is_file()
        assert continued.selection.resume and continued.checkpoints.epoch == 1
        run("upload")
        assert not scope["published"].uploaded and scope["published"].path.is_file()
        run("drive_setup")
        run("drive_backup")
        assert scope["trial"].copied_digest == scope["trial"].bundle.sha256
        assert scope["restored"].kind == "ultralytics"
    if figures:
        figures.mkdir(exist_ok=True, parents=True)
        shutil.copyfile("predictions.png", figures / f"{family}-{task}.png")
    print(f"Verified {family}/{task}", flush=True)


def check_polo(source, figures):
    """Keep the original POLO backend separate from the installed Ultralytics."""
    if source is None:
        source = Path.cwd() / "POLO"
        subprocess.run(["git", "init", "--quiet", source], check=True)
        subprocess.run(["git", "fetch", "--depth=1", "https://github.com/gigumay/POLO.git",
                        POLO_COMMIT], cwd=source, check=True)
        subprocess.run(["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"], cwd=source, check=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    if head != POLO_COMMIT:
        raise ValueError(f"Expected POLO at {POLO_COMMIT}, found {head}")
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "ultralytics"], cwd=source, text=True
    )
    if changes:
        raise ValueError(f"Expected clean POLO Python sources in {source}")

    # This legacy trainer loads its own freshly created optimizer checkpoint.
    # The override and the fork are visible only to this clean, single-use process.
    command = [sys.executable, Path(__file__).resolve(), "--family", "yolo", "--task", "polo", "--polo-worker"]
    if figures:
        command.extend(["--figures", figures])
    subprocess.run(command, env={**os.environ, "PYTHONPATH": str(source),
                                 "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=TASKS, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--figures", type=Path, help="Copy verified prediction plots into this directory")
    parser.add_argument("--polo-source", type=Path, default=os.environ.get("DATASET_FIXER_POLO_SOURCE"),
                        help="Existing pinned POLO checkout. By default fetch it into a temporary directory.")
    parser.add_argument("--polo-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.task not in TASKS[args.family]:
        parser.error(f"{args.family} tasks are {', '.join(TASKS[args.family])}")
    if log := os.environ.get("FIXER_DOCS_COVERAGE"):
        os.environ["FIXER_DOCS_COVERAGE"] = str(Path(log).resolve())
    figures = args.figures.resolve() if args.figures else None
    if args.task == "polo" and not args.polo_worker:
        source = args.polo_source.resolve() if args.polo_source else None
        with TemporaryDirectory(prefix="fixer-polo-") as working, chdir(working):
            check_polo(source, figures)
        return
    with TemporaryDirectory(prefix="fixer-model-") as working, chdir(working):
        os.environ.update(
            PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
            DATASET_FIXER_CACHE_DIR=str(Path.cwd() / "cache"),
            XDG_CACHE_HOME=str(Path.cwd() / ".cache"),
            YOLO_CONFIG_DIR=str(Path.cwd() / "yolo"), YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
            MPLBACKEND="Agg",
            WANDB_MODE="offline",
            WANDB_DATA_DIR=str(Path.cwd() / "wandb-data"),
            HF_HUB_OFFLINE="1", nnUNet_compile="false",
            NO_ALBUMENTATIONS_UPDATE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1", RAYON_NUM_THREADS="1", TOKIO_WORKER_THREADS="1",
            POLARS_MAX_THREADS="1", MKL_NUM_THREADS="1",
        )
        os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / "mpl"))
        check(args.family, args.task, figures)


if __name__ == "__main__":
    main()
