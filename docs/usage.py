"""Join the reference, downloads and native checks to the same executable sources."""
import ast
import json
import re
from pathlib import Path
from textwrap import indent

import data_usage
import id_usage
import media_usage
import model_usage
from model_usage import CONFIGURED, TRAINED, LOADED

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT / "examples"
DOWNLOADS = ROOT / "public/examples"
USAGE = {**data_usage.USAGE, **id_usage.USAGE, **media_usage.USAGE, **model_usage.USAGE}
TASKS = {**model_usage.TASKS, **media_usage.TASKS, **dict.fromkeys(id_usage.USAGE, "id")}
EXTERNAL = {"public_examples.download_sawit_examples"}

# A returned record is best introduced where readers can see the code that made it.
# Reuse the complete program from its guide, including inputs and printed fields.
RESULT_EXAMPLES = {
    "Checkpoints": ("Keep the selected weights and add experiment notes to the saved files.", "models/provider"),
    "TrainingEvent": ("Check how a progress callback numbers the first completed epoch.", "models/events"),
    "training.TrainingCallback": ("Test a progress callback before starting a training run.", "models/events"),
    "ModelTypes": ("Select RF-DETR explicitly for a short training run.", "models/train_rfdetr"),
    "ModelBadge": ("Pair each label in a legend with its display color.", "models/labels"),
    "ModelPresentation": ("Build a title and legend for a model plot.", "models/presentation"),
    "DatasetTraceNode": ("Inspect the first dataset in the history of an exported split.", "data/api_trace"),
    "VideoPrediction": ("Find the recording and the CSV for the first video.", "models/media_video"),
    "PredictionCacheMissError": ("Check whether predictions are available without running inference.", "models/cache_errors"),
    "PredictionScoreUnavailableError": ("Check whether a saved mask supports a different threshold.", "models/semantic_scores"),
    "SemanticComparisonResult": ("Read the validation Dice score before changing the cutoff.", "models/semantic_scores"),
    "convert.Kind": ("Select a training layout that matches the annotation task.", "models/prepare"),
    "convert.Prepared": ("Locate the YAML file for the generated training layout.", "models/prepare"),
    "TrainingResult": ("Find the selected weights and open the model after training.", "models/load"),
    "bundle.Bundle": ("Check the ZIP contents and checksum before copying it.", "models/bundle"),
    "SampleTrace": ("Find a bird photo’s original path and the transformations that led to this split.", "data/api_trace"),
    "ImagePrediction": ("Inspect the first validation frame, including any detected objects.", "models/predict_files"),
    "ComparisonResult": ("Rank two prediction thresholds on the same six validation frames.", "models/compare"),
    "DatasetComparisonResult": ("Check that moving six images into validation preserved the total.", "data/report"),
    "ThresholdCalibrationResult": ("Look up the selected threshold for each model.", "models/calibrate"),
}


EXPLANATIONS = {
    **data_usage.EXPLANATIONS,
    **model_usage.EXPLANATIONS,
    **id_usage.EXPLANATIONS,
    **media_usage.EXPLANATIONS,
    "models/load": "The [training result](/api/trainingresult/#model) opens the best checkpoint. The last line identifies the model and its backend.",
    "models/events": "The [epoch index](/api/trainingevent/#epoch) starts at zero. The callback adds one so the first completed epoch prints as `1`.",
    "models/cache_errors": "[Cache-only prediction](/api/model/#predict-cache_only) reports `missing` for the empty folder. Retrying without that restriction runs inference and fills the [cache](/api/model/#predict-prediction_cache). The last call reads all six results without running inference again.",
    "models/semantic_scores": "The [ranking](/api/semanticcomparisonresult/#ranking) compares the model with the validation masks. The copy keeps the first mask but drops its probabilities, so [changing the threshold](/api/predictionresult/#as_semantic) reports `missing-probability-maps`. The original predictions still have probabilities, so the final call produces six masks at 0.75. If you have only the masks, omit the threshold to keep them unchanged.",
    "models/train_rfdetr": "The [RF-DETR selection](/api/modeltypes/#rfdetr) uses a single training batch. The printed [bundle path](/api/trainingresult/#bundle) points to the saved model.",
}


# A guide uses the same prerequisites as the API entry for the same operation.
# Add entries here only for operations exclusive to the guides.
RECIPES = {
    "data/duplicates": ("detect", data_usage.EXPORT),
    "models/data": ("detect", ()),
    "models/preview_yolo": ("pose", ("models/data",)),
    "models/preview_rfdetr": ("pose", ("models/data",)),
    "models/events": ("detect", ()),
    "models/cache_errors": ("detect", LOADED),
    "models/semantic_scores": ("semantic_segment", model_usage.PREDICTED),
    "models/checkpoints": ("detect", TRAINED),
    "models/resume_wandb": ("detect", ()),
    "models/fine_tune": ("detect", TRAINED),
    "models/fine_tune_files": ("detect", (*TRAINED, "models/save_local")),
    "models/load": ("detect", TRAINED),
    "models/drive_setup": ("detect", ()),
    "models/drive_backup": ("detect", (*TRAINED, "models/drive_setup")),
    "models/save_local": ("detect", TRAINED),
    "models/reopen": ("detect", (*TRAINED, "models/save_local")),
    "models/reference": ("segment", LOADED),
    "models/train_nnunet": ("semantic_segment", CONFIGURED),
    "models/train_rfdetr": ("detect", CONFIGURED),
    "models/train_polo": ("polo", ("models/data",)),
}
for key, (_, name, setup) in USAGE.items():
    recipe = TASKS.get(key, "detect"), setup
    if RECIPES.setdefault(name, recipe) != recipe:
        raise ValueError(f"{name} has conflicting setup steps")
for path in (SOURCES / "data").glob("*.py"):
    RECIPES.setdefault(f"data/{path.stem}", ("detect", ()))


def backend(name):
    task, setup = RECIPES[name]
    if task == "id":
        return "id"
    for family in ("rfdetr", "nnunet"):
        if f"models/train_{family}" in (*setup, name) or name == f"models/preview_{family}":
            return family
    return "yolo"


# The guide and API reference share both the script and the resulting figure.
PLOTS = {
    "models/preview_yolo": ("models/yolo", "Original pose labels and a rotated YOLO training frame"),
    "models/preview_rfdetr": ("models/rfdetr", "Original pose labels and a rotated RF-DETR training frame"),
    "models/fine_tune_files": ("models/shared", "One original training frame and its augmented version"),
    "data/filter_tiles": ("data/points", "Three POLO tiles with an animal center and radius marked in each"),
    "data/masks": ("data/masks", "Two synthetic frames with the foreground masks overlaid"),
    "data/duplicates": ("data/duplicate", "The duplicate bird photo kept in validation and excluded from training"),
    "data/api_repair": ("data/repair", "The bird's crossed red outline and the repaired green mask side by side"),
    "data/augment": ("data/augment", "Original bird and its mirrored copy with a matching box"),
    "data/visualize": ("data/annotations", "Twelve training photos with class labels and bounding boxes"),
    "data/customize": ("data/detail", "Zoomed-in animal crops with high-contrast boxes"),
    "data/open": ("data/overview", "Annotated photos and class counts for the 12 training images"),
    "data/plot": ("data/preview", "Three camera-trap photos with their bounding boxes"),
    "data/inspect_samples": ("data/selection", "Three labeled photos from the training set"),
    "data/report": ("data/comparison", "Training and validation counts before and after splitting"),
    "data/synthetic": ("data/pose", "Head and tail points in two synthetic frames"),
    "data/identity": ("data/crops", "Three individuals from the held-out clip"),
    "models/single_preview": ("models/validation", "A validation frame and the model output"),
    "models/collection_preview": ("models/thresholds", "Foreground masks at two thresholds"),
    "models/plot": ("models/yolo-detect", "Labels and predictions for a validation frame"),
    "models/id_references": ("models/id-references", "Reference crops for each gallery animal"),
    "models/id_attention": ("models/id-attention", "Query locations that affect the match score"),
    "models/id_reference_attention": ("models/id-reference-attention", "Reference crops and their attention maps"),
    "models/id_markings": ("models/id-markings", "Effect of blurring markings across clips"),
}
LIVE = {"data/" + name for name in (
    "api_repair",
    "open", "validate", "visualize", "split", "tile", "balance", "api_add", "api_move_class", "api_move_group", "api_rename", "api_task",
)}


def source(name, task="detect"):
    code = (SOURCES / (name + ".py")).read_text().strip()
    if name == "models/data":
        # Apply the same one-line edit readers make in the training walkthrough.
        code = code.replace('task = "detect"', f'task = "{task}"', 1)
    return code


def needs_photos(program):
    return bool(re.search(r"""Dataset\.open\(\s*["']animals["']""", program))


def script(name):
    """Assemble a complete program that can be run again without overwriting a run."""
    task, setup = RECIPES[name]
    parts = (*setup, name)
    body = "\n\n".join(source(part, task) for part in parts)
    # Isolate output paths even on the second run. Only photo examples need input files.
    if "models/data" in parts or name.startswith(("data/", "external/")):
        photos = needs_photos(body)
        # Different tasks can give the same frames different labels.
        training = "models/data" in parts
        preamble = (("import os\n" if training else "")
                    + "from contextlib import chdir\nfrom tempfile import mkdtemp\n"
                    + ("from shutil import copytree\n" if photos else "")
                    + '\nwork = mkdtemp(prefix="fixer-", dir=".")\nprint("Example folder", work)\n'
                    + ('os.environ["DATASET_FIXER_CACHE_DIR"] = os.path.abspath(os.path.join(work, "cache"))\n' if training else "")
                    + ('copytree("animals", work + "/animals")\n' if photos else "")
                    + "with chdir(work):\n")
        body = preamble + indent(body, "    ")
    # A main guard keeps spawned native training processes from rerunning the example.
    return 'if __name__ == "__main__":\n' + indent(body, "    ") + "\n"


# Several operations share one program. At the second method, keep only
# its call in view and link to the original output and standalone script.
CALL_NOTES = {
    "Dataset.rebalance_empty": "One empty photo alongside four bird photos gives the requested 20% limit.",
    "Dataset.report": "The saved PNG pairs the class counts with annotated photos.",
    "DatasetTrace.summary": "The summary counts three datasets, including the temporary split.",
    "Geometry.as_dict": "The JSON includes both sizes and the scale factor of two.",
    "Model.hash": "The hash ties the export name to the checkpoint contents.",
    "ModelCollection.compare": "The ranking uses the two assigned names to distinguish thresholds.",
    "PredictionCache.entry": "The printed folder identifies this validation run within its namespace.",
    "PredictionCache.namespace": "The second path shows where the video frame predictions are cached.",
    "PredictionCache.package_default": "The video cache uses the package location independently of the dataset folder.",
    "PredictionCache.save": "The saved entry points to the new review cache.",
    "id.Gallery.save": "The archive includes the reference crops so the gallery can move to another machine.",
    "id.Gallery.load": "The printed summary comes from the reopened gallery.",
    "id.RejectionCalibration.save": "The JSON preserves the calibrated threshold for later queries.",
    "id.RejectionCalibration.load": "The query uses the restored threshold to count rejected matches.",
}


def example(key, seen, anchor):
    if key in RESULT_EXAMPLES:
        purpose, name = RESULT_EXAMPLES[key]
        api = ""
    else:
        purpose, name, _ = USAGE[key]
        code = source(name, TASKS.get(key, "detect"))
        symbol = key.split(".")[-1]
        for node in ast.walk(ast.parse(code)):
            if isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] == symbol:
                break
            if isinstance(node, ast.ExceptHandler) and node.type and ast.unparse(node.type) == symbol:
                break
        else:
            raise ValueError(f"{name} must demonstrate {key}")
        api = f' apiKey="{key}"'
        if name in seen:
            target = "#" + seen[name] if seen[name] else "#_top"
            yield purpose
            yield f'<div data-api-call="{key}">'
            yield f"```python\n{ast.get_source_segment(code, node)}\n```"
            yield "</div>"
            yield f"{CALL_NOTES[key]} [Full example and output]({target}) · [Download script](/examples/{key}.py)"
            return
    if (key in EXTERNAL) != name.startswith("external/"):
        raise ValueError(f"Unrecognized external example for {key}")
    seen[name] = anchor
    yield purpose
    if key in EXTERNAL:
        yield "Running this downloads photos and labels from the upstream dataset."
    live = " live" if name in LIVE else ""
    yield f'<Example name="{name}"{api}{live} />'
    yield EXPLANATIONS[name]


def example_names():
    for _, name in RESULT_EXAMPLES.values():
        yield name
    content = ROOT / "src/content/docs"
    for path in content.rglob("*.mdx"):
        if not path.is_relative_to(content / "api"):
            yield from re.findall(r'<Example\s+name="([^"]+)"', path.read_text())


def manifest():
    programs = {}
    for name in sorted(set(example_names()) | {name for _, name, _ in USAGE.values()}):
        task, setup = RECIPES[name]
        program = script(name)
        programs[name] = dict(script=program, setup=bool(setup), task=task, backend=backend(name), plot=PLOTS.get(name),
                              photos=needs_photos(program),
                              trained=any(step.startswith("models/train_") or step == "models/id_train_open"
                                          for step in (*setup, name)))
    return json.dumps(programs, indent=2) + "\n"


def downloads():
    targets = {key: name for key, (_, name, _) in USAGE.items()}
    targets.update({name.replace("/", "-"): name for name in example_names()})
    files = {}
    for key, name in targets.items():
        path = DOWNLOADS / f"{key}.py"
        files[path] = script(name)
        compile(files[path], str(path), "exec")
    return files
