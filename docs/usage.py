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

# A guide uses the same prerequisites as the API entry for the same operation.
# Add entries here only for operations exclusive to the guides.
RECIPES = {
    "data/duplicates": ("detect", data_usage.EXPORT),
    "models/data": ("detect", ()),
    "models/checkpoints": ("detect", TRAINED),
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
        if f"models/train_{family}" in (*setup, name):
            return family
    return "yolo"


# The guide and API reference share both the script and the resulting figure.
PLOTS = {
    "data/augment": ("data/augment", "Original bird and its mirrored copy with a matching box"),
    "data/visualize": ("data/annotations", "Twelve training photos with class labels and bounding boxes"),
    "data/customize": ("data/detail", "Zoomed-in animal crops with high-contrast boxes"),
    "data/open": ("data/overview", "Annotated photos and class counts for the 12 training images"),
    "data/plot": ("data/preview", "Three camera-trap photos with their bounding boxes"),
    "data/inspect_samples": ("data/selection", "Three labeled photos from the filtered training set"),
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
    "open", "visualize", "split", "tile", "balance", "api_add", "api_move_class", "api_move_group", "api_rename", "api_task",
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
        preamble = ("from contextlib import chdir\nfrom tempfile import mkdtemp\n"
                    + ("from shutil import copytree\n" if photos else "")
                    + '\nwork = mkdtemp(prefix="fixer-", dir=".")\nprint("Example folder", work)\n'
                    + ('copytree("animals", work + "/animals")\n' if photos else "")
                    + "with chdir(work):\n")
        body = preamble + indent(body, "    ")
    # A main guard keeps spawned native training processes from rerunning the example.
    return 'if __name__ == "__main__":\n' + indent(body, "    ") + "\n"


def example(key):
    purpose, name, _ = USAGE[key]
    code = source(name, TASKS.get(key, "detect"))
    if not any(isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] == key.split(".")[-1]
               for node in ast.walk(ast.parse(code))):
        raise ValueError(f"{name} must demonstrate {key}")
    if (key in EXTERNAL) != name.startswith("external/"):
        raise ValueError(f"Unrecognized external example for {key}")
    yield f'**Example** · {purpose}'
    if key in EXTERNAL:
        yield "Running this downloads photos and labels from the upstream dataset."
    live = " live" if name in LIVE else ""
    yield f'<Example name="{name}" apiKey="{key}"{live} />'
    yield from plot(name)


def plot(name):
    if name in PLOTS and name not in LIVE:
        path, alt = PLOTS[name]
        yield (f'<a href="/figures/{path}.png" class="api-plot">'
               f'<img src="/figures/{path}.png" alt="{alt}" loading="lazy" /></a>')


def guide_names():
    content = ROOT / "src/content/docs"
    for path in content.rglob("*.mdx"):
        if not path.is_relative_to(content / "api"):
            yield from re.findall(r'<Example\s+name="([^"]+)"', path.read_text())


def manifest():
    programs = {}
    for name in sorted(set(guide_names()) | {name for _, name, _ in USAGE.values()}):
        task, setup = RECIPES[name]
        program = script(name)
        programs[name] = dict(script=program, setup=bool(setup), task=task, backend=backend(name), plot=PLOTS.get(name),
                              photos=needs_photos(program),
                              trained=any(step.startswith("models/train_") or step == "models/id_train_open"
                                          for step in (*setup, name)))
    return json.dumps(programs, indent=2) + "\n"


def downloads():
    targets = {key: name for key, (_, name, _) in USAGE.items()}
    targets.update({name.replace("/", "-"): name for name in guide_names()})
    files = {}
    for key, name in targets.items():
        path = DOWNLOADS / f"{key}.py"
        files[path] = script(name)
        compile(files[path], str(path), "exec")
    return files
