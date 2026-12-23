"""Generate the Starlight Python reference without importing training dependencies.

Run with Python 3.11+ from any directory. The source checkout can be selected
with DATASET_FIXER_SRC (the directory containing dataset_fixer).
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass, field
from functools import cache
from importlib.util import resolve_name
import json
from pathlib import Path
import re

from scripts.prepare import SRC, source_revision
import usage


ROOT = Path(__file__).resolve().parent
CONTENT = ROOT / "src/content/docs"
SIDEBAR = ROOT / ".generated/sidebar.json"
PACKAGE = "dataset_fixer"
REPOSITORY = "https://github.com/mooch443/dataset-fixer"

# A symbol belongs to exactly one guide. Aliases share a reference page.
GUIDES = {
    "loading/open": ("Open a dataset", "Dataset public_examples.download_sawit_examples"),
    "loading/validation": ("Validate annotations", "DatasetValidationError PolygonRepairConfig"),
    "loading/formats": ("Formats and tasks", "Task"),
    "loading/synthetic": ("Synthetic scenes", "synthetic.generate synthetic.identity"),
    "exploration/inspect": ("Inspect a dataset", "id.stats"),
    "exploration/split": ("Split without leakage", "id.Protocol"),
    "exploration/transform": ("Transform annotations", "id.from_dataset"),
    "exploration/export": ("Export and trace", "DatasetTrace DatasetTraceNode SampleTrace bounded_slug"),
    "training/train": ("Train a model", "train ModelTypes TrainingSession TrainingResult id.train"),
    "training/configure": ("Configure training",
                           "TrainingConfig TrainingEvent training.TrainingCallback Geometry "
                           "convert.prepare convert.Kind convert.Prepared id.register_backbone id.default_augmentations"),
    "training/checkpoints": ("Save checkpoints", "CheckpointConfig CheckpointProvider Checkpoints "
                             "bundle.create bundle.Config bundle.Outcome bundle.Bundle"),
    "integrations/wandb": ("W&B tracking and Drive backups", "WandbConfig wandb.configure wandb.upload"),
    "inference/models": ("Load models", "Model ModelCollection"),
    "inference/predict": ("Predict on images and videos", "ModelInput PredictionResult ImagePrediction "
                          "VideoPredictionResult VideoPrediction PredictionCache PredictionCacheMissError id.Gallery"),
    "inference/compare": ("Compare models", "ComparisonResult SemanticComparisonResult"),
    "inference/calibrate": ("Calibrate thresholds", "calibrate_prediction_thresholds ThresholdCalibrationResult "
                            "PredictionScoreUnavailableError id.RejectionCalibration"),
    "plotting/datasets": ("Visualize annotations", "MarkerStyle"),
    "plotting/predictions": ("Inspect predictions", "id.visualize_attention id.explain_markings"),
    "plotting/reports": ("Read dataset reports", "DatasetComparisonResult"),
    "plotting/style": ("Style figures", "ModelBadge ModelPresentation model_badges model_label "
                       "model_full_label model_presentation"),
}

# Keep frequently visited methods near the top of the two largest pages.
SECTIONS = {
    "Dataset": {
        "loading/open": "open name location data_yaml format image_dirs mask_dirs task splits classes",
        "loading/validation": "warnings validation_audit training_ready assert_trainable",
        "exploration/inspect": "sample filter add",
        "exploration/split": "split move_images_with_classes move_n_groups holdout with_sampling limit_coverage",
        "exploration/transform": "remove_classes rename_classes rebalance_classes rebalance_empty tile augment",
        "exploration/export": "export export_formats export_video trace update manifest manifest_path "
                              "settings history provenance",
        "plotting/datasets": "visualize report compare",
    },
    "Model": {
        "inference/models": "load_many describe loaded unload name slug canonical_name kind task path model_folder "
                            "model_type source_key source_dataset_zip source_created_at wandb training_dataset "
                            "checkpoint checkpoint_files checkpoint_sha256 digest hash",
        "inference/predict": "predict settings inference resolution native_tile_size input_size upscale_factor "
                             "effective_resolution geometry device workers batch_size nnunet_tta folds confidence "
                             "postprocess foreground_probability_threshold prediction_threshold",
        "inference/compare": "compare",
        "inference/calibrate": "gallery enroll embed rejection calibrate",
        "plotting/predictions": "visualize",
    },
}

# These public properties and helpers have no standalone docstring in the package.
DESCRIPTIONS = {
    "training.TrainingCallback": "A callable that accepts one `TrainingEvent` and returns `None`.",
    "ModelTypes": "Model families accepted by the `type` argument of `train()`.",
    "TrainingResult.model": "Load and reuse the model for the best checkpoint. Raises `RuntimeError` if no best weights exist.",
    "DatasetTrace.tiles": "Sample mappings that have a tile index or recorded crop.",
    "DatasetTrace.complete": "Whether every dataset in the ancestry chain is available at its resolved path.",
    "DatasetTrace.summary": "Format the ancestry chain and sample counts as text.",
    "ImagePrediction.identity_id": "Assigned gallery identity, or `None` if no individual was identified.",
    "ImagePrediction.rejected": "Whether the identity query was rejected, or `None` when no decision was recorded.",
    "Geometry.complete": "Whether the native tile size, scale and model input size are all known.",
    "Geometry.as_dict": "Return the native tile size, scale and input size as JSON-compatible values.",
    "VideoPredictionResult.summary": "Summarize the model, task, output location, videos, frames, objects and inference time.",
    "id.Gallery.identities": "Distinct enrolled identity labels in sorted order.",
    "id.Gallery.fingerprint": "SHA-256 digest of the embeddings, model fingerprint, labels and reference records.",
    "convert.Prepared.data_yaml": "Path to the prepared training YAML when available, otherwise `None`.",
    "convert.Prepared.manifest": "Path to the first generated preparation manifest.",
}

DETAILS = {
    "synthetic.generate": {
        "individuals": "Number of animals in each scene. With `individuals=3`, look for three pairs of head and tail points. You can also supply a mapping from identity names to appearance vectors.",
        "clips": "Number of recordings to generate. The example creates three.",
        "frames_per_clip": "Number of consecutive images in each recording. Four frames in each of three clips gives 12 images.",
        "difference": "How much the animals differ in appearance, from 0 to 1. Zero gives them identical starting appearances. Defaults to 0.25 when you give an animal count. Omit this when supplying appearance vectors.",
        "neck_focus": "How much of the variation in appearance is concentrated behind the eyes, from 0 to 1. At 1, all other areas look alike. Omit this when supplying appearance vectors.",
        "patterns": "Body markings to choose from. The default allows stripes, dots and stars. Omit this when supplying appearance vectors.",
    },
    "public_examples.download_sawit_examples": {
        "root": "Dedicated example directory. Changing the selection replaces the two generated dataset folders.",
        "images_per_class": "How many images to select for each of the frog, lizard and bird groups. Use at least four.",
    },
    "id.Protocol": {
        "training": "Training view with reserved unknown and novel identities excluded.",
        "references": "Selected reference observations for enrollment.",
        "reference_candidates": "Pool of observations eligible for reference selection.",
        "queries": "Fixed validation and test queries after excluding enrollment observations.",
        "limitations": "Warnings about independence between reference and query observations.",
    },
    "CheckpointProvider": {"config": "Checkpoint publication and backup policy."},
    "id.visualize_attention": {"destination": "Optional output image path. Raw attributions are saved in NPZ and JSON files."},
    "id.train": {"kwargs": "Additional options passed to [train](/api/train/) with `type='id'`."},
    "Model.embed": {"kwargs": "Embedding options including split, batch size, device and prediction cache."},
    "id.Gallery.visualize": {"kwargs": "Options accepted by [Dataset.visualize](/api/dataset/#visualize)."},
    "id.Gallery.visualize_attention": {"kwargs": "Reference selection and display options described below."},
}

# Document values returned by methods with no explicit return annotation.
RESULTS = {
    "TrainingSession.finish": "bool", "TrainingResult.model": "Model",
    "TrainingResult.evaluate": "ComparisonResult | SemanticComparisonResult",
    "TrainingResult.calibrate": "id.RejectionCalibration",
    "Model.gallery": "id.Gallery | None", "Model.rejection": "id.RejectionCalibration | None",
    "Model.enroll": "id.Gallery", "Model.calibrate": "id.RejectionCalibration", "Model.embed": "PredictionResult",
    "ImagePrediction.embedding": "np.ndarray | None", "ImagePrediction.identity_id": "str | None",
    "ImagePrediction.similarity": "float | None", "ImagePrediction.rejected": "bool | None",
    "id.train": "TrainingResult", "id.from_dataset": "Dataset", "id.stats": "pd.DataFrame",
    "id.register_backbone": "str", "id.default_augmentations": "list",
    "id.visualize_attention": "Altair chart", "id.explain_markings": "pd.DataFrame",
    "id.Protocol.open_set": "id.Protocol", "id.Gallery.identities": "tuple[str, ...]",
    "id.Gallery.fingerprint": "str", "id.Gallery.summary": "pd.DataFrame", "id.Gallery.scores": "np.ndarray",
    "id.Gallery.visualize": "Altair chart", "id.Gallery.visualize_attention": "Altair chart",
    "id.Gallery.validate": "None", "id.Gallery.save": "Path", "id.Gallery.load": "id.Gallery",
    "id.RejectionCalibration.validate": "None", "id.RejectionCalibration.save": "Path",
    "id.RejectionCalibration.load": "id.RejectionCalibration",
}

NOTES = {
    "Dataset": "Start with [Dataset.open](#open). Most transformations return a new plan. "
               "Use [export](#export) to write the planned images and annotations.",
    "Model": "Use [predict](#predict) for inference or [compare](#compare) to evaluate a labeled split. "
             "[load_many](#load_many) returns a [ModelCollection](/api/modelcollection/).",
}


API_GROUPS = {ast.ClassDef: "Classes", ast.FunctionDef: "Functions", ast.Assign: "Type aliases"}


@dataclass
class Entry:
    key: str
    path: Path
    node: ast.AST
    aliases: list[str] = field(default_factory=list)

    @property
    def slug(self):
        return "api/" + self.key.lower().replace(".", "/").strip("_")


@cache
def module(name):
    base = SRC.joinpath(*name.split("."))
    path = base / "__init__.py" if base.is_dir() else base.with_suffix(".py")
    return path, ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body


def resolve(namespace, name):
    path, body = module(namespace)
    for node in body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name:
            return path, node
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == name:
            return path, node
        if isinstance(node, ast.ImportFrom):
            for item in node.names:
                if (item.asname or item.name) == name:
                    scope = namespace if path.name == "__init__.py" else namespace.rpartition(".")[0]
                    target = resolve_name("." * node.level + (node.module or ""), scope)
                    return resolve(target, item.name)
    raise ValueError(f"Unresolved public export {namespace}.{name}")


def is_package_metadata(name):
    return name.startswith("__") and name.endswith("__")


def inventory():
    entries = {}
    for path in sorted((SRC / PACKAGE).rglob("__init__.py")):
        namespace = ".".join(path.parent.relative_to(SRC).parts)
        for node in module(namespace)[1]:
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "__all__":
                for name in ast.literal_eval(node.value):
                    if is_package_metadata(name):
                        continue
                    source, definition = resolve(namespace, name)
                    key = f"{namespace}.{name}".removeprefix(PACKAGE + ".")
                    if definition in entries:
                        entries[definition].aliases.append(key)
                    else:
                        entries[definition] = Entry(key, source, definition)
    # This helper is documented in examples/README.md outside the export lists.
    path, node = resolve(PACKAGE + ".public_examples", "download_sawit_examples")
    entries[node] = Entry("public_examples.download_sawit_examples", path, node)
    return {entry.key: entry for entry in entries.values()}


@dataclass
class Documentation:
    intro: str
    parameters: dict[str, dict[str, str]] = field(default_factory=dict)
    returns: str = ""
    notes: str = ""


def describe(node, name):
    """Read Google-style, grouped and unheaded parameter lists in the package."""
    doc = ast.get_docstring(node) if isinstance(node, (ast.ClassDef, ast.FunctionDef)) else None
    if not doc and name not in DESCRIPTIONS:
        raise ValueError(f"{name} needs a docstring or an entry in DESCRIPTIONS")
    lines = (doc or DESCRIPTIONS[name]).splitlines()
    intro, notes, result = [], [], []
    sections = {}
    section = current = None
    for line in lines:
        if line in {"Parameters:", "Args:", "Attributes:", "Common parameters:", "Grid parameters:",
                    "Coverage parameters:", "Returns:"}:
            section = "Parameters" if line == "Args:" else line[:-1]
            current = None
        elif match := re.match(r"^(?:    )?(\*{0,2}[a-z_]\w*):(?: |$)(.*)", line):
            section = section or "Parameters"
            current = sections.setdefault(section, {}).setdefault(match[1].lstrip("*"), [])
            current.append(match[2])
        elif section == "Returns":
            result.append(line.strip())
        elif section is None:
            intro.append(line)
        elif line.startswith(" ") and current is not None:
            current.append(line.strip())
        elif line.strip():
            current = None
            notes.append(line.strip())
    params = {title: {key: " ".join(values).strip() for key, values in params.items()
                      if not (isinstance(node, ast.ClassDef) and key.startswith("_"))}
              for title, params in sections.items()}
    if name in DETAILS:
        params.setdefault("Parameters", {}).update(DETAILS[name])
    if name == "synthetic.generate":
        intro[0] = "Generate labeled clips of moving animals. Each animal keeps its appearance across frames."
    if name == "Dataset.tile":
        # The CSV is transient. OutputBuilder collects it in the final dataset manifest.
        coverage = params["Coverage parameters"]
        coverage["background_ratio"] = coverage["background_ratio"].replace(
            "coverage_summary/tile_summary.csv", "manifest['audits']['coverage.tile_summary']")
    return Documentation("\n".join(intro).strip(), params, " ".join(result).strip(), " ".join(notes))


def annotation(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value  # quoted forward reference
    return ast.unparse(node) if node is not None else ""


def arguments(node):
    """Yield the exact parameter order, including keyword-only and positional-only markers."""
    args = node.args
    positional = [*args.posonlyargs, *args.args]
    defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults
    for index, (arg, default) in enumerate(zip(positional, defaults)):
        if index == 0 and arg.arg in {"self", "cls"}:
            continue
        yield arg.arg, annotation(arg.annotation), default_value(default)
        if index + 1 == len(args.posonlyargs):
            yield "/", "", ""
    if args.vararg:
        yield "*" + args.vararg.arg, annotation(args.vararg.annotation), ""
    elif args.kwonlyargs:
        yield "*", "", ""
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        yield arg.arg, annotation(arg.annotation), default_value(default)
    if args.kwarg:
        yield "**" + args.kwarg.arg, annotation(args.kwarg.annotation), ""


def default_value(value):
    return ast.unparse(value) if value is not None else ""


def fields(node):
    for item in node.body:
        if not isinstance(item, ast.AnnAssign) or item.target.id.startswith("_"):
            continue
        value = item.value
        init = True
        if isinstance(value, ast.Call) and ast.unparse(value.func) == "field":
            options = {kw.arg: kw.value for kw in value.keywords}
            init = "init" not in options or ast.literal_eval(options["init"])
            value = options.get("default")
            if "default_factory" in options:
                value = ast.Call(func=options["default_factory"], args=[], keywords=[])
        yield item.target.id, annotation(item.annotation), default_value(value), init


def parameter(arg, hint, default):
    if hint:
        arg += ": " + hint
    if default:
        arg += (" = " if hint else "=") + default
    return arg


def listing(label, rows, *, heading=None, column="Description"):
    yield f"<details>\n<summary>{heading or label} ({len(rows)})</summary>"
    yield table((label, column), rows)
    yield "</details>"


def frontmatter(title, summary):
    description = re.sub(r":\w+:|`", "", summary.splitlines()[0])
    return f"---\ntitle: {json.dumps(title)}\ndescription: {json.dumps(description)}\n---"


def table(headers, rows):
    def row(values):
        return "| " + " | ".join(value.replace("|", r"\|") for value in values) + " |"
    return "\n".join([row(headers), row(["---"] * len(headers)), *(row(values) for values in rows)])


def guide_link(path):
    return f"[{GUIDES[path][0]}](/{path}/)"


def reference_path(slug):
    # Functions and classes with worked examples use the same component as the guides.
    prefix = slug.removeprefix("api/").replace("/", ".")
    interactive = any(key.lower() == prefix or key.lower().startswith(prefix + ".") for key in (*usage.USAGE, *usage.RESULT_EXAMPLES))
    return CONTENT / (slug + (".mdx" if interactive else ".md"))


class Reference:
    def __init__(self, entries, revision):
        self.entries = entries
        self.source = f"{REPOSITORY}/blob/{revision}/src/"
        self.tooltips = {}
        self.results = {}
        self.keywords = {}
        self.positional = {}
        self.links = {}
        for key, entry in entries.items():
            for alias in [key, *entry.aliases]:
                self.links[alias] = f"/{entry.slug}/"
            self.links.setdefault(key.split(".")[-1], f"/{entry.slug}/")
            if isinstance(entry.node, ast.ClassDef):
                for member in entry.node.body:
                    if isinstance(member, ast.FunctionDef) and not member.name.startswith("_"):
                        self.links[f"{key}.{member.name}"] = f"/{entry.slug}/#{member.name}"

    def prose(self, text, key):
        def link(match):
            label = match[1].removeprefix(PACKAGE + ".")
            path = self.links.get(f"{key}.{label}") or self.links.get(label)
            return f"[`{label}`]({path})" if path else f"`{label}`"

        text = re.sub(r":(?:class|func|meth|attr|mod):`([^`]+)`", link, text).replace("``", "`")
        # Preserve the two mode definitions in Dataset.tile as a readable list.
        text = re.sub(r'\n    (`"\w+"`):\n        ', r'\n- \1 — ', text)
        text = text.replace("\nModes:\n", "\n")
        return re.sub(r"(?<!\n)\n(?![\n-])\s*", " ", text)

    def source_link(self, entry, node):
        return f"[Source]({self.source}{entry.path.relative_to(SRC).as_posix()}#L{node.lineno})"

    def tooltip(self, entry, anchor, label, code, text):
        # Use the same anchors and docstrings as the visible reference tables.
        path = f"/{entry.slug}/" + (f"#{anchor}" if anchor else "")
        summary = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", self.prose(text, entry.key))
        if len(summary) > 320:
            summary = summary[:316].rsplit(" ", 1)[0] + "…"
        self.tooltips[path] = dict(label=label, code=code, summary=summary)

    def result_type(self, key, hint):
        # Only propagate a receiver when the return type identifies one public class.
        name = (hint or "").removesuffix(" | None")
        target = self.links.get(name)
        if target and target.endswith("/"):
            self.results[key] = target

    def callable_tooltip(self, entry, key, anchor, params, result, summary):
        self.result_type(key, result)
        args = [parameter(arg, "", default) for arg, _, default in params]
        shown = args[:3] + (["…"] if len(args) > 3 else [])
        if len(args) > 3 or len(key) + len(", ".join(shown)) > 40:
            code = key + "(\n    " + ",\n    ".join(shown) + "\n)"
        else:
            code = f"{key}({', '.join(shown)})"
        if result:
            code += f" -> {result}"
        self.tooltip(entry, anchor, "Method" if anchor else "Function", code, summary)

    def details(self, entry, key, doc, params, result, *, attributes=False):
        descriptions = {name: text for section in doc.parameters.values() for name, text in section.items()}
        args = {arg.lstrip("*"): (arg, hint, default) for arg, hint, default in params if arg not in {"*", "/"}}
        mismatch = args.keys() ^ {name for name, text in descriptions.items() if text}
        if mismatch:
            raise ValueError(f"Check parameter descriptions for {key}: {sorted(mismatch)}")
        keyword_only = False
        qualifiers = {}
        for arg, hint, default in params:
            if arg.startswith("*"):
                keyword_only = True
            elif arg == "/":
                qualifiers = dict.fromkeys(qualifiers, "positional only")
            else:
                qualifiers[arg] = "keyword only" if keyword_only else ""
        self.positional[key] = [arg for arg in qualifiers if qualifiers[arg] != "keyword only"]
        for title, rows in doc.parameters.items():
            if not rows:
                continue
            label = "Fields" if attributes and title == "Parameters" else title
            values = []
            for name, (arg, hint, default) in args.items():
                if name not in rows:
                    continue
                text = rows[name]
                code = f"`{arg}`"
                if attributes:
                    anchor = name
                else:
                    prefix = key.removeprefix(entry.key + ".") + "-" if key != entry.key else ""
                    if isinstance(entry.node, ast.ClassDef) and key == entry.key:
                        prefix = "init-"
                    anchor = prefix + name
                code = f'<span id="{anchor}">[{code}](#{anchor})</span>'
                if (not arg.startswith(("*", "_")) and qualifiers.get(arg) != "positional only"
                        and title != "Attributes"):
                    self.keywords.setdefault(key, {})[name] = anchor
                kind = "Field" if attributes else "Parameter"
                self.tooltip(entry, anchor, f"{kind} · {key}", parameter(arg, hint, default), text)
                description = self.prose(text, entry.key)
                if (key, name) in {("train", "weights"), ("TrainingSession.train", "weights"), ("Dataset.visualize", "weights")}:
                    description += (' Use `weights="local.pt"`, `weights="animals-model.zip"`, `weights="gdrive:models/local.pt"` or '
                                    '`weights="wandb:team/project/run123"`. See [model sources](/inference/models/#model-sources).')
                if key in {"train", "TrainingSession.train"} and name == "weights":
                    description += " [Fine-tune an existing model](/training/train/#fine-tune-an-existing-model)."
                if key == "TrainingSession" and name == "resume":
                    description += (" [Compare weights and resume](/training/train/#weights-or-resume) or "
                                    "[resume from W&B, Forge or Drive](/training/checkpoints/#resume-from-wb-or-drive).")
                if (key, name) in {("Model", "source"), ("Model.load_many", "models")}:
                    description += " See [model source syntax](#model-sources)."
                if key == "train" and name == "wandb":
                    description += " [Track a training run](/integrations/wandb/#track-a-training-run)."
                if key in {"TrainingSession", "TrainingSession.train"} and name == "wandb":
                    description += (" [Track a training run](/integrations/wandb/#track-a-training-run) or "
                                    "[continue an existing run](/training/checkpoints/#resume-from-wb-or-drive).")
                if (key, name) == ("CheckpointConfig", "wandb_contents"):
                    description += " [Save resumable checkpoints](/integrations/wandb/#track-a-training-run)."
                if (key, name) == ("CheckpointConfig", "backup_dir"):
                    description += ' Use `"gdrive:backups"` for [Google Drive](/integrations/wandb/#google-drive-backups).'
                details = []
                if hint:
                    details.append(f"`{hint}`")
                if default:
                    details.append(f"Default `{default}`")
                if qualifiers.get(arg):
                    details.append(qualifiers[arg])
                if details:
                    description += '<br/><span class="parameter-info">' + " · ".join(details) + "</span>"
                values.append((code, description))
            constructor = key == entry.key and isinstance(entry.node, ast.ClassDef) and not attributes
            yield from listing(label, values, heading="Constructor parameters" if constructor else label)
        if doc.notes:
            yield self.prose(doc.notes, entry.key)
        returned = result or RESULTS.get(key)
        if returned or doc.returns:
            parts = [f"`{returned}`"] if returned else []
            if doc.returns:
                parts.append(self.prose(doc.returns, entry.key))
            yield "**Returns** " + " · ".join(parts)
        elif key != entry.key or isinstance(entry.node, ast.FunctionDef):
            raise ValueError(f"Missing result type or description for {key}")
        if key in NOTES and key != entry.key:
            yield NOTES[key]
        hints = [hint for _, hint, _ in params] + [result or RESULTS.get(key, "")]
        types = dict.fromkeys(re.findall(r"\b(?:\w+\.)?[A-Z]\w*", " ".join(hints)))
        links = [f"[`{t}`]({self.links[t]})" for t in types if t in self.links and self.links[t] != f"/{entry.slug}/"]
        if links:
            yield "Related types · " + " · ".join(links)

    def members(self, entry, members, seen):
        properties = []
        for node in members:
            key = f"{entry.key}.{node.name}"
            doc = describe(node, key)
            summary, _, more = doc.intro.partition("\n\n")
            result = annotation(node.returns)
            if any(ast.unparse(d) == "property" for d in node.decorator_list):
                hint = result or RESULTS[key]
                self.result_type(key, hint)
                self.tooltip(entry, node.name, "Property", f"{key}: {hint}", summary)
                output = f"[`{hint}`]({self.links[hint]})" if hint in self.links else f"`{hint}`"
                label = f'<span id="{node.name}">[`{node.name}`](#{node.name})</span><br/>{output}'
                properties.append((label, self.prose(doc.intro, entry.key) + " " + self.source_link(entry, node)))
                continue

            yield f"### {node.name}"
            yield from usage.example(key, seen, node.name)
            if more:
                yield self.prose(more, entry.key)
            params = list(arguments(node))
            self.callable_tooltip(entry, key, node.name, params, result or RESULTS.get(key), summary)
            yield from self.details(entry, key, doc, params, result)
            yield self.source_link(entry, node)
        if properties:
            yield from listing("Property", properties, heading="Properties")

    def class_details(self, entry, doc, seen):
        node = entry.node
        methods = {item.name: item for item in node.body if isinstance(item, ast.FunctionDef)}
        has_example = entry.key in usage.USAGE or entry.key in usage.RESULT_EXAMPLES
        if has_example:
            yield from self.constructor(entry, doc, methods)
        public = {key: value for key, value in methods.items() if not key.startswith("_")}
        for guide, names in SECTIONS.get(entry.key, {}).items():
            members = [public.pop(name) for name in names.split() if name in public]
            if members:
                yield "## " + GUIDES[guide][0]
                yield from self.members(entry, members, seen)
                yield f"Read the guide · {guide_link(guide)}"
        if public:
            yield "## Members"
            yield from self.members(entry, public.values(), seen)

        if not has_example:
            yield "## Class reference"
            yield from self.constructor(entry, doc, methods)

    def constructor(self, entry, doc, methods):
        node = entry.node
        if any(ast.unparse(base) == "Enum" for base in node.bases):
            values = []
            for item in node.body:
                if isinstance(item, ast.Assign):
                    name = ast.unparse(item.targets[0])
                    self.tooltip(entry, name.lower(), "Member", f"{entry.key}.{name} = {ast.unparse(item.value)}", "")
                    values.append((f'<span id="{name.lower()}">`{node.name}.{name}`</span>', f"`{ast.unparse(item.value)}`"))
            yield from listing("Member", values, heading="Members", column="Value")
        init = methods.get("__init__")
        data_fields = list(fields(node))
        if init or data_fields:
            params = list(arguments(init)) if init else [(n, t, d) for n, t, d, _ in data_fields]
            yield from self.details(entry, entry.key, doc, params, "", attributes=bool(data_fields))

    def page(self, entry, guide):
        node, key = entry.node, entry.key
        doc = describe(node, key)
        yield frontmatter(key, doc.intro)
        if reference_path(entry.slug).suffix == ".mdx":
            relative = "../" * (entry.slug.count("/") + 2)
            yield f"import Example from '{relative}components/Example.astro';"
        if key == "Model":
            yield "import { Content as ModelSources } from '../../../components/ModelSources.md';"
        summary, _, more = doc.intro.partition("\n\n")
        if isinstance(node, ast.FunctionDef):
            self.callable_tooltip(entry, key, "", arguments(node), annotation(node.returns) or RESULTS.get(key), summary)
        else:
            self.tooltip(entry, "", "Class" if isinstance(node, ast.ClassDef) else "Type alias", key, summary)
        seen = {}
        if key in usage.USAGE or key in usage.RESULT_EXAMPLES:
            yield from usage.example(key, seen, "")
        else:
            yield self.prose(summary, key)
        if key in NOTES:
            yield NOTES[key]
        if key == "Model":
            yield "## Model sources"
            yield "<ModelSources />"
        if more:
            yield self.prose(more, key)
        if isinstance(node, ast.ClassDef):
            yield from self.class_details(entry, doc, seen)
        elif isinstance(node, ast.FunctionDef):
            if key not in usage.USAGE:
                raise ValueError(f"Missing usage example for {key}")
            params, result = list(arguments(node)), annotation(node.returns)
            yield from self.details(entry, key, doc, params, result)
        elif isinstance(node, ast.Assign):
            yield f"```python\n{ast.unparse(node)}\n```"
        else:
            raise ValueError(f"Unsupported export {key}")

        scope, _, name = key.rpartition(".")
        module_name = f"{PACKAGE}.{scope}" if scope else PACKAGE
        yield "## Import"
        yield f"```python\nfrom {module_name} import {name}\n```"
        if entry.aliases:
            yield "Also available as " + ", ".join(f"`{PACKAGE}.{alias}`" for alias in entry.aliases) + "."
        yield f"{guide_link(guide)} · {self.source_link(entry, node)}"

    def render(self):
        pages = {}
        groups = {kind: [] for kind in API_GROUPS}
        for guide, (_, keys) in GUIDES.items():
            for key in keys.split():
                if key not in self.entries:
                    continue
                entry = self.entries[key]
                if entry.slug in pages:
                    raise ValueError(f"Duplicate API page {entry.slug}")
                groups[type(entry.node)].append(entry)
                pages[entry.slug] = "\n\n".join(part for part in self.page(entry, guide) if part) + "\n"
        missing = set(self.entries) - {entry.key for group in groups.values() for entry in group}
        if missing:
            raise ValueError(f"Assign these new public exports to a guide in GUIDES: {sorted(missing)}")
        sidebar = []
        index = [frontmatter("API reference", "Browse Python classes, functions and type aliases in dataset-fixer."),
                 "Start with [Dataset.open](/api/dataset/#open) to load data, [train](/api/train/) to fit a model "
                 "or [Model.predict](/api/model/#predict) to run inference. Each entry links to its Python source."]
        for kind, group in groups.items():
            if not group:
                continue
            title = API_GROUPS[kind]
            group.sort(key=lambda entry: entry.key.casefold())
            index.append(f"## {title}")
            index.append(table(("Python API", "Purpose"), [
                (f"[`{entry.key}`](/" + entry.slug + "/)", self.prose(
                    describe(entry.node, entry.key).intro.splitlines()[0], entry.key))
                for entry in group
            ]))
            sidebar.append({"label": title, "items": [
                {"label": e.key, "slug": e.slug, "attrs": {"data-api-kind": self.tooltips[f"/{e.slug}/"]["label"]}}
                for e in group
            ]})
        pages["api/index"] = "\n\n".join(index) + "\n"
        files = {reference_path(slug): body for slug, body in pages.items()}
        files[SIDEBAR] = json.dumps(sidebar, indent=2) + "\n"
        # Keep the full signatures and descriptions lazy until readers hover or focus a link.
        symbols = {path: tip["label"] for path, tip in self.tooltips.items()
                   if tip["label"] in {"Class", "Function", "Method", "Type alias"}}
        # Resolve imports, keyword arguments and chained calls without loading docstrings.
        imports = {alias: self.links[key] for key, entry in self.entries.items() for alias in (key, *entry.aliases)}
        # Forwarded options keep the original parameter's documentation.
        for method, owner, excluded in (
            ("id.train", "train", {"dataset", "type"}),
            ("id.Gallery.visualize", "Dataset.visualize", set()),
            ("id.Gallery.visualize_attention", "id.visualize_attention", {"source", "gallery", "identity_id"}),
        ):
            if method in self.links and owner in self.keywords:
                args = self.keywords.setdefault(method, {})
                for name, anchor in self.keywords[owner].items():
                    if name not in excluded:
                        args.setdefault(name, self.links[owner].split("#")[0] + "#" + anchor)
        code = {
            "imports": imports,
            "results": {self.links[key]: path for key, path in self.results.items()},
            "keywords": {self.links[key]: params for key, params in self.keywords.items()},
            "positional": {self.links[key]: names for key, names in self.positional.items() if names},
            "members": [path for path, tip in self.tooltips.items()
                        if tip["label"].startswith(("Property", "Field", "Member"))],
        }
        files[ROOT / ".generated/code-api.json"] = json.dumps(code, indent=2) + "\n"
        files[ROOT / ".generated/symbols.json"] = json.dumps(symbols, indent=2) + "\n"
        files[ROOT / ".generated/tooltips.json"] = json.dumps(self.tooltips, ensure_ascii=False) + "\n"
        return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if any API page or the sidebar needs regeneration.")
    args = parser.parse_args()
    _, revision = source_revision()
    entries = inventory()
    files = Reference(entries, revision).render()
    files[ROOT / ".generated/examples.json"] = usage.manifest()
    files.update(usage.downloads())
    stale = (set((CONTENT / "api").rglob("*.md*")) | set(usage.DOWNLOADS.glob("*.py"))) - files.keys()
    changed = {path for path, text in files.items() if not path.exists() or path.read_text(encoding="utf-8") != text}
    if args.check and (stale or changed):
        raise SystemExit(f"Run generate_api.py to refresh {len(stale | changed)} out-of-date reference files")
    for path in changed:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(files[path], encoding="utf-8")
    for path in stale:
        path.unlink()
    print(f"API reference covers {len(entries)} entries, {sum(len(e.aliases) for e in entries.values())} aliases and {len(usage.USAGE)} worked examples.")


if __name__ == "__main__":
    main()
