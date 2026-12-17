"""Keep documented printouts separate from backend progress logs."""
import json
import os
from pathlib import Path
import re


def record(name, text):
    root = os.environ.get("FIXER_DOCS_OUTPUTS")
    if not root:
        return
    text = text.strip().replace(str(Path.cwd().resolve()), ".")
    text = re.sub(r"(\.[\w-]+\.pipeline-)[^/\s]+/", r"\1…/", text)
    text = re.sub(r"/[^\s'\"]*/dataset-fixer-validation-audit-[\w-]+/", "audit/", text)
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    path = Path(root) / (name + ".txt")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def assemble(root):
    from usage import PLOTS, SOURCES, USAGE, example_names
    outputs = {}
    for name in sorted(set(example_names()) | {name for _, name, _ in USAGE.values()}):
        path = root / (name + ".txt")
        if name.startswith("external/"):
            path = SOURCES / (name + ".txt")
        if not path.is_file():
            raise ValueError(f"Missing preview run for {name}")
        text = path.read_text().strip()
        if re.search(r"/(?:Users|private/var|home/runner|tmp/fixer-)\b", text):
            raise ValueError(f"{name} printed a machine-specific path")
        if text:
            outputs[name] = text
        elif name not in PLOTS:
            raise ValueError(f"{name} needs a printout or a generated plot")
    return json.dumps(outputs, indent=2, ensure_ascii=False) + "\n"
