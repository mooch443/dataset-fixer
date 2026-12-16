"""Verify generated import paths and member signatures against the installed Python dependencies."""

import ast
from enum import Enum
from importlib import import_module
import inspect
import json
import re
import sys

from generate_api import PACKAGE, ROOT, SRC, inventory, reference_path
from usage import USAGE


def exported(key):
    module, _, symbol = f"{PACKAGE}.{key}".rpartition(".")
    return getattr(import_module(module), symbol)


def check_signature(key, obj, page):
    name = key.split(".")[-1]
    if inspect.isroutine(obj) and (key not in USAGE or f'apiKey="{key}"' not in page):
        raise ValueError(f"Missing usage example for {key}")
    match = re.search(r'```python wrap title="Signature"\n(?:\w+\.)?' + name + r"(\(.*?\).*?)\n```", page, re.S)
    if not match:
        raise ValueError(f"Missing signature for {key}")
    # Parse the displayed signature independently of the generator's parameter formatter.
    args = ast.parse("def f" + match[1] + ": pass").body[0].args
    displayed = [*args.posonlyargs, *args.args, args.vararg, *args.kwonlyargs, args.kwarg]
    names = [arg.arg for arg in displayed if arg and not arg.arg.startswith("_")]
    params = inspect.signature(obj).parameters
    expected = [n for n in params if n not in {"self", "cls"} and not n.startswith("_")]
    keywords = [p.name for p in params.values() if p.kind is p.KEYWORD_ONLY and p.name in expected]
    if names != expected or [n.arg for n in args.kwonlyargs if n.arg in names] != keywords:
        raise ValueError(f"Signature drift for {key}. Expected {inspect.signature(obj)}, found {match[1]}")


def check_class(key, obj, page):
    if issubclass(obj, Enum):
        for name in obj.__members__:
            if f'id="{name.lower()}"' not in page:
                raise ValueError(f"Missing enum member {key}.{name}")
    elif not getattr(obj, "_is_protocol", False):
        check_signature(key, obj, page)
    for name in inspect.get_annotations(obj):
        if not name.startswith("_") and f'id="{name}"' not in page:
            raise ValueError(f"Missing field {key}.{name}")
    for name, value in vars(obj).items():
        if name.startswith("_") or not (inspect.isfunction(value) or isinstance(value, (property, staticmethod, classmethod))):
            continue
        member = f"{key}.{name}"
        if f"\n### {name}\n" not in page:
            raise ValueError(f"Missing member {member}")
        if not isinstance(value, property):
            check_signature(member, getattr(obj, name), page)


def main():
    sys.path.insert(0, str(SRC))
    # Validate both documented W&B spellings offline, without requesting a private run.
    from dataset_fixer.model_sources import is_wandb_reference, normalize_wandb_run
    for reference in ("wandb:team/project/run123", "https://wandb.ai/team/project/runs/run123"):
        if not is_wandb_reference(reference) or normalize_wandb_run(reference) != "team/project/run123":
            raise ValueError(f"Unrecognized model source in documentation: {reference}")
    expected = {"public_examples.download_sawit_examples"}
    for path in (SRC / PACKAGE).rglob("__init__.py"):
        namespace = ".".join(path.parent.relative_to(SRC).parts)
        for name in import_module(namespace).__all__:
            expected.add(f"{namespace}.{name}".removeprefix(PACKAGE + "."))

    previews = json.loads((ROOT / ".generated/tooltips.json").read_text())
    checked = set()
    for key, entry in inventory().items():
        page = reference_path(entry.slug).read_text(encoding="utf-8")
        # Check the emitted links independently of how Python parameters are grouped.
        anchors = re.findall(r'<span id="([^"]+)">|^### (\w+)$', page, re.MULTILINE)
        for fragment in ["", *("#" + (field or method) for field, method in anchors)]:
            target = f"/{entry.slug}/{fragment}"
            if not previews.get(target, {}).get("code"):
                raise ValueError(f"Missing API link preview for {target}")
        obj = exported(key)
        module, _, name = f"{PACKAGE}.{key}".rpartition(".")
        if f"\nfrom {module} import {name}\n" not in page:
            raise ValueError(f"Missing public import for {key}")
        checked.add(key)
        for alias in entry.aliases:
            if obj is not exported(alias) or f"`{PACKAGE}.{alias}`" not in page:
                raise ValueError(f"Invalid or missing alias {alias} for {key}")
            checked.add(alias)
        if inspect.isclass(obj):
            check_class(key, obj, page)
        elif inspect.isfunction(obj):
            check_signature(key, obj, page)
    if checked != expected:
        raise ValueError(f"Public API inventory differs from the package: {sorted(checked ^ expected)}")
    print(f"Verified {len(checked)} Python import paths and their public members.")


if __name__ == "__main__":
    main()
