"""Verify generated import paths and member signatures against the installed Python dependencies."""

import dataclasses
from enum import Enum
from importlib import import_module
import inspect
import json
import re
import sys

from generate_api import PACKAGE, ROOT, SRC, inventory, is_package_metadata, reference_path
from usage import USAGE


def exported(key):
    module, _, symbol = f"{PACKAGE}.{key}".rpartition(".")
    return getattr(import_module(module), symbol)


def check_signature(key, obj, page):
    """Match the one visible parameter table to the installed callable."""
    name = key.split(".")[-1]
    prefix = ""
    if inspect.isroutine(obj):
        if key not in USAGE:
            raise ValueError(f"Missing usage example for {key}")
        source = USAGE[key][1]
        if f'<Example name="{source}"' not in page:
            raise ValueError(f"Missing usage example for {key}")
        if f"### {name}\n" in page:
            prefix = name + "-"
    elif not dataclasses.is_dataclass(obj):
        prefix = "init-"

    params = inspect.signature(obj).parameters
    expected = [n for n in params if n not in {"self", "cls"} and not n.startswith("_")]
    fields = {f.name for f in dataclasses.fields(obj) if not f.init} if dataclasses.is_dataclass(obj) else set()
    rows = re.findall(r'^\| <span id="' + re.escape(prefix) + r'(\w+)">(.*)$', page, re.MULTILINE)
    displayed = []
    for arg, label in rows:
        if arg.startswith("_") or arg in fields or (not prefix and arg not in expected):
            continue
        displayed.append(arg)
        if arg not in params:
            raise ValueError(f"Unknown parameter {key}.{arg}")
        param = params[arg]
        info = label.partition('<span class="parameter-info">')[2]
        if (param.kind == param.KEYWORD_ONLY) != ("keyword only" in info):
            raise ValueError(f"Incorrect keyword-only marker for {key}.{arg}")
        if (param.default is not param.empty) != ("Default `" in info):
            raise ValueError(f"Incorrect default marker for {key}.{arg}")
    if sorted(displayed) != sorted(expected):
        raise ValueError(f"Signature drift for {key}. Expected {expected}, found {displayed}")


def check_class(key, obj, page):
    if "<Example " not in page:
        raise ValueError(f"Missing class example for {key}")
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
        if isinstance(value, property):
            if f'id="{name}"' not in page:
                raise ValueError(f"Missing property {member}")
            continue
        if f"\n### {name}\n" not in page:
            raise ValueError(f"Missing member {member}")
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
            if not is_package_metadata(name):
                expected.add(f"{namespace}.{name}".removeprefix(PACKAGE + "."))

    previews = json.loads((ROOT / ".generated/tooltips.json").read_text())
    checked = set()
    for key, entry in inventory().items():
        page = reference_path(entry.slug).read_text(encoding="utf-8")
        examples = re.findall(r'<Example name="([^"]+)"', page)
        if len(set(examples)) != len(examples):
            raise ValueError(f"Repeated example on {key}")
        if 'title="Signature"' in page:
            raise ValueError(f"Keep the signature in the parameter table for {key}")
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
