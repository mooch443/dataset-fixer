# dataset-fixer
# Copyright (c) 2026 Tristan Walter
# SPDX-License-Identifier: AGPL-3.0-only
# See ADDITIONAL-TERMS.txt for the terms under section 7.

"""Compact field displays for public configuration and result objects."""

from dataclasses import fields, is_dataclass
from enum import Enum
from itertools import islice
from os.path import isabs
from pathlib import Path, PurePath
import re
from textwrap import indent

import numpy as np
import pandas as pd

from .utils import shorten_middle


_SECRET = re.compile(r"api[_-]?key|password|secret|token|authorization|^auth$|cookie|^passwd$|credential|private[_-]?key", re.I)


def display_path(path: str | PurePath) -> str:
    """Keep local paths readable without resolving symlinks or probing the filesystem."""
    if isabs(path):
        try:
            return str(Path(path).relative_to(Path.cwd()))
        except (ValueError, OSError):
            pass
    return str(path)


def _items(record):
    # Read stored fields only. Properties may load checkpoints, hash files or run inference.
    if is_dataclass(record):
        return ((f.name, getattr(record, f.name)) for f in fields(record)
                if f.repr and not f.name.startswith("_"))
    return ((k, v) for k, v in vars(record).items() if not k.startswith("_"))


def _group(left, entries, right=")"):
    entries = list(entries)
    line = left + ", ".join(entries) + right
    if "\n" not in line and len(line) <= 76:
        return line
    return left + "\n" + indent(",\n".join(entries), "  ") + "\n" + right


def _value(value, depth=0):
    """Preview containers without copying their contents or invoking arbitrary repr methods."""
    kind = type(value).__name__
    if isinstance(value, Enum):
        return f"{kind}.{value.name}"
    if isinstance(value, PurePath):
        return f"Path({shorten_middle(display_path(value), 50 if depth else 56)!r})"
    if isinstance(value, str):
        if "://" in value:
            value = re.sub(r"://[^/\s]+@", "://", value.split("?")[0].split("#")[0])
        if value.startswith('["/'):
            # ID predictions can use a JSON array containing a path as the image key.
            value = value.replace(str(Path.cwd()) + "/", "./", 1)
        return repr(shorten_middle(display_path(value), 48 if depth else 64))
    if value is None or type(value) in (bool, float, int):
        return repr(value)
    if isinstance(value, (np.number, np.bool_)):
        return str(value)
    if isinstance(value, np.ndarray) or (kind == "Tensor" and type(value).__module__ == "torch"):
        return f"{kind}(shape={tuple(value.shape)}, dtype={value.dtype})"
    if isinstance(value, (pd.Series, pd.DataFrame)):
        return f"{kind}(shape={value.shape})"
    if isinstance(value, (tuple, list, dict)):
        if depth >= 2:
            return f"{kind}(len={len(value)})"
        if isinstance(value, dict):
            left, right = "{", "}"
            entries = (f"{_value(k, depth + 1)}: {_field(k, v, depth + 1)}" for k, v in value.items())
        else:
            left, right = ("[", "]") if isinstance(value, list) else ("(", ",)" if len(value) == 1 else ")")
            if len(value) > 4 and is_dataclass(value[0]):
                return f"{kind}(len={len(value)}, first={type(value[0]).__name__})"
            entries = (_value(v, depth + 1) for v in value)
        parts = list(islice(entries, 4))
        if len(parts) < len(value):
            parts.append(f"… +{len(value) - len(parts)}")
        return _group(left, parts, right)
    if depth < 2 and is_dataclass(value) and type(value).__module__.startswith("dataset_fixer."):
        members = [f"{k}={_field(k, v, depth + 1)}" for k, v in islice(_items(value), 3)]
        if len(fields(value)) > len(members):
            members.append("…")
        return _group(f"{kind}(", members)
    return f"<{kind}>"


def _field(key, value, depth):
    if isinstance(key, str) and _SECRET.search(key):
        return "<redacted>"
    return _value(value, depth)


class Printable:
    """Use one field layout in print() and notebook output, preserving Python repr()."""

    __slots__ = ()

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # IPython checks each class's own __repr__ before inherited pretty printers.
        if "_repr_pretty_" not in vars(cls):
            cls._repr_pretty_ = Printable._repr_pretty_

    def _display_items(self):
        return _items(self)

    def __str__(self) -> str:
        entries = (f"{k}={_field(k, v, 0)}" for k, v in self._display_items())
        return _group(f"{type(self).__name__}(", entries)

    def _repr_pretty_(self, printer, cycle):
        printer.text(f"{type(self).__name__}(…)" if cycle else str(self))
