# dataset-fixer
# Copyright (c) 2026 Tristan Walter
# SPDX-License-Identifier: AGPL-3.0-only
# See ADDITIONAL-TERMS.txt for the terms under section 7.

"""Shared model source resolution for loading, training, previews and comparison."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import tempfile
import warnings
import zipfile
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from tqdm.auto import tqdm

from .errors import DatasetValidationError, ValidationIssue
from .geometry import Geometry, first_value, from_metadata
from .sources import (
    _atomic_json, _is_colab_drive_file, cache_root, extract_archive,
    filesystem_path, local_source, sha256_progress, source_basename,
)

if TYPE_CHECKING:
    from .model import Model


SUPPORTED_BUNDLE_FORMATS = {
    "model-bundle",
    "dataset-fixer-nnunet-model-folder-v1",
    "ultralytics-yolo26-sem-reproducibility-bundle-v1",
    "ultralytics-yolo26-instance-seg-reproducibility-bundle-v1",
}
_DOWNLOAD_CHUNK = 8 * 1024 * 1024


@dataclass(frozen=True)
class ResolvedModelSource:
    path: Path
    name: str
    options: dict[str, Any] = field(default_factory=dict)
    geometry: Geometry = field(default_factory=Geometry)
    manifest: dict[str, Any] = field(default_factory=dict)
    source: str | None = None


_CREATION_TIME_KEYS = (
    "checkpoint_created_at",
    "date",
    "finished_at",
    "completed_at",
    "created_at",
    "started_at",
    "run_created_at",
    "timestamp",
)


def _creation_time(*values: Any, run: Any = None) -> str | None:
    """Return portable checkpoint/run provenance without consulting its name."""

    candidates: list[Any] = []
    if run is not None:
        candidates.extend(
            getattr(run, key, None)
            for key in (
                "created_at",
                "finished_at",
                "heartbeat_at",
                "updated_at",
            )
        )
    for value in values:
        if not isinstance(value, Mapping):
            continue
        # Prefer checkpoint/training/run provenance nested in the bundle over
        # the bundle's own packaging timestamp at the top level.
        for section in (
            "model",
            "outcome",
            "training_outcome",
            "run",
            "training",
            "timing",
        ):
            nested = value.get(section)
            if isinstance(nested, Mapping):
                candidates.extend(nested.get(key) for key in _CREATION_TIME_KEYS)
        candidates.extend(value.get(key) for key in _CREATION_TIME_KEYS)
    for candidate in candidates:
        if candidate is None or isinstance(candidate, bool):
            continue
        if isinstance(candidate, (int, float)):
            try:
                return datetime.fromtimestamp(
                    float(candidate), timezone.utc
                ).isoformat()
            except (OverflowError, OSError, ValueError):
                continue
        text = str(candidate).strip()
        if text:
            return text
    return None


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetValidationError(
            ValidationIssue("Could not read model metadata", value=str(path))
        ) from exc
    if not isinstance(value, dict):
        raise DatasetValidationError(
            ValidationIssue("Model metadata must be a JSON object", value=str(path))
        )
    return value


def _one(paths: list[Path], label: str) -> Path:
    values = sorted({path.resolve() for path in paths})
    if len(values) != 1:
        raise DatasetValidationError(
            ValidationIssue(
                f"Model bundle must contain exactly one {label}",
                value=[str(path) for path in values],
            )
        )
    return values[0]


def _bundle_manifest(root: Path) -> Path:
    return _one(
        [
            path
            for name in ("bundle_manifest.json", "model-bundle.json")
            for path in root.rglob(name)
        ],
        "bundle manifest",
    )


def _task(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip().lower().replace("_", "-")
    aliases = {
        "semantic": "semantic",
        "semantic-segment": "semantic",
        "semantic-segmentation": "semantic",
        "yolo-sem": "semantic",
        "yolo-seg": "segment",
        "instance-segmentation": "segment",
        "seg": "segment",
        "nnunet": "semantic",
    }
    return aliases.get(normalized, normalized)


_GENERIC_CHECKPOINT_STEMS = {"best", "last", "model", "weights", "checkpoint"}


def _model_type(value: Any, *, kind: str, task: str | None = None) -> str:
    """Normalize bundle/checkpoint architecture metadata for report labels."""

    raw = str(value or "").strip().lower().replace("_", "-")
    if kind == "nnunet":
        aliases = {
            "resenc-m": "nnunet-m",
            "resenc-l": "nnunet-l",
            "resenc-xl": "nnunet-xl",
            "resenc-capped": "nnunet-capped",
            "plain": "nnunet-plain",
        }
        if raw in aliases:
            return aliases[raw]
        compact = re.sub(r"[^a-z0-9]+", "", raw)
        if "resenccapped" in compact:
            return "nnunet-capped"
        for size in ("xl", "l", "m"):
            if re.search(rf"resenc(?:unet)?{size}(?:plans|$)", compact):
                return f"nnunet-{size}"
        if "resenc" in compact:
            return "nnunet-resenc"
        if "plainconv" in compact or compact == "plain":
            return "nnunet-plain"
        if raw.startswith("nnunet-"):
            return raw
        return f"nnunet-{raw}" if raw else "nnunet"

    stem = Path(raw.removeprefix("ultralytics:")).stem
    matches = re.findall(
        r"(?:yolox|yolo(?:v?\d+)?[a-z]?)(?:-(?:sem|seg|pose|locate))?",
        stem,
    )
    normalized = matches[-1] if matches else stem
    if normalized in _GENERIC_CHECKPOINT_STEMS:
        normalized = ""
    if normalized and not normalized.endswith(("-sem", "-seg", "-pose", "-locate")):
        if task in {"semantic", "semantic_segment"}:
            normalized += "-sem"
        elif task == "segment":
            normalized += "-seg"
        elif task == "pose":
            normalized += "-pose"
        elif task == "polo":
            normalized += "-locate"
    if normalized:
        return normalized
    return {
        "detect": "ultralytics-detect",
        "segment": "ultralytics-seg",
        "semantic": "ultralytics-sem",
        "semantic_segment": "ultralytics-sem",
        "pose": "ultralytics-pose",
        "polo": "ultralytics-locate",
    }.get(task, "ultralytics")


def _source_dataset_zip(*values: Mapping[str, Any]) -> str | None:
    """Return a portable training-dataset archive name from model metadata."""

    candidates: list[Any] = []
    for value in values:
        dataset = dict(value.get("dataset") or {})
        signature = dict(dataset.get("dataset_signature") or {})
        source_dataset = dict(dataset.get("source_dataset") or {})
        run = dict(value.get("run") or {})
        stable_state = dict(run.get("stable_run_state") or {})
        top_level_stable_state = dict(value.get("stable_run_state") or {})
        candidates.extend(
            (
                dataset.get("source_dataset_zip"),
                dataset.get("dataset_source"),
                signature.get("source"),
                dataset.get("source_archive"),
                source_dataset.get("path"),
                stable_state.get("source_dataset_zip"),
                top_level_stable_state.get("source_dataset_zip"),
                value.get("source_dataset_zip"),
                value.get("source_archive"),
                dataset.get("name"),
            )
        )
    selected = first_value(*candidates)
    if selected is None:
        return None
    return source_basename(str(selected))


def _manifest_geometry(manifest: Mapping[str, Any], source: str) -> Geometry:
    geometry = dict(manifest.get("geometry") or {})
    dataset = dict(manifest.get("dataset") or {})
    model = dict(manifest.get("model") or {})
    comparison = dict(manifest.get("compare_models") or {})
    training = dict(manifest.get("training") or {})
    train_args = dict(manifest.get("train_args") or training.get("train_args") or {})
    explicit = {
        "native_tile_size": first_value(
            geometry.get("native_tile_size"),
            manifest.get("native_tile_size"),
            dataset.get("native_tile_size"),
        ),
        "upscale_factor": first_value(
            manifest.get("upscale_factor"),
            geometry.get("upscale_factor"),
            dataset.get("upscale_factor"),
            comparison.get("upscale_factor"),
        ),
        "input_size": first_value(
            manifest.get("input_size"),
            geometry.get("input_size"),
            manifest.get("adapter_output_size"),
            dataset.get("input_size"),
            dataset.get("adapter_output_size"),
            model.get("input_size"),
            model.get("imgsz"),
            train_args.get("imgsz"),
        ),
    }
    return from_metadata(explicit, source=source)


def _validate_checkpoint(path: Path, manifest: Mapping[str, Any], *, progress: bool) -> str:
    model = dict(manifest.get("model") or {})
    outcome = dict(manifest.get("outcome") or manifest.get("training_outcome") or {})
    # A bundle can contain selected weights and a different full-state checkpoint.
    # Match the archive-relative path, including nnU-Net's fold, before falling
    # back to the primary-checkpoint digest used by older bundles.
    entries = [entry for entry in manifest.get("files", ()) if isinstance(entry, Mapping)]
    expected = [entry["sha256"] for entry in entries
                if entry.get("sha256") and path.as_posix().endswith("/" + str(entry.get("path", "")))]
    primary = first_value(model.get("checkpoint"), outcome.get("checkpoint"), manifest.get("checkpoint"))
    if primary is None or path.name == Path(str(primary)).name:
        legacy = first_value(model.get("checkpoint_sha256"), outcome.get("checkpoint_sha256"), manifest.get("checkpoint_sha256"))
        if legacy is not None:
            expected.append(legacy)
    actual = sha256_progress(path, progress=progress)
    if any(str(digest).lower() != actual for digest in expected):
        raise DatasetValidationError(
            ValidationIssue(
                "Model checkpoint SHA-256 does not match its bundle manifest",
                value=actual,
                expected=expected,
                source=str(path),
            )
        )
    return actual


def _resolve_bundle(path: Path, *, name: str | None, progress: bool, selector: str | None = None) -> ResolvedModelSource:
    extracted = extract_archive(path, category="models", progress=progress)
    manifest_path = _bundle_manifest(extracted.root)
    manifest = _read_json(manifest_path)
    bundle_format = str(manifest.get("format") or manifest.get("kind") or "")
    if bundle_format not in SUPPORTED_BUNDLE_FORMATS:
        raise DatasetValidationError(
            ValidationIssue(
                "Unsupported model bundle format",
                value=bundle_format,
                expected=sorted(SUPPORTED_BUNDLE_FORMATS),
                source=str(manifest_path),
            )
        )
    manifest_root = manifest_path.parent
    geometry = _manifest_geometry(manifest, str(path))
    model_metadata = dict(manifest.get("model") or {})
    if selector == "last":
        if not model_metadata.get("latest_checkpoint"):
            raise ValueError("No latest checkpoint in this bundle. Publish with wandb_contents='full'.")
        model_metadata["checkpoint"] = model_metadata["latest_checkpoint"]
    elif selector == "best_f1":
        if not model_metadata.get("best_f1_checkpoint"):
            raise FileNotFoundError("No best F1 checkpoint in this bundle")
        model_metadata["checkpoint"] = model_metadata["best_f1_checkpoint"]
    run = dict(manifest.get("run") or {})
    configured_name = first_value(
        name,
        model_metadata.get("name"),
        run.get("name"),
        run.get("wandb_run_name"),
        path.stem,
    )
    options: dict[str, Any] = {}
    if created_at := _creation_time(manifest):
        options["source_created_at"] = created_at
    source_dataset_zip = _source_dataset_zip(manifest)
    if source_dataset_zip is not None:
        options["source_dataset_zip"] = source_dataset_zip

    is_nnunet = bundle_format == "dataset-fixer-nnunet-model-folder-v1" or str(
        first_value(model_metadata.get("framework"), manifest.get("framework"), "")
    ).lower() in {"nnunet", "nnunetv2", "nnunet-v2"}
    is_rfdetr = str(model_metadata.get("framework") or manifest.get("framework")) == "rfdetr"
    is_id = str(model_metadata.get("framework") or manifest.get("framework")) == "id"
    if is_rfdetr or is_id:
        checkpoint = model_metadata.get("checkpoint")
        if not checkpoint:
            raise ValueError("RF-DETR bundle must identify its selected checkpoint")
        source_path = _one(list(manifest_root.rglob(Path(checkpoint).name)), "RF-DETR checkpoint")
        _validate_checkpoint(source_path, manifest, progress=progress)
        options.update(kind="id" if is_id else "rfdetr", task=model_metadata.get("task", manifest.get("task")),
                       model_type=model_metadata.get("model_name", "rfdetr"))
        if is_id:
            for key, filename in (("gallery", "gallery.npz"), ("rejection", "rejection.json")):
                artifact = manifest_root / "identity" / filename
                if artifact.is_file():
                    options[f"identity_{key}"] = artifact
        if geometry.input_size and geometry.input_size[0] == geometry.input_size[1]:
            options["resolution"] = geometry.input_size[0]
    elif is_nnunet:
        candidates = [
            value.parent
            for value in extracted.root.rglob("plans.json")
            if (value.parent / "dataset.json").is_file()
        ]
        model_root = _one(candidates, "nnU-Net model folder")
        compare = dict(manifest.get("compare_models") or {})
        folds_value = first_value(
            model_metadata.get("folds"),
            compare.get("folds"),
            manifest.get("folds"),
            [model_metadata.get("fold")] if model_metadata.get("fold") is not None else None,
        )
        folds = tuple(str(value) for value in (folds_value or (0,)))
        checkpoint = str(
            first_value(
                model_metadata.get("checkpoint"),
                compare.get("checkpoint"),
                manifest.get("checkpoint"),
                "checkpoint_final.pth",
            )
        )
        from .nnunet_engine import checkpoint_path as resolve_fold_checkpoint
        checkpoint_files = [resolve_fold_checkpoint(model_root / f"fold_{fold}" / checkpoint) for fold in folds]
        missing = [value for value in checkpoint_files if not value.is_file()]
        if missing:
            raise DatasetValidationError(
                ValidationIssue(
                    "Incomplete nnU-Net model bundle",
                    value=[str(value) for value in missing],
                    expected=f"{checkpoint} in every selected fold",
                )
            )
        for checkpoint_path in checkpoint_files:
            _validate_checkpoint(checkpoint_path, manifest, progress=progress)
        options.update(
            kind="nnunet",
            task="semantic",
            model_type=_model_type(
                first_value(
                    model_metadata.get("model_preset"),
                    model_metadata.get("plans"),
                    model_metadata.get("planner"),
                    manifest.get("model_preset"),
                    model_root.name,
                ),
                kind="nnunet",
                task="semantic",
            ),
            folds=folds,
            checkpoint=checkpoint,
        )
        source_path = model_root
    else:
        checkpoint_name = str(
            first_value(model_metadata.get("checkpoint"), manifest.get("checkpoint"), "best.pt")
        )
        candidates = [
            value
            for value in manifest_root.rglob(Path(checkpoint_name).name)
            if value.is_file()
        ]
        if selector != "last" and not candidates and Path(checkpoint_name).name != "best.pt":
            candidates = [value for value in manifest_root.rglob("best.pt") if value.is_file()]
        source_path = _one(candidates, "Ultralytics checkpoint")
        _validate_checkpoint(source_path, manifest, progress=progress)
        resolved_task = _task(model_metadata.get("task", manifest.get("task")))
        options.update(
            kind="ultralytics",
            task=resolved_task,
            model_type=_model_type(
                first_value(
                    model_metadata.get("model_name"),
                    model_metadata.get("model_weights"),
                    model_metadata.get("initialization_source"),
                    model_metadata.get("base_model"),
                    dict(manifest.get("training") or {}).get("base_model"),
                    source_path.stem,
                ),
                kind="ultralytics",
                task=resolved_task,
            ),
        )
        if geometry.input_size is not None:
            if geometry.input_size[0] == geometry.input_size[1]:
                options["resolution"] = geometry.input_size[0]
    return ResolvedModelSource(
        source_path,
        str(configured_name),
        options=options,
        geometry=geometry,
        manifest=manifest,
        source=str(path),
    )


_WANDB_URL = re.compile(r"(?:https?://)?(?:(?:www\.)?wandb\.ai/|forge\.coreweave\.com/wandb/)")


def is_wandb_reference(value: str) -> bool:
    value = value.strip()
    return value.startswith("wandb:") or _WANDB_URL.match(value) is not None


_CHECKPOINT_SELECTORS = {"best", "best_f1", "last"}


def _wandb_reference(value: str, *, run: Any = None) -> tuple[str, str | None]:
    raw = value.strip()
    if raw.startswith("wandb:"):
        raw = raw.removeprefix("wandb:").strip("/")
    if _WANDB_URL.match(raw):
        parsed = urlparse(raw if "://" in raw else f"https://{raw}")
        path = parsed.path.removeprefix("/wandb/") if parsed.hostname == "forge.coreweave.com" else parsed.path
        parts = [part for part in path.split("/") if part]
    else:
        parts = [part for part in urlparse(raw).path.split("/") if part]
    selector = None
    run_length = 4 if parts[2:3] == ["runs"] else 3
    if len(parts) > run_length and parts[-1] in _CHECKPOINT_SELECTORS:
        selector = parts.pop()
    if len(parts) >= 4 and parts[2] == "runs":
        parts = [parts[0], parts[1], parts[3]]
    if len(parts) != 3 or parts[-1] == "runs":
        raise ValueError(
            "W&B source must be wandb:entity/project/run-id or a full run URL"
        )
    parts[2] = str(getattr(run, "id", "") or parts[2]).strip()
    return "/".join(parts), selector


def normalize_wandb_run(value: str, *, run: Any = None) -> str:
    return _wandb_reference(value, run=run)[0]


def wandb_run_url(source: str, *, run: Any = None) -> str:
    """Return the canonical run URL while replacing aliases with ``run.id``."""

    entity, project, run_id = normalize_wandb_run(source, run=run).split("/")
    return f"https://wandb.ai/{entity}/{project}/runs/{run_id}"


def _wandb_option(run: Any, source: str) -> dict[str, str]:
    return {"wandb": wandb_run_url(source, run=run)} if run is not None else {}


def _wandb_file(run: Any, requested: str | None) -> Any:
    files = {str(value.name): value for value in run.files()}

    def match(name: str) -> list[str]:
        return [
            candidate
            for candidate in files
            if candidate == name or Path(candidate).name == Path(name).name
        ]

    summary = dict(getattr(run, "summary", {}) or {})
    preferred = requested or summary.get("evaluation_bundle")
    if preferred:
        matches = match(str(preferred))
        if len(matches) == 1:
            return files[matches[0]]
        if requested:
            raise FileNotFoundError(f"Requested W&B file is missing or ambiguous: {requested}")
    zipped = sorted(name for name in files if name.lower().endswith(".zip"))
    if len(zipped) == 1:
        return files[zipped[0]]
    best = sorted(name for name in files if Path(name).name.lower() in {"best.pt", "best.pth", "checkpoint_best_total.pth", "checkpoint_best.pth"})
    if not zipped and len(best) == 1:
        return files[best[0]]
    raise DatasetValidationError(
        ValidationIssue(
            "Could not select one model file from the W&B run",
            value={"zip_files": zipped, "best_pt_files": best},
            suggestion="Specify run_file in the source mapping.",
        )
    )


def _remote_identity(run: Any, remote: Any) -> dict[str, Any]:
    return {
        "run": str(getattr(run, "path", None) or getattr(run, "id", "")),
        "run_updated_at": str(getattr(run, "updated_at", "") or ""),
        "name": str(remote.name),
        "size": getattr(remote, "size", None),
        "md5": getattr(remote, "md5", None),
        "updated_at": str(getattr(remote, "updated_at", "") or ""),
    }


def _artifact_provenance_path(path: Path) -> Path:
    # W&B verifies every file under the download root, including extra files.
    # Keep our metadata outside that root, also for nested artifact members.
    key = hashlib.sha256(str(path.resolve()).encode("utf-8")).hexdigest()
    return cache_root() / "models" / "artifact-provenance" / f"{key}.json"


def _resume_artifacts(run: Any, run_path: str) -> list[str]:
    """Use committed outputs from this run only, even after an interrupted summary update."""
    project, run_id = run_path.rsplit("/", 1)
    prefix = f"{project}/model-{getattr(run, 'id', None) or run_id}:v"
    versions = {}
    if callable(getattr(run, "logged_artifacts", None)):
        for artifact in run.logged_artifacts():
            ref = artifact.qualified_name
            if (artifact.type == "model" and ref.startswith(prefix)
                    and ref[len(prefix):].isdigit() and artifact.state == "COMMITTED"):
                versions[int(ref[len(prefix):])] = ref
    if versions:
        return [versions[n] for n in sorted(versions, reverse=True)]
    summary = dict(getattr(run, "summary", {}) or {})
    ref = summary.get("checkpoint_artifact") or summary.get("best_model_artifact")
    return [ref] if ref else []


def _best_only_bundle(path: Path) -> bool:
    """Older and standalone checkpoints still need the trainer's optimizer check."""
    if path.suffix.lower() != ".zip":
        return False
    with zipfile.ZipFile(path) as archive:
        if "bundle_manifest.json" not in archive.namelist():
            return False
        model = json.loads(archive.read("bundle_manifest.json")).get("model") or {}
    return "latest_checkpoint" in model and not model["latest_checkpoint"]


def _best_artifacts(run: Any) -> list[str]:
    summary = dict(getattr(run, "summary", {}) or {})
    artifact_ref = summary.get("best_map_artifact") or summary.get("best_model_artifact") or summary.get("checkpoint_artifact")
    if artifact_ref is None and callable(getattr(run, "logged_artifacts", None)):
        try:
            best_artifacts = [a for a in run.logged_artifacts() if a.type == "model" and "best" in a.aliases]
        except Exception:
            # Artifact discovery is optional for legacy runs. An explicitly
            # recorded artifact below remains authoritative and must verify.
            warnings.warn("Unable to discover W&B model artifacts; trying legacy run files.", RuntimeWarning, stacklevel=2)
            best_artifacts = []
        if len(best_artifacts) == 1:
            artifact_ref = best_artifacts[0].qualified_name
    return [artifact_ref] if artifact_ref else []


def _download_wandb(
    reference: str,
    *,
    requested: str | None,
    progress: bool,
    for_resume: bool = False,
) -> tuple[Path, Any]:
    try:
        sdk = importlib.import_module("wandb")
    except ImportError as exc:
        raise ImportError(
            "Loading wandb: model sources requires W&B; reinstall dataset-fixer"
        ) from exc
    run_path, selector = _wandb_reference(reference)
    if selector and requested is not None:
        raise ValueError("Choose either a W&B checkpoint selector or run_file")
    if for_resume and selector in {"best", "best_f1"}:
        raise ValueError("Use weights= for selected best weights, or resume= with a bare run or /last")
    for_resume = for_resume or selector == "last"
    api = sdk.Api()
    run = api.run(run_path)
    refs = []
    if selector == "best_f1":
        ref = run.summary.get("best_f1_artifact")
        if not ref:
            raise FileNotFoundError(f"No best F1 checkpoint was published for {run_path}")
        refs = [ref]
    elif requested is None:
        refs = _resume_artifacts(run, run_path) if for_resume else _best_artifacts(run)
    for ref in refs:
        artifact = api.artifact(str(ref))
        if for_resume and (artifact.metadata or {}).get("latest_checkpoint") is False:
            continue
        identity = {"name": artifact.qualified_name, "digest": artifact.digest}
        identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        root = cache_root() / "models" / "wandb-artifacts" / identity_hash
        artifact.download(root=str(root))
        # Older releases added local provenance beside the downloaded weights.
        # Remove only our matching sidecars, never manifest members or unknown
        # extras; let the SDK continue to reject corrupt or unexpected files.
        for sidecar in root.rglob("*.artifact.json"):
            relative = sidecar.relative_to(root).as_posix()
            entries = artifact.manifest.entries
            if relative in entries or relative.removesuffix(".artifact.json") not in entries:
                continue
            try:
                owned = _read_json(sidecar) == identity
            except DatasetValidationError:
                owned = False
            if owned:
                sidecar.unlink(missing_ok=True)
        artifact.verify(root=str(root))
        metadata = dict(artifact.metadata or {})
        bundles = list(root.rglob("*.zip"))
        if metadata.get("bundle_file"):
            path = (root / metadata["bundle_file"]).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file():
                raise ValueError("Artifact bundle path is missing or invalid")
            if metadata.get("sha256") and sha256_progress(path, progress=False) != metadata["sha256"]:
                raise ValueError("Downloaded artifact bundle checksum does not match")
        elif len(bundles) == 1:
            path = bundles[0]
        else:
            candidates = [p for p in root.rglob("*") if p.name in {"best.pt", "best.pth", "checkpoint_best_total.pth", "checkpoint_best.pth"}]
            path = _one(candidates, "best checkpoint in model artifact")
        if for_resume and _best_only_bundle(path):
            continue
        _atomic_json(_artifact_provenance_path(path), identity)
        return path, run
    if refs:
        raise ValueError("No retained full W&B checkpoint. Use the Drive model.zip backup or "
                         "weights= for a new run. Publish with wandb_contents='full' to enable resume.")
    remote = _wandb_file(run, requested)
    identity = _remote_identity(run, remote)
    identity_hash = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode("utf-8")
    ).hexdigest()[:20]
    root = cache_root() / "models" / "wandb" / Path(run_path) / identity_hash
    destination = root / Path(str(remote.name)).name
    metadata = destination.with_suffix(destination.suffix + ".remote.json")
    if destination.is_file() and metadata.is_file():
        try:
            stored = json.loads(metadata.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            stored = {}
        expected_size = identity.get("size")
        if stored == identity and (
            expected_size is None or destination.stat().st_size == int(expected_size)
        ):
            if progress:
                print(f"Cache hit: W&B file {remote.name}")
            return destination, run

    root.mkdir(parents=True, exist_ok=True)
    temporary_root = Path(tempfile.mkdtemp(prefix=".download-", dir=root))
    try:
        downloaded_path = _download_wandb_file(
            remote,
            temporary_root,
            expected_size=identity.get("size"),
            progress=progress,
        )
        if not downloaded_path.is_file():
            raise RuntimeError(f"W&B download did not create a file: {downloaded_path}")
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".partial", dir=root
        )
        os.close(descriptor)
        temporary = Path(temporary_name)
        temporary.unlink()
        downloaded_path.replace(temporary)
        temporary.replace(destination)
        metadata.write_text(json.dumps(identity, indent=2, sort_keys=True), encoding="utf-8")
    finally:
        import shutil

        shutil.rmtree(temporary_root, ignore_errors=True)
    return destination, run


def _download_wandb_file(
    remote: Any,
    root: Path,
    *,
    expected_size: int | None,
    progress: bool,
) -> Path:
    """Stream a signed W&B file URL with byte progress when available."""

    direct_url = str(getattr(remote, "url", "") or "").strip()
    target = root / Path(str(remote.name)).name
    if direct_url:
        try:
            request = Request(direct_url, headers={"User-Agent": "dataset-fixer"})
            with urlopen(request, timeout=60) as response, target.open("wb") as handle, tqdm(
                total=(
                    int(expected_size)
                    if expected_size is not None
                    else int(response.headers.get("Content-Length") or 0) or None
                ),
                desc=f"Downloading W&B file {remote.name}",
                unit="B",
                unit_scale=True,
                disable=not progress,
            ) as bar:
                for chunk in iter(lambda: response.read(_DOWNLOAD_CHUNK), b""):
                    handle.write(chunk)
                    bar.update(len(chunk))
                handle.flush()
                os.fsync(handle.fileno())
            if expected_size is not None and target.stat().st_size != int(expected_size):
                raise OSError(
                    f"W&B file size changed during download: expected {expected_size}, "
                    f"received {target.stat().st_size}"
                )
            return target.resolve()
        except Exception:
            target.unlink(missing_ok=True)
            if progress:
                print(
                    "Direct W&B byte-progress download was unavailable; "
                    "using the authenticated SDK downloader."
                )

    if progress and not direct_url:
        print(
            f"Downloading W&B file {remote.name} with the authenticated SDK "
            "(byte progress is unavailable for this file)."
        )
    downloaded = remote.download(root=str(root), exist_ok=True)
    try:
        return Path(downloaded.name).resolve()
    finally:
        close = getattr(downloaded, "close", None)
        if callable(close):
            close()


def _checkpoint_metadata_files(path: Path) -> tuple[Path, ...]:
    return (
        path.with_suffix(".json"),
        path.parent / "model_metadata.json",
        path.parent / "metadata.json",
        path.parent / "bundle_manifest.json",
    )


def _checkpoint_metadata(path: Path) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for candidate in _checkpoint_metadata_files(path):
        if candidate.is_file():
            values.update(_read_json(candidate))
    try:
        torch = importlib.import_module("torch")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        checkpoint = None
    if isinstance(checkpoint, Mapping):
        if checkpoint.get("identity", {}).get("framework") == "id":
            return {**values, **checkpoint["identity"], "task": "id"}
        from .rfdetr_engine import NotRFDETRCheckpoint, checkpoint_metadata
        try:
            rfdetr = checkpoint_metadata(path, checkpoint=checkpoint)
        except NotRFDETRCheckpoint:
            pass
        else:
            return {**values, **{key: value for key, value in rfdetr.items() if value is not None}}
        train_args = dict(checkpoint.get("train_args") or {})
        serialized = checkpoint.get("ema") or checkpoint.get("model")
        model_args = dict(getattr(serialized, "args", {}) or {})
        architecture = dict(getattr(serialized, "yaml", {}) or {})
        # Match the Ultralytics loader's explicit task before inferring from the head.
        task = getattr(serialized, "task", None) or train_args.get("task") or model_args.get("task")
        if not task and isinstance(serialized, torch.nn.Module) and architecture.get("head"):
            from ultralytics.nn.tasks import guess_model_task
            task = guess_model_task(serialized)
        if task:
            values.setdefault("task", task)
        if architecture.get("yaml_file"):
            # Training arguments name the input file, which can be renamed freely.
            values["architecture_yaml"] = architecture["yaml_file"]
            model_args.setdefault("model", architecture["yaml_file"])
        if train_args.get("data"):
            names = getattr(serialized, "names", None)
            if names:
                names = dict(enumerate(names)) if isinstance(names, list) else names
                values["checkpoint_schema"] = {"classes": {str(k): v for k, v in names.items()}}
                if architecture.get("kpt_shape"):
                    values["checkpoint_schema"]["kpt_shape"] = list(architecture["kpt_shape"])
        checkpoint_created_at = first_value(
            checkpoint.get("checkpoint_created_at"),
            checkpoint.get("date"),
            checkpoint.get("created_at"),
            checkpoint.get("finished_at"),
        )
        if checkpoint_created_at is not None:
            values.setdefault("checkpoint_created_at", checkpoint_created_at)
        values.setdefault("train_args", train_args)
        values.setdefault("model_args", model_args)
    return values


def _resolve_checkpoint(
    path: Path,
    *,
    name: str | None,
    run: Any = None,
    progress: bool,
) -> ResolvedModelSource:
    metadata = _checkpoint_metadata(path)
    if metadata.get("framework") == "id":
        resolution = metadata["preprocessing"]["resolution"]
        return ResolvedModelSource(path, str(name or path.stem),
            options={"kind": "id", "task": "id", "model_type": metadata["backbone"], "resolution": resolution},
            geometry=Geometry.create(input_size=resolution), manifest=metadata, source=str(path))
    if metadata.get("framework") == "rfdetr":
        resolution = metadata["model_config"].get("resolution")
        return ResolvedModelSource(
            path, str(name or path.stem),
            options={"kind": "rfdetr", "task": metadata["task"], "model_type": metadata["model_name"],
                     "resolution": resolution},
            geometry=Geometry.create(input_size=resolution),
            manifest=metadata, source=str(path),
        )
    train_args = dict(metadata.get("train_args") or {})
    model_args = dict(metadata.get("model_args") or {})
    run_config = dict(getattr(run, "config", {}) or {})
    run_summary = dict(getattr(run, "summary", {}) or {})
    geometry = from_metadata(
        dict(metadata.get("geometry") or {}),
        dict(metadata.get("dataset") or {}),
        metadata,
        dict(run_config.get("geometry") or {}),
        dict(run_config.get("dataset") or {}),
        run_config,
        train_args,
        model_args,
        source=str(path),
    )
    task = _task(
        first_value(metadata.get("task"), train_args.get("task"), model_args.get("task"), run_config.get("task"))
    )
    digest = sha256_progress(path, progress=progress)
    expected = first_value(
        metadata.get("checkpoint_sha256"),
        run_summary.get("selected_checkpoint_sha256"),
        run_summary.get("checkpoint_sha256"),
    )
    if expected is not None and str(expected).lower() != digest:
        raise DatasetValidationError(
            ValidationIssue(
                "Standalone checkpoint SHA-256 does not match metadata",
                source=str(path),
                value=digest,
                expected=str(expected),
            )
        )
    options: dict[str, Any] = {"kind": "ultralytics"}
    if created_at := _creation_time(metadata, run_config, run=run):
        options["source_created_at"] = created_at
    source_dataset_zip = _source_dataset_zip(metadata, run_config)
    if source_dataset_zip is not None:
        options["source_dataset_zip"] = source_dataset_zip
    if task:
        options["task"] = task
    model_metadata = dict(metadata.get("model") or {})
    run_train_args = dict(run_config.get("train_args") or {})
    candidates = (
        model_metadata.get("model_weights"),
        model_metadata.get("initialization_source"),
        model_metadata.get("base_model"),
        train_args.get("model"),
        model_args.get("model"),
        run_train_args.get("model"),
        run_config.get("model_weights"),
        run_config.get("base_model"),
    )
    architecture = metadata.get("architecture_yaml") or next(
        (value for value in candidates
         if value and Path(str(value)).stem.lower() not in _GENERIC_CHECKPOINT_STEMS),
        path.stem,
    )
    options["model_type"] = _model_type(
        architecture,
        kind="ultralytics",
        task=task,
    )
    if geometry.input_size and geometry.input_size[0] == geometry.input_size[1]:
        options["resolution"] = geometry.input_size[0]
    display = first_value(name, getattr(run, "display_name", None), path.stem)
    return ResolvedModelSource(
        path,
        str(display),
        options=options,
        geometry=geometry,
        manifest=metadata,
        source=str(path),
    )


def resolve_model_source(
    source: str | Path | Model | ResolvedModelSource,
    *,
    name: str | None = None,
    run_file: str | None = None,
    progress: bool = True,
    for_resume: bool = False,
) -> ResolvedModelSource:
    """Resolve local, gdrive: and W&B sources for all model-consuming APIs.

    For W&B runs, for_resume selects the newest full bundle. The training
    backend selects its recovery member and validates the optimizer state.
    """

    from .model import Model

    if isinstance(source, ResolvedModelSource):
        return replace(source, name=name) if name is not None else source
    if isinstance(source, Model):
        resolved = getattr(source, "_resolved_source", None) or resolve_model_source(source.path, progress=progress)
        # Refresh run-backed models for continuation only. A local model with
        # tracking metadata or an explicitly chosen run file stays pinned.
        if (for_resume and resolved.source and is_wandb_reference(resolved.source)
                and resolved.manifest.get("source_artifact")):
            return resolve_model_source(resolved.source, name=name or source.name,
                                        progress=progress, for_resume=True)
        options = {**resolved.options, "kind": source.kind}
        if source.task is not None:
            options["task"] = source.task
        if source.resolution is not None:
            options["resolution"] = source.resolution
        if source.kind == "nnunet":
            options.update(folds=source.folds, checkpoint=source.checkpoint)
        return replace(resolved, name=name or source.name, options=options, geometry=source.geometry, source=source.source_key)
    if not isinstance(source, (str, Path)):
        raise TypeError("weights must be a model path, W&B reference, or dataset-fixer Model")
    raw = str(source)
    selector = None
    run = None
    if is_wandb_reference(raw):
        run_path, selector = _wandb_reference(raw)
        suffix = f"/{selector}" if selector else ""
        source_key = f"wandb:{run_path}{suffix}"
        path, run = _download_wandb(source_key, requested=run_file, progress=progress, for_resume=for_resume)
        if for_resume and run is not None:
            # Use the actual run ID even when the supplied reference was an alias.
            source_key = f"wandb:{normalize_wandb_run(source_key, run=run)}{suffix}"
        resolved_name = name or source_key
    else:
        source_key = raw
        package, _, tail = raw.rstrip("/").rpartition("/")
        if package.lower().endswith(".zip") and tail in _CHECKPOINT_SELECTORS:
            selector = tail
            source = package
        path = filesystem_path(source).resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        resolved_name = name
    source_metadata = {}
    for provenance_path in (_artifact_provenance_path(path), path.with_suffix(path.suffix + ".artifact.json")):
        if provenance_path.is_file():
            source_metadata = {"source_artifact": _read_json(provenance_path)}
            break
    if path.is_dir():
        if path.name.startswith("fold_") and not (path / "plans.json").is_file():
            parent = path.parent
            if (parent / "dataset.json").is_file() and (parent / "plans.json").is_file():
                fold = path.name.removeprefix("fold_")
                metadata = (
                    _read_json(parent / "model_metadata.json")
                    if (parent / "model_metadata.json").is_file()
                    else {}
                )
                return ResolvedModelSource(
                    parent,
                    str(resolved_name or parent.name),
                    options={
                        "kind": "nnunet",
                        "task": "semantic",
                        "model_type": _model_type(
                            first_value(
                                metadata.get("model_preset"),
                                dict(metadata.get("model") or {}).get("model_preset"),
                                dict(metadata.get("model") or {}).get("plans"),
                                parent.name,
                            ),
                            kind="nnunet",
                            task="semantic",
                        ),
                        **(
                            {"source_dataset_zip": source_dataset_zip}
                            if (
                                source_dataset_zip := _source_dataset_zip(metadata)
                            ) is not None
                            else {}
                        ),
                        "folds": (fold,),
                        **(
                            {"source_created_at": created_at}
                            if (created_at := _creation_time(metadata)) is not None
                            else {}
                        ),
                    },
                    geometry=from_metadata(metadata, source=str(parent)),
                    source=source_key,
                )
        if (path / "dataset.json").is_file() and (path / "plans.json").is_file():
            metadata = (
                _read_json(path / "model_metadata.json")
                if (path / "model_metadata.json").is_file()
                else {}
            )
            return ResolvedModelSource(
                path,
                str(resolved_name or path.name),
                options={
                    "kind": "nnunet",
                    "task": "semantic",
                    "model_type": _model_type(
                        first_value(
                            metadata.get("model_preset"),
                            dict(metadata.get("model") or {}).get("model_preset"),
                            dict(metadata.get("model") or {}).get("plans"),
                            path.name,
                        ),
                        kind="nnunet",
                        task="semantic",
                    ),
                    **(
                        {"source_dataset_zip": source_dataset_zip}
                        if (
                            source_dataset_zip := _source_dataset_zip(metadata)
                        ) is not None
                        else {}
                    ),
                    **(
                        {"source_created_at": created_at}
                        if (created_at := _creation_time(metadata)) is not None
                        else {}
                    ),
                },
                geometry=from_metadata(metadata, source=str(path)),
                source=source_key,
            )
        raise DatasetValidationError(
            ValidationIssue(
                "Model folder is not an official nnU-Net model folder",
                value=str(path),
                expected="dataset.json and plans.json",
            )
        )
    if path.suffix.lower() == ".zip":
        resolved = _resolve_bundle(path, name=resolved_name, progress=progress, selector=selector)
        if selector:
            source_metadata["checkpoint_selector"] = selector
        resolved = replace(resolved, manifest={**resolved.manifest, **source_metadata})
        options = dict(resolved.options)
        if created_at := _creation_time(resolved.manifest, run=run):
            options["source_created_at"] = created_at
        options.update(_wandb_option(run, source_key))
        return replace(resolved, source=source_key, options=options)
    if path.suffix.lower() in {".pth", ".ckpt", ".safetensors"} and path.parent.name.startswith("fold_") and (path.parent.parent / "plans.json").is_file():
        resolved = resolve_model_source(path.parent, name=resolved_name, progress=progress)
        return replace(resolved, options={**resolved.options, "checkpoint": path.name},
                       manifest={**resolved.manifest, **source_metadata}, source=source_key)
    if selector == "last" and path.name not in {"last.pt", "last.ckpt", "last.pth"}:
        raise ValueError("No latest checkpoint in this W&B run")
    if path.suffix.lower() in {".pt", ".pth", ".ckpt"}:
        # A detached cache copy would hide adjacent metadata and args.yaml.
        # ZIPs use extract_archive's own cache, and folds stay with plans.json.
        if _is_colab_drive_file(path) and not any(
            candidate.is_file()
            for candidate in (
                *_checkpoint_metadata_files(path),
                path.parent / "args.yaml",
                path.parent.parent / "args.yaml",
            )
        ):
            path = local_source(path, progress=progress)
        resolved = _resolve_checkpoint(
            path,
            name=resolved_name,
            run=run,
            progress=progress,
        )
        return replace(
            resolved,
            source=source_key,
            manifest={**resolved.manifest, **source_metadata},
            options={**resolved.options, **_wandb_option(run, source_key)},
        )
    if path.is_file() and path.suffix.lower() in {".onnx", ".torchscript", ".engine", ".mlmodel", ".tflite", ".pb"}:
        return ResolvedModelSource(path, str(resolved_name or path.stem), options={"kind": "ultralytics"}, source=source_key)
    raise DatasetValidationError(
        ValidationIssue(
            "Unsupported model source",
            value=str(path),
            expected="a local or gdrive: checkpoint, nnU-Net folder, model bundle ZIP, or W&B run",
        )
    )
