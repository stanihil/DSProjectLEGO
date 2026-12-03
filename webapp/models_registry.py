"""Findet Modelle im ``MODELS/``-Ordner und liest ihre Metadaten.

Die App kennt keine fest verdrahteten Pfade: alles, was als ``*.pt`` unter
``MODELS/`` liegt, erscheint in der Oberfläche. Metadaten kommen bevorzugt
aus einer JSON-Datei neben dem Modell (gleicher Stammname), sonst aus dem
Checkpoint selbst.

Sidecar-Format siehe ``projectV1/models/README.md``::

    {"task": "cls", "dataset": "...", "classes": [...], "imgsz": 224,
     "arch": "yolo26s-cls", "metrics": {"top1": 0.93}}
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

from .config import DETECTION_DIR, MODELS_DIR, PUBLISHED_MODELS_DIR


@dataclass(frozen=True)
class ModelSpec:
    """Ein Modell im MODELS-Ordner, ohne es geladen zu haben."""

    path: Path
    task: str  # "detect" oder "classify"
    classes: tuple[str, ...]
    imgsz: int
    meta: Mapping[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return str(self.path)

    @property
    def stem(self) -> str:
        return self.path.stem

    @property
    def class_count(self) -> int:
        return len(self.classes) or int(self.meta.get("class_count") or 0)

    @property
    def label(self) -> str:
        """Kurzlabel für Selectboxen, z. B.
        ``yolo26m-cls · 19 Klassen · legosteine-19-05 · Top-1 0.93``."""
        pieces: list[str] = []
        arch = self.meta.get("arch")
        if arch:
            pieces.append(str(arch))
        if self.class_count:
            pieces.append(f"{self.class_count} Klassen")
        dataset = self.meta.get("dataset")
        if dataset:
            pieces.append(str(dataset))
        if self.task == "classify":
            top1 = _metric(self.meta, "top1")
            if top1 is not None:
                pieces.append(f"Top-1 {top1:.2f}")
        else:
            map50 = _metric(self.meta, "map50")
            if map50 is not None:
                pieces.append(f"mAP50 {map50:.2f}")
        return " · ".join(pieces) or self.stem


def _metric(meta: Mapping[str, Any], name: str) -> float | None:
    metrics = meta.get("metrics")
    if not isinstance(metrics, Mapping):
        return None
    value = metrics.get(name)
    return float(value) if isinstance(value, (int, float)) else None


def _normalise_task(value: Any) -> str | None:
    text = str(value or "").lower()
    if text.startswith("det"):
        return "detect"
    if text.startswith("cls"):
        return "classify"
    return None


def _task_from_location(path: Path) -> str | None:
    parents = {parent.resolve() for parent in path.parents}
    if DETECTION_DIR.resolve() in parents:
        return "detect"
    if (MODELS_DIR / "classification").resolve() in parents:
        return "classify"
    return _normalise_task("detect" if "_det" in path.stem.lower() else None)


def _load_sidecar(path: Path) -> dict[str, Any] | None:
    candidates = [path.with_suffix(".json")]
    # Auch Modelle akzeptieren, die nur in projectV1/models/ dokumentiert sind.
    candidates.append(PUBLISHED_MODELS_DIR / f"{path.stem}.json")
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            data = json.loads(candidate.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            return data
    return None


def _from_checkpoint(path: Path) -> ModelSpec | None:
    """Fallback für ein Modell ohne Sidecar: kurz laden und fragen."""
    try:
        from ultralytics import YOLO

        model = YOLO(str(path))
    except Exception:
        return None
    task = _normalise_task(getattr(model, "task", "")) or "classify"
    names = model.names or {}
    classes = tuple(str(n) for n in (names.values() if isinstance(names, dict) else names))
    return ModelSpec(
        path=path,
        task=task,
        classes=classes,
        imgsz=640 if task == "detect" else 224,
        meta={"arch": path.stem.split("_")[-1], "source": "checkpoint"},
    )


def _spec_for(path: Path) -> ModelSpec | None:
    data = _load_sidecar(path)
    if data:
        task = _normalise_task(data.get("task")) or _task_from_location(path) or "classify"
        classes = data.get("classes") or data.get("names") or []
        if isinstance(classes, Mapping):
            classes = classes.values()
        return ModelSpec(
            path=path,
            task=task,
            classes=tuple(str(c) for c in classes),
            imgsz=int(data.get("imgsz") or (640 if task == "detect" else 224)),
            meta=data,
        )
    return _from_checkpoint(path)


@lru_cache(maxsize=1)
def scan_models() -> tuple[ModelSpec, ...]:
    """Alle Modelle unter MODELS/. Gecacht, bis ``reload_models()`` kommt."""
    if not MODELS_DIR.is_dir():
        return ()
    specs: list[ModelSpec] = []
    for path in sorted(MODELS_DIR.rglob("*.pt")):
        if path.name.startswith(".") or not path.is_file():
            continue
        spec = _spec_for(path)
        if spec is not None:
            specs.append(spec)
    return tuple(specs)


def by_task(task: str) -> list[ModelSpec]:
    """Modelle einer Aufgabe, neueste Veröffentlichung zuerst."""
    specs = [spec for spec in scan_models() if spec.task == task]
    return sorted(specs, key=lambda s: str(s.meta.get("published_at") or ""), reverse=True)


def reload_models() -> None:
    scan_models.cache_clear()
