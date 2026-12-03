"""Füllt ``MODELS/`` mit den vorhandenen Modellen.

    python -m webapp.core.sync_models          # Symlinks anlegen (Default)
    python -m webapp.core.sync_models --copy   # echte Kopien statt Symlinks
    python -m webapp.core.sync_models --force  # bestehende Einträge ersetzen

Quellen:

* ``projectV1/models/*.pt``            → ``MODELS/classification/``
* ``projectV1/backend/models/.../best.pt`` → ``MODELS/detection/``

Die App liest ausschliesslich ``MODELS/``. Wer ein neues Modell testen will,
legt es dort ab (mit oder ohne ``.json`` daneben) und drückt in der App
"Modelle neu laden".
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .config import (
    CLASSIFICATION_DIR,
    DETECTION_DIR,
    DETECTION_SOURCE,
    PUBLISHED_MODELS_DIR,
    ROOT,
)

DETECTION_SIDECAR = {
    "task": "detect",
    "dataset": "lego-archive-1klasse",
    "arch": "yolo26s",
    "imgsz": 640,
    "class_count": 1,
    "classes": ["lego_brick"],
    "notes": (
        "Detektor für einzelne Steine (1 Klasse). Training auf dem "
        "Archiv-Datensatz mit hellem Hintergrund; auf Handyfotos ist mit "
        "deutlich weniger Treffern zu rechnen."
    ),
}


def _relative_link(source: Path, target: Path) -> None:
    target.symlink_to(os.path.relpath(source.resolve(), target.parent.resolve()))


def _place(source: Path, target: Path, *, copy: bool, force: bool) -> bool:
    """Datei als Link/Kopie ablegen. True, wenn etwas geschrieben wurde."""
    if target.exists() or target.is_symlink():
        if not force:
            return False
        target.unlink()
    if copy:
        shutil.copy2(source, target)
    else:
        _relative_link(source, target)
    return True


def _detection_metrics() -> dict:
    results = DETECTION_SOURCE.parent.parent / "results.csv"
    if not results.is_file():
        return {}
    with results.open() as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {}
    last = rows[-1]
    metrics = {}
    for key, name in (("metrics/mAP50(B)", "map50"), ("metrics/mAP50-95(B)", "map50_95")):
        value = last.get(key)
        if value not in (None, ""):
            metrics[name] = round(float(value), 4)
    return metrics


def _write_detection_sidecar(target: Path) -> None:
    payload = dict(DETECTION_SIDECAR)
    payload["file"] = target.name
    payload["metrics"] = _detection_metrics()
    payload["source"] = str(DETECTION_SOURCE.relative_to(ROOT))
    payload["published_at"] = datetime.fromtimestamp(
        target.stat().st_mtime, tz=timezone.utc).isoformat(timespec="seconds")
    target.with_suffix(".json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def ensure_models(*, copy: bool = False, force: bool = False,
                  verbose: bool = True) -> list[str]:
    """Legt fehlende Modelle in MODELS/ ab und gibt die Namen zurück."""
    DETECTION_DIR.mkdir(parents=True, exist_ok=True)
    CLASSIFICATION_DIR.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    if PUBLISHED_MODELS_DIR.is_dir():
        for source in sorted(PUBLISHED_MODELS_DIR.glob("*.pt")):
            target = CLASSIFICATION_DIR / source.name
            if _place(source, target, copy=copy, force=force):
                created.append(f"classification/{target.name}")
            sidecar = source.with_suffix(".json")
            if sidecar.is_file():
                side_target = target.with_suffix(".json")
                if force or not side_target.exists():
                    shutil.copy2(sidecar, side_target)

    if DETECTION_SOURCE.is_file():
        target = DETECTION_DIR / f"{DETECTION_SOURCE.parent.parent.name}.pt"
        if _place(DETECTION_SOURCE, target, copy=copy, force=force):
            created.append(f"detection/{target.name}")
        if force or not target.with_suffix(".json").exists():
            _write_detection_sidecar(target)

    if verbose:
        for name in created:
            print(f"  angelegt: {name}")
        if not created:
            print("  alles schon vorhanden")
    return created


def main() -> int:
    parser = argparse.ArgumentParser(description="MODELS/ mit vorhandenen Modellen füllen.")
    parser.add_argument("--copy", action="store_true", help="kopieren statt verlinken")
    parser.add_argument("--force", action="store_true", help="bestehende Einträge ersetzen")
    args = parser.parse_args()
    print("MODELS/")
    ensure_models(copy=args.copy, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
