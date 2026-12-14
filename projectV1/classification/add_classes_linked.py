#!/usr/bin/env python3
"""Fügt einzelne Klassen aus einer Quelle zu einem bestehenden
Klassifikations-Datensatz hinzu (per Hardlink, ohne die restlichen Bilder
neu zu codieren).

Anwendungsfall: ``data_selected`` (Fotos + Renders, 18 Klassen) um die zwei
fehlenden Klassen ``3023`` und ``54200`` aus ``Legosteine_comp`` auf 20 Klassen
erweitern.

    .venv/bin/python projectV1/classification/add_classes_linked.py \
        --data projectV1/classification/data_selected \
        --source Legosteine_comp \
        --classes 3023 54200

Reproduzierbar von Null liesse sich der 20-Klassen-Datensatz auch direkt mit
``build_dataset.py`` bauen, wenn man die Extra-Klassen vorher in einen Ordner
mit Unterordnern pro Klasse legt (``--source`` mehrfach angeben).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import IMAGE_EXT, split_samples  # noqa: E402


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        return
    except OSError:
        pass
    try:
        os.symlink(os.path.relpath(src.resolve(), dst.parent), dst)
    except OSError:
        shutil.copy2(src, dst)


def rewrite_metadata(data: Path, extra_note: str) -> None:
    """classes.txt, data.yaml und dataset_stats.json aus dem Dateisystem neu."""
    classes = sorted(p.name for p in (data / "train").iterdir() if p.is_dir())
    (data / "classes.txt").write_text("\n".join(classes) + "\n")

    lines = [f"path: {data}", "train: train", "val: val", "test: test",
             f"nc: {len(classes)}", "names:"]
    lines += [f"  {i}: '{name}'" for i, name in enumerate(classes)]
    (data / "data.yaml").write_text("\n".join(lines) + "\n")

    split_counts = {"train": 0, "val": 0, "test": 0}
    per_class: dict[str, dict[str, int]] = {}
    for cls in classes:
        per_class[cls] = {}
        for split in ("train", "val", "test"):
            d = data / split / cls
            n = sum(1 for f in d.iterdir() if f.suffix.lower() in IMAGE_EXT) if d.is_dir() else 0
            per_class[cls][split] = n
            split_counts[split] += n

    stats_path = data / "dataset_stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.is_file() else {}
    stats.update({
        "classes": len(classes),
        "split_counts": split_counts,
        "per_class": per_class,
        "note": extra_note,
    })
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    return classes, split_counts


def main() -> int:
    ap = argparse.ArgumentParser(description="Klassen per Hardlink ergänzen.")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--classes", nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if not (a.data / "train").is_dir():
        print(f"Kein train/ in {a.data}")
        return 1

    existing = {p.name for p in (a.data / "train").iterdir() if p.is_dir()}
    added: list[str] = []
    for cls in a.classes:
        if cls in existing:
            print(f"  {cls}: existiert schon, übersprungen")
            continue
        src_dir = a.source / cls
        if not src_dir.is_dir():
            print(f"  {cls}: Quelle fehlt ({src_dir})")
            continue
        images = sorted(p for p in src_dir.iterdir() if p.suffix.lower() in IMAGE_EXT)
        if not images:
            print(f"  {cls}: keine Bilder in {src_dir}")
            continue
        rng = random.Random(f"{a.seed}-{cls}")
        train, val, test = split_samples(images, 0.2, 0.1, rng)
        for split_name, items in (("train", train), ("val", val), ("test", test)):
            for img in items:
                dst = (a.data / split_name / cls
                       / f"full_{cls}_{img.stem}{img.suffix.lower()}")
                link_or_copy(img, dst)
        added.append(cls)
        print(f"  {cls}: +{len(train)} train / +{len(val)} val / +{len(test)} test "
              f"({len(images)} Bilder aus {src_dir})")

    if not added:
        print("Nichts hinzugefügt.")
        return 0

    classes, split_counts = rewrite_metadata(
        a.data, f"ergänzt um {', '.join(added)} aus {a.source}")
    print(f"\nKlassen jetzt: {len(classes)}")
    print(f"Splits: {split_counts}")
    print(f"classes.txt / data.yaml / dataset_stats.json aktualisiert.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())