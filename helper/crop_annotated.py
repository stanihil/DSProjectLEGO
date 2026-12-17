#!/usr/bin/env python3
"""Schneidet annotierte Objekte aus X-AnyLabeling-JSONs in Klassenordner.

Quelle ist ein Ordner mit Bildern und gleichnamigen ``.json``-Dateien
(X-AnyLabeling). Jede Rechteck-Annotation wird mit Rand ausgeschnitten und
unter ihrem Label in ``<out>/<teilenummer>/`` gespeichert. Die Klassenliste
kommt standardmäßig aus ``projectV1/classification/data_selected/classes.txt``
(20 Teilenummern); alle Klassenordner werden angelegt, auch wenn ein Batch
noch keine Bilder für eine Klasse enthält.

Zusätzlich wird pro Crop ein YOLO-Label mit Ganzbild-Box geschrieben
(``0.5 0.5 1.0 1.0``), damit der Ordner wie die anderen Klassifikationsquellen
weiterverwendet werden kann.

Beispiel:

    .venv/bin/python helper/crop_annotated.py \
        --src "Bilder 1Batch" \
        --out Legosteine_cropped

Weitere Bilder für denselben Datensatz: einfach in ``--src`` legen und den
Befehl erneut ausführen. Vorhandene Crops werden übersprungen. Mit ``--force``
wird der Zielordner komplett neu aufgebaut.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

try:  # HEIC/HEIF (iPhone-Fotos)
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # ohne das Paket bleiben HEIC-Dateien einfach unberücksichtigt
    pass

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "projectV1/classification"))

from cut_multi_lego_yolo import class_key, crop_with_margin, rect_xyxy  # noqa: E402
from label_dataset import write_full_label  # noqa: E402

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".heif"}
DEFAULT_CLASSES = REPO / "projectV1/classification/data_selected/classes.txt"

# Labels ohne Teilenummer bzw. offensichtliche Fehllabels. Sie werden
# übersprungen und in der Zusammenfassung ausgewiesen.
JUNK_LABELS = {"lego_brick", "30062"}

MANIFEST_FIELDS = [
    "file",
    "class",
    "class_id",
    "source_image",
    "shape_index",
    "box",
    "source_width",
    "source_height",
    "crop_width",
    "crop_height",
]


def load_classes(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def load_manifest(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as fh:
        return {row["file"]: row for row in csv.DictReader(fh)}


def write_manifest(path: Path, rows: dict[str, dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(sorted(rows.values(), key=lambda row: (class_key(row["class"]), row["file"])))


def write_stats(path: Path, classes: list[str], counts: Counter) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["class", "class_id", "crops"])
        writer.writeheader()
        for class_id, name in enumerate(classes):
            writer.writerow({"class": name, "class_id": class_id, "crops": counts[name]})


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="X-AnyLabeling-Boxen in 20 Klassenordner ausschneiden."
    )
    ap.add_argument("--src", type=Path, default=REPO / "Bilder 1Batch",
                    help="Ordner mit Bildern und gleichnamigen .json-Dateien")
    ap.add_argument("--out", type=Path, default=REPO / "Legosteine_cropped",
                    help="Zielordner mit einem Unterordner pro Teilenummer")
    ap.add_argument("--classes-file", type=Path, default=DEFAULT_CLASSES,
                    help="kanonische Klassenliste (eine Teilenummer pro Zeile)")
    ap.add_argument("--margin", type=float, default=0.06,
                    help="Rand um jede Box, relativ zur Boxgröße (Default: 0.06)")
    ap.add_argument("--quality", type=int, default=95, help="JPEG-Qualität")
    ap.add_argument("--force", action="store_true",
                    help="Zielordner löschen und komplett neu aufbauen")
    ap.add_argument("--dry-run", action="store_true",
                    help="nur zählen, nichts schreiben")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    if not args.src.is_dir():
        print(f"Quelle nicht gefunden: {args.src}")
        return 1
    if not args.classes_file.is_file():
        print(f"Klassenliste nicht gefunden: {args.classes_file}")
        return 1

    classes = load_classes(args.classes_file)
    if not classes:
        print(f"Leere Klassenliste: {args.classes_file}")
        return 1
    class_ids = {name: index for index, name in enumerate(classes)}

    if args.out.exists() and args.force and not args.dry_run:
        shutil.rmtree(args.out)

    if not args.dry_run:
        for name in classes:
            (args.out / name).mkdir(parents=True, exist_ok=True)

    images = sorted(
        path for path in args.src.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXT
    )
    if not images:
        print(f"Keine Bilder in {args.src}")
        return 1

    manifest_path = args.out / "manifest.csv"
    rows = {} if args.force else load_manifest(manifest_path)
    counts: Counter = Counter()
    skipped_labels: Counter = Counter()
    missing_json: list[str] = []
    new_crops = 0
    existing_crops = 0

    for image_path in images:
        json_path = image_path.with_suffix(".json")
        if not json_path.is_file():
            missing_json.append(image_path.name)
            continue

        data = json.loads(json_path.read_text(encoding="utf-8"))
        shapes = data.get("shapes", [])
        with Image.open(image_path) as source:
            img = source.convert("RGB")
            for index, shape in enumerate(shapes):
                if shape.get("shape_type") not in (None, "rectangle"):
                    continue

                label = str(shape.get("label", "")).strip().rstrip("\\").strip()
                if label not in class_ids:
                    skipped_labels[label] += 1
                    continue

                box = rect_xyxy(shape)
                crop = crop_with_margin(img, box, args.margin)
                if crop is img:
                    crop = img.copy()
                name = f"{image_path.stem}_{index:02d}.jpg"
                target = args.out / label / name
                counts[label] += 1

                row = {
                    "file": f"{label}/{name}",
                    "class": label,
                    "class_id": class_ids[label],
                    "source_image": image_path.name,
                    "shape_index": index,
                    "box": " ".join(f"{value:.1f}" for value in box),
                    "source_width": img.width,
                    "source_height": img.height,
                    "crop_width": crop.width,
                    "crop_height": crop.height,
                }
                rows[row["file"]] = row

                if not args.dry_run:
                    if target.exists() and not args.force:
                        existing_crops += 1
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        crop.save(target, quality=args.quality)
                        new_crops += 1
                    label_path = target.with_suffix(".txt")
                    if not label_path.exists() or args.force:
                        write_full_label(label_path, class_ids[label])
                crop.close()

    total = sum(counts.values())
    stats_counts = Counter(row["class"] for row in rows.values())
    print(f"Bilder:           {len(images)}")
    print(f"Annotationen:     {total} in {sum(1 for c in classes if counts[c])} Klassen")
    if args.dry_run:
        print("[dry-run] nichts geschrieben")
    else:
        print(f"Neue Crops:       {new_crops}")
        print(f"Vorhanden:        {existing_crops} (übersprungen)")
    if skipped_labels:
        print(f"Übersprungen:     {sum(skipped_labels.values())} "
              f"{dict(skipped_labels)}")
    if missing_json:
        print(f"[WARN] Bilder ohne JSON: {len(missing_json)}  {missing_json[:5]}")

    print("\nCrops pro Klasse (gesamt):")
    for name in sorted(classes, key=class_key):
        print(f"  {name:>8}  {stats_counts[name]:>4}")

    empty = [name for name in classes if stats_counts[name] == 0]
    if empty:
        print(f"\nNoch leer: {', '.join(empty)}")

    if not args.dry_run:
        (args.out / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
        write_manifest(manifest_path, rows)
        write_stats(args.out / "crop_stats.csv", classes, stats_counts)
        print(f"\nZiel:     {args.out}")
        print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
