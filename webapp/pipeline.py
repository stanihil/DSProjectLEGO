"""Die eigentliche Pipeline: Detection → Zuschnitt → Klassifikation.

Reines Python (Pillow + Ultralytics), kein Streamlit. Dadurch lässt sich
jeder Schritt in einem Test oder Skript einzeln aufrufen.
"""

from __future__ import annotations

import csv
import io
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from PIL import Image, ImageDraw, ImageFont

from .config import (
    CLS_BATCH,
    CROP_MARGIN,
    DET_CONF,
    DET_IOU,
    MAX_DETECTIONS,
    MIN_BOX_PX,
)
from .models_registry import ModelSpec

# Feste Farben, damit dieselbe Box in Bild und Liste gleich aussieht.
PALETTE = [
    (230, 57, 70), (29, 120, 219), (42, 157, 91), (241, 143, 1),
    (114, 79, 196), (0, 150, 166), (214, 51, 132), (108, 117, 125),
]


@dataclass(frozen=True)
class PipelineSettings:
    det_conf: float = DET_CONF
    det_iou: float = DET_IOU
    crop_margin: float = CROP_MARGIN
    max_det: int = MAX_DETECTIONS
    cls_batch: int = CLS_BATCH
    device: str = "cpu"
    dedupe: bool = True
    dedupe_iou: float = 0.5
    dedupe_ios: float = 0.75


@dataclass
class Box:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    label: str = ""

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass
class PartHit:
    model_key: str
    part: str
    confidence: float
    top5: tuple[tuple[str, float], ...] = ()


@dataclass
class CropResult:
    index: int
    box: Box
    image: Image.Image
    hits: dict[str, PartHit] = field(default_factory=dict)


@dataclass
class PipelineResult:
    image: Image.Image
    annotated: Image.Image
    crops: list[CropResult]
    settings: PipelineSettings
    timings: dict[str, float] = field(default_factory=dict)


def default_device() -> str:
    """MPS auf Apple Silicon, sonst CUDA, sonst CPU."""
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


# --------------------------------------------------------------------------
# Schritte
# --------------------------------------------------------------------------

def detect(model: Any, image: Image.Image, settings: PipelineSettings) -> list[Box]:
    """YOLO-Detection auf dem ganzen Bild."""
    result = model.predict(
        image,
        conf=settings.det_conf,
        iou=settings.det_iou,
        imgsz=640,
        device=settings.device,
        max_det=settings.max_det,
        verbose=False,
    )[0]

    names = result.names or {}
    boxes: list[Box] = []
    if result.boxes is None:
        return boxes
    for coords, score, cls_id in zip(
        result.boxes.xyxy.cpu().numpy(),
        result.boxes.conf.cpu().numpy(),
        result.boxes.cls.cpu().numpy(),
    ):
        x1, y1, x2, y2 = (int(round(v)) for v in coords)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image.width, x2), min(image.height, y2)
        if x2 - x1 < MIN_BOX_PX or y2 - y1 < MIN_BOX_PX:
            continue
        label = str(names.get(int(cls_id), int(cls_id))) if isinstance(names, dict) else ""
        boxes.append(Box(x1, y1, x2, y2, float(score), label))
    # Grosse/zentrale Teile zuerst, damit die Nummerierung stabil bleibt.
    boxes.sort(key=lambda b: (-b.width * b.height, b.y1, b.x1))
    return boxes


def _intersection(a: Box, b: Box) -> float:
    width = max(0, min(a.x2, b.x2) - max(a.x1, b.x1))
    height = max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
    return float(width * height)


def _iou(a: Box, b: Box) -> float:
    inter = _intersection(a, b)
    union = a.width * a.height + b.width * b.height - inter
    return inter / union if union > 0 else 0.0


def _ios(a: Box, b: Box) -> float:
    """Intersection over smaller area – fängt Boxen, die ineinander liegen."""
    smaller = min(a.width * a.height, b.width * b.height)
    return _intersection(a, b) / smaller if smaller > 0 else 0.0


def deduplicate(boxes: Sequence[Box], iou_thr: float, ios_thr: float,
                merge_ratio: float = 1.75, width_tol: float = 0.2) -> list[Box]:
    """Doppelte Detektionen desselben Steins zusammenfassen.

    Der Detektor liefert auf Einzelsteinen gelegentlich zwei Boxen. Zwei
    Fälle: die eine liegt in der anderen (IoS), oder der Stein wird in zwei
    Hälften zerlegt (zwei gleich breite, überlappende Boxen, deren Vereinigung
    kaum grösser ist als die grössere). Behalten wird die sichere Box, im
    zweiten Fall die Vereinigung beider.
    """
    kept: list[Box] = []
    for box in sorted(boxes, key=lambda b: -b.score):
        if any(_iou(box, other) >= iou_thr or _ios(box, other) >= ios_thr
               for other in kept):
            continue
        merged = False
        for index, other in enumerate(kept):
            if _same_object(box, other, merge_ratio, width_tol):
                kept[index] = _union(box, other)
                merged = True
                break
        if not merged:
            kept.append(box)
    return kept


def _same_object(a: Box, b: Box, merge_ratio: float, width_tol: float) -> bool:
    """Zwei überlappende, gleich breite Boxen, die zusammen ein Teil sind."""
    intersection = _intersection(a, b)
    if intersection <= 0:
        return False
    smaller = min(a.width * a.height, b.width * b.height)
    if smaller <= 0 or intersection / smaller < 0.05:
        return False
    if min(a.width, b.width) / max(a.width, b.width) < 1 - width_tol:
        return False
    union_area = a.width * a.height + b.width * b.height - intersection
    return union_area <= merge_ratio * max(a.width * a.height, b.width * b.height)


def _union(a: Box, b: Box) -> Box:
    return Box(
        min(a.x1, b.x1), min(a.y1, b.y1),
        max(a.x2, b.x2), max(a.y2, b.y2),
        max(a.score, b.score), a.label or b.label,
    )


def crop_box(image: Image.Image, box: Box, margin: float) -> Image.Image:
    """Box mit relativem Rand ausschneiden (wie beim Training)."""
    mx = int(box.width * margin)
    my = int(box.height * margin)
    left = max(0, box.x1 - mx)
    top = max(0, box.y1 - my)
    right = min(image.width, box.x2 + mx)
    bottom = min(image.height, box.y2 + my)
    return image.crop((left, top, right, bottom))


def classify(model: Any, spec: ModelSpec, crops: Sequence[Image.Image],
             device: str, batch: int = CLS_BATCH) -> list[PartHit]:
    """Alle Crops in einem Batch klassifizieren."""
    if not crops:
        return []
    results = model.predict(
        list(crops),
        imgsz=spec.imgsz,
        batch=batch,
        device=device,
        verbose=False,
    )
    hits: list[PartHit] = []
    for result in results:
        probs = result.probs
        top5_ids = [int(i) for i in probs.top5]
        top5_conf = [float(c) for c in probs.top5conf]
        names = result.names if isinstance(result.names, dict) else dict(enumerate(result.names))
        hits.append(PartHit(
            model_key=spec.key,
            part=str(names.get(top5_ids[0], top5_ids[0])),
            confidence=top5_conf[0],
            top5=tuple((str(names.get(i, i)), c) for i, c in zip(top5_ids, top5_conf)),
        ))
    return hits


def run(
    image: Image.Image,
    *,
    detector: Any | None,
    detector_spec: ModelSpec | None,
    classifiers: Sequence[tuple[ModelSpec, Any]],
    settings: PipelineSettings,
) -> PipelineResult:
    """Komplette Pipeline. ``detector=None`` klassifiziert das ganze Bild."""
    started = time.perf_counter()

    removed = 0
    if detector is not None:
        boxes = detect(detector, image, settings)
        if settings.dedupe:
            unique = deduplicate(boxes, settings.dedupe_iou, settings.dedupe_ios)
            removed = len(boxes) - len(unique)
            boxes = sorted(unique, key=lambda b: (-b.width * b.height, b.y1, b.x1))
    else:
        boxes = [Box(0, 0, image.width, image.height, 1.0, "ganzes Bild")]
    detect_done = time.perf_counter()

    crops = [
        CropResult(index=index, box=box, image=crop_box(image, box, settings.crop_margin))
        for index, box in enumerate(boxes)
    ]

    for spec, model in classifiers:
        hits = classify(model, spec, [crop.image for crop in crops],
                        settings.device, settings.cls_batch)
        for crop, hit in zip(crops, hits):
            crop.hits[spec.key] = hit
    classify_done = time.perf_counter()

    primary = classifiers[0][0].key if classifiers else None
    annotated = annotate(image, crops, primary)

    return PipelineResult(
        image=image,
        annotated=annotated,
        crops=crops,
        settings=settings,
        timings={
            "detect_ms": (detect_done - started) * 1000,
            "classify_ms": (classify_done - detect_done) * 1000,
            "total_ms": (classify_done - started) * 1000,
            "boxes": len(crops),
            "duplicates_removed": removed,
        },
    )


# --------------------------------------------------------------------------
# Auswertung / Darstellung
# --------------------------------------------------------------------------

def part_counts(result: PipelineResult, model_key: str) -> list[dict]:
    """Teilenummern mit Anzahl und Konfidenz, häufigste zuerst."""
    grouped: dict[str, list[float]] = {}
    for crop in result.crops:
        hit = crop.hits.get(model_key)
        if hit is None:
            continue
        grouped.setdefault(hit.part, []).append(hit.confidence)

    rows = [
        {
            "part": part,
            "count": len(confs),
            "mean_conf": sum(confs) / len(confs),
            "min_conf": min(confs),
        }
        for part, confs in grouped.items()
    ]
    rows.sort(key=lambda row: (-row["count"], row["part"]))
    return rows


def detail_rows(result: PipelineResult, specs: Sequence[ModelSpec]) -> list[dict]:
    """Eine Zeile pro Crop, mit allen aktivierten Klassifikatoren."""
    rows: list[dict] = []
    for crop in result.crops:
        row: dict[str, Any] = {
            "box": crop.index + 1,
            "x1": crop.box.x1, "y1": crop.box.y1,
            "x2": crop.box.x2, "y2": crop.box.y2,
            "det_conf": round(crop.box.score, 3),
        }
        for spec in specs:
            hit = crop.hits.get(spec.key)
            row[f"{spec.stem} · Teil"] = hit.part if hit else ""
            row[f"{spec.stem} · Konfidenz"] = round(hit.confidence, 3) if hit else None
        rows.append(row)
    return rows


def to_csv(result: PipelineResult, specs: Sequence[ModelSpec]) -> bytes:
    buffer = io.StringIO()
    rows = detail_rows(result, specs)
    if rows:
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def _font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # sehr alte Pillow-Versionen
        return ImageFont.load_default()


def annotate(image: Image.Image, crops: Sequence[CropResult],
             primary_model: str | None, show_labels: bool = True) -> Image.Image:
    """Boxen zeichnen, optional mit Nummer, Teilenummer und Konfidenz.

    ``show_labels=False`` lässt nur die farbigen Rahmen stehen – nützlich,
    wenn man das Originalbild ohne Text beurteilen will. Die Rahmenfarbe
    bleibt dieselbe wie in der Teileliste.
    """
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    scale = min(canvas.width, canvas.height)
    font = _font(max(14, int(scale * 0.028)))
    line = max(2, int(scale * 0.004))
    placed: list[tuple[int, int, int, int]] = []

    def is_free(rect: tuple[int, int, int, int]) -> bool:
        x1, y1, x2, y2 = rect
        return not any(
            x1 < other_x2 and x2 > other_x1 and y1 < other_y2 and y2 > other_y1
            for other_x1, other_y1, other_x2, other_y2 in placed
        )

    for crop in crops:
        colour = PALETTE[crop.index % len(PALETTE)]
        draw.rectangle(crop.box.as_tuple(), outline=colour, width=line)
        if not show_labels:
            continue

        hit = crop.hits.get(primary_model) if primary_model else None
        label = f"{crop.index + 1}"
        if hit is not None:
            label = f"{crop.index + 1}  {hit.part}  {hit.confidence:.0%}"

        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        pad = max(4, int(scale * 0.008))
        text_w, text_h = right - left, bottom - top
        badge_w, badge_h = text_w + 2 * pad, text_h + 2 * pad

        x = min(max(0, crop.box.x1), max(0, canvas.width - badge_w))
        y = max(0, crop.box.y1 - badge_h)
        # Labels sollen sich nicht überdecken: über der Box, in der Box,
        # darunter, sonst eine Zeile höher.
        for candidate in (crop.box.y1 - badge_h, crop.box.y1 + pad,
                          crop.box.y2, crop.box.y1 - 2 * badge_h):
            candidate = max(0, min(candidate, canvas.height - badge_h))
            if is_free((x, candidate, x + badge_w, candidate + badge_h)):
                y = candidate
                break
        placed.append((x, y, x + badge_w, y + badge_h))

        draw.rounded_rectangle(
            (x, y, x + badge_w, y + badge_h),
            radius=pad, fill=colour,
        )
        draw.text((x + pad, y + pad - top), label, font=font, fill=(255, 255, 255))
    return canvas
