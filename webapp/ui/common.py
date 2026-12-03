"""Gemeinsame Bausteine beider Ansichten: Bildquelle, Lauf, Ergebnisdarstellung."""

from __future__ import annotations

import hashlib
import html
from dataclasses import dataclass

import streamlit as st
from PIL import Image

from .. import pipeline
from ..config import UPLOAD_TYPES
from ..image_io import ImageFormatError, is_heic, normalize_image, to_jpeg_bytes
from ..models_registry import ModelSpec
from ..pipeline import PipelineResult
from .controls import Selection

RESULT_KEY = "pipeline_result"
SIGNATURE_KEY = "pipeline_signature"


@dataclass
class LoadedImage:
    image: Image.Image
    id: str
    name: str
    converted_from: str | None = None


@st.cache_resource(show_spinner=False)
def load_model(path: str):
    """YOLO-Gewichte einmal pro Prozess laden."""
    from ultralytics import YOLO

    return YOLO(path)


def short_label(spec: ModelSpec) -> str:
    return str(spec.meta.get("dataset") or spec.stem)


def image_source(prefix: str) -> LoadedImage | None:
    """Kamera oder Datei. Konvertiert HEIC/TIFF/PNG nach RGB."""
    method = st.radio(
        "Bildquelle",
        ["📷 Aufnehmen", "📁 Hochladen"],
        horizontal=True,
        key=f"{prefix}_method",
        label_visibility="collapsed",
    )
    if method.startswith("📷"):
        upload = st.camera_input("Foto aufnehmen", key=f"{prefix}_camera")
    else:
        upload = st.file_uploader(
            "Bild hochladen", type=UPLOAD_TYPES, key=f"{prefix}_upload")

    if upload is None:
        return None

    data = upload.getvalue()
    name = getattr(upload, "name", "kamera.jpg")
    converted = "HEIC" if is_heic(data, name) else None
    try:
        image = normalize_image(data, name)
    except ImageFormatError as exc:
        st.error(str(exc))
        return None

    identifier = getattr(upload, "file_id", None) or hashlib.md5(data).hexdigest()
    loaded = LoadedImage(image=image, id=str(identifier), name=name, converted_from=converted)

    if converted:
        st.caption(f"{converted} → JPG konvertiert ({image.width} × {image.height} px)")
        st.download_button(
            "Konvertiertes JPG speichern",
            data=to_jpeg_bytes(image),
            file_name=f"{name.rsplit('.', 1)[0]}.jpg",
            mime="image/jpeg",
        )
    return loaded


def _signature(selection: Selection, image_id: str) -> tuple:
    settings = selection.settings
    return (
        image_id,
        selection.detector.key if selection.detector else None,
        tuple(spec.key for spec in selection.classifiers),
        settings.det_conf,
        settings.crop_margin,
        settings.device,
        settings.max_det,
        settings.dedupe,
    )


def resolve_result(selection: Selection, image: Image.Image | None,
                   image_id: str, start: bool) -> PipelineResult | None:
    """Startet die Pipeline bei Klick und liefert das passende Ergebnis."""
    signature = _signature(selection, image_id)

    if start and image is not None and selection.classifiers:
        with st.spinner("Detection, Zuschnitt und Klassifikation laufen …"):
            detector = (load_model(selection.detector.path.as_posix())
                        if selection.detector else None)
            pairs = [(spec, load_model(spec.path.as_posix()))
                     for spec in selection.classifiers]
            st.session_state[RESULT_KEY] = pipeline.run(
                image,
                detector=detector,
                detector_spec=selection.detector,
                classifiers=pairs,
                settings=selection.settings,
            )
            st.session_state[SIGNATURE_KEY] = signature

    if st.session_state.get(SIGNATURE_KEY) != signature:
        if st.session_state.get(RESULT_KEY) is not None:
            st.caption("Bild oder Einstellungen geändert – bitte neu starten.")
        return None
    return st.session_state.get(RESULT_KEY)


# --------------------------------------------------------------------------
# Darstellung
# --------------------------------------------------------------------------

def render_annotated(result: PipelineResult, selection: Selection) -> None:
    st.image(result.annotated, width="stretch")
    primary = selection.classifiers[0] if selection.classifiers else None
    label = f"Beschriftung: {short_label(primary)}" if primary else "ohne Klassifikation"
    timings = result.timings
    removed = int(timings.get("duplicates_removed", 0))
    extra = f" · {removed} Doppelte entfernt" if removed else ""
    st.caption(
        f"{timings['boxes']:.0f} Boxen mit Nummern{extra} · {label} · "
        f"{timings['detect_ms'] / 1000:.2f} s Detection, "
        f"{timings['classify_ms'] / 1000:.2f} s Klassifikation"
    )


def _pills(rows: list[dict]) -> None:
    if not rows:
        return
    items = "".join(
        f'<span class="pill"><b>{html.escape(str(row["part"]))}</b>'
        f'<span>×{row["count"]}</span></span>'
        for row in rows
    )
    st.markdown(f'<div class="pillrow">{items}</div>', unsafe_allow_html=True)


def _model_metrics(rows: list[dict]) -> None:
    total = sum(row["count"] for row in rows)
    mean = sum(row["mean_conf"] * row["count"] for row in rows) / total
    first, second, third = st.columns(3)
    first.metric("Teile", total)
    second.metric("Teilenummern", len(rows))
    third.metric("Ø Konfidenz", f"{mean:.0%}")


def render_parts(result: PipelineResult, selection: Selection, compact: bool = False) -> None:
    if not result.crops:
        st.warning(
            "Keine Boxen erkannt. Detection-Konfidenz in den Einstellungen senken, "
            "ein anderes Foto versuchen oder „keine Detection“ wählen."
        )
        return

    specs = selection.classifiers
    tabs = [None]
    if len(specs) > 1:
        tabs = st.tabs([short_label(spec) for spec in specs])

    for index, spec in enumerate(specs):
        target = tabs[index] if tabs[0] is not None else st.container()
        with target:
            rows = pipeline.part_counts(result, spec.key)
            if not rows:
                st.info("Keine Klassifikationen.")
                continue
            if not compact:
                _model_metrics(rows)
            _pills(rows)
            table = [
                {
                    "Teilenummer": row["part"],
                    "Anzahl": row["count"],
                    "Ø Konfidenz": f"{row['mean_conf']:.0%}",
                }
                for row in rows
            ]
            if not compact:
                for row, raw in zip(table, rows):
                    row["min. Konfidenz"] = f"{raw['min_conf']:.0%}"
            st.dataframe(
                table,
                hide_index=True,
                width="stretch",
                height=min(340, 38 + 35 * len(table)),
            )


def render_crops(result: PipelineResult, selection: Selection,
                 columns: int = 4, limit: int = 24) -> None:
    primary = selection.classifiers[0] if selection.classifiers else None
    crops = result.crops[:limit]
    for offset in range(0, len(crops), columns):
        cols = st.columns(columns)
        for col, crop in zip(cols, crops[offset:offset + columns]):
            hit = crop.hits.get(primary.key) if primary else None
            caption = f"#{crop.index + 1}"
            if hit is not None:
                caption += f" · {hit.part} ({hit.confidence:.0%})"
            with col:
                st.image(crop.image, width="stretch")
                st.caption(caption)
    if len(result.crops) > limit:
        st.caption(f"… und {len(result.crops) - limit} weitere (siehe Tabelle).")


def render_details(result: PipelineResult, selection: Selection) -> None:
    with st.expander("Alle Boxen als Tabelle (CSV)"):
        st.dataframe(
            pipeline.detail_rows(result, selection.classifiers),
            hide_index=True,
            width="stretch",
        )
        st.download_button(
            "CSV herunterladen",
            data=pipeline.to_csv(result, selection.classifiers),
            file_name="lego_teile.csv",
            mime="text/csv",
        )
