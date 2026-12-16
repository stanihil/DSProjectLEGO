"""Gemeinsame Bausteine beider Ansichten: Bildquelle, Lauf, Ergebnisdarstellung."""

from __future__ import annotations

import hashlib
import html
from dataclasses import dataclass
from urllib.parse import urlparse

import streamlit as st
from PIL import Image

from ..core import pipeline
from ..core.config import UPLOAD_TYPES
from ..core.image_io import ImageFormatError, is_heic, normalize_image, to_jpeg_bytes
from ..core.models_registry import ModelSpec
from ..core.pipeline import PipelineResult
from ..core.recommender import (
    MAX_BUCKET_PARTS,
    MAX_RECOMMENDATIONS,
    TEST_PARTS_PER_TYPE,
    add_test_parts,
    recommend_sets,
)
from .controls import Selection

RESULT_KEY = "pipeline_result"
SIGNATURE_KEY = "pipeline_signature"
RECOMMENDATION_KEY = "set_recommendation"
RECOMMENDATION_ERROR_KEY = "set_recommendation_error"
DETECTED_INVENTORY_KEY = "detected_part_inventory"
RECOMMENDATION_TEST_KEY = "set_recommendation_test_mode"
RECOMMENDATION_RANGE_KEY = "set_recommendation_range"
RECOMMENDATION_QUERY_KEY = "set_recommendation_query"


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


def _secure_context() -> bool:
    """Kamera (getUserMedia) ist nur über HTTPS oder localhost erlaubt.

    Über ``http://172.x.x.x`` fragt Chrome auf dem iPhone gar nicht erst nach
    der Berechtigung. Dann nutzt die App den Datei-Dialog, der die native
    iPhone-Kamera öffnet.
    """
    try:
        headers = st.context.headers
        if (headers.get("x-forwarded-proto") or "").lower() == "https":
            return True
        url = st.context.url
    except Exception:
        return True
    if not url:
        return True
    parsed = urlparse(str(url))
    if parsed.scheme == "https":
        return True
    return (parsed.hostname or "").lower() in {"localhost", "127.0.0.1", "::1"}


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
        if _secure_context():
            upload = st.camera_input("Foto aufnehmen", key=f"{prefix}_camera")
        else:
            upload = st.file_uploader(
                "Foto aufnehmen",
                type=UPLOAD_TYPES,
                key=f"{prefix}_camera_file",
                help="Öffnet den iPhone-Datei-Dialog. Dort „Foto aufnehmen“ "
                     "wählen – das ist die native Kamera.",
            )
            st.caption(
                "Live-Kamera ist über HTTP gesperrt (Browser-Regel). "
                "„Foto aufnehmen“ im Datei-Dialog nutzt die iPhone-Kamera "
                "ohne Berechtigungsabfrage. Für die Live-Vorschau die App "
                "über HTTPS starten."
            )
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
    )


def resolve_result(selection: Selection, image: Image.Image | None,
                   image_id: str, start: bool) -> PipelineResult | None:
    """Startet die Pipeline bei Klick und liefert das passende Ergebnis."""
    signature = _signature(selection, image_id)

    if start and image is not None and selection.classifiers:
        with st.spinner("Detection, Zuschnitt, Klassifikation und lokale Set-Suche laufen …"):
            st.session_state[RECOMMENDATION_KEY] = None
            st.session_state[RECOMMENDATION_ERROR_KEY] = None
            st.session_state[DETECTED_INVENTORY_KEY] = {}
            st.session_state[RECOMMENDATION_TEST_KEY] = False
            st.session_state[RECOMMENDATION_QUERY_KEY] = None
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
            primary = selection.classifiers[0]
            rows = pipeline.part_counts(st.session_state[RESULT_KEY], primary.key)
            inventory = {row["part"]: row["count"] for row in rows}
            st.session_state[DETECTED_INVENTORY_KEY] = inventory
            try:
                st.session_state[RECOMMENDATION_KEY] = recommend_sets(
                    inventory,
                    min_parts=1,
                    max_parts=MAX_BUCKET_PARTS,
                )
            except (RuntimeError, ValueError) as exc:
                st.session_state[RECOMMENDATION_ERROR_KEY] = str(exc)
            st.session_state[RECOMMENDATION_QUERY_KEY] = (
                tuple(sorted(inventory.items())),
                1,
                MAX_BUCKET_PARTS,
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

def primary_model(selection: Selection) -> ModelSpec | None:
    return selection.classifiers[0] if selection.classifiers else None


def render_annotated(result: PipelineResult, selection: Selection) -> None:
    primary = primary_model(selection)
    label_col, confidence_col = st.columns(2)
    with label_col:
        show_labels = st.toggle(
            "Klassen im Bild zeigen",
            value=True,
            key="show_labels",
            help="Aus = nur die farbigen Rahmen, ohne Nummer und Teilenummer.",
        )
    with confidence_col:
        show_confidence = st.toggle(
            "Konfidenz im Bild zeigen",
            value=True,
            key="show_confidence",
            disabled=not show_labels or primary is None,
            help="Blendet nur die Prozentangabe in den Labels aus. "
                 "Teilenummer und Box bleiben sichtbar.",
        )

    if show_labels and show_confidence:
        image = result.annotated
    else:
        image = pipeline.annotate(
            result.image, result.crops,
            primary.key if primary else None,
            show_labels=show_labels,
            show_confidence=show_confidence,
        )
    st.image(image, width="stretch")

    if not show_labels:
        label = "nur Rahmen"
    elif primary is None:
        label = "ohne Klassifikation"
    else:
        label = f"Beschriftung: {short_label(primary)}"
        if not show_confidence:
            label += " (ohne Konfidenz)"
    timings = result.timings
    boxes = f"{timings['boxes']:.0f} Boxen"
    if show_labels:
        boxes += " mit Nummern"
    st.caption(
        f"{boxes} · {label} · "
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
    render_recommendation()


def render_recommendation() -> None:
    """Show complete Rebrickable set matches for the primary classifier."""
    st.subheader(f"Bauempfehlungen (bis zu {MAX_RECOMMENDATIONS})")
    detected_inventory = st.session_state.get(DETECTED_INVENTORY_KEY, {})
    if not detected_inventory:
        st.info("Keine erkannten Teile zum Empfehlen.")
        return

    min_parts, max_parts = st.slider(
        "Setgröße filtern (Teile)",
        min_value=1,
        max_value=MAX_BUCKET_PARTS,
        value=(1, MAX_BUCKET_PARTS),
        key=RECOMMENDATION_RANGE_KEY,
        help="Nur Sets innerhalb dieser Teilezahl-Spanne berücksichtigen.",
    )
    if st.button(
        f"Test: +{TEST_PARTS_PER_TYPE} je erkannter Teilenummer",
        key="test_set_recommendation",
    ):
        st.session_state[RECOMMENDATION_TEST_KEY] = True
        st.session_state[RECOMMENDATION_QUERY_KEY] = None

    if st.session_state.get(RECOMMENDATION_TEST_KEY):
        st.caption(
            f"Testbestand: +{TEST_PARTS_PER_TYPE} je erkannter Teilenummer. "
            "Die erkannten Mengen bleiben unverändert."
        )

    recommendation_inventory = detected_inventory
    if st.session_state.get(RECOMMENDATION_TEST_KEY):
        recommendation_inventory = add_test_parts(detected_inventory)
    query_key = (
        tuple(sorted(recommendation_inventory.items())),
        min_parts,
        max_parts,
    )
    if query_key != st.session_state.get(RECOMMENDATION_QUERY_KEY):
        try:
            with st.spinner("Lokale Set-Suche läuft …"):
                st.session_state[RECOMMENDATION_KEY] = recommend_sets(
                    recommendation_inventory,
                    min_parts=min_parts,
                    max_parts=max_parts,
                )
            st.session_state[RECOMMENDATION_ERROR_KEY] = None
        except (RuntimeError, ValueError) as exc:
            st.session_state[RECOMMENDATION_KEY] = None
            st.session_state[RECOMMENDATION_ERROR_KEY] = str(exc)
        st.session_state[RECOMMENDATION_QUERY_KEY] = query_key

    error = st.session_state.get(RECOMMENDATION_ERROR_KEY)
    if error:
        st.error(f"Lokale Set-Suche fehlgeschlagen: {error}")
        return

    recommendations = st.session_state.get(RECOMMENDATION_KEY) or []
    if isinstance(recommendations, dict):
        recommendations = [recommendations]
    if not recommendations:
        st.info("Kein vollständiger Bausatz passt zu den erkannten Teilen.")
        return

    for index, recommendation in enumerate(recommendations, start=1):
        st.markdown(
            f"{index}. **[{html.escape(recommendation['name'])}]"
            f"({html.escape(recommendation['url'])})** "
            f"({html.escape(recommendation['set_num'])})"
        )
        if recommendation.get("num_parts") is not None:
            st.caption(f"{recommendation['num_parts']} Teile · Farben ignoriert")


def render_crops(result: PipelineResult, selection: Selection,
                 columns: int = 4, limit: int = 24) -> None:
    primary = primary_model(selection)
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


def _step_crop(delta: int, total: int, key: str) -> None:
    """Callback der Vor/Zurück-Knöpfe; läuft vor dem nächsten Rerun."""
    st.session_state[key] = (st.session_state.get(key, 0) + delta) % total


def render_crop_detail(result: PipelineResult, selection: Selection) -> None:
    """Ein Ausschnitt gross, mit den Klassen aller aktiven Modelle."""
    total = len(result.crops)
    if total == 0:
        st.info("Keine Ausschnitte.")
        return

    primary = primary_model(selection)
    key = "crop_pos"
    position = st.session_state.get(key, 0)
    if not isinstance(position, int) or not 0 <= position < total:
        position = 0
    st.session_state[key] = position

    def label(index: int) -> str:
        crop = result.crops[index]
        hit = crop.hits.get(primary.key) if primary else None
        if hit is None:
            return f"#{index + 1}"
        return f"#{index + 1} · {hit.part} · {hit.confidence:.0%}"

    previous, picker, following = st.columns([1, 8, 1], vertical_alignment="bottom")
    with previous:
        st.button(
            "◀", key="crop_previous", width="stretch", disabled=total <= 1,
            on_click=_step_crop, args=(-1, total, key),
            help="Vorheriger Ausschnitt",
        )
    with following:
        st.button(
            "▶", key="crop_next", width="stretch", disabled=total <= 1,
            on_click=_step_crop, args=(1, total, key),
            help="Nächster Ausschnitt",
        )
    with picker:
        chosen = st.selectbox(
            "Ausschnitt",
            list(range(total)),
            index=position,
            format_func=label,
            label_visibility="collapsed",
        )
    if chosen != position:
        st.session_state[key] = chosen

    crop = result.crops[chosen]
    image_col, info_col = st.columns([3, 2], gap="large")

    with image_col:
        with st.container(border=True):
            st.image(crop.image, width="stretch")
            st.caption(
                f"#{chosen + 1} · Ausschnitt {crop.image.width} × {crop.image.height} px · "
                f"Detection {crop.box.score:.0%} · Box "
                f"({crop.box.x1}, {crop.box.y1})–({crop.box.x2}, {crop.box.y2})"
            )

    with info_col:
        if not selection.classifiers:
            st.info("Kein Klassifikationsmodell aktiv.")
            return
        tabs = st.tabs([short_label(spec) for spec in selection.classifiers])
        for tab, spec in zip(tabs, selection.classifiers):
            hit = crop.hits.get(spec.key)
            with tab:
                if hit is None:
                    st.caption("Keine Vorhersage für dieses Modell.")
                    continue
                st.markdown(f"### {hit.part}")
                st.progress(
                    min(1.0, hit.confidence),
                    text=f"Konfidenz {hit.confidence:.0%}",
                )
                if len(hit.top5) > 1:
                    st.dataframe(
                        [
                            {"Teilenummer": part, "Konfidenz": f"{conf:.0%}"}
                            for part, conf in hit.top5
                        ],
                        hide_index=True,
                        width="stretch",
                        height=min(210, 38 + 35 * len(hit.top5)),
                    )


def render_crops_section(result: PipelineResult, selection: Selection,
                         columns: int = 4, limit: int = 24) -> None:
    """Raster oder Einzelansicht – umschaltbar, Auswahl bleibt erhalten."""
    if not result.crops:
        st.info("Keine Ausschnitte.")
        return
    mode = st.segmented_control(
        "Ausschnitt-Ansicht",
        ["Raster", "Einzeln"],
        default="Raster",
        key="crop_view",
        label_visibility="collapsed",
        help="Raster zeigt alle Ausschnitte nebeneinander, Einzeln einen "
             "gross mit den Klassen aller aktiven Modelle.",
    )
    if (mode or "Raster") == "Einzeln":
        render_crop_detail(result, selection)
    else:
        render_crops(result, selection, columns=columns, limit=limit)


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
