"""Modellauswahl und Einstellungen (Sidebar auf Desktop, Expander mobil)."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from ..core.config import CROP_MARGIN, DET_CONF
from ..core.models_registry import ModelSpec, by_task, reload_models
from ..core.pipeline import PipelineSettings, default_device


@dataclass
class Selection:
    detector: ModelSpec | None
    classifiers: list[ModelSpec]
    settings: PipelineSettings


NO_DETECTION = "__none__"  # Sentinel: ganzes Bild klassifizieren


def _device_options() -> list[str]:
    options = [default_device()]
    for fallback in ("cpu", "mps"):
        if fallback not in options:
            options.append(fallback)
    return options


def _sync_state(det_keys: list[str], cls_keys: list[str]) -> None:
    """Verworfene Modell-Keys aus dem Session-State räumen (nach Reload)."""
    if st.session_state.get("det_model") not in det_keys:
        st.session_state.pop("det_model", None)
    # Alte Mehrfachauswahl (Liste) auf Einzelauswahl migrieren.
    previous = st.session_state.pop("cls_models", None)
    if "cls_model" not in st.session_state and previous:
        first = previous[0] if isinstance(previous, list) else previous
        if first in cls_keys:
            st.session_state["cls_model"] = first
    if st.session_state.get("cls_model") not in cls_keys:
        st.session_state.pop("cls_model", None)


def render(container=None) -> Selection:
    container = container if container is not None else st.sidebar
    detectors = by_task("detect")
    classifiers = by_task("classify")
    det_by_key = {spec.key: spec for spec in detectors}
    cls_by_key = {spec.key: spec for spec in classifiers}

    with container:
        st.subheader("Modelle")
        st.caption(f"{len(det_by_key)} Detection · {len(cls_by_key)} Klassifikation · aus `MODELS/`")
        if not det_by_key and not cls_by_key:
            st.error("Keine Modelle in `MODELS/` gefunden.")
            st.code("PYTHONPATH=projectV1/UI python -m webapp.core.sync_models",
                    language="bash")
            return Selection(None, [], PipelineSettings())

        _sync_state([NO_DETECTION] + list(det_by_key), list(cls_by_key))

        det_options = [NO_DETECTION] + list(det_by_key)
        if "det_model" not in st.session_state and det_by_key:
            st.session_state["det_model"] = next(iter(det_by_key))
        det_key = st.selectbox(
            "Detection",
            det_options,
            format_func=lambda key: (
                "— keine (ganzes Bild klassifizieren)"
                if key == NO_DETECTION else det_by_key[key].label
            ),
            key="det_model",
            help="Findet die Boxen im Foto. Ohne Detection wird das ganze Bild "
                 "als ein Teil klassifiziert – sinnvoll bei einem einzelnen Stein.",
        )
        if not det_by_key:
            st.caption("Kein Detection-Modell in `MODELS/detection/`.")

        if cls_by_key:
            if "cls_model" not in st.session_state:
                st.session_state["cls_model"] = next(iter(cls_by_key))
            cls_key = st.selectbox(
                "Klassifikation",
                list(cls_by_key),
                format_func=lambda key: cls_by_key[key].label,
                key="cls_model",
                help="Genau ein Teilenummer-Modell. Bei Bedarf oben ein "
                     "anderes Modell wählen.",
            )
        else:
            cls_key = None
            st.caption("Kein Klassifikationsmodell in `MODELS/classification/`.")

        with st.expander("Einstellungen", expanded=False):
            conf = st.slider(
                "Detection-Konfidenz", 0.05, 0.90, DET_CONF, 0.05,
                key="det_conf",
                help="Höher = weniger, aber sicherere Boxen.",
            )
            margin = st.slider(
                "Rand um die Box", 0.0, 0.30, CROP_MARGIN, 0.02,
                key="crop_margin",
                help="Wie viel Umgebung beim Ausschneiden mitgenommen wird. "
                     "Das Training nutzt 6 %, dieser Standard 10 %.",
            )
            device = st.selectbox(
                "Gerät", _device_options(), key="device",
                help="MPS = Apple-GPU. CPU ist langsamer, aber immer verfügbar.",
            )

        with st.expander("Modell-Details", expanded=False):
            selected = [det_by_key[det_key]] if det_key in det_by_key else []
            if cls_key in cls_by_key:
                selected.append(cls_by_key[cls_key])
            for spec in selected:
                st.markdown(f"**{spec.stem}**")
                st.caption(f"{spec.task} · {spec.imgsz} px · "
                           f"{spec.class_count} Klassen"
                           + (f" · {spec.meta['dataset']}" if spec.meta.get("dataset") else ""))
                if spec.classes:
                    st.code(", ".join(spec.classes), language=None)
                metrics = spec.meta.get("metrics")
                if isinstance(metrics, dict) and metrics:
                    st.caption(" · ".join(f"{k} {v}" for k, v in metrics.items()))

        if st.button("Modelle neu laden", width="stretch", key="reload_models"):
            reload_models()
            st.rerun()

    return Selection(
        detector=det_by_key.get(det_key),
        classifiers=[cls_by_key[cls_key]] if cls_key in cls_by_key else [],
        settings=PipelineSettings(
            det_conf=conf,
            crop_margin=margin,
            device=device,
        ),
    )
