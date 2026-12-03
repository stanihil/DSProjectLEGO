"""Handy-Ansicht: eine Spalte, Teileliste direkt unter dem Bild."""

from __future__ import annotations

import streamlit as st

from . import common
from .controls import Selection


def render(selection: Selection) -> None:
    st.markdown("#### 1. Foto")
    image, image_id = common.image_source("photo")
    start = st.button(
        "Analysieren",
        type="primary",
        width="stretch",
        disabled=image is None or not selection.classifiers,
    )
    if not selection.classifiers:
        st.caption("Oben unter „Modelle & Einstellungen“ ein Klassifikationsmodell wählen.")

    result = common.resolve_result(selection, image, image_id, start)
    if result is None:
        st.info("Foto aufnehmen oder hochladen, dann **Analysieren**.")
        return

    st.markdown("#### 2. Ergebnis")
    common.render_annotated(result)

    st.markdown("#### 3. Teileliste")
    common.render_parts(result, selection, compact=True)

    with st.expander(f"Ausschnitte ({len(result.crops)})", expanded=False):
        common.render_crops(result, selection, columns=2)

    common.render_details(result, selection)
