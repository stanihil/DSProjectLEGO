"""Handy-Ansicht: eine Spalte, Teileliste direkt unter dem Bild."""

from __future__ import annotations

import streamlit as st

from .. import common
from ..controls import Selection


def render(selection: Selection) -> None:
    st.markdown('<div class="step">1 · Foto</div>', unsafe_allow_html=True)
    source = common.image_source("photo")
    start = st.button(
        "Analysieren",
        type="primary",
        width="stretch",
        disabled=source is None or not selection.classifiers,
    )
    if not selection.classifiers:
        st.caption(
            "Oben unter „Modelle & Einstellungen“ ein Klassifikationsmodell wählen."
        )

    result = common.resolve_result(
        selection,
        source.image if source else None,
        source.id if source else "",
        start,
    )
    if result is None:
        st.info("Foto aufnehmen oder hochladen, dann **Analysieren**.")
        return

    st.markdown('<div class="step">2 · Boxen</div>', unsafe_allow_html=True)
    common.render_annotated(result, selection)

    st.markdown('<div class="step">3 · Teileliste</div>', unsafe_allow_html=True)
    common.render_parts(result, selection, compact=True)

    with st.expander(f"Ausschnitte ({len(result.crops)})", expanded=False):
        common.render_crops_section(result, selection, columns=2)

    common.render_details(result, selection)
