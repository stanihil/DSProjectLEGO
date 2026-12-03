"""Desktop-Ansicht: Bild links, Ergebnis rechts, Ausschnitte darunter."""

from __future__ import annotations

import streamlit as st

from .. import common
from ..controls import Selection

EMPTY_STATE = """
<div class="empty">
  <b>Noch kein Ergebnis.</b>
  <ol>
    <li>Foto aufnehmen oder hochladen.</li>
    <li>Modelle links prüfen (Detection + Klassifikation).</li>
    <li><b>Analyse starten</b> – die Boxen erscheinen hier mit Nummern.</li>
  </ol>
</div>
"""


def render(selection: Selection) -> None:
    left, right = st.columns([2, 3], gap="large")

    with left:
        with st.container(border=True):
            st.markdown('<div class="step">Foto</div>', unsafe_allow_html=True)
            source = common.image_source("photo")
            if source is not None:
                st.image(
                    source.image,
                    caption=f"{source.name} · {source.image.width} × {source.image.height} px",
                    width="stretch",
                )
            start = st.button(
                "Analyse starten",
                type="primary",
                width="stretch",
                disabled=source is None or not selection.classifiers,
            )
            if not selection.classifiers:
                st.caption("Mindestens ein Klassifikationsmodell auswählen.")
        result = common.resolve_result(
            selection,
            source.image if source else None,
            source.id if source else "",
            start,
        )

    with right:
        with st.container(border=True):
            st.markdown('<div class="step">Ergebnis</div>', unsafe_allow_html=True)
            if result is None:
                st.markdown(EMPTY_STATE, unsafe_allow_html=True)
            else:
                common.render_annotated(result, selection)
                common.render_parts(result, selection)

    if result is not None:
        st.divider()
        st.subheader("Ausschnitte")
        common.render_crops_section(result, selection, columns=4)
        common.render_details(result, selection)
