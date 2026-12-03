"""Desktop-Ansicht: Bild links, Ergebnis rechts, Ausschnitte darunter."""

from __future__ import annotations

import streamlit as st

from . import common
from .controls import Selection


def render(selection: Selection) -> None:
    left, right = st.columns([2, 3], gap="large")

    with left:
        image, image_id = common.image_source("photo")
        if image is not None:
            st.image(image, caption=f"{image.width} × {image.height} px", width="stretch")
        start = st.button(
            "Analyse starten",
            type="primary",
            width="stretch",
            disabled=image is None or not selection.classifiers,
        )
        if not selection.classifiers:
            st.caption("Mindestens ein Klassifikationsmodell auswählen.")
        result = common.resolve_result(selection, image, image_id, start)

    with right:
        if result is None:
            st.info("Foto wählen und **Analyse starten** – oder links die Kamera öffnen.")
        else:
            common.render_annotated(result)
            common.render_parts(result, selection)

    if result is not None:
        st.divider()
        st.subheader("Ausschnitte")
        common.render_crops(result, selection, columns=4)
        common.render_details(result, selection)
