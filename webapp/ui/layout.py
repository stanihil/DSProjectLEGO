"""Rahmen der App: Kopfzeile, Ansichtsumschaltung, Modellauswahl."""

from __future__ import annotations

import streamlit as st

from ..config import APP_ICON, APP_TITLE, MODELS_DIR
from ..models_registry import reload_models
from ..sync_models import ensure_models
from . import controls, mobile_view, web_view

VIEW_WEB = "Web"
VIEW_MOBILE = "Mobil"
VIEW_AUTO = "Automatisch"


def _looks_mobile() -> bool:
    """User-Agent aus den Request-Headern, wenn Streamlit ihn liefert."""
    try:
        user_agent = (st.context.headers.get("user-agent") or "").lower()
    except Exception:
        return False
    return any(token in user_agent for token in ("iphone", "ipad", "android", "mobile"))


def _ensure_models() -> None:
    """MODELS/ einmalig füllen, aber nur wenn es leer ist."""
    if any(MODELS_DIR.rglob("*.pt")):
        return
    try:
        ensure_models(verbose=False)
        reload_models()
    except Exception:
        pass  # Fehler zeigt die Modellauswahl mit Befehl an


def _header() -> str:
    title, switch = st.columns([3, 2], vertical_alignment="center")
    with title:
        st.markdown(f"# {APP_ICON} {APP_TITLE}")
        st.caption("Foto → Detection → Zuschnitt → Klassifikation → Teileliste")
    with switch:
        choice = st.segmented_control(
            "Ansicht",
            [VIEW_AUTO, VIEW_WEB, VIEW_MOBILE],
            default=VIEW_AUTO,
            key="view_mode",
            label_visibility="collapsed",
        )
    choice = choice or VIEW_AUTO
    if choice == VIEW_WEB:
        return "web"
    if choice == VIEW_MOBILE:
        return "mobile"
    return "mobile" if _looks_mobile() else "web"


def render() -> None:
    _ensure_models()
    mode = _header()

    if mode == "web":
        selection = controls.render(st.sidebar)
        web_view.render(selection)
    else:
        with st.expander("⚙️ Modelle & Einstellungen", expanded=False):
            selection = controls.render(st.container())
        mobile_view.render(selection)

    st.divider()
    st.caption(
        "Klassifikation ist auf 19 Teilenummern trainiert. Eine Ø-Konfidenz "
        "unter 50 % heißt „unsicher“, nicht automatisch „falsch“ – bei "
        "ähnlichen Bausteinen (z. B. 3002/3003, 3623/3710) ist das erwartbar."
    )
