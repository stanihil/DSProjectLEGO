"""Rahmen der App: Kopfzeile, automatische Ansicht, Modellauswahl."""

from __future__ import annotations

import streamlit as st

from ..core.config import MODELS_DIR
from ..core.models_registry import reload_models
from ..core.sync_models import ensure_models
from . import controls, style
from .views import mobile, web


def _looks_mobile() -> bool:
    """User-Agent bzw. Client-Hint auswerten. Es gibt keine manuelle Wahl."""
    try:
        headers = st.context.headers
        user_agent = (headers.get("user-agent") or "").lower()
        client_hint = (headers.get("sec-ch-ua-mobile") or "").strip()
    except Exception:
        return False
    if client_hint == "?1":
        return True
    return any(
        token in user_agent
        for token in ("iphone", "ipod", "ipad", "android", "mobile")
    )


def _ensure_models() -> None:
    """MODELS/ einmalig füllen, aber nur wenn es leer ist."""
    if any(MODELS_DIR.rglob("*.pt")):
        return
    try:
        ensure_models(verbose=False)
        reload_models()
    except Exception:
        pass  # Fehler zeigt die Modellauswahl mit Befehl an


def _header() -> None:
    st.markdown(
        '<div class="app-title">🧱 LEGO Teileerkennung</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="app-sub">Foto → Detection → Zuschnitt → '
        'Klassifikation → Teileliste</div>',
        unsafe_allow_html=True,
    )


def render() -> None:
    style.apply()
    _ensure_models()
    _header()

    if _looks_mobile():
        with st.expander("⚙️ Modelle & Einstellungen", expanded=False):
            selection = controls.render(st.container())
        mobile.render(selection)
    else:
        selection = controls.render(st.sidebar)
        web.render(selection)

    st.divider()
    st.caption(
        "Klassifikation ist auf 19 Teilenummern trainiert. Eine Ø-Konfidenz "
        "unter 50 % heißt „unsicher“, nicht automatisch „falsch“ – bei "
        "ähnlichen Bausteinen (z. B. 3002/3003, 3623/3710) ist das erwartbar."
    )
