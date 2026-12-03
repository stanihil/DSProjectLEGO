"""Einstiegspunkt: ``streamlit run webapp/app.py``."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from webapp.config import APP_ICON, APP_TITLE  # noqa: E402

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

from webapp.ui import layout  # noqa: E402

layout.render()
