"""Farben, Abstände und kleine Bausteine für die Oberfläche."""

from __future__ import annotations

import streamlit as st

CSS = """
<style>
  /* Streamlits eigenen Header transparent halten – er überlagert sonst den
     Titel. Der Sidebar-Button muss aber sichtbar und klickbar bleiben, damit
     sich die Leiste nach dem Ausblenden wieder einblenden lässt. */
  [data-testid="stHeader"] {
    background: transparent !important;
    pointer-events: none !important;
  }
  [data-testid="stHeader"] [data-testid="stToolbar"] {
    display: flex !important;
    background: transparent !important;
    pointer-events: none !important;
  }
  [data-testid="stHeader"] [data-testid="stExpandSidebarButton"] {
    display: inline-flex !important;
    pointer-events: auto !important;
  }
  [data-testid="stDecoration"],
  [data-testid="stStatusWidget"],
  #MainMenu,
  footer {
    display: none !important;
  }

  .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }
  .stApp:has([data-testid="stExpandSidebarButton"]) .block-container { padding-top: 3.4rem; }
  [data-testid="stSidebar"] .block-container { padding-top: 1rem; }

  .app-title { font-size: 2.05rem; font-weight: 750; letter-spacing: -0.035em;
               line-height: 1.15; margin-bottom: .15rem; }
  .app-sub { color: #8a8f98; font-size: .95rem; margin-bottom: .4rem; }

  [data-testid="stMetric"] { border: 1px solid rgba(128,128,128,.25);
                             border-radius: 14px; padding: .5rem .85rem; }
  [data-testid="stMetricValue"] { font-size: 1.5rem; }
  [data-testid="stMetricLabel"] { opacity: .7; }

  .pillrow { display: flex; flex-wrap: wrap; gap: .4rem; margin: .25rem 0 .8rem; }
  .pill { display: inline-flex; align-items: baseline; gap: .35rem;
          padding: .28rem .7rem; border-radius: 999px;
          background: color-mix(in srgb, var(--primary-color, #ff4b4b) 12%, transparent);
          border: 1px solid color-mix(in srgb, var(--primary-color, #ff4b4b) 38%, transparent);
          font-variant-numeric: tabular-nums; }
  .pill b { font-size: 1rem; font-weight: 650; }
  .pill span { font-size: .82rem; opacity: .75; }

  .empty { border: 1px dashed rgba(128,128,128,.45); border-radius: 16px;
           padding: 1.3rem 1.5rem; color: #8a8f98; }
  .empty ol { margin: .55rem 0 0 1rem; padding: 0; }

  .step { color: #8a8f98; font-size: .8rem; letter-spacing: .04em;
          text-transform: uppercase; margin-bottom: .2rem; }

  img { border-radius: 10px; }
</style>
"""


def apply() -> None:
    """Muss bei jedem Rerun laufen – Streamlit baut die Seite neu auf."""
    st.markdown(CSS, unsafe_allow_html=True)
