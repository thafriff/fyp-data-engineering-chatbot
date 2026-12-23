"""
The DECA landing page as the app's first screen (author, 2026-12-06). Display only.

The page itself is built in landing/ (Vite) and packed into one HTML file (src/app/landing.html, by landing/embed.py). Here it is
shown full-screen in a frame. Its "Open DECA" and "Open in DECA" links press hidden Streamlit buttons on this page (one per entry in
settings.LANDING_TARGETS, and one more each for the page's light mode); a pressed button marks the session as entered and opens the chosen page, so the chat, the picked model and
the rest of the session behave exactly as before. Once entered (or once any page's sidebar has been drawn), the app never shows the
landing page again in that session.
"""

from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from config import settings

ROOT = Path(__file__).resolve().parents[2]
ENTERED = "ui_entered"           # session flag: the student has gone past the landing page

# Full-screen frame; the app's own sidebar, header and bottom bar are hidden while the landing page shows; the buttons are invisible.
_CSS = """<style>
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], header[data-testid="stHeader"],
[data-testid="stBottom"] { display: none !important; }
[data-testid="stMain"] iframe { position: fixed; inset: 0; width: 100vw !important; height: 100vh !important; height: 100dvh !important; border: 0;
  z-index: 999990; background: #0C0B09; }
[class*="st-key-landing_go_"] { display: none !important; }
</style>"""


def mark_entered() -> None:
    """Remember that this session has gone past the landing page."""
    st.session_state[ENTERED] = True


def from_browser() -> bool:
    """True when a real browser made the request (it always sends a Host header; AppTest sends none)."""
    return bool(st.context.headers.get("Host"))


def should_show() -> bool:
    """True when the landing page should be shown instead of the chat: switched on, built, not yet passed in this session, and a
    real browser is asking (a browser always sends a Host header; the unit tests' AppTest sends none, so they test the chat)."""
    if not settings.LANDING_ENABLED or st.session_state.get(ENTERED):
        return False
    if not from_browser():
        return False
    return (ROOT / settings.LANDING_FILE).exists()


@st.cache_data(show_spinner=False)
def _page(path: str, modified: float) -> str:
    """The packed landing page (cached; `modified` makes a rebuilt file load again)."""
    return Path(path).read_text(encoding="utf-8")


def show() -> None:
    """Draw the landing page and its hidden page buttons; a pressed button opens that page of the app."""
    path = ROOT / settings.LANDING_FILE
    st.html(_CSS)
    pressed = None
    for key in settings.LANDING_TARGETS:
        for mode, dark in (("", True), ("_light", False)):      # the design chosen with the landing page's own switch
            with st.container(key=f"landing_go_{key}{mode}"):
                if st.button(f"{key}{mode}", key=f"landing_button_{key}{mode}"):
                    pressed = key
                    st.session_state["ui_dark"] = dark           # the app opens in the same design (ui.is_dark)
    if pressed:
        mark_entered()
        page = settings.LANDING_TARGETS[pressed]
        if page == "app.py":
            st.rerun()               # the chat is this script: run it again, now past the landing page
        st.switch_page(page)
    components.html(_page(str(path), path.stat().st_mtime), height=800, scrolling=True)   # the page scrolls inside its frame
