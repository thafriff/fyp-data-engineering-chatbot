"""
Page styling for the Streamlit chat interface. Display only: nothing here touches retrieval or generation.
Values live in config/settings.py (DEV_UI_*, UI_*); the rules live in src/app/theme.css and, in light mode, src/app/theme_light.css
(redesign, 2026-11-28).
"""

import json
import re
from functools import lru_cache
from pathlib import Path

from config import settings
from src.app import assets

THEME_CSS = Path(__file__).with_name("theme.css")
THEME_LIGHT_CSS = Path(__file__).with_name("theme_light.css")
_COMING_SOON = re.compile(r"/\* @coming-soon.*?/\* @end \*/", re.S)
# Streamlit's test ids for the alert kinds, matched to the colour names of settings.UI_ALERTS_LIGHT.
_ALERT_IDS = {"info": "stAlertContentInfo", "success": "stAlertContentSuccess", "warning": "stAlertContentWarning",
              "error": "stAlertContentError"}


def dark_bold_css(theme_type: str | None) -> str:
    """CSS that makes bold text stand out in the dark theme (settings.DEV_UI_DARK_BOLD_*), or "" in the light theme.
    theme_type is st.context.theme.type: "dark" or "light" when Streamlit knows the theme, None when it does not; then the
    rule applies only when the browser prefers a dark colour scheme (which Streamlit's default "system" theme follows)."""
    if theme_type == "light":
        return ""
    rule = (f'[data-testid="stMarkdownContainer"] strong, [data-testid="stMarkdownContainer"] b '
            f"{{ font-weight: {settings.DEV_UI_DARK_BOLD_WEIGHT}; color: {settings.DEV_UI_DARK_BOLD_COLOR}; }}")
    if theme_type == "dark":
        return f"<style>{rule}</style>"
    return f"<style>@media (prefers-color-scheme: dark) {{ {rule} }}</style>"


def tokens(mode: str) -> dict[str, str]:
    """The colour tokens of a mode: "dark" (settings.UI_TOKENS) or "light" (settings.UI_TOKENS_LIGHT)."""
    return settings.UI_TOKENS_LIGHT if mode == "light" else settings.UI_TOKENS


def token_css(mode: str = "dark") -> str:
    """The design tokens as CSS variables (--ui-bg, --ui-gold ...), the mode's shadows, and the pictures the CSS draws (the emblem
    keeps its dark tile in both modes, like a logo)."""
    lines = [f"--ui-{name}: {value};" for name, value in tokens(mode).items()]
    lines += [f"--ui-{name}: {value};" for name, value in settings.UI_SHADOWS[mode].items()]
    error_background, error_text = settings.UI_ATTACH_ERROR_COLORS[mode]
    lines.append(f"--ui-error-bg: {error_background}; --ui-error-text: {error_text};")
    lines.append(f"--ui-emblem: {assets.data_uri(assets.emblem_svg())};")
    lines.append(f"--ui-mic: {assets.data_uri(assets.MIC_SVG)};")
    lines.append(f"--ui-file: {assets.data_uri(assets.FILE_SVG)};")
    lines.append(f"--ui-diagram-note: {json.dumps(settings.EXCERPT_DIAGRAM_NOTE)};")   # shown when Mermaid cannot draw one
    return ":root { " + " ".join(lines) + " }"


def light_alert_css() -> str:
    """Light-mode colours for the alert boxes (st.info / success / warning / error) and for :orange[...] text."""
    rules = []
    for kind, test_id in _ALERT_IDS.items():
        background, text = settings.UI_ALERTS_LIGHT[kind]
        rules.append(f'[data-testid="stAlertContainer"]:has([data-testid="{test_id}"]) {{ background: {background} !important; '
                     f"color: {text} !important; }}")
        rules.append(f'[data-testid="stAlertContainer"]:has([data-testid="{test_id}"]) :is(p, li, span, strong, div) '
                     f"{{ color: {text} !important; }}")
    rules.append(f'.stMarkdownColoredText {{ color: {settings.UI_ALERTS_LIGHT["orange"][1]} !important; }}')   # only :orange[] is used
    return "\n".join(rules)


@lru_cache(maxsize=4)
def design_css(coming_soon: bool | None = None, mode: str = "dark") -> str:
    """The whole design system as one <style> block: tokens, theme.css and, in light mode, theme_light.css and the alert colours.
    The "coming soon" rules (the microphone slot) are left out when settings.UI_COMING_SOON is False. Cached per mode: the files are
    read once per server process (restart after editing them)."""
    coming_soon = settings.UI_COMING_SOON if coming_soon is None else coming_soon
    rules = THEME_CSS.read_text(encoding="utf-8")
    if not coming_soon:
        rules = _COMING_SOON.sub("", rules)
    if mode == "light":
        rules += "\n" + THEME_LIGHT_CSS.read_text(encoding="utf-8") + "\n" + light_alert_css()
    return f"<style>{token_css(mode)}\n{rules}</style>"
