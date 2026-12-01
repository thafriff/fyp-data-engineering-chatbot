"""
SVG artwork for the chat interface (redesign, 2026-11-28): the Course Assistant emblem and two small glyphs. Display only.

Original drawings: the emblem is three stacked rounded bars (the layers of a data pipeline) with a four-point spark (the assistant), in
the gold of settings.UI_TOKENS. st.html strips inline <svg>, so the artwork reaches the page as CSS url() values (styles.token_css): the
emblem as a background image (chat avatar, sidebar mark, hero), the glyphs as masks coloured by the theme.
"""

from urllib.parse import quote

from config import settings

T = settings.UI_TOKENS


def emblem_svg(uid: str = "e") -> str:
    """The emblem on a 64 x 64 grid. uid prefixes the gradient ids."""
    return (
        '<svg viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">'
        f'<defs><linearGradient id="{uid}-g" x1="8" y1="6" x2="58" y2="60" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0" stop-color="{T["gold-pale"]}"/><stop offset=".55" stop-color="{T["gold"]}"/>'
        f'<stop offset="1" stop-color="{T["gold-deep"]}"/></linearGradient>'
        f'<linearGradient id="{uid}-b" x1="0" y1="0" x2="0" y2="64" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0" stop-color="{T["raised"]}"/><stop offset="1" stop-color="{T["sidebar"]}"/></linearGradient></defs>'
        f'<rect x="1.5" y="1.5" width="61" height="61" rx="17" fill="url(#{uid}-b)" stroke="url(#{uid}-g)" stroke-width="1.5"/>'
        f'<rect x="15" y="21" width="24" height="5" rx="2.5" fill="url(#{uid}-g)"/>'
        f'<rect x="15" y="30" width="33" height="5" rx="2.5" fill="url(#{uid}-g)" opacity=".85"/>'
        f'<rect x="15" y="39" width="18" height="5" rx="2.5" fill="url(#{uid}-g)" opacity=".7"/>'
        f'<path d="M48 12.5l1.7 4.6 4.6 1.7-4.6 1.7-1.7 4.6-1.7-4.6-4.6-1.7 4.6-1.7z" fill="{T["gold-pale"]}"/>'
        "</svg>")


# Glyphs used as CSS masks: only their shape matters (drawn in black), the theme colours them.
MIC_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><rect x="9" y="3" width="6" height="11" rx="3" fill="#000"/>'
           '<path d="M6 11a6 6 0 0 0 12 0M12 17v4" fill="none" stroke="#000" stroke-width="2" stroke-linecap="round"/></svg>')

# A document, drawn on the file chips of attached files (feature C).
FILE_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#000" stroke-width="1.6" '
            'stroke-linecap="round" stroke-linejoin="round"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/>'
            '<path d="M14 3v5h5"/><path d="M9 13h6"/><path d="M9 17h4"/></svg>')


def data_uri(svg: str) -> str:
    """An SVG as a CSS url() value."""
    return f'url("data:image/svg+xml;charset=utf-8,{quote(svg)}")'
