"""
SVG artwork for the chat interface (redesign, 2026-11-28): the Course Assistant emblem and two small glyphs. Display only.

The emblem is the DECA logo (author, 2026-12-06): three stacked diamond plates with a four-point star, drawn here in SVG, in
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
        # the DECA mark (author's logo, 2026-12-06): three stacked diamond plates, bronze to pale gold, and a four-point star
        '<path d="M14.5 39.2 32 29 49.5 39.2 32 49.4Z" fill="#a9874f"/><path d="M14.5 39.2 32 29V49.4Z" fill="#d9b86e"/>'
        '<path d="M14.5 31.9 32 22.2 49.5 31.9 32 41.6Z" fill="#d6bb7d"/><path d="M17 31.9 32 23.6 47 31.9 32 40.2Z" fill="#f4e6bf"/>'
        '<path d="M14.5 24.7 32 14.7 49.5 24.7 32 34.3Z" fill="#b8975e"/><path d="M14.5 24.7 32 14.7V34.3Z" fill="#e3c77f"/>'
        '<path d="M40.4 15c.5 3 1.3 4.3 4.8 5.1-3.5.8-4.3 2.1-4.8 5.4-.5-3.3-1.3-4.6-4.9-5.4 3.6-.8 4.4-2.1 4.9-5.1Z" fill="#f6ecc9"/>'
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
