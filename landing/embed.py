"""
Pack the built landing page (landing/dist, made by `vite build`) into ONE self-contained HTML file for the chatbot:
the CSS, the JavaScript, the fonts and the logo image are written inline, so the Streamlit app can show the page in a frame
with no extra server. Output: src/app/landing.html (read by src/app/landing.py).

Run from the project root:  venv\\Scripts\\python landing\\embed.py   (npm run build in landing/ runs it too)
"""

import base64
import re
import sys
from pathlib import Path

LANDING = Path(__file__).resolve().parent
DIST = LANDING / "dist"
OUT = LANDING.parent / "src" / "app" / "landing.html"
TYPES = {".woff2": "font/woff2", ".webp": "image/webp", ".png": "image/png"}


def data_uri(path: Path) -> str:
    """A file as a base64 data: URI."""
    return f"data:{TYPES[path.suffix]};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def inline_assets(text: str) -> str:
    """Replace /fonts/... and /logo-... references with data URIs."""
    def repl(m):
        path = DIST / m.group(1).lstrip("/")
        return data_uri(path) if path.exists() else m.group(0)
    return re.sub(r"(/(?:fonts/[\w.-]+\.woff2|logo-[\w-]+\.(?:webp|png)))", repl, text)


def main() -> None:
    html = (DIST / "index.html").read_text(encoding="utf-8")
    html = re.sub(r'<link rel="icon"[^>]*>\s*', "", html)                       # the app has its own tab icon
    html = re.sub(r'<link rel="preload"[^>]*>\s*', "", html)

    def css(m):
        return "<style>" + inline_assets((DIST / m.group(1).lstrip("/")).read_text(encoding="utf-8")) + "</style>"
    html = re.sub(r'<link rel="stylesheet"[^>]*href="([^"]+)"[^>]*>', css, html)

    def js(m):
        code = inline_assets((DIST / m.group(1).lstrip("/")).read_text(encoding="utf-8"))
        if "</script" in code.lower():
            sys.exit("the script contains '</script': cannot inline it safely")
        return f'<script type="module">{code}</script>'
    html = re.sub(r'<script type="module"[^>]*src="([^"]+)"[^>]*></script>', js, html)

    html = inline_assets(html)
    # tells main.js it runs inside the chatbot, so its links press the app's own page buttons
    html = html.replace("<head>", "<head>\n<script>window.DECA_EMBED = true;</script>", 1)
    OUT.write_text(html, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
