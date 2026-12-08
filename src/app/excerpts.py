"""
How an excerpt's text is shown in the chat/quiz Sources list and the study plan's "Read this part" (display only; author,
2026-12-08). Nothing here changes a chunk, the retrieval, the prompt or the citation check.

- Code chunks (.sql, .py) stay a code block, and text from a PDF or a .txt file stays plain text, as before.
- Text from a Markdown file (the DE Wiki, the Zoomcamp notes, a student's .md upload) is drawn as formatted Markdown instead of
  raw symbols: lists, bold, links, tables and code blocks keep their layout, and a heading becomes a bold line so it is never
  bigger than the answer text.
- A Mermaid diagram in the excerpt is drawn, with "Diagram from the course material [n]" under it (as for answers,
  src/core/diagrams.py). One that cannot be drawn (cut off by the chunking, or not starting with a diagram type) is replaced by
  settings.EXCERPT_DIAGRAM_NOTE; theme.css shows the same note if the browser still fails to draw one.
- Images (their files are not in the knowledge base), raw HTML tags and "$" (Streamlit reads $...$ as maths) are made safe.
"""

import re

import streamlit as st

from config import settings

# A fenced block: the opening fence and its info word, the code, then the closing fence (or the end of the excerpt: cut off).
_FENCE = re.compile(r"^([ \t]*)(```+)[ \t]*([^\n`]*)\n(.*?)(?:(?P<close>^[ \t]*\2[ \t]*$)|\Z)", re.MULTILINE | re.DOTALL)
_HEADING = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+(.+?)[ \t#]*$", re.MULTILINE)
_IMAGE = re.compile(r"!\[[^\]\n]*\]\([^)\n]*\)")
_FOOTNOTE = re.compile(r"\[\^([^\]\s]+)\](?!:)")
_INLINE_CODE = re.compile(r"(`+)[^`\n]*?\1")
_TAG = re.compile(r"</?([a-zA-Z][a-zA-Z0-9]*)\b[^>\n]*>")


def is_markdown(source: dict) -> bool:
    """True for an excerpt that came from a Markdown file (course notes or a student's .md upload), not for code."""
    return source.get("source_type") != "code" and str(source.get("file") or "").lower().endswith(".md")


def diagram_can_draw(code: str) -> bool:
    """True when the Mermaid code starts (after %% comment and init lines) with a diagram type, so Mermaid can draw it."""
    for line in code.splitlines():
        line = line.strip()
        if not line or line.startswith("%%"):
            continue
        return line.split()[0].lower() in settings.EXCERPT_MERMAID_TYPES
    return False


def _safe(text: str, in_table: bool) -> str:
    """Text outside inline code: raw HTML (Streamlit would print it as text) and "$" (read as maths) made safe. <br> becomes a
    line break, or a space inside a table row (a line break would split the row); <summary> becomes bold; other tags go."""
    def tag(match: re.Match) -> str:
        name = match.group(1).lower()
        if name == "br":
            return " " if in_table else "  \n"
        return "**" if name == "summary" else ""
    return _TAG.sub(tag, text).replace("$", r"\$")


def _line(row: str) -> str:
    """One prose line made safe, leaving inline code as written (a backslash would show there)."""
    in_table = row.lstrip().startswith("|")
    pieces, last = [], 0
    for code in _INLINE_CODE.finditer(row):
        pieces += [_safe(row[last:code.start()], in_table), code.group(0)]
        last = code.end()
    pieces.append(_safe(row[last:], in_table))
    return "".join(pieces)


def _prose(text: str, whole: str) -> str:
    """Markdown outside code blocks, made safe: headings as bold lines, images replaced, raw HTML and "$" made safe, and a
    footnote mark ([^1]) dropped when its note is not in the excerpt (whole), where it would show as raw text."""
    text = _FOOTNOTE.sub(lambda m: m.group(0) if f"[^{m.group(1)}]:" in whole else "", text)
    text = _HEADING.sub(lambda m: f"**{m.group(1).strip()}**", text)
    text = _IMAGE.sub(settings.EXCERPT_IMAGE_NOTE, text)
    return "\n".join(_line(row) for row in text.split("\n"))


def _caption(number: int | None, upload: bool) -> str:
    """The line under a drawn diagram, naming the excerpt by its number when it has one."""
    caption = settings.DIAGRAM_CAPTION_UPLOAD if upload else settings.DIAGRAM_CAPTION
    return caption.format(n=number) if number is not None else caption.replace(" [{n}]", "")


def excerpt_markdown(text: str, number: int | None = None, upload: bool = False) -> str:
    """A Markdown excerpt as shown: prose made safe, code blocks kept (a cut-off one closed), a Mermaid block drawn with its
    caption or replaced by the "diagram in the original source" note."""
    out, last = [], 0
    for block in _FENCE.finditer(text):
        out.append(_prose(text[last:block.start()], text))
        indent, fence, info, code = block.group(1, 2, 3, 4)
        closed = block.group("close") is not None
        if info.strip().lower().startswith("mermaid"):
            if closed and diagram_can_draw(code):
                out.append(f"```mermaid\n{code.rstrip()}\n```\n\n{_caption(number, upload)}\n")
            else:
                out.append(f"*{settings.EXCERPT_DIAGRAM_NOTE}*\n")
        else:
            out.append(f"{indent}{fence}{info}\n{code.rstrip()}\n{indent}{fence}\n")
        last = block.end()
    out.append(_prose(text[last:], text))
    return "".join(out).rstrip()


def show_excerpt(box, source: dict, number: int | None = None) -> None:
    """Draw one excerpt's text into box (a container or the page): code as code, Markdown formatted, other text plain."""
    if source.get("source_type") == "code":
        box.code(source["text"], language=None, wrap_lines=True)
    elif is_markdown(source):
        box.markdown(excerpt_markdown(source["text"], number, upload=str(source.get("chunk_id", "")).startswith("U")))
    else:                                     # PDF and .txt text: plain, as extracted
        box.text(source["text"])
