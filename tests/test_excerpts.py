"""
Tests for the excerpt display (src/app/excerpts.py; author, 2026-12-08; display only): Markdown excerpts in the Sources list and the
study plan's "Read this part" are drawn formatted, with small headings; Mermaid diagrams are drawn with their caption or replaced
by the "diagram in the original source" note; PDF text and code chunks are shown as before. No model call, no network.

Run: venv\\Scripts\\python tests\\test_excerpts.py
"""

import json
import os
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"

from streamlit.testing.v1 import AppTest  # noqa: E402

from config import settings  # noqa: E402
from src.app import excerpts, styles  # noqa: E402

CHUNKS = ROOT / "data" / "chunks" / "chunks.json"
FENCE_LINE = re.compile(r"^[ \t]*```", re.MULTILINE)


def md(cid="S05-0001", text="x", file="Concepts/Data Lake.md", kind="wiki"):
    return {"chunk_id": cid, "source_name": "Data Engineering Wiki", "section": "Data Lake", "page": None, "file": file,
            "source_type": kind, "score": 0.8, "text": text}


class WhichExcerptsAreMarkdown(unittest.TestCase):
    def test_only_markdown_files(self):
        self.assertTrue(excerpts.is_markdown(md()))
        self.assertTrue(excerpts.is_markdown(md("S06-0009", file="01-docker-terraform/02-virtual-environment.md",
                                                kind="course_notes")))
        self.assertTrue(excerpts.is_markdown(md("U1-0001", file="my_notes.MD", kind="upload")))
        self.assertFalse(excerpts.is_markdown(md("S04-0042", file="S04_cleaned.txt", kind="textbook")), "PDF text stays plain")
        self.assertFalse(excerpts.is_markdown(md("U1-0002", file="notes.pdf", kind="upload")))
        self.assertFalse(excerpts.is_markdown(md("S06-0500", file="05-batch/code/job.md", kind="code")), "code stays code")


class Formatting(unittest.TestCase):
    def test_headings_become_bold_lines(self):
        got = excerpts.excerpt_markdown("# Data Lake\n\nText.\n\n### Why ##\nMore.")
        self.assertEqual(got, "**Data Lake**\n\nText.\n\n**Why**\nMore.")

    def test_lists_bold_links_and_tables_are_kept(self):
        text = "- **One**: a [link](https://example.org)\n- two\n\n| a | b |\n|---|---|\n| 1 | 2 |"
        self.assertEqual(excerpts.excerpt_markdown(text), text)

    def test_images_html_and_dollars_are_made_safe(self):
        got = excerpts.excerpt_markdown("![logo](images/logo.png) Costs $5 and `echo $HOME`<br/>next\n<details>\n"
                                        "<summary>More</summary>\n\n| <br> AWS | GCP |")
        self.assertIn(settings.EXCERPT_IMAGE_NOTE, got)
        self.assertNotIn("images/logo.png", got)
        self.assertIn(r"Costs \$5", got)
        self.assertIn("`echo $HOME`", got, "inline code is left as written")
        self.assertIn("  \nnext", got, "<br> is a line break in prose")
        self.assertIn("**More**", got)
        self.assertNotIn("<details>", got)
        self.assertIn("|   AWS | GCP |", got, "<br> inside a table row becomes a space, so the row stays one line")

    def test_footnote_marks_without_their_note_are_dropped(self):
        got = excerpts.excerpt_markdown("Raw data.[^1] More[^2].\n\n[^2]: the note\n\n```python\nre.sub(r'[^0-9]', s)\n```")
        self.assertIn("Raw data. More[^2].", got)
        self.assertIn("re.sub(r'[^0-9]', s)", got, "code is never touched")

    def test_code_blocks_are_kept_and_a_cut_off_one_is_closed(self):
        self.assertEqual(excerpts.excerpt_markdown("Run:\n\n```bash\n# not a heading\necho $X\n```\n"),
                         "Run:\n\n```bash\n# not a heading\necho $X\n```")
        got = excerpts.excerpt_markdown("## Tree\n\n```text\n.\n├── main.tf")
        self.assertEqual(len(FENCE_LINE.findall(got)), 2)
        self.assertTrue(got.rstrip().endswith("```"))


class Diagrams(unittest.TestCase):
    DIAGRAM = "```mermaid\n%%{init: {}}%%\ngraph LR\n  A[CSV] --> B[Pipeline]\n```"

    def test_a_diagram_is_drawn_with_its_caption(self):
        got = excerpts.excerpt_markdown("Intro.\n\n" + self.DIAGRAM + "\n\nAfter.", number=3)
        self.assertIn("```mermaid\n%%{init: {}}%%\ngraph LR", got)
        self.assertIn(settings.DIAGRAM_CAPTION.format(n=3), got)
        self.assertIn("After.", got)
        upload = excerpts.excerpt_markdown(self.DIAGRAM, number=2, upload=True)
        self.assertIn(settings.DIAGRAM_CAPTION_UPLOAD.format(n=2), upload)
        unnumbered = excerpts.excerpt_markdown(self.DIAGRAM)
        self.assertIn(settings.DIAGRAM_CAPTION.replace(" [{n}]", ""), unnumbered)
        self.assertNotIn("{n}", unnumbered)

    def test_a_diagram_that_cannot_be_drawn_shows_the_note_and_no_code(self):
        cut = excerpts.excerpt_markdown("Intro.\n\n```mermaid\ngraph LR\n  A --> B")
        style_only = excerpts.excerpt_markdown("```mermaid\n  classDef yellow fill:#FFD700;\n```")
        for got in (cut, style_only):
            self.assertIn(settings.EXCERPT_DIAGRAM_NOTE, got)
            self.assertNotIn("mermaid", got)
            self.assertNotIn("-->", got)
            self.assertNotIn("classDef", got)

    def test_every_course_diagram(self):
        if not CHUNKS.exists():
            self.skipTest("data/chunks/chunks.json is Git ignored")
        chunks = [c for c in json.loads(CHUNKS.read_text(encoding="utf-8")) if excerpts.is_markdown(c)]
        drawn, noted = [], []
        for c in chunks:
            got = excerpts.excerpt_markdown(c["text"], 1)
            drawn += [c["chunk_id"]] * got.count("```mermaid")
            noted += [c["chunk_id"]] * got.count(settings.EXCERPT_DIAGRAM_NOTE)
            self.assertEqual(len(FENCE_LINE.findall(got)) % 2, 0, f"{c['chunk_id']}: every code block closed")
            outside = FENCE_LINE.split(got)[::2]                     # the text between code blocks
            self.assertFalse(any(re.search(r"^#{1,6} ", part, re.MULTILINE) for part in outside),
                             f"{c['chunk_id']}: no Markdown heading left (it would be bigger than the answer)")
        self.assertEqual(len(drawn), 33)
        self.assertEqual(sorted(noted), ["S06-0151", "S06-0163"], "their blocks hold only style lines (cut off)")


class Shown(unittest.TestCase):
    """Through Streamlit: which element each kind of excerpt becomes, in the Sources list."""

    SCRIPT = '''
import streamlit as st
from src.app.shared import show_cited_sources
sources = st.session_state["sources"]
show_cited_sources(sources, {"cited_ids": [s["chunk_id"] for s in sources], "outside_set": [], "malformed": []})
'''

    def test_sources_list(self):
        at = AppTest.from_string(self.SCRIPT, default_timeout=60)
        at.session_state["sources"] = [
            md("S05-0001", "## Data Lake\n\nA **lake**.\n\n" + Diagrams.DIAGRAM),
            {**md("S04-0042", "TECHNOLOGY IN EVERYDAY LIFE\n# not markdown", file="S04.txt", kind="textbook"), "page": 376},
            md("S06-0500", "SELECT *\nFROM trips;", file="05/q.sql", kind="code"),
        ]
        at.run()
        self.assertFalse(at.exception, at.exception)
        wiki, pdf, code = [e for e in at.expander if e.label.startswith("[")]
        self.assertEqual([m.value for m in wiki.markdown],
                         ["**Data Lake**\n\nA **lake**.\n\n```mermaid\n%%{init: {}}%%\ngraph LR\n  A[CSV] --> B[Pipeline]\n```"
                          "\n\n" + settings.DIAGRAM_CAPTION.format(n=1)])
        self.assertEqual([t.value for t in pdf.text], ["TECHNOLOGY IN EVERYDAY LIFE\n# not markdown"], "PDF text as before")
        self.assertEqual([c.value for c in code.code], ["SELECT *\nFROM trips;"], "code as before")
        self.assertEqual([c.value for c in wiki.caption], ["Chunk S05-0001"], "chunk ID kept")


class Styles(unittest.TestCase):
    def test_failed_diagram_note_and_light_mode(self):
        dark = styles.design_css(mode="dark")
        self.assertIn('[data-testid="stMermaidError"]::before', dark)
        self.assertIn(f"--ui-diagram-note: {json.dumps(settings.EXCERPT_DIAGRAM_NOTE)};", dark)
        self.assertNotIn('[data-testid="stMermaidChart"] img { filter', dark)
        light = styles.design_css(mode="light")
        self.assertIn('[data-testid="stMermaidChart"] img { filter: invert(1) hue-rotate(180deg); }', light)


if __name__ == "__main__":
    unittest.main(verbosity=2)
