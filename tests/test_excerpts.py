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


class PdfReflow(unittest.TestCase):
    """PDF text (author, 2026-12-15; display only): the PDF's line ends inside a sentence are joined for display."""

    WIDE = "x" * 100                      # one full-width line, so the wrap length is that of a textbook page

    def test_which_excerpts_are_reflowed(self):
        self.assertTrue(excerpts.is_pdf_text(md("S04-0079", file="S04.txt", kind="textbook")))
        self.assertTrue(excerpts.is_pdf_text(md("S03-0048", file="S03.txt", kind="lecture_slides")))
        self.assertTrue(excerpts.is_pdf_text(md("U1-0003", file="notes.PDF", kind="upload")))
        self.assertFalse(excerpts.is_pdf_text(md("U1-0004", file="notes.txt", kind="upload")), "a .txt upload stays plain")
        self.assertFalse(excerpts.is_pdf_text(md())), "Markdown is formatted, not reflowed"
        self.assertFalse(excerpts.is_pdf_text(md("S06-0500", file="05/q.sql", kind="code")))

    def test_a_sentence_broken_by_the_pdf_is_joined(self):
        text = ("A shop keeps its orders in one table and its customers in another. A report reads both tables, matching\n"
                "rows, counting orders, adding totals, sorting names, and printing pages.")
        self.assertEqual(excerpts.pdf_markdown(text),
                         "A shop keeps its orders in one table and its customers in another. A report reads both tables, "
                         "matching rows, counting orders, adding totals, sorting names, and printing pages.")

    def test_paragraph_breaks_and_headings_are_kept(self):
        got = excerpts.pdf_markdown(f"{self.WIDE}\nends here.\n\nRelational Model\nThe relational model of data is based on")
        self.assertEqual(got, f"{self.WIDE} ends here.\n\nRelational Model  \nThe relational model of data is based on")

    def test_a_word_split_by_a_hyphen_is_joined(self):
        got = excerpts.pdf_markdown(f"{self.WIDE} it is impor-\ntant to keep object-\noriented and machine-\nreadable.")
        self.assertIn("it is important to keep", got, "a soft hyphen goes: 'important' is a word in the course text")
        self.assertIn("object-oriented", got, "a real hyphen stays")
        self.assertIn("machine-readable.", got)

    def test_bullets_stay_list_items_and_a_wrapped_bullet_is_joined(self):
        text = (f"To combine the two tables, choose one of these ways:\n"
                f"• A left join returns each row of the first table even if the second one lacks a match; look at the note\n"
                f"below the sample query.\n•A cross join pairs every row with every row.\n"
                f"1. First step\n2) Second step")
        self.assertEqual(excerpts.pdf_markdown(text),
                         "To combine the two tables, choose one of these ways:\n\n"
                         "- A left join returns each row of the first table even if the second one lacks a match; look at the note "
                         "below the sample query.\n- A cross join pairs every row with every row.\n"
                         "1. First step\n2. Second step")

    def test_create_table_is_kept_as_code(self):
        text = ("To start the sample shop, run CREATE TABLE, which lets you\nmake the first table of the shop like this:\n"
                "CREATE TABLE Shop (\nID int,\nOwner varchar(80),\nFloor int\n);\n"
                "which gives you an empty Shop table to fill.")
        self.assertEqual(excerpts.pdf_markdown(text),
                         "To start the sample shop, run CREATE TABLE, which lets you make the first table of the shop like this:"
                         "\n\n```sql\nCREATE TABLE Shop (\nID int,\nOwner varchar(80),\nFloor int\n);\n```\n\n"
                         "which gives you an empty Shop table to fill.")

    def test_sql_without_a_semicolon_and_prose_that_starts_with_a_keyword(self):
        got = excerpts.pdf_markdown("SELECT statement with WHERE criteria\nSELECT StorID, qty\nFROM Sales\n"
                                    "WHERE qty >= 20 and qty <= 50\nExample #3 illustrates NOT BETWEEN.\n"
                                    "DROP TABLE is used to drop an existing table.")
        self.assertTrue(got.startswith("SELECT statement with WHERE criteria\n\n```sql\n"), "a heading, not code")
        self.assertIn("```sql\nSELECT StorID, qty\nFROM Sales\nWHERE qty >= 20 and qty <= 50\n```", got)
        self.assertIn("DROP TABLE is used to drop an existing table.", got, "prose, not code")
        self.assertIn(r"Example \#3", got, "Markdown symbols in prose stay literal")

    def test_slide_lists_and_glossaries_keep_their_lines(self):
        self.assertEqual(excerpts.pdf_markdown("The following are available:\nmap(func)\nfilter(func)"),
                         "The following are available:  \nmap(func)  \nfilter(func)")
        self.assertEqual(excerpts.pdf_markdown(f"{self.WIDE}\ncolumn: see attribute\ndegree: number of attributes"),
                         f"{self.WIDE}  \ncolumn: see attribute  \ndegree: number of attributes")

    def test_the_chunk_text_is_not_changed(self):
        text = "Because every order in the sample shop has to name one customer and one product, the table will need\neach field."
        before = str(text)
        excerpts.pdf_markdown(text)
        self.assertEqual(text, before)

    def test_every_course_pdf_excerpt(self):
        if not CHUNKS.exists():
            self.skipTest("data/chunks/chunks.json is Git ignored")
        pdf = [c for c in json.loads(CHUNKS.read_text(encoding="utf-8")) if excerpts.is_pdf_text(c)]
        self.assertEqual({c["chunk_id"].split("-")[0] for c in pdf}, set(settings.EXCERPT_REFLOW_SOURCES))
        for c in pdf:
            got = excerpts.pdf_markdown(c["text"])
            self.assertEqual(len(FENCE_LINE.findall(got)) % 2, 0, f"{c['chunk_id']}: every code block closed")
            letters = lambda s: re.sub(r"[^A-Za-z0-9]", "", s)          # noqa: E731
            self.assertEqual(letters(got.replace("```sql", "").replace("```text", "")), letters(c["text"]),
                             f"{c['chunk_id']}: no text lost or added (only line ends, hyphens and escapes change)")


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
        at.session_state["ui_dev"] = True                  # Developer mode: the chunk ID line is shown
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
        self.assertEqual([m.value for m in pdf.markdown], ["TECHNOLOGY IN EVERYDAY LIFE  \n\\# not markdown"],
                         "PDF text reflowed (2026-12-15); a # in it stays literal")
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

    def test_light_mode_code_blocks_stay_dark(self):
        """2026-12-15: the light inline-code colours must not reach a code block (Streamlit puts a div between pre and code),
        and an HTML tag written in a CSS comment makes st.html drop the whole style block."""
        light = styles.design_css(mode="light")
        self.assertIn('[data-testid="stMarkdownContainer"] code:not(pre code) {', light)
        self.assertNotIn(":not(pre) > code", light)
        comments = re.findall(r"/\*.*?\*/", light, re.DOTALL)
        self.assertFalse([c for c in comments if re.search(r"</?[a-zA-Z]", c)], "no HTML tag inside a CSS comment")


if __name__ == "__main__":
    unittest.main(verbosity=2)
