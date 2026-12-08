"""
Offline tests for Mermaid diagrams in answers (src/core/diagrams.py; display only, author 2026-12-06, option A): a diagram
matched to a retrieved chunk is drawn with "Diagram from the course material [n]" under it, an unmatched one is shown as plain
code, and an answer without a diagram is unchanged. NOTHING HERE CALLS A MODEL: the local stream is faked, cloud calls refused.

Run from the project root:  venv\\Scripts\\python tests\\test_diagrams.py
"""

import os
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"

from streamlit.testing.v1 import AppTest  # noqa: E402

from config import settings  # noqa: E402
from src.core import diagrams, intent, llm  # noqa: E402

APP = str(ROOT / "src" / "app" / "app.py")

LAKE = "```mermaid\ngraph LR\n  A[Structured data] --> L[(Data lake)]\n  B[Unstructured data] --> L\n  L --> C[Analysts]\n```"
SOURCES = [
    {"chunk_id": "S01-0001", "text": "A data warehouse stores cleaned data."},
    {"chunk_id": "S05-0005", "text": "A data lake keeps raw data.\n\n" + LAKE + "\n\nIt is cheap storage."},
    {"chunk_id": "U1-0002", "text": "My notes\n```mermaid\nflowchart TD\n  X[Kafka] --> Y[Spark]\n  Y --> Z[Lake]\n```"},
]
CAPTION = settings.DIAGRAM_CAPTION


def drawn(text: str) -> int:
    return len(re.findall(r"```[ \t]*mermaid", text, re.IGNORECASE))


class Label(unittest.TestCase):
    def test_matched_diagram_keeps_drawing_with_its_citation_number(self):
        answer = f"A data lake holds raw data [1]. It feeds analysts [2].\n\n{LAKE}\n\nThat is all."
        shown, extra = diagrams.label(answer, SOURCES, ["S01-0001", "S05-0005"])
        self.assertEqual(drawn(shown), 1)
        self.assertIn(LAKE + "\n\n" + CAPTION.format(n=2), shown)
        self.assertEqual(extra, [])

    def test_small_copying_changes_still_match(self):
        copied = "```Mermaid\ngraph LR\nA[Structured data]   -->  L[(Data lake)]\nB[Unstructured data] --> L\nL --> C[Analysts]\n```"
        shown, _ = diagrams.label(copied, SOURCES, ["S05-0005"])
        self.assertIn(CAPTION.format(n=1), shown)
        self.assertEqual(drawn(shown), 1)

    def test_matched_but_uncited_excerpt_is_numbered_after_the_cited_ones(self):
        shown, extra = diagrams.label(f"Raw data [1].\n\n{LAKE}", SOURCES, ["S01-0001"])
        self.assertEqual(extra, ["S05-0005"])
        self.assertIn(CAPTION.format(n=2), shown)

    def test_upload_diagram_names_the_file(self):
        block = "```mermaid\nflowchart TD\n  X[Kafka] --> Y[Spark]\n  Y --> Z[Lake]\n```"
        shown, extra = diagrams.label(block, SOURCES, [])
        self.assertIn(settings.DIAGRAM_CAPTION_UPLOAD.format(n=1), shown)
        self.assertEqual(extra, ["U1-0002"])

    def test_unmatched_diagram_is_plain_code_without_a_caption(self):
        made_up = "```mermaid\ngraph TD\n  P[Compute engine] --> Q[Blob storage]\n  Q --> R[Data scientist]\n```"
        shown, extra = diagrams.label(f"Lakes are cheap [1].\n\n{made_up}", SOURCES, ["S05-0005"])
        self.assertEqual(drawn(shown), 0)
        self.assertIn("```text\ngraph TD", shown)
        self.assertNotIn("Diagram from", shown)
        self.assertEqual(extra, [])

    def test_a_shared_header_alone_is_not_a_match(self):
        shown, _ = diagrams.label("```mermaid\ngraph LR\n  Q[Other] --> W[Thing]\n```", SOURCES, [])
        self.assertEqual(drawn(shown), 0)

    def test_a_diagram_cut_off_before_its_closing_fence_is_not_drawn(self):
        shown, _ = diagrams.label("Lakes [1].\n\n" + LAKE[:-3], SOURCES, ["S05-0005"])
        self.assertEqual(drawn(shown), 0)
        self.assertNotIn("Diagram from", shown)

    def test_mixed_answer_handles_each_diagram_on_its_own(self):
        made_up = "```mermaid\ngraph TD\n  P[One] --> Q[Two]\n```"
        shown, _ = diagrams.label(f"{made_up}\n\n{LAKE}", SOURCES, ["S05-0005"])
        self.assertEqual(drawn(shown), 1)
        self.assertEqual(shown.count("Diagram from"), 1)

    def test_no_diagram_no_change(self):
        for answer in ("OLAP is for analysis [1].", "```sql\nSELECT * FROM t;\n```", "Use `mermaid` in docs [1]."):
            self.assertEqual(diagrams.label(answer, SOURCES, ["S01-0001"]), (answer, []))


class Streaming(unittest.TestCase):
    def test_nothing_is_drawn_while_streaming_and_the_answer_is_kept_as_written(self):
        answer = f"Lakes [S05-0005].\n\n{LAKE}\n\nEnd `x` here."
        for size in (1, 2, 3, 5, 7, 11):
            pieces = [answer[i:i + size] for i in range(0, len(answer), size)]
            raw: list[str] = []
            shown = "".join(diagrams.hold_while_streaming(iter(pieces), raw))
            self.assertEqual("".join(raw), answer, size)
            self.assertEqual(drawn(shown), 0, size)
            self.assertEqual(shown, answer.replace("```mermaid", "```text"), size)


class ChatPage(unittest.TestCase):
    """The real chat page and retrieval ("what is a data lake" retrieves a chunk with a Mermaid diagram); the local model's
    stream is faked to copy that diagram, or to invent one."""

    def run_chat(self, invent: bool):
        def fake_stream(question, chunks, model=None, **kwargs):
            source = next(c for c in chunks if "```mermaid" in c.text)
            block = re.search(r"```mermaid\n.*?```", source.text, re.DOTALL).group(0)
            if invent:
                block = "```mermaid\ngraph TD\n  P[Compute engine] --> Q[Blob storage]\n  Q --> R[Data scientist]\n```"
            text = f"A data lake stores raw data [{chunks[0].chunk_id}].\n\n{block}\n"
            for i in range(0, len(text), 4):
                yield text[i:i + 4]
        patches = (mock.patch.object(llm, "stream_generate", fake_stream),
                   mock.patch.object(llm, "check_backend", lambda model: (True, "fake backend")),
                   mock.patch.object(llm, "_send_openai", side_effect=AssertionError("no cloud call in this test")),
                   mock.patch.object(llm, "_send_google", side_effect=AssertionError("no cloud call in this test")),
                   mock.patch.object(intent, "classify", lambda message: "REAL_QUESTION"))
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        at = AppTest.from_file(APP, default_timeout=180).run()
        at.selectbox[0].set_value(settings.DEV_LLM_MODEL).run()
        at.chat_input[0].set_value("what is a data lake").run()
        self.assertFalse(at.exception, at.exception)
        return at

    def test_copied_diagram_is_drawn_with_its_caption_and_listed_in_sources(self):
        at = self.run_chat(invent=False)
        message = at.session_state.messages[-1]
        self.assertEqual(drawn(message["content"]), 1)
        number = re.search(r"Diagram from the course material \[(\d+)\]", message["content"])
        self.assertIsNotNone(number, message["content"])
        listed = message["citations"]["cited_ids"] + message["citations"]["diagram_ids"]
        self.assertTrue(listed[int(number.group(1)) - 1].startswith("S"))
        self.assertIn("```mermaid", message["raw_answer"])                   # the model's own text is kept as written
        captioned = [m.value for m in at.chat_message[-1].markdown if "Diagram from the course material" in m.value]
        # one in the answer, and one in the Sources list, where the excerpt itself now draws its diagram (src/app/excerpts.py)
        in_sources = sum("Diagram from the course material" in m.value for e in at.chat_message[-1].expander for m in e.markdown)
        self.assertEqual((len(captioned), in_sources), (2, 1))

    def test_invented_diagram_is_shown_as_code(self):
        at = self.run_chat(invent=True)
        message = at.session_state.messages[-1]
        self.assertEqual(drawn(message["content"]), 0)
        self.assertIn("```text\ngraph TD", message["content"])
        self.assertNotIn("Diagram from", message["content"])
        self.assertEqual(message["citations"]["diagram_ids"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
