"""
Offline tests of "Did you mean ...?" after a fallback (src/core/suggest.py; since 2026-12-06 driven by the reviewed close-term
table config/close_terms.json, see tests/test_close_terms.py) and of the chat page's element positions (author's
test, 2026-12-06): "what is a data leak" fell back with no help, and while the next answer was being made the student's new
question bubble briefly showed the previous answer's leftover caption and "retrieved material" box.

Real retrieval; no model is called (a fallback never calls one).
Run from the project root:  venv\\Scripts\\python tests\\test_suggest.py
"""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"

from config import settings  # noqa: E402
from src.core import intent, suggest  # noqa: E402


def real_question(message):
    return "REAL_QUESTION"


class DidYouMean(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.core.rag import RagPipeline
        cls.pipeline = RagPipeline()

    def ask(self, message):
        with mock.patch.object(intent, "classify", real_question):
            return self.pipeline.answer(message, model=settings.DEV_LLM_MODEL)

    def test_real_word_typos_get_a_suggestion_and_still_fall_back(self):
        for typed, expected in {"what is a data leak": "what is a data lake", "how to write a quarry": "how to write a query"}.items():
            result = self.ask(typed)
            self.assertTrue(result.used_fallback, typed)
            self.assertEqual(result.suggestion, expected)
            self.assertFalse(self.ask(expected).used_fallback, expected)       # the suggestion is really answered

    def test_off_topic_questions_get_no_suggestion(self):
        for message in ("what is the capital of france", "best nasi lemak in shah alam", "symptoms of the flu",
                        "how does karma work", "how to cook rice"):
            result = self.ask(message)
            self.assertTrue(result.used_fallback, message)
            self.assertIsNone(result.suggestion, message)

    def test_answered_questions_never_search_for_a_suggestion(self):
        with mock.patch.object(suggest, "did_you_mean", side_effect=AssertionError("called")):
            self.assertFalse(self.ask("what is a data lake").used_fallback)

    def test_switch_off(self):
        with mock.patch.object(settings, "SUGGEST_ENABLED", False):
            self.assertIsNone(self.ask("what is a data leak").suggestion)

    def test_options_come_only_from_the_reviewed_table(self):
        self.assertEqual([[r["term"] for r in o] for o in suggest.options("what is data leak", "what is data leak")], [["data lake"]])
        self.assertEqual(suggest.options("what is a data lakehouse", "what is a data lakehouse"), [])   # protected / course words
        self.assertEqual(suggest.options("what is a seeds file", "what is a seeds file"), [])           # no free one-letter guesses


class ChatPositions(unittest.TestCase):
    """The hidden page heading sits in the hero's slot, so messages keep their positions between runs."""

    def test_heading_shares_the_hero_slot(self):
        source = (ROOT / "src" / "app" / "app.py").read_text(encoding="utf-8")
        self.assertIn("with hero_slot.container():\n        ui.screen_reader_heading", source)
        self.assertNotIn("if st.session_state.messages:\n    ui.screen_reader_heading", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
