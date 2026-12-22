"""
Offline tests of typos in course phrases (author, 2026-12-22: "quiz me on star chem" got the fallback): src/core/phrases.py and its use in
the spelling corrector and in "Did you mean ...?". No model is called. The full measurement is evaluation/context_typo_eval.py.

Run from the project root:  venv\\Scripts\\python tests\\test_phrases.py
"""

import hashlib
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"

from src.core import phrases  # noqa: E402
from src.core.rag import RagPipeline  # noqa: E402
from src.core.spelling import SpellCorrector  # noqa: E402

CASES = ROOT / "evaluation" / "context_typo_cases.json"


class Context(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.speller = SpellCorrector()

    def test_the_cases_are_the_ones_hashed_before_the_code(self):
        self.assertEqual(hashlib.sha256(CASES.read_bytes()).hexdigest(), CASES.with_suffix(".sha256").read_text().split()[0])

    def test_a_typo_is_read_beside_its_neighbour(self):
        for typed, want in {"star chem": "star schema", "data lak": "data lake", "dat lake": "data lake", "batch prcssing": "batch processing",
                            "what is star shem": "what is star schema"}.items():
            self.assertEqual(self.speller.correct(typed), want)

    def test_other_text_is_not_pulled_towards_the_course(self):
        for text in ("star wars movies", "best phone data plan", "what is a data lake", "table tennis rules"):
            self.assertEqual(self.speller.correct(text), text)
        self.assertNotIn("schema", self.speller.correct("organic chem notes"))
        self.assertEqual(self.speller.correct("wiht kafka"), "with kafka")

    def test_left_out_vowels_and_distance(self):
        self.assertEqual(phrases.cost("prcssing", "processing"), 1.5)
        self.assertIsNone(phrases.cost("cat", "schema"))

    def test_a_comma_ends_the_context(self):
        _, before, _ = phrases.neighbours("star, chem")[1]
        self.assertIsNone(before)


class Chat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe = RagPipeline()

    def test_the_authors_message_makes_a_quiz(self):
        result = self.pipe.answer("quiz me on star chem", model="deepseek-flash")
        self.assertEqual((result.intent, result.quiz_topic), ("quiz", "star schema"))
        self.assertIsNotNone(result.quiz_call)

    def test_a_real_word_slip_is_only_suggested(self):
        result = self.pipe.answer("what is a fat table?", model="deepseek-flash")
        self.assertEqual((result.used_fallback, result.suggestion), (True, "what is a fact table?"))
        for text in ("how do I prevent a data leak?", "what are good table manners?"):
            self.assertIsNone(self.pipe.answer(text, model="deepseek-flash").suggestion, text)


if __name__ == "__main__":
    unittest.main(verbosity=1)
