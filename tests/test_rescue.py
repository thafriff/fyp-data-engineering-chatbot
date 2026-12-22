"""
Offline tests of the second try before the fallback (author, 2026-12-22: "quiz me on str chem"): src/core/rescue.py and
RagPipeline._rescue. No model is called. The full measurement is evaluation/hard_typo_eval.py.

Run from the project root:  venv\\Scripts\\python tests\\test_rescue.py
"""

import hashlib
import json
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
from src.core import intent, rescue  # noqa: E402
from src.core.rag import RagPipeline  # noqa: E402

CASES = ROOT / "evaluation" / "hard_typo_cases.json"


class Rescue(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe = RagPipeline()

    def ask(self, message):
        with mock.patch.object(intent, "classify", return_value="REAL_QUESTION"):
            return self.pipe.answer(message, model="deepseek-flash")

    def test_the_cases_are_the_ones_hashed_before_the_code(self):
        self.assertEqual(hashlib.sha256(CASES.read_bytes()).hexdigest(), CASES.with_suffix(".sha256").read_text().split()[0])

    def test_quiz_plan_and_question_with_both_words_wrong(self):
        for message in ("quiz me on str chem", "quiz me on str chema", "quiz me on starschema"):
            result = self.ask(message)
            self.assertEqual((result.quiz_topic, result.assumed), ("star schema", settings.TOPIC_ASSUMED_NOTE.format(topic="star schema")), message)
            self.assertIsNotNone(result.quiz_call)
        self.assertEqual(self.ask("plan 2 hours for str chem").search_query, "star schema")
        result = self.ask("what is str chem")
        self.assertEqual((result.used_fallback, result.search_query), (False, "what is star schema"))

    def test_the_model_is_told_what_was_assumed(self):
        with mock.patch("src.core.llm.cloud_generate") as generate:
            generate.return_value.text = "An answer."
            self.ask("what is str chem").cloud_call()
        self.assertEqual(generate.call_args.kwargs["corrections"], [("str chem", "star schema")])

    def test_other_subjects_stay_refused(self):
        for message in ("str wars", "chem exam tips", "what is chem", "best nasi lemk", "table tenis rules"):
            self.assertTrue(self.ask(message).used_fallback, message)

    def test_correct_and_malay_text_is_left_alone(self):
        self.assertFalse(rescue.still_unknown("how does Kafka work with dbt"))
        self.assertFalse(rescue.still_unknown("apa itu star schema"))
        questions = json.loads((ROOT / "evaluation" / "test_questions.json").read_text(encoding="utf-8"))["questions"]
        self.assertEqual([q["question"] for q in questions if rescue.still_unknown(self.pipe.search_text(q["question"]))
                          and self.ask(q["question"]).search_query != self.pipe.search_text(q["question"])], [])


if __name__ == "__main__":
    unittest.main(verbosity=1)
