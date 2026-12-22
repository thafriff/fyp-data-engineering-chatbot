"""
Offline tests of typo handling in request words (author, 2026-12-22: "quz me on star chema" was answered as a question):
src/core/command_typos.py and the places that use it. No model is called. The full measurement is evaluation/typo_eval.py.

Run from the project root:  venv\\Scripts\\python tests\\test_command_typos.py
"""

import hashlib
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
from src.core import intent, quiz, study_plan  # noqa: E402
from src.core.command_typos import distance, repair  # noqa: E402
from src.core.rag import RagPipeline  # noqa: E402
from src.core.search_text import remove_leading, spelling_corrections  # noqa: E402

CASES = ROOT / "evaluation" / "typo_cases.json"


class Words(unittest.TestCase):
    def test_the_cases_are_the_ones_hashed_before_the_code(self):
        self.assertEqual(hashlib.sha256(CASES.read_bytes()).hexdigest(), CASES.with_suffix(".sha256").read_text().split()[0])

    def test_distance_counts_a_swap_as_one_slip(self):
        self.assertEqual([distance("qiuz", "quiz"), distance("quz", "quiz"), distance("quiz", "quiz"), distance("kafka", "quiz")], [1, 1, 0, 3])

    def test_request_words_are_repaired(self):
        for typed, want in {"quz me on star chema": "quiz me on star chema", "quizme on sql": "quiz me on sql", "quiz em on spark": "quiz me on spark",
                            "male me a quiz on kafka": "make me a quiz on kafka", "plan 3 huors for sql": "plan 3 hours for sql",
                            "pla 3 hours for sql": "plan 3 hours for sql", "make me a study pla for etl": "make me a study plan for etl"}.items():
            self.assertEqual(repair(typed), want)

    def test_correct_messages_and_course_words_are_left_alone(self):
        for text in ("quiz me on star schema", "what is a queue", "what does a Kafka topic hold?", "plan 2 jam untuk SQL", "compare dbt and Kestra",
                     "how do I load dat into BigQuery?", "explain query execution plans in SQL", "what is a DAG"):
            self.assertEqual(repair(text), text)


class Routing(unittest.TestCase):
    def test_quiz_plan_and_small_talk_with_typos(self):
        self.assertEqual(intent.route("quz me on kafka").quiz_topic, "kafka")
        request = intent.route("i hav 3 huors to studdy data warehousing").plan_request
        self.assertEqual((request.topic, request.minutes), ("data warehousing", 180))
        self.assertEqual([intent.small_talk_kind(m) for m in ("thnks", "gud morning", "hw r u")], ["thanks", "greeting", "how_are_you"])
        self.assertIsNone(intent.small_talk_kind("kafka"))

    def test_look_alikes_are_not_requests(self):
        for text in ("what is a test in dbt", "how do i quit vim", "what is a query plan", "the team will play 3 games"):
            fixed = repair(remove_leading(text))
            self.assertIsNone(quiz.detect(fixed), text)
            self.assertIsNone(study_plan.detect(fixed), text)

    def test_a_quiz_on_a_schema_is_a_quiz_but_an_assessed_task_is_not(self):
        self.assertEqual(intent.route("make me a quiz on star schema").kind, "quiz")
        self.assertEqual(intent.route("write the full SQL query for my assignment and then quiz me on it").path, "task_request")


class Search(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe = RagPipeline()

    def test_the_authors_message_makes_a_quiz(self):
        with mock.patch.object(intent, "classify", side_effect=AssertionError("no model call")):
            result = self.pipe.answer("quz me on star chema wiht 5 questons", model="deepseek-flash")
        self.assertEqual((result.intent, result.quiz_topic), ("quiz", "star schema"))
        self.assertIsNotNone(result.quiz_call)
        self.assertEqual(result.assumed, settings.TOPIC_ASSUMED_NOTE.format(topic="star schema"))

    def test_course_term_wins_and_a_message_in_capitals_is_corrected(self):
        self.assertEqual(self.pipe.speller.correct("nosl databases"), "nosql databases")
        self.assertEqual(self.pipe.search_text("WHAT IS A SNOWFALKE SHCEMA"), "what is a snowflake schema")
        self.assertEqual(self.pipe.search_text("what is CSS"), "what is CSS")
        self.assertEqual(self.pipe.search_text("hat is Kestra?"), "what is Kestra?")
        self.assertEqual(spelling_corrections("WHAT IS A SHCEMA", "what is a schema", ["a schema is"]), [("SHCEMA", "schema")])


if __name__ == "__main__":
    unittest.main(verbosity=1)
