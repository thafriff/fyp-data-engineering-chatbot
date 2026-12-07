"""
Offline tests: quiz and study plan TOPICS get the same typo + close-term handling as a chat question (author, 2026-12-06: "quiz me
on kfka"), and a short quiz says so clearly with its check log. The behaviour cases are in evaluation/topic_typo_cases.json (hashed
before the code; run evaluation/topic_typo_eval.py).

Real retrieval; the quiz and plan writers are faked, so no model is called. Run from the project root:
    venv\\Scripts\\python tests\\test_topic_typos.py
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

from streamlit.testing.v1 import AppTest  # noqa: E402

from config import settings  # noqa: E402
from src.core import intent, llm, quiz  # noqa: E402
from src.core.study_plan import PlanRequest  # noqa: E402

QUIZ_PAGE = str(ROOT / "src" / "app" / "pages" / "2_Quiz.py")


def real_question(message):
    return "REAL_QUESTION"


class TopicFix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.core.rag import RagPipeline
        cls.pipeline = RagPipeline()

    def test_typos_are_fixed_and_noted(self):
        for typed, topic in {"kfka": "kafka", "sprak": "spark", "star scheme": "star schema", "pipe line": "pipeline"}.items():
            self.assertEqual(self.pipeline.topic_fix(typed), (topic, settings.TOPIC_ASSUMED_NOTE.format(topic=topic)), typed)

    def test_correct_british_and_protected_topics_stay_as_typed(self):
        for typed in ("kafka", "normalisation", "elt", "oltp", "data lakehouse", "star schema"):
            self.assertEqual(self.pipeline.topic_fix(typed), (typed, None), typed)

    def test_every_entry_point_uses_it(self):
        with mock.patch.object(intent, "classify", real_question):
            chat_quiz = self.pipeline.answer("quiz me on kfka")
            page_quiz = self.pipeline.quiz_for_topic("kfka")
            chat_plan = self.pipeline.answer("i have 2 hours to study kfka")
            page_plan = self.pipeline.plan_for(PlanRequest(topic="kfka", minutes=120, mode="hours"))
        for result in (chat_quiz, page_quiz):
            self.assertEqual((result.quiz_topic, result.assumed), ("kafka", settings.TOPIC_ASSUMED_NOTE.format(topic="kafka")))
        for result in (chat_plan, page_plan):
            self.assertEqual((result.search_query, result.assumed), ("kafka", settings.TOPIC_ASSUMED_NOTE.format(topic="kafka")))

    def test_did_you_mean_for_quiz_and_plan(self):
        with mock.patch.object(intent, "classify", real_question):
            self.assertEqual(self.pipeline.answer("quiz me on data leak").suggestion, "quiz me on data lake")
            self.assertEqual(self.pipeline.quiz_for_topic("data leak").suggestion, "data lake")
            self.assertEqual(self.pipeline.answer("i have 2 hours to study data leak").suggestion, "i have 2 hours to study data lake")
            self.assertIsNone(self.pipeline.quiz_for_topic("preventing a data leak").suggestion)


def short_quiz(topic, chunks, model, search, on_status=None, size=3):
    """A 2-question quiz with its check log, as make_quiz returns it when one question failed every attempt."""
    ids = [c.chunk_id for c in chunks]
    mcq = {"type": "mcq", "question": "What is a Kafka topic?", "options": {"A": "a", "B": "b", "C": "c", "D": "d"}, "correct": "A",
           "explanation": f"Topics [{ids[0]}].", "chunk_ids": ids[:1]}
    rounds = [{"attempt": 1, "requested": {"mcq": 2, "short": 1}, "parsed": True, "items": [
        {"type": "mcq", "passed": True, "used": True, "reason": None, "question": "What is a Kafka topic?"},
        {"type": "short", "passed": False, "used": False, "reason": "question does not retrieve its cited chunk",
         "question": "What do tumbling windows do to stream time?"}]}]
    return {"topic": topic, "model": model, "chunk_ids": ids, "rounds": rounds, "seconds": 0.1, "usage": None,
            "items": [mcq, {**mcq, "question": "What is a Kafka partition?"}]}


class QuizPage(unittest.TestCase):
    def setUp(self):
        for p in (mock.patch.object(quiz, "make_quiz", short_quiz), mock.patch.object(llm, "_api_key", lambda provider: "fake"),
                  mock.patch.object(llm, "_send_openai", side_effect=AssertionError("no model call")),
                  mock.patch.object(intent, "classify", real_question)):
            p.start()
            self.addCleanup(p.stop)

    def test_typo_note_short_quiz_note_and_check_log(self):
        at = AppTest.from_file(QUIZ_PAGE, default_timeout=180).run()
        at.text_input[0].input("kfka")
        next(b for b in at.button if b.label == "Make a quiz").click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(any(settings.TOPIC_ASSUMED_NOTE.format(topic="kafka") == m.value for m in at.markdown))
        self.assertTrue(any(settings.QUIZ_FEWER_NOTE.format(n=2) == i.value for i in at.info))
        self.assertTrue(any(e.label == settings.QUIZ_CHECKS_LABEL for e in at.expander))
        self.assertTrue(any("tumbling windows" in m.value and "does not retrieve" in m.value for m in at.markdown))

    def test_did_you_mean_button_makes_the_quiz(self):
        at = AppTest.from_file(QUIZ_PAGE, default_timeout=180).run()
        at.text_input[0].input("data leak")
        next(b for b in at.button if b.label == "Make a quiz").click().run()
        self.assertTrue(any(settings.FALLBACK_MESSAGE in i.value for i in at.info))
        next(b for b in at.button if b.label == settings.SUGGEST_LABEL.format(question="data lake")).click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(any("data lake" in m.value and "Quiz" in m.value for m in at.markdown))


if __name__ == "__main__":
    unittest.main(verbosity=2)
