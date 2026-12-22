"""
"How much time do you have?" and the reply to it (author, 2026-12-23: "study plan from my file", then "2 hours", got the fallback):
study_plan.missing / complete and RagPipeline._completed_plan. Real search, no model call.

Run from the project root:  venv\\Scripts\\python tests\\test_plan_reply.py
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "evaluation")]

import chat_file_eval  # noqa: E402
import plan_reply_eval  # noqa: E402
from src.core import chat_files, intent, rag  # noqa: E402
from src.core.conversation import Conversation  # noqa: E402


class Reply(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = rag.RagPipeline()
        cls.uploads = chat_file_eval.attach(cls.pipeline, chat_file_eval.cases()["files"], ["nlp_notes.md"])

    def setUp(self):
        patch = mock.patch.object(intent, "classify", lambda m: "REAL_QUESTION")
        patch.start()
        self.addCleanup(patch.stop)

    def test_locked_cases(self):
        data = plan_reply_eval.cases()
        for case in data["design"] + data["held_out"]:
            ok, what = plan_reply_eval.run(self.pipeline, self.uploads, case)
            self.assertTrue(ok, f"{case['id']} {case['reply']}: {what}")

    def test_the_authors_chat_gives_a_plan_from_the_file(self):
        session, convo = self.pipeline.with_uploads(self.uploads), Conversation()
        self.assertEqual(session.answer("study plan from my file", model="deepseek-flash", conversation=convo).intent, "plan_ask_time")
        result = session.answer("2 hours", model="deepseek-flash", conversation=convo)
        result, number = chat_files.from_file(session, result, "2 hours", "deepseek-flash", convo)
        self.assertEqual((result.intent, number), ("study_plan", 1))
        self.assertIsNotNone(result.plan_call)

    def test_the_question_is_forgotten_after_one_message(self):
        convo = Conversation()
        for message in ("study plan for spark", "hello"):
            self.pipeline.answer(message, model="deepseek-flash", conversation=convo)
        self.assertIsNone(convo.pending_plan)
        self.assertIsNone(self.pipeline.answer("2 hours", model="deepseek-flash", conversation=convo).plan_call)


if __name__ == "__main__":
    unittest.main(verbosity=1)
