"""
A plan or quiz asked for from the attached file in any wording (author, 2026-12-23): src/core/file_request.py. Real search, no model call.
The locked wordings are in evaluation/file_wording_cases.json.

Run from the project root:  venv\\Scripts\\python tests\\test_file_request.py
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "evaluation")]

import chat_file_eval  # noqa: E402
import file_wording_eval  # noqa: E402
from src.core import chat_files, file_request, intent, rag  # noqa: E402
from src.core.conversation import Conversation  # noqa: E402

KNOWN_MISSES: set[str] = set()
FILES = [SimpleNamespace(number=1, name="Lesson 9 NLP (1).pdf"), SimpleNamespace(number=2, name="week2.md")]


class Wording(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = rag.RagPipeline()
        cls.session = file_wording_eval.session()

    def ask(self, message, convo):
        with mock.patch.object(intent, "classify", lambda m: "REAL_QUESTION"):
            return chat_files.from_file(self.session, self.session.answer(message, model="deepseek-flash", conversation=convo), message,
                                        "deepseek-flash", convo)

    def test_locked_wordings(self):
        data = file_wording_eval.cases()
        for message, want in data["design"] + data["held_out"]:
            if message not in KNOWN_MISSES:
                self.assertEqual(file_wording_eval.got(self.session, message), want, message)

    def test_a_named_file_is_that_file_and_my_file_is_the_newest(self):
        for message, number in (("study plan from Lesson 9 NLP (1).pdf 2 hours", 1), ("study plan from week2.md 2 hours", 2),
                                ("study plan from my file 2 hours", 2)):
            self.assertEqual(file_request.detect(message, FILES).plan_request.from_file, number, message)

    def test_a_topic_from_the_file_stays_on_the_file(self):
        """Spark-like case: the course covers stop words too, but the student asked for the file."""
        convo = Conversation()
        result, number = self.ask("quiz me on stop words from my notes", convo)
        self.assertEqual((result.intent, number, {c.chunk_id[0] for c in result.chunks}), ("quiz", 1, {"U"}))
        result, number = self.ask("i want 5 questions", convo)
        self.assertEqual((number, {c.chunk_id[0] for c in result.chunks}), (1, {"U"}))
        result, number = self.ask("quiz me on spark", convo)
        self.assertEqual((number, convo.quiz_file), (None, None))
        result, number = self.ask("quiz me on kafka from my file", convo)                 # not in the file: said plainly
        self.assertIsNone(result.quiz_call)
        self.assertIn("nlp_notes.md", "".join(result.answer_stream))

    def test_without_a_file_nothing_runs(self):
        self.assertIsNone(file_request.detect("make a study plan from my file", []))
        with mock.patch.object(file_request, "detect", side_effect=AssertionError("no file")):
            self.pipeline.answer("quiz me on spark", model="deepseek-flash", conversation=Conversation())


if __name__ == "__main__":
    unittest.main(verbosity=1)
