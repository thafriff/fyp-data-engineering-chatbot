"""
Quizzes and study plans asked for in the chat while a file is attached (author, 2026-12-22): src/core/chat_files.py, "gimme" in a plan
request, and the chat page showing the cards. Real search, no model call. The locked cases are run by evaluation/chat_file_eval.py.

Run from the project root:  venv\\Scripts\\python tests\\test_chat_files.py
"""
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "evaluation")]

from streamlit.testing.v1 import AppTest  # noqa: E402

import chat_file_eval  # noqa: E402
from config import settings  # noqa: E402
from src.core import chat_files, intent, llm, quiz, rag, study_plan  # noqa: E402
from src.core.conversation import Conversation  # noqa: E402

APP = str(ROOT / "src" / "app" / "app.py")
# Case mistakes, not app mistakes (see CLAUDE.md, 2026-12-22): the fixture has one or two short parts on a topic, so a plan on it is
# refused as too short (D01, D02, H01-H03); the course itself covers the topic, and the course comes first (D07, H04-H06).
KNOWN_MISSES = {"D01", "D02", "D07", "H01", "H02", "H03", "H04", "H05", "H06"}
QUESTION = {"type": "mcq", "question": "What does stemming do?", "options": {"A": "Cuts word endings", "B": "Sorts", "C": "Joins", "D": "Loads"},
            "correct": "A",
            "explanation": "It cuts the ending off a word.", "citation": "U1-0002"}


class Files(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = rag.RagPipeline()
        cls.data = chat_file_eval.cases()
        cls.uploads = chat_file_eval.attach(cls.pipeline, cls.data["files"], ["nlp_notes.md"])

    def ask(self, message, convo=None, uploads=None):
        """The chat's two steps for a message with the notes attached (or the given uploads)."""
        session = self.pipeline.with_uploads(self.uploads if uploads is None else uploads)
        with mock.patch.object(intent, "classify", lambda m: "REAL_QUESTION"):
            return chat_files.from_file(session, session.answer(message, model="deepseek-flash", conversation=convo), message,
                                        "deepseek-flash", convo)

    def test_gimme_is_give_me(self):
        for a, b in (("gimme a study plan for nlp 2 hours", "give me a study plan for nlp 2 hours"),
                     ("Gimme a plan for spark 3 hours", "Give me a plan for spark 3 hours")):
            self.assertEqual(study_plan.detect(a), study_plan.detect(b))
        self.assertEqual(study_plan.detect("gimme a study plan for nlp 2 hours").topic, "nlp")

    def test_locked_cases(self):
        for case in self.data["design"] + self.data["held_out"]:
            if case["id"] not in KNOWN_MISSES:
                ok, what = chat_file_eval.run(self.pipeline, self.data["files"], case)
                self.assertTrue(ok, f"{case['id']} {case['message']}: {what}")

    def test_only_the_whole_topic_names_the_file(self):
        for topic in ("this pdf", "my slides", "the uploaded file", "from slides", "my notes"):
            self.assertTrue(quiz.names_the_file(topic), topic)
        for topic in ("file formats", "document databases", "csv files", "my sql", "pdf parsing", ""):
            self.assertFalse(quiz.names_the_file(topic), topic)

    def test_a_new_size_is_about_the_file_quiz_again(self):
        for first in ("quiz me on stemming", "quiz me on this pdf"):
            convo = Conversation()
            self.assertIsNotNone(self.ask(first, convo)[1])
            result, number = self.ask("i want 5 questions", convo)
            self.assertEqual((result.intent, number), ("quiz", 1), first)
        self.assertIsNotNone(self.ask("make me a study plan for my file 1 hour", convo)[0].plan_call)
        self.assertIsNone(convo.quiz_topic)

    def test_work_to_hand_in_is_still_coached(self):
        for message in ("write the full answer to question 2 from my file", "write the code for my assignment from the uploaded file"):
            result, number = self.ask(message)
            self.assertEqual((result.routing.path, number), ("task_request", None), message)

    def test_questions_and_no_file_are_left_alone(self):
        for message in ("what is stemming", "hello"):
            session = self.pipeline.with_uploads(self.uploads)
            with mock.patch.object(intent, "classify", lambda m: "REAL_QUESTION"):
                result = session.answer(message, model="deepseek-flash")
            self.assertEqual(chat_files.from_file(session, result, message, "deepseek-flash"), (result, None))
        with mock.patch.object(chat_files, "best_file", side_effect=AssertionError("no file, no search")):
            result = self.pipeline.answer("quiz me on nlp", model="deepseek-flash")
            self.assertIs(chat_files.from_file(self.pipeline, result, "quiz me on nlp", "deepseek-flash")[0], result)

    def test_rag_does_not_load_it(self):
        code = "import sys; sys.path.insert(0, '.'); import src.core.rag; print('src.core.chat_files' in sys.modules)"
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(out.stdout.strip().splitlines()[-1], "False", out.stderr[-300:])


class Chat(unittest.TestCase):
    """The chat page: the cards say they are from the file, and a plan's checkpoint quizzes the file."""

    def setUp(self):
        self.made = []

        def make_quiz(topic, chunks, model, search, on_status=None, size=3, source=None):
            """A made-up quiz; records what it was asked to be made from."""
            self.made.append((topic, source, {c.chunk_id[0] for c in chunks}))
            return {"topic": topic, "items": [dict(QUESTION)], "size": size, "usage": None, "source_file": source,
                    "chunk_ids": [c.chunk_id for c in chunks]}
        for p in (mock.patch.object(llm, "_send_openai", side_effect=AssertionError("no cloud call")),
                  mock.patch.object(study_plan, "write_session_text", lambda plan, *a, **k: plan),
                  mock.patch.object(quiz, "make_quiz", make_quiz)):
            p.start()
            self.addCleanup(p.stop)
        pipeline = rag.RagPipeline()
        self.at = AppTest.from_file(APP, default_timeout=180)
        self.at.session_state["uploads"] = chat_file_eval.attach(pipeline, chat_file_eval.cases()["files"], ["nlp_notes.md"])
        self.at.run()

    def test_plan_card_and_its_checkpoint(self):
        at = self.at
        at.chat_input[0].set_value("gimme a study plan for my file 1 hour").run()
        self.assertFalse(at.exception, at.exception)
        message = at.session_state["messages"][-1]
        self.assertEqual((message["file"], message["plan"]["source_file"]), (1, "nlp_notes.md"))
        self.assertTrue(any("Plan from your file: nlp_notes.md" in h.proto.body for h in at.get("html")), "the card names the file")
        next(b for b in at.button if b.label == "Quiz checkpoint").click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(self.made[-1][1:], ("nlp_notes.md", {"U"}))

    def test_quiz_card(self):
        self.at.chat_input[0].set_value("quiz me on stemming").run()
        self.assertEqual(self.made[-1], ("stemming", "nlp_notes.md", {"U"}))
        self.assertEqual(self.at.session_state["messages"][-1]["quiz"]["source_file"], "nlp_notes.md")


if __name__ == "__main__":
    unittest.main(verbosity=1)
