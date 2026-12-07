"""
Offline tests for the quiz size choice (3 / 5 / 10, default 3; author, 2026-12-06). NOTHING HERE CALLS A MODEL: the quiz writer is
faked and the classifier replaced. The parsing cases come from evaluation/quiz_size_cases.json, written and hashed BEFORE the code.

Run from the project root:  venv\\Scripts\\python tests\\test_quiz_size.py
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

from streamlit.testing.v1 import AppTest  # noqa: E402

from config import settings  # noqa: E402
from src.core import intent, llm, quiz  # noqa: E402
from src.core.search_text import remove_leading  # noqa: E402
from tests.test_quiz import CHUNKS, MCQ, MCQ2, SHORT, found, reply  # noqa: E402

EVAL = ROOT / "evaluation"
CASES = json.loads((EVAL / "quiz_size_cases.json").read_text(encoding="utf-8"))
APP = str(ROOT / "src" / "app" / "app.py")
QUIZ_PAGE = str(ROOT / "src" / "app" / "pages" / "2_Quiz.py")


def real_question(message):
    return "REAL_QUESTION"


class Parsing(unittest.TestCase):
    def test_hash(self):
        digest = (EVAL / "quiz_size_cases.sha256").read_text(encoding="utf-8").split()[0]
        self.assertEqual(hashlib.sha256((EVAL / "quiz_size_cases.json").read_bytes()).hexdigest(), digest)

    def test_every_size_case(self):
        for case in CASES["size_cases"] + CASES["size_held_out"]:
            text = remove_leading(case["text"])
            asked = quiz.requested_size(text)
            self.assertEqual((quiz.detect(text), asked, quiz.size_for(asked)), (case["topic"], case["requested"], case["size"]),
                             case["text"])

    def test_requests_without_a_size_read_exactly_as_before(self):
        for message, before in CASES["default_unchanged"]["before"].items():
            self.assertEqual(quiz.detect(remove_leading(message)), before, message)

    def test_local_cap_and_rounding_notes(self):
        for case in CASES["local_cases"]:
            used, note = quiz.fit_size(case["size"], case["model"])
            self.assertEqual((used, bool(note)), (case["used"], case["note"]), case)
        self.assertEqual(quiz.fit_size(10, "qwen3.5:2b")[1],
                         settings.QUIZ_LOCAL_SIZE_NOTE.format(max=5, asked=10))
        self.assertEqual(quiz.fit_size(5, "deepseek-flash", 7), (5, settings.QUIZ_SIZE_ROUNDED_NOTE.format(size=5, asked=7)))
        self.assertEqual(quiz.fit_size(3, "deepseek-flash", None), (3, None))

    def test_the_default_size_is_the_old_quiz(self):
        shape = settings.QUIZ_SIZES[settings.QUIZ_DEFAULT_SIZE]
        self.assertEqual(settings.QUIZ_DEFAULT_SIZE, 3)
        self.assertEqual((shape["mcq"], shape["short"], shape["top_k"], shape["max_tokens"]),
                         (settings.QUIZ_MCQ_COUNT, settings.QUIZ_SHORT_COUNT, None, settings.QUIZ_MAX_OUTPUT_TOKENS))


class Making(unittest.TestCase):
    """make_quiz asks for the size's mix with the size's output limit; the default call is the old one."""

    def run_make(self, *replies, size=None):
        sent, queue = [], list(replies)

        def fake_generate(messages, model_name, on_status, max_tokens=None):
            sent.append((messages, max_tokens))
            return queue.pop(0), None
        kwargs = {} if size is None else {"size": size}
        with mock.patch.object(quiz, "_generate", fake_generate):
            try:
                made = quiz.make_quiz("star schema", CHUNKS, "deepseek-flash", found("S04-0210", "S05-0138"), **kwargs)
            except quiz.QuizError as error:
                made = error
        return made, sent

    def test_default_call_is_unchanged(self):
        made, sent = self.run_make(reply(MCQ, MCQ2, SHORT))
        messages, max_tokens = sent[0]
        self.assertEqual(messages, quiz.build_messages("star schema", CHUNKS, 2, 1))
        self.assertEqual(max_tokens, settings.QUIZ_MAX_OUTPUT_TOKENS)
        self.assertEqual((len(made["items"]), made["size"]), (3, 3))

    def test_size_ten_asks_seven_and_three_with_the_bigger_limit(self):
        made, sent = self.run_make(reply(MCQ, MCQ2, SHORT), reply(), reply(), size=10)
        self.assertEqual(sent[0][0], quiz.build_messages("star schema", CHUNKS, 7, 3))
        self.assertEqual(sent[0][1], 4000)
        self.assertEqual((len(made["items"]), made["size"]), (3, 10))           # never padded: fewer, shown with the note
        self.assertIn(settings.QUIZ_RETRY_INSTRUCTION.split("{avoid}")[0].format(mcq=5, short=2),
                      sent[1][0][1]["content"])                                     # the retry asks only for what is missing

    def test_size_five_asks_four_and_one(self):
        _, sent = self.run_make(reply(MCQ, MCQ2, SHORT), reply(), reply(), size=5)
        self.assertEqual((sent[0][0], sent[0][1]), (quiz.build_messages("star schema", CHUNKS, 4, 1), 2500))


class Excerpts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.core.rag import RagPipeline
        cls.pipeline = RagPipeline()

    def setUp(self):
        # No model may be reached from these tests (a first version called quiz_call outside its mock and wrote real quizzes).
        for p in (mock.patch.object(llm, "cloud_complete", side_effect=AssertionError("no cloud call")),
                  mock.patch.object(llm, "local_complete_json", side_effect=AssertionError("no local call")),
                  mock.patch.object(intent, "classify", real_question)):
            p.start()
            self.addCleanup(p.stop)

    def test_size_three_retrieves_exactly_as_a_question(self):
        search = self.pipeline.search_text("star schema")
        got = [c.chunk_id for c in self.pipeline._quiz_chunks(search, 3)]
        self.assertEqual(got, [c.chunk_id for c in self.pipeline.retriever.retrieve(search)])

    def test_bigger_sizes_keep_extra_excerpts_only_above_the_threshold(self):
        for topic in ("kafka topics", "etl vs elt", "primary keys"):
            search = self.pipeline.search_text(topic)
            for size in (5, 10):
                got = self.pipeline._quiz_chunks(search, size)
                self.assertLessEqual(len(got), settings.QUIZ_SIZES[size]["top_k"])
                self.assertEqual([c.chunk_id for c in got[:settings.TOP_K]],
                                 [c.chunk_id for c in self.pipeline.retriever.retrieve(search)])
                self.assertTrue(all(c.score >= settings.QUIZ_EXTRA_MIN_SCORE for c in got[settings.TOP_K:]))

    def test_chat_reads_the_size_and_the_local_model_makes_five(self):
        with mock.patch.object(quiz, "make_quiz", lambda *a, **k: k.get("size")):
            cloud = self.pipeline.answer("quiz me on kafka with 10 questions", "deepseek-flash")
            local = self.pipeline.answer("quiz me on kafka 10 soalan", "qwen3.5:2b")
            plain = self.pipeline.answer("quiz me on kafka", "deepseek-flash")
            made = (cloud.quiz_call(), local.quiz_call(), plain.quiz_call())       # inside the mock: no model is called
        self.assertEqual(made, (10, 5, 3))
        self.assertEqual((cloud.quiz_topic, cloud.size_note, len(cloud.chunks), len(plain.chunks)), ("kafka", None, 12, 5))
        self.assertEqual(local.size_note, settings.QUIZ_LOCAL_SIZE_NOTE.format(max=5, asked=10))
        self.assertIsNone(plain.size_note)


def sized_quiz(topic, chunks, model, search, on_status=None, size=3):
    """A quiz of 2 items whatever the size, so a size above 2 shows the 'Only N' note."""
    ids = [c.chunk_id for c in chunks]
    items = [{**quiz.clean_item(MCQ), "chunk_ids": ids[:1], "explanation": f"A fact table [{ids[0]}]."},
             {**quiz.clean_item(MCQ2), "chunk_ids": ids[:1], "explanation": f"Measures [{ids[0]}]."}]
    return {"topic": topic, "model": model, "size": size, "chunk_ids": ids, "rounds": [], "seconds": 0.1, "usage": None,
            "items": items}


class QuizPage(unittest.TestCase):
    def setUp(self):
        self.sizes = []

        def record(*args, **kwargs):
            self.sizes.append(kwargs.get("size"))
            return sized_quiz(*args, **kwargs)
        for p in (mock.patch.object(quiz, "make_quiz", record), mock.patch.object(llm, "_api_key", lambda provider: "fake"),
                  mock.patch.object(llm, "_send_openai", side_effect=AssertionError("no model call")),
                  mock.patch.object(intent, "classify", real_question)):
            p.start()
            self.addCleanup(p.stop)

    def make(self, size=None):
        at = AppTest.from_file(QUIZ_PAGE, default_timeout=180).run()
        if size is not None:
            at.session_state["quiz_page_size"] = size
        at.text_input[0].input("star schema")
        next(b for b in at.button if b.label == "Make a quiz").click().run()
        self.assertFalse(at.exception, at.exception)
        return at

    def test_default_is_three(self):
        at = self.make()
        self.assertEqual(self.sizes, [3])
        self.assertTrue(any(settings.QUIZ_FEWER_NOTE.format(n=2) == i.value for i in at.info))

    def test_ten_on_the_cloud_model_and_its_note(self):
        at = self.make(10)
        self.assertEqual(self.sizes, [10])
        self.assertTrue(any(settings.QUIZ_FEWER_NOTE.format(n=2) == i.value for i in at.info))

    def test_ten_on_the_local_model_makes_five_and_says_why(self):
        at = AppTest.from_file(QUIZ_PAGE, default_timeout=180)
        at.session_state["answer_model"] = "qwen3.5:2b"           # the model picked in the chat sidebar
        at.run()
        at.session_state["quiz_page_size"] = 10
        at.text_input[0].input("star schema")
        next(b for b in at.button if b.label == "Make a quiz").click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(self.sizes, [5])
        self.assertTrue(any(settings.QUIZ_LOCAL_SIZE_NOTE.format(max=5, asked=10) == m.value for m in at.markdown))

if __name__ == "__main__":
    unittest.main(verbosity=2)
