"""
Offline tests of "Quiz from your file" (author, 2026-12-07): src/core/file_quiz.py, UploadIndex.search_file / file_chunks, the
source=<file> variant of quiz.build_messages / make_quiz, the Quiz page's "Quiz from" choice, its upload button and the card labels.
Cases hashed before the code: evaluation/file_quiz_cases.json (evaluation/file_quiz_eval.py runs them with real retrieval and, with
--live, a real model). No model is called here: every model call is faked or refused.

Run from the project root:  venv\\Scripts\\python tests\\test_file_quiz.py
"""

import hashlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"

from streamlit.testing.v1 import AppTest  # noqa: E402

from config import settings  # noqa: E402
from src.app import shared  # noqa: E402
from src.core import file_plan, file_quiz, llm, quiz  # noqa: E402
from src.core.retriever import RetrievedChunk  # noqa: E402
from src.core.study_plan import PlanRequest  # noqa: E402
from src.core.uploads import UploadIndex  # noqa: E402

CASES_FILE = ROOT / "evaluation" / "file_quiz_cases.json"
CASES = json.loads(CASES_FILE.read_text(encoding="utf-8"))
APP = str(ROOT / "src" / "app" / "app.py")
QUIZ_PAGE = str(ROOT / "src" / "app" / "pages" / "2_Quiz.py")


def file_bytes(spec: dict) -> bytes:
    return (ROOT / spec["fixture"]).read_bytes() if "fixture" in spec else spec["text"].encode("utf-8")


def axis_encode(texts):
    """Each text on its own axis by a hash: different texts, different vectors (no model needed)."""
    out = np.zeros((len(texts), 384), dtype="float32")
    for row, text in enumerate(texts):
        out[row, int(hashlib.md5(text.encode()).hexdigest(), 16) % 384] = 1.0
    return out


def session(*keys: str) -> UploadIndex:
    """An upload index with the case files, embedded with the real model (the cached pipeline's)."""
    encode = shared.load_pipeline().course.encode_passages
    uploads = UploadIndex()
    for key in keys:
        spec = CASES["files"][key]
        uploads.add(spec["name"], file_bytes(spec), encode)
    return uploads


def item(kind: str, chunk_id: str, question: str) -> dict:
    """A quiz item that passes every check when its question retrieves chunk_id."""
    base = {"type": kind, "question": question, "explanation": f"Because. [{chunk_id}]", "chunk_ids": [chunk_id]}
    if kind == "mcq":
        return {**base, "options": {"A": "snapshot", "B": "bucket", "C": "manifest", "D": "catalog"}, "correct": "A"}
    return {**base, "answer": "snapshot", "key_points": ["snapshot"]}


class HashedSet(unittest.TestCase):
    def test_the_cases_are_the_ones_hashed_before_the_code(self):
        expected = (ROOT / "evaluation" / "file_quiz_cases.sha256").read_text(encoding="utf-8").split()[0]
        self.assertEqual(hashlib.sha256(CASES_FILE.read_bytes()).hexdigest(), expected)


class Prompt(unittest.TestCase):
    CHUNK = RetrievedChunk(chunk_id="U1-0001", score=0.8, text="Iceberg keeps snapshots.", source_id="U1",
                           source_name="Student upload: notes.md", source_type="upload", section="Snapshots", page=None,
                           file="notes.md", topic=None)

    def test_course_prompt_unchanged_and_file_prompt_says_so(self):
        course = quiz.build_messages("x", [self.CHUNK], 2, 1)
        self.assertEqual(course, quiz.build_messages("x", [self.CHUNK], 2, 1, None, source=None))
        self.assertEqual(course[0]["content"], settings.QUIZ_SYSTEM_PROMPT)
        self.assertTrue(course[1]["content"].startswith("Course excerpts:"))
        own = quiz.build_messages("x", [self.CHUNK], 2, 1, source="notes.md")
        self.assertEqual(own[0]["content"], settings.QUIZ_FILE_SYSTEM_PROMPT)
        self.assertTrue(own[1]["content"].startswith(settings.QUIZ_FILE_EXCERPTS_HEADER))
        self.assertNotIn("Course excerpts", own[1]["content"])
        self.assertEqual(course[1]["content"].split("\n", 1)[1], own[1]["content"].split("\n", 1)[1])   # only the header differs


class Pieces(unittest.TestCase):
    def test_spread_keeps_file_order_and_both_ends(self):
        chunks = [mock.Mock(chunk_id=f"U1-{n:04d}") for n in range(1, 21)]
        picked = [c.chunk_id for c in file_quiz.spread(chunks, 5)]
        self.assertEqual(picked, sorted(picked))
        self.assertEqual((picked[0], picked[-1], len(set(picked))), ("U1-0001", "U1-0020", 5))
        self.assertEqual(len(file_quiz.spread(chunks[:3], 5)), 3)

    def test_brief_and_task_cases(self):
        for spec in CASES["guardrail"]["files"]:
            self.assertEqual(bool(file_quiz.looks_like_brief(file_bytes(spec).decode("utf-8"))), spec["refuse"], spec["id"])
        for case in CASES["guardrail"]["topics"]:
            self.assertEqual(file_quiz.asks_for_task(case["topic"]), case["refuse"], case["id"])
        self.assertIsNone(file_quiz.looks_like_brief("This topic often comes up in the exam."))     # one signal alone is notes

    def test_search_file_searches_one_file_only(self):
        uploads = UploadIndex()
        for key in ("iceberg", "delta"):
            spec = CASES["files"][key]
            uploads.add(spec["name"], file_bytes(spec), axis_encode)
        vector = uploads._vectors["U1-0002"].reshape(1, -1)        # exactly a chunk of file 1: still only file 2 is searched
        self.assertTrue(all(h.chunk_id.startswith("U2-") for h in uploads.search_file(vector, 2, 10)))
        self.assertEqual([c.chunk_id for c in uploads.file_chunks(2)], ["U2-0001", "U2-0002", "U2-0003"])


class Prepare(unittest.TestCase):
    """prepare() with the real embedding model on the case files; the model call is refused unless faked."""

    @classmethod
    def setUpClass(cls):
        cls.pipeline = shared.load_pipeline()
        cls.uploads = session("iceberg", "delta", "tiny")

    def prepare(self, number, topic, size=3, model="deepseek-flash"):
        return file_quiz.prepare(self.uploads, number, topic, model, size, self.pipeline.course.encode_query, self.pipeline.search_text)

    def test_topic_in_file_not_in_file_and_the_whole_file(self):
        self.assertEqual(self.prepare(1, "time travel").kind, "quiz")
        missing = self.prepare(1, "Kafka consumer groups")
        self.assertEqual((missing.kind, missing.quiz_call), ("not_found", None))
        self.assertIn("doesn't seem to cover", missing.message)
        whole = self.prepare(1, "")
        ids = [c.chunk_id for c in whole.chunks]
        self.assertEqual(len(ids), settings.TOP_K)
        self.assertEqual(ids, sorted(ids))

    def test_two_files_the_right_one_and_its_search(self):
        got = self.prepare(2, "time travel")
        self.assertTrue(got.chunks and all(c.chunk_id.startswith("U2-") for c in got.chunks))
        self.assertTrue(all(h.chunk_id.startswith("U2-") for h in got.search("What does VACUUM delete?")))

    def test_the_quiz_uses_only_the_files_chunks_and_is_labelled(self):
        got = self.prepare(1, "time travel")
        first = got.chunks[0].chunk_id
        reply = json.dumps({"questions": [item("mcq", first, "What does an Iceberg snapshot list?"),
                                          item("mcq", first, "What is time travel in Apache Iceberg tables?"),
                                          item("short", first, "How do you read an older Iceberg snapshot in Spark SQL?")]})
        sent = []

        def fake(messages, model, on_status, max_tokens=None):
            sent.append(messages)
            return reply, None
        with mock.patch.object(quiz, "_generate", fake), mock.patch.object(quiz, "check_item", lambda i, r, s: None):
            made = got.quiz_call()
        self.assertEqual(made["source_file"], CASES["files"]["iceberg"]["name"])
        self.assertEqual(made["file_topic"], "time travel")
        self.assertTrue(all(i.startswith("U1-") for i in made["chunk_ids"]))
        self.assertIn(settings.QUIZ_FILE_EXCERPTS_HEADER, sent[0][1]["content"])
        self.assertNotRegex(sent[0][1]["content"], r"\[S\d{2}-\d{4}\]")

    def test_a_brief_or_a_task_gets_no_model_call(self):
        brief = UploadIndex()
        spec = CASES["guardrail"]["files"][0]
        brief.add(spec["name"], file_bytes(spec), self.pipeline.course.encode_passages)
        with mock.patch.object(quiz, "_generate", side_effect=AssertionError("no model call")):
            got = file_quiz.prepare(brief, 1, "", "deepseek-flash", 3, self.pipeline.course.encode_query, self.pipeline.search_text)
            self.assertEqual((got.kind, got.quiz_call), ("brief", None))
            self.assertIn("assignment, lab sheet or exam paper", got.message)
            task = self.prepare(1, "answer question 2 from my file")
            self.assertEqual((task.kind, task.quiz_call), ("task", None))

    def test_a_markdown_brief_is_refused_when_its_signals_are_in_headings(self):
        """2026-12-21: headings are kept apart from a part's text, and a heading with nothing under it is in no part at all."""
        under = "Draw an entity relationship diagram for a small library with members, books and loans."
        briefs = {"text under every heading": f"# Assignment 1: Library (15% of the final grade)\n\nRead this first, please.\n\n"
                                              f"## Question 1 (10 marks)\n\n{under}\n",
                  "empty title heading": f"# Assignment 1\n\n## Question 1 (10 marks)\n\n{under}\n"}
        notes = {"plain headings": f"# Library notes\n\n## Entities\n\n{under}\n",
                 "one signal only": f"# Lab 2 notes\n\n## Entities\n\n{under}\n",
                 "a comment in code": f"# Library notes\n\n{under}\n\n```python\n# Assignment 1 (10 marks)\nx = 1\n```\n"}
        pipeline = self.pipeline
        for text, kinds in [(t, ("brief", "brief")) for t in briefs.values()] + [(t, None) for t in list(notes.values())[:2]]:
            uploads = UploadIndex()
            uploads.add("library.md", text.encode("utf-8"), axis_encode)
            got = file_quiz.prepare(uploads, 1, "", "deepseek-flash", 3, pipeline.course.encode_query, pipeline.search_text)
            plan = file_plan.prepare(uploads, 1, "", PlanRequest(topic="", minutes=60), "deepseek-flash",
                                     pipeline.course.encode_query, pipeline.search_text)
            if kinds:
                self.assertEqual((got.kind, plan.kind), kinds, text)
            else:
                self.assertEqual(got.kind, "quiz", text)
                self.assertNotEqual(plan.kind, "brief", text)
        uploads = UploadIndex()
        record = uploads.add("code.md", notes["a comment in code"].encode("utf-8"), axis_encode)
        self.assertEqual(record.headings, ["Library notes"])               # a # comment inside a code block is not a heading

    def test_a_short_quiz_says_only_n_from_your_file(self):
        got = self.prepare(3, "", size=5)
        chunk = got.chunks[0].chunk_id
        reply = json.dumps({"questions": [item("mcq", chunk, "What does Z-ordering sort the rows of a data file by?"),
                                          item("short", chunk, "Why does Z-ordering let a query engine skip files?")]})
        with mock.patch.object(quiz, "_generate", lambda *a, **k: (reply, None)), \
                mock.patch.object(quiz, "check_item", lambda i, r, s: None):
            made = got.quiz_call()
        self.assertEqual((len(made["items"]), made["size"]), (2, 5))
        at = AppTest.from_function(render_card, args=(made,), default_timeout=60).run()
        self.assertFalse(at.exception, at.exception)
        texts = [m.value for m in at.markdown]
        self.assertTrue(any(t.startswith("**Quiz from your file: tiny\\_note.txt.** 2 questions.") for t in texts), texts)
        self.assertIn(settings.QUIZ_FILE_FEWER_NOTE.format(n=2), [i.value for i in at.info])

    def test_too_few_questions_is_a_file_message(self):
        got = self.prepare(3, "")
        with mock.patch.object(quiz, "_generate", lambda *a, **k: ('{"questions": []}', None)):
            with self.assertRaises(quiz.QuizError) as caught:
                got.quiz_call()
        self.assertIn("tiny_note.txt", str(caught.exception))


def render_card(made):
    """The quiz card on its own (AppTest.from_function)."""
    from src.app import quiz_view
    quiz_view.render(made, [], "test_card")


class Isolation(unittest.TestCase):
    def test_the_runners_and_the_pipeline_never_import_file_quiz(self):
        code = ("import sys; sys.path.insert(0, '.'); sys.path.insert(0, 'evaluation/notebook04'); import src.core.rag, check_parity; "
                "print('src.core.file_quiz' in sys.modules)")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300,
                             env={**os.environ, "HF_HUB_OFFLINE": "1"})
        self.assertEqual(out.stdout.strip().splitlines()[-1], "False", out.stderr[-2000:])
        for path in (ROOT / "evaluation" / "notebook04").glob("*.py"):
            self.assertNotIn("file_quiz", path.read_text(encoding="utf-8"), path.name)


class Page(unittest.TestCase):
    """The Quiz page (AppTest). Every model call is refused; quiz calls are faked where a quiz is made."""

    def setUp(self):
        for p in (mock.patch.object(llm, "_send_openai", side_effect=AssertionError("no cloud call")),
                  mock.patch.object(llm, "_send_google", side_effect=AssertionError("no cloud call"))):
            p.start()
            self.addCleanup(p.stop)

    def page(self, uploads=None):
        at = AppTest.from_file(QUIZ_PAGE, default_timeout=120)
        if uploads is not None:
            at.session_state["uploads"] = uploads
        return at.run()

    def test_no_file_no_choice_and_the_course_quiz_as_before(self):
        calls = []

        def fake(self_, topic, model=None, size=3):
            calls.append((self_, topic, model, size))
            raise RuntimeError("stop here")
        at = self.page()
        self.assertFalse(at.radio, "no 'Quiz from' choice without a file")
        with mock.patch("src.core.rag.RagPipeline.quiz_for_topic", fake):
            at.text_input(key="quiz_topic_text").input("star schema").run()
            next(b for b in at.button if b.label == "Make a quiz").click().run()
        self.assertEqual(len(calls), 1)
        pipeline, topic, model, size = calls[0]
        self.assertIs(pipeline, shared.load_pipeline())           # the cached course pipeline itself
        self.assertEqual((topic, model, size), ("star schema", "deepseek-flash", 3))

    def test_with_files_the_choice_names_them_and_course_stays_course_only(self):
        uploads = session("iceberg", "delta")
        at = self.page(uploads)
        self.assertFalse(at.exception, at.exception)
        radio = at.radio(key="quiz_from")
        self.assertEqual(radio.label, settings.QUIZ_FROM_LABEL)
        self.assertEqual(radio.value, "course")
        self.assertEqual(list(radio.options), [settings.QUIZ_FROM_COURSE, CASES["files"]["iceberg"]["name"],
                                               CASES["files"]["delta"]["name"]])
        seen = []

        def fake(self_, topic, model=None, size=3):
            seen.append(self_)
            raise RuntimeError("stop here")
        with mock.patch("src.core.rag.RagPipeline.quiz_for_topic", fake):
            at.text_input(key="quiz_topic_text").input("time travel").run()
            next(b for b in at.button if b.label == "Make a quiz").click().run()
        self.assertIs(seen[0], shared.load_pipeline())            # never the session's upload pipeline
        self.assertNotIn("SessionRetriever", type(seen[0].retriever).__name__)

    def test_a_file_quiz_card_title_and_source_labels(self):
        uploads = session("iceberg")
        at = self.page(uploads)
        at.radio(key="quiz_from").set_value(1).run()
        self.assertFalse(at.pills, "no course topic buttons in file mode")
        at.text_input(key="quiz_file_topic").input("time travel").run()

        def fake_make(topic, chunks, model, search, on_status=None, size=3, source=None):
            return {"topic": topic, "model": model, "size": size, "source_file": source, "rounds": [], "usage": None, "seconds": 0.1,
                    "chunk_ids": [c.chunk_id for c in chunks],
                    "items": [{"type": "mcq", "question": "What is time travel?", "explanation": f"Old snapshots. [{chunks[0].chunk_id}]",
                               "chunk_ids": [chunks[0].chunk_id], "options": {"A": "a", "B": "b", "C": "c", "D": "d"}, "correct": "A"},
                              {"type": "short", "question": "What removes old snapshots?", "answer": "expire_snapshots",
                               "key_points": ["expire_snapshots"], "explanation": f"Maintenance. [{chunks[0].chunk_id}]",
                               "chunk_ids": [chunks[0].chunk_id]}]}
        with mock.patch.object(quiz, "make_quiz", fake_make):
            next(b for b in at.button if b.label == "Make a quiz").click().run()
        self.assertFalse(at.exception, at.exception)
        shown = at.session_state["quiz_page"]
        self.assertTrue(all(s["chunk_id"].startswith("U1-") for s in shown["sources"]))
        self.assertTrue(all(shared.source_label(s).startswith(f"{settings.UPLOAD_LABEL} · upload_sample_iceberg_notes.md · ")
                            for s in shown["sources"]))
        self.assertTrue(any(m.value.startswith("**Quiz from your file: upload\\_sample\\_iceberg\\_notes.md.** 2 questions on time travel")
                            for m in at.markdown))

    def test_a_brief_file_is_refused_with_the_reason(self):
        brief = UploadIndex()
        spec = CASES["guardrail"]["files"][1]
        brief.add(spec["name"], file_bytes(spec), shared.load_pipeline().course.encode_passages)
        at = self.page(brief)
        at.radio(key="quiz_from").set_value(1).run()
        with mock.patch.object(quiz, "make_quiz", side_effect=AssertionError("no quiz for a brief")):
            next(b for b in at.button if b.label == "Make a quiz").click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(any("exam paper" in w.value for w in at.warning))

    def test_the_page_upload_button_shares_the_session_files(self):
        at = self.page()
        box = at.get("file_uploader")[0].proto
        self.assertEqual(sorted(t.lstrip(".") for t in box.type), sorted(settings.UPLOAD_TYPES))
        self.assertEqual((box.max_upload_size_mb, box.multiple_files), (settings.UPLOAD_MAX_MB, True))
        self.assertTrue(any("right to use" in c.value and "DeepSeek" in c.value for c in at.caption))
        spec = CASES["files"]["delta"]
        sent = [True]

        def uploader(*args, **kwargs):
            if sent:
                sent.clear()
                return [SimpleNamespace(name=spec["name"], size=10, getvalue=lambda: file_bytes(spec))]
            return []
        with mock.patch("streamlit.file_uploader", uploader):
            at.run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual([f.name for f in at.session_state["uploads"].files], [spec["name"]])
        self.assertEqual(list(at.radio(key="quiz_from").options), [settings.QUIZ_FROM_COURSE, spec["name"]])
        self.assertTrue([b for b in at.button if b.key == "ui_fileremove_quiz_1"])

    def test_new_chat_clears_the_files_and_the_choice_goes(self):
        uploads = session("iceberg")
        chat = AppTest.from_file(APP, default_timeout=240)
        chat.session_state["uploads"] = uploads
        chat.run()
        next(b for b in chat.button if b.label == settings.DEV_UI_NEW_CHAT_LABEL).click().run()
        self.assertFalse(chat.session_state["uploads"].files)
        at = self.page(chat.session_state["uploads"])
        self.assertFalse(at.radio)


if __name__ == "__main__":
    unittest.main(verbosity=1)
