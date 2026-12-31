"""
Offline tests of "Study plan from your file" (author, 2026-12-08): src/core/file_plan.py, the PDF bookmark capture in
src/core/uploads.py, the optional prompt arguments of study_plan.write_session_text, the Study plan page's "Plan from" choice and the
file plan card. Cases hashed before the code: evaluation/file_plan_cases.json (evaluation/file_plan_eval.py runs them with real
retrieval and, with --live, a real model). No model is called here: every model call is faked or refused.

Run from the project root:  venv\\Scripts\\python tests\\test_file_plan.py
"""

import hashlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evaluation"))
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"

from streamlit.testing.v1 import AppTest  # noqa: E402

from config import settings  # noqa: E402
from file_plan_eval import file_bytes, pdf_bytes  # noqa: E402
from src.app import shared  # noqa: E402
from src.core import file_plan, llm, quiz, study_plan  # noqa: E402
from src.core.study_plan import PlanRequest  # noqa: E402
from src.core.uploads import UploadIndex  # noqa: E402

CASES_FILE = ROOT / "evaluation" / "file_plan_cases.json"
CASES = json.loads(CASES_FILE.read_text(encoding="utf-8"))
PLAN_PAGE = str(ROOT / "src" / "app" / "pages" / "1_Study_plan.py")


def session(*keys: str) -> tuple[UploadIndex, list[int]]:
    """An upload index with the case files, embedded with the real model (the cached pipeline's)."""
    encode = shared.load_pipeline().course.encode_passages
    uploads = UploadIndex()
    numbers = [uploads.add(CASES["files"][k]["name"], file_bytes(CASES["files"][k]), encode).number for k in keys]
    return uploads, numbers


def prepare(uploads, number, minutes=120, focus=""):
    pipeline = shared.load_pipeline()
    return file_plan.prepare(uploads, number, focus, PlanRequest(topic="", minutes=minutes), "deepseek-flash",
                             pipeline.course.encode_query, pipeline.search_text)


def refuse(*args, **kwargs):
    raise AssertionError("no model call in this test")


class HashedSet(unittest.TestCase):
    def test_the_cases_are_the_ones_hashed_before_the_code(self):
        expected = (ROOT / "evaluation" / "file_plan_cases.sha256").read_text(encoding="utf-8").split()[0]
        self.assertEqual(hashlib.sha256(CASES_FILE.read_bytes()).hexdigest(), expected)


class Outline(unittest.TestCase):
    def test_bookmarks_are_recorded_and_ids_and_sections_do_not_change(self):
        spec = CASES["files"]["pdf_bookmarks"]
        encode = shared.load_pipeline().course.encode_passages
        with_marks, without = UploadIndex(), UploadIndex()
        a = with_marks.add("a.pdf", pdf_bytes(spec["pages"], spec["toc"]), encode)
        b = without.add("a.pdf", pdf_bytes(spec["pages"], None), encode)
        self.assertEqual([row[1] for row in a.outline], ["Introduction", "Batch processing", "Stream processing", "Further reading"])
        self.assertEqual(b.outline, [])
        self.assertEqual(a.chunk_ids, b.chunk_ids)
        strip = lambda ix: [{k: v for k, v in c.items()} for c in ix.chunks.values()]       # noqa: E731
        self.assertEqual(strip(with_marks), strip(without))

    def test_text_files_have_no_outline(self):
        uploads, _ = session("txt_plain")
        self.assertIsNone(uploads.files[0].outline)

    def test_level_choice(self):
        self.assertEqual(file_plan.outline_level([[1, "A", 1], [2, "B", 1], [2, "C", 3]]), [("B", 1), ("C", 3)])
        self.assertEqual(file_plan.outline_level([[1, "A", 1], [1, "B", 4], [2, "C", 2]]), [("A", 1), ("B", 4)])
        self.assertEqual(file_plan.outline_level([[1, "Only", 1]]), [("Only", 1)])
        self.assertEqual(file_plan.outline_level([[1, "Bad", -1], [1, "  ", 2]]), [])


class Structure(unittest.TestCase):
    def titles(self, key):
        uploads, (n,) = session(key)
        return [s["title"] for s in file_plan.sections(uploads.files[0], uploads.file_chunks(n))]

    def test_bookmarks_nested_bookmarks_and_parts(self):
        self.assertEqual(self.titles("pdf_bookmarks"), ["Introduction", "Batch processing", "Stream processing"])
        self.assertEqual(self.titles("pdf_nested"), ["Ingestion", "Transformation", "Serving"])
        self.assertEqual(self.titles("pdf_plain"), ["Part 1: pages 1-5", "Part 2: pages 6-11"])

    def test_pages_before_the_first_bookmark(self):
        spec = CASES["files"]["pdf_nested"]
        uploads = UploadIndex()
        record = uploads.add("x.pdf", pdf_bytes(spec["pages"], [[1, "Transformation", 3], [1, "Serving", 5]]),
                             shared.load_pipeline().course.encode_passages)
        got = [s["title"] for s in file_plan.sections(record, uploads.file_chunks(record.number))]
        self.assertEqual(got, ["Opening pages 1-2", "Transformation", "Serving"])


class Time(unittest.TestCase):
    def test_fitted_lengths_hold_the_need_without_a_tiny_tail(self):
        for budget in range(20, 600, 5):
            for need in range(10, 400, 7):
                lengths = file_plan.fitted_lengths(budget, need)
                self.assertTrue(all(x <= settings.PLAN_SESSION_MINUTES for x in lengths))
                if sum(study_plan.session_lengths(budget)) >= need:
                    self.assertGreaterEqual(sum(lengths), need)
                    self.assertLessEqual(sum(lengths) + settings.PLAN_BREAK_MINUTES * (len(lengths) - 1), budget)

    def test_many_budgets_stay_inside_the_rules(self):
        uploads, (n,) = session("pdf_plain")
        own = set(uploads.files[0].chunk_ids)
        for minutes in (20, 30, 45, 60, 75, 90, 120, 180, 300):
            got = prepare(uploads, n, minutes)
            self.assertEqual(got.kind, "plan", minutes)
            plan = got.plan
            self.assertLessEqual(study_plan.total_minutes(plan), minutes)
            self.assertTrue(all(s["minutes"] <= 45 for s in plan["sessions"]))
            self.assertTrue(all(s["minutes"] >= settings.PLAN_MIN_SUBTOPIC_MINUTES for s in plan["sessions"]), minutes)
            self.assertFalse(any(i.get("review") for s in plan["sessions"] for i in s["items"]))
            self.assertTrue(set(plan["chunk_ids"]) <= own)
            self.assertTrue(plan["sessions"][-1]["checkpoint"])
            self.assertEqual(plan["card_title"], "Plan from your file: data_quality_slides.pdf")

    def test_days_mode(self):
        uploads, (n,) = session("md_notes")
        pipeline = shared.load_pipeline()
        got = file_plan.prepare(uploads, n, "", PlanRequest(topic="", minutes=240, mode="days", days=2, minutes_per_day=120),
                                "deepseek-flash", pipeline.course.encode_query, pipeline.search_text)
        days = [s["day"] for s in got.plan["sessions"]]
        self.assertEqual(days, sorted(days))
        self.assertTrue(all(s["minutes"] <= 45 for s in got.plan["sessions"]))


class Refusals(unittest.TestCase):
    def setUp(self):
        for p in (mock.patch.object(llm, "cloud_complete", refuse), mock.patch.object(quiz, "_generate", refuse)):
            p.start()
            self.addCleanup(p.stop)

    def test_too_short_brief_task_not_found_and_limits_make_no_model_call(self):
        uploads, numbers = session("md_tiny", "brief", "pdf_bookmarks")
        tiny, brief, pdf = numbers
        self.assertEqual(prepare(uploads, tiny).kind, "too_short")
        self.assertEqual(prepare(uploads, brief).kind, "brief")
        self.assertEqual(prepare(uploads, pdf, focus="write the full answers to my assignment").kind, "task")
        self.assertEqual(prepare(uploads, pdf, focus="photosynthesis in plants").kind, "not_found")
        self.assertEqual(prepare(uploads, pdf, minutes=10).kind, "limit")
        self.assertEqual(prepare(uploads, pdf, minutes=settings.PLAN_MAX_HOURS * 60 + 60).kind, "limit")
        self.assertIn("quiz", prepare(uploads, tiny).message.lower())       # the too-short message points to a file quiz


class QuestionsAndCheckpoints(unittest.TestCase):
    def test_file_prompt_file_search_and_template_rule(self):
        uploads, (n,) = session("pdf_plain")
        own = set(uploads.files[0].chunk_ids)
        got = prepare(uploads, n, 90)
        seen = {}

        def fake(model, messages, max_tokens, json_output=False, on_status=None):
            seen["messages"] = messages
            raise RuntimeError("stop")
        with mock.patch.object(llm, "cloud_complete", fake):
            plan = got.plan_call()
        self.assertEqual(seen["messages"][0]["content"], settings.FILE_PLAN_SYSTEM_PROMPT)
        self.assertIn("never refer to the excerpts, the file", seen["messages"][1]["content"])
        self.assertTrue(set(__import__("re").findall(r"\[(U\d+-\d{4})\]", seen["messages"][1]["content"])) <= own)
        self.assertEqual([q for s in plan["sessions"] for q in s["questions"]], [], "'Part N' titles make no template question")
        self.assertIsNone(file_plan.template("Part 2: pages 6-11"))
        self.assertEqual(file_plan.template("Batch processing"), study_plan.template_question("Batch processing"))

    def test_course_defaults_unchanged(self):
        sessions = [{"n": 1, "items": [{"title": "Star schema", "chunk_ids": ["S01-0001"]}]}]
        text = lambda cid: "text"            # noqa: E731
        self.assertEqual(study_plan._prompt(sessions, text), study_plan._prompt(sessions, text, None, None))
        self.assertEqual(study_plan._prompt(sessions, text)[0]["content"], settings.PLAN_SYSTEM_PROMPT)

    def test_checkpoint_is_a_file_quiz_on_its_chunks(self):
        uploads, (n,) = session("pdf_bookmarks")
        own = uploads.files[0].chunk_ids
        captured = {}

        def fake_make(topic, chunks, model, search, on_status=None, size=3, source=None):
            captured.update(topic=topic, ids=[c.chunk_id for c in chunks], source=source,
                            hits=[h.chunk_id for h in search("What is a tumbling window?")])
            return {"items": [], "usage": None}
        pipeline = shared.load_pipeline()
        with mock.patch.object(quiz, "make_quiz", fake_make):
            chunks, call = file_plan.checkpoint(uploads, n, "Batch processing", own[1:4], "deepseek-flash",
                                                pipeline.course.encode_query, pipeline.search_text)
            call()
        self.assertEqual(captured["ids"], own[1:4])
        self.assertEqual(captured["source"], "processing_styles.pdf")
        self.assertTrue(set(captured["hits"]) <= set(own))


class QuestionsAboutTheCourse(unittest.TestCase):
    """Author's bug (2026-12-30, in front of the supervisor): a lecture's title slide led to "... and why are they studied in a business
    data analytics course?", which no passage answers, so the chat gave the fallback."""
    SHOWN = "What are MapReduce and Hadoop, and why are they studied in a business data analytics course?"

    def test_the_part_about_the_course_is_cut_or_the_question_dropped(self):
        for typed, kept in ((self.SHOWN, "What are MapReduce and Hadoop?"),
                            ("What is Hadoop and how is it covered in this lecture?", "What is Hadoop?"),
                            ("Why is Hadoop taught in the ITS480 course?", None),
                            ("What topics does this lesson cover?", None),
                            ("What is the main focus of these slides?", None),
                            ("Who prepared the lecture on MapReduce?", None),
                            ("Why is Hive important for a data analytics course, and what is HQL?", None)):
            self.assertEqual(file_plan.answerable(typed), kept, typed)

    def test_real_questions_are_not_changed(self):
        for question in ("What is Hadoop, and why is it used for big data?", "How does MAP count the words in each document?",
                         "What is the primary key of the course table?", "How is a Python module different from a class?",
                         "What does Oozie do and how does it run jobs in order?", "How are files stored in HDFS?",
                         "What is the presentation layer in a three-tier architecture?", "Of course joins are slow, but why?"):
            self.assertEqual(file_plan.answerable(question), question)

    def test_the_plan_shows_the_cut_question(self):
        uploads, (number,) = session("md_notes")
        good = "What is time travel in Apache Iceberg?"
        prepared = prepare(uploads, number)

        def fake(model, messages, max_tokens, json_output=False, on_status=None):
            rows = [{"session": s["n"], "goal": "Learn it.", "questions": [good[:-1] + ", and why is it studied in a data engineering course?",
                     "Why is this studied in a data engineering course?"]} for s in prepared.plan["sessions"]]
            return mock.Mock(text=json.dumps({"sessions": rows}), input_tokens=1, output_tokens=1, cost_usd_list=0.0, latency_seconds=0.1)
        with mock.patch.object(llm, "cloud_complete", fake), mock.patch.object(study_plan, "_grounded", lambda *a: True):
            plan = prepared.plan_call()
        for s in plan["sessions"]:
            self.assertEqual(s["questions"][0], good)
            self.assertFalse([q for q in s["questions"] if "studied" in q])


class Isolation(unittest.TestCase):
    def test_rag_and_the_notebook_runners_do_not_load_file_plan(self):
        code = ("import sys; sys.path.insert(0, '.'); import src.core.rag; import evaluation.notebook04.check_parity; "
                "print('src.core.file_plan' in sys.modules)")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                             env={**os.environ, "HF_HUB_OFFLINE": "1"})
        self.assertEqual(out.stdout.strip().splitlines()[-1], "False", out.stderr[-500:])


class Page(unittest.TestCase):
    """The Study plan page (AppTest). Every model call is refused; plan calls are faked where a plan is made."""

    def setUp(self):
        for p in (mock.patch.object(llm, "_send_openai", side_effect=AssertionError("no cloud call")),
                  mock.patch.object(llm, "_send_google", side_effect=AssertionError("no cloud call"))):
            p.start()
            self.addCleanup(p.stop)

    def page(self, uploads=None):
        at = AppTest.from_file(PLAN_PAGE, default_timeout=180)
        if uploads is not None:
            at.session_state["uploads"] = uploads
        return at.run()

    def test_no_file_no_choice_and_the_course_planner_as_before(self):
        at = self.page()
        self.assertFalse(at.exception, at.exception)
        self.assertFalse(at.radio, "no 'Plan from' choice without a file")
        seen = []

        def fake(self_, request, model=None, routed=None, asked=None):
            seen.append((self_, request.topic))
            raise RuntimeError("stop here")
        with mock.patch("src.core.rag.RagPipeline.plan_for", fake):
            at.text_input(key="plan_topic_text").input("star schema").run()
            next(b for b in at.button if b.label == "Make a plan").click().run()
        self.assertEqual(seen[0][1], "star schema")
        self.assertIs(seen[0][0], shared.load_pipeline())

    def test_file_plan_card_title_sources_and_checkpoint_maker(self):
        uploads, (n,) = session("pdf_bookmarks")
        at = self.page(uploads)
        radio = at.radio(key="plan_from")
        self.assertEqual(list(radio.options), [settings.QUIZ_FROM_COURSE, "processing_styles.pdf"])
        radio.set_value(n).run()
        self.assertFalse(at.pills, "no course topic buttons in file mode")

        def fake_call(model, messages, max_tokens, json_output=False, on_status=None):
            raise RuntimeError("offline")
        with mock.patch.object(llm, "cloud_complete", fake_call):
            next(b for b in at.button if b.label == "Make a plan").click().run()
        self.assertFalse(at.exception, at.exception)
        shown = at.session_state["plan_page"]
        self.assertEqual(shown["file"], n)
        self.assertTrue(all(s["chunk_id"].startswith(f"U{n}-") for s in shown["sources"]))
        self.assertEqual(shown["plan"]["card_title"], "Plan from your file: processing_styles.pdf")
        self.assertTrue(any("Plan from your file" in h.value for h in at.get("html")) or
                        any("Plan from your file" in m.value for m in at.markdown))

    def test_a_brief_is_refused_with_a_warning(self):
        uploads, (n,) = session("brief")
        at = self.page(uploads)
        at.radio(key="plan_from").set_value(n).run()
        next(b for b in at.button if b.label == "Make a plan").click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(any("looks like an assignment" in w.value for w in at.warning))

    def test_removed_file_resets_the_choice_and_the_checkpoint_says_so(self):
        uploads, (n,) = session("pdf_bookmarks")
        make = shared.file_checkpoint_quiz_maker("deepseek-flash", n + 5)
        with mock.patch("src.app.attachments.session_uploads", lambda: uploads):
            self.assertEqual(make("x", []), {"error": settings.FILE_PLAN_FILE_GONE})


if __name__ == "__main__":
    unittest.main(verbosity=1)
