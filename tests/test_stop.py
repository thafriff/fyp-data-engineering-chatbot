"""
Offline tests for the chat's Stop button (author, 2026-12-23). No model is called.

A click ends the running Streamlit script the next time it draws something, so two things are tested: the page keeps drawing while a
silent call runs (ui.interruptible), and the click leaves a note in the chat (chat_history.stop_answer).

Run from the project root:  venv\\Scripts\\python tests\\test_stop.py
"""

import os
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"

from streamlit.testing.v1 import AppTest  # noqa: E402

import streamlit as st  # noqa: E402

from config import settings  # noqa: E402
from src.app import chat_history, ui  # noqa: E402
from src.core import llm, quiz  # noqa: E402

APP = str(ROOT / "src" / "app" / "app.py")
PAGES = {"quiz": str(ROOT / "src" / "app" / "pages" / "2_Quiz.py"), "plan": str(ROOT / "src" / "app" / "pages" / "1_Study_plan.py")}
USER = {"role": "user", "content": "what is etl?"}


class Clicked(BaseException):
    """Stands in for Streamlit's own signal that ends a script after a click."""


class Slot:
    """A placeholder that counts the drawings and, like Streamlit, raises after a click."""
    def __init__(self, click_after=None):
        self.drawn, self.click_after = 0, click_after

    def html(self, _):
        self.drawn += 1
        if self.drawn == self.click_after:
            raise Clicked


@mock.patch.object(settings, "UI_STOP_TICK_SECONDS", 0.02)
class Interruptible(unittest.TestCase):
    def test_result_and_error_come_back(self):
        self.assertEqual(ui.interruptible(lambda: 7, Slot(), "x"), 7)
        with self.assertRaises(ZeroDivisionError):
            ui.interruptible(lambda: 1 / 0, Slot(), "x")

    def test_a_click_ends_the_wait_before_the_work_is_done(self):
        release = threading.Event()
        self.addCleanup(release.set)
        start = time.perf_counter()
        with self.assertRaises(Clicked):
            ui.interruptible(lambda: release.wait(30), Slot(click_after=2), "x")
        self.assertLess(time.perf_counter() - start, 10)

    def test_a_stream_loses_nothing(self):
        for pieces in ([], ["a"], ["a", "", "b"]):
            self.assertEqual(list(ui.first_piece_interruptible(iter(pieces), Slot(), "x")), pieces)


class Note(unittest.TestCase):
    def stop(self, *messages):
        state = {"messages": list(messages)}
        chat_history.stop_answer(state)
        return state["messages"]

    def test_a_stopped_question_gets_one_note(self):
        messages = self.stop(USER)
        self.assertEqual(len(messages), 2)
        self.assertTrue(messages[1]["stopped"] and messages[1]["failed"])
        self.assertEqual(len(self.stop(*messages)), 2)                          # a second click adds nothing

    def test_after_an_upload_the_note_is_added_too(self):
        self.assertEqual(len(self.stop(USER, {"role": "assistant", "content": "", "upload_lines": []})), 3)

    def test_a_finished_answer_or_an_empty_chat_is_left_alone(self):
        self.assertEqual(len(self.stop(USER, {"role": "assistant", "content": "ETL is ..."})), 2)
        self.assertEqual(self.stop(), [])


class Page(unittest.TestCase):
    def setUp(self):
        self.buttons = []

        def fake_stream(question, chunks, **_):
            yield f"Answer [{chunks[0].chunk_id}]."
        real = ui.stop_button
        for p in (mock.patch.object(llm, "stream_generate", fake_stream),
                  mock.patch.object(llm, "check_backend", lambda model: (True, "fake backend")),
                  mock.patch.object(ui, "stop_button", lambda *a: (self.buttons.append(1), real(*a)))):
            p.start()
            self.addCleanup(p.stop)
        self.at = AppTest.from_file(APP, default_timeout=180).run()
        self.at.selectbox[0].set_value(settings.DEV_LLM_MODEL).run()

    def test_the_button_is_drawn_for_an_answer_and_gone_after_it(self):
        self.assertEqual(self.buttons, [])
        self.at.chat_input[0].set_value("what is a data warehouse?").run()
        self.assertFalse(self.at.exception, self.at.exception)
        self.assertEqual(self.buttons, [1])
        self.assertNotIn("ui_stop_button", [b.key for b in self.at.button])

    def test_the_note_is_shown_and_the_chat_goes_on(self):
        self.at.session_state["messages"] = [USER]
        chat_history.stop_answer(self.at.session_state)
        self.at.run()
        self.assertFalse(self.at.exception, self.at.exception)
        self.assertTrue(any(settings.UI_STOPPED_NOTE in c.value for c in self.at.caption))
        self.assertEqual(len(self.at.error), 0)
        self.at.chat_input[0].set_value("what is a data warehouse?").run()
        self.assertFalse(self.at.exception, self.at.exception)
        self.assertIn("Answer", self.at.session_state["messages"][-1]["content"])


class QuizAndPlanPages(unittest.TestCase):
    """The same button on the Quiz and Study plan pages; the click itself is played by ui.stop_button calling its on_click."""
    def make(self, page, model, call, click=False):
        """Press "Make a quiz" / "Make a plan" with the model call faked; returns (page after the run, how often Stop was drawn)."""
        drawn = []

        def button(slot, on_click):
            drawn.append(1)
            if click:                 # as Streamlit does: the callback, then the script starts again
                on_click()
                st.rerun()
        method, attribute = ("quiz_for_topic", "quiz_call") if page == "quiz" else ("plan_for", "plan_call")
        result = mock.Mock(chunks=[], suggestion=None, assumed=None, size_note=None, **{attribute: call})
        at = AppTest.from_file(PAGES[page], default_timeout=180)
        at.session_state["answer_model"] = model
        with mock.patch(f"src.core.rag.RagPipeline.{method}", lambda *a, **k: result), mock.patch.object(ui, "stop_button", button):
            at.run()
            at.text_input[0].set_value("star schema").run()
            next(b for b in at.button if b.label in ("Make a quiz", "Make a plan")).click().run()
        self.assertFalse(at.exception, at.exception)
        return at, len(drawn)

    def test_stop_leaves_a_note_and_makes_nothing(self):
        for page in PAGES:
            for model in (settings.DEV_LLM_MODEL, "deepseek-flash"):
                with self.subTest(page=page, model=model):
                    at, drawn = self.make(page, model, mock.Mock(side_effect=AssertionError("stopped before the call")), click=True)
                    self.assertEqual(drawn, 1)
                    self.assertTrue(any(settings.UI_STOPPED_PAGE_NOTE in c.value for c in at.caption))
                    self.assertNotIn(f"{page}_page", at.session_state)
                    at.run()                  # said once
                    self.assertFalse(any(settings.UI_STOPPED_PAGE_NOTE in c.value for c in at.caption))

    def test_a_checkpoint_quiz_has_the_button_and_a_stop_brings_the_checkpoint_back(self):
        def page():
            from unittest import mock as m
            from src.app import plan_view, ui as app_ui
            import streamlit as streamlit

            def click(slot, on_click):
                streamlit.session_state["drawn"] = True
                on_click()
                streamlit.rerun()
            with m.patch.object(plan_view, "checkpoint_chunks", lambda plan, n: ("SQL", ["S01-0001"])), \
                    m.patch.object(app_ui, "stop_button", click):
                plan_view._checkpoint({}, 1, "p", lambda titles, ids, run: run(lambda: {"error": "not stopped"}))
        at = AppTest.from_function(page, default_timeout=60).run()
        at.button[0].click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(at.session_state["drawn"])
        self.assertNotIn("p_cp1", at.session_state)
        self.assertEqual([b.label for b in at.button], ["Quiz checkpoint"])

    def test_an_error_is_shown_as_before(self):
        for model in (settings.DEV_LLM_MODEL, "deepseek-flash"):
            at, drawn = self.make("quiz", model, mock.Mock(side_effect=quiz.QuizError("no quiz today")))
            self.assertEqual((drawn, [e.value for e in at.error]), (1, ["no quiz today"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
