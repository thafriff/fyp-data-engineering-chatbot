"""
Offline tests for the Study plan / Quiz page UX of 2026-12-07 (author): the 8 knowledge-base topic buttons with a smaller box for a
narrower topic (same component on both pages), "Back to your study plan" at the top of the chat after a plan's question, and the
plan page's inputs kept as the student left them. No model is called.

Run from the project root:  venv\\Scripts\\python tests\\test_plan_back_and_topics.py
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

APP = str(ROOT / "src" / "app" / "app.py")
PLAN_PAGE = str(ROOT / "src" / "app" / "pages" / "1_Study_plan.py")
QUIZ_PAGE = str(ROOT / "src" / "app" / "pages" / "2_Quiz.py")
PLAN = {"topic": "ETL", "mode": "hours", "days": 1, "minutes_per_day": 0, "per_day_given": False, "budget_minutes": 45,
        "sessions": [{"n": 1, "day": None, "minutes": 45, "break_after": 0, "checkpoint": False, "goal": "Learn ETL.",
                      "questions": ["What is ETL?"], "items": [{"title": "ETL vs ELT", "minutes": 45, "chunk_ids": [],
                                                              "source_name": ""}]}],
        "more_time": [], "note": "", "chunk_ids": []}


class TopicButtons(unittest.TestCase):
    def test_same_buttons_on_both_pages_and_a_click_fills_the_box(self):
        for page, prefix in ((PLAN_PAGE, "plan"), (QUIZ_PAGE, "quiz")):
            at = AppTest.from_file(page, default_timeout=60).run()
            self.assertFalse(at.exception, at.exception)
            pills = at.pills(key=f"{prefix}_topic_pick")
            self.assertEqual(list(pills.options), list(settings.UI_TOPIC_BUTTONS), page)
            box = at.text_input(key=f"{prefix}_topic_text")
            self.assertEqual(box.label, settings.UI_TOPIC_TEXT_LABEL)
            pills.set_value("ETL / ELT").run()
            self.assertEqual(at.text_input(key=f"{prefix}_topic_text").value, "ETL and ELT", page)
            at.text_input(key=f"{prefix}_topic_text").input("star schema").run()       # typing a narrower topic unpicks the button
            self.assertIsNone(at.pills(key=f"{prefix}_topic_pick").value, page)
            self.assertEqual(at.text_input(key=f"{prefix}_topic_text").value, "star schema")

    def test_no_topic_says_so(self):
        for page, label in ((PLAN_PAGE, "Make a plan"), (QUIZ_PAGE, "Make a quiz")):
            at = AppTest.from_file(page, default_timeout=60).run()
            next(b for b in at.button if b.label == label).click().run()
            self.assertIn(settings.UI_TOPIC_MISSING, [i.value for i in at.info], page)


class BackToPlan(unittest.TestCase):
    def chat(self, **state):
        at = AppTest.from_file(APP, default_timeout=120)
        for key, value in state.items():
            at.session_state[key] = value
        return at.run()

    def test_back_button_only_after_a_plan_question(self):
        self.assertFalse([b for b in self.chat().button if b.label == settings.UI_PLAN_BACK_LABEL])
        self.assertFalse([b for b in self.chat(plan_return=True).button if b.label == settings.UI_PLAN_BACK_LABEL],
                         "no plan to go back to")
        at = self.chat(plan_return=True, plan_page={"plan": PLAN, "sources": [], "key": "plan_page_1", "model": "deepseek-flash"})
        self.assertFalse(at.exception, at.exception)
        self.assertTrue([b for b in at.button if b.label == settings.UI_PLAN_BACK_LABEL])

    def test_plan_question_sets_the_way_back_and_the_plan_is_kept(self):
        at = AppTest.from_file(PLAN_PAGE, default_timeout=60)
        at.session_state["plan_page"] = {"plan": PLAN, "sources": [], "key": "plan_page_1", "model": "deepseek-flash"}
        at.run()
        self.assertFalse(at.exception, at.exception)
        next(b for b in at.button if b.label == "What is ETL?").click().run()
        self.assertTrue(at.session_state["plan_return"])
        self.assertEqual(at.session_state["pending_question"], "What is ETL?")
        self.assertEqual(at.session_state["plan_page"]["plan"], PLAN)

    def test_arriving_on_the_plan_page_clears_the_way_back(self):
        at = AppTest.from_file(PLAN_PAGE, default_timeout=60)
        at.session_state["plan_return"] = True
        at.run()
        self.assertNotIn("plan_return", at.session_state)


class BackToChatPlan(unittest.TestCase):
    """Author, 2026-12-22: a plan made IN the chat had no way back after a clicked question went to the bottom."""

    def test_link_leads_to_the_session_clicked_last(self):
        from src.app import plan_view
        messages = [{"role": "assistant", "plan": PLAN, "plan_key": "plan_c1_1"}]
        state = {}
        with mock.patch.object(plan_view.st, "session_state", state):
            self.assertIsNone(plan_view.back_link([{"role": "user", "content": "hi"}]))
            self.assertIn('href="#plan-plan-c1-1-s1"', plan_view.back_link(messages))
            asked = []
            plan_view._ask_from(asked.append, "What is ETL?", "plan_c1_1", 1)
            self.assertEqual((asked, state[plan_view.SPOT]), (["What is ETL?"], ("plan_c1_1", 1)))
            state[plan_view.SPOT] = ("plan_other_chat", 4)            # a click in another chat does not count here
            self.assertIn("-s1", plan_view.back_link(messages))

    def test_the_chat_page_draws_the_link_and_its_target(self):
        at = AppTest.from_file(APP, default_timeout=120)
        at.session_state["messages"] = [{"role": "assistant", "content": "", "plan": PLAN, "plan_key": "plan_c1_1", "sources": [],
                                         "model": "deepseek-flash"}]
        at.run()
        self.assertFalse(at.exception, at.exception)
        self.assertTrue(any('id="plan-plan-c1-1-s1"' in c.value for c in at.caption))


class ScrollToTheQuestion(unittest.TestCase):
    def test_a_clicked_question_scrolls_into_view_and_a_typed_one_is_left_to_streamlit(self):
        from src.app import ui
        with mock.patch.object(ui, "scroll_here") as scroll:
            at = AppTest.from_file(APP, default_timeout=120).run()
            at.chat_input[0].set_value("thanks").run()                # small talk: no model call
            self.assertFalse(scroll.called)
            at.session_state["pending_question"] = "thanks"
            at.run()
            self.assertEqual(scroll.call_count, 1)
        self.assertFalse(at.exception, at.exception)


class InputsKept(unittest.TestCase):
    def test_inputs_come_back_as_left(self):
        """A widget not drawn (the student is on the chat) loses its value; the saved copy puts it back."""
        at = AppTest.from_file(PLAN_PAGE, default_timeout=60)
        for key, value in {"_kept_plan_unit": "days", "_kept_plan_amount_days": 5, "_kept_plan_hours_per_day": 1.5,
                           "_kept_plan_topic_text": "kafka"}.items():
            at.session_state[key] = value
        at.run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(at.selectbox(key="plan_unit").value, "days")
        self.assertEqual(at.number_input(key="plan_amount_days").value, 5)
        self.assertEqual(at.number_input(key="plan_hours_per_day").value, 1.5)
        self.assertEqual(at.text_input(key="plan_topic_text").value, "kafka")
        self.assertFalse(at.warning, "no 'default value and Session State' warning")


if __name__ == "__main__":
    unittest.main(verbosity=1)
