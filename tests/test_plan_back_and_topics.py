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
            self.assertIsNone(plan_view.back_link(messages), "the plan was just made")
            messages.append({"role": "user", "content": "hi"})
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


TWO = {**PLAN, "sessions": [{**PLAN["sessions"][0], "questions": ["thanks", "hello"]},
                            {**PLAN["sessions"][0], "n": 2, "questions": ["thanks", "bye"]}]}      # small talk: no model call


class ButtonsUnderTheAnswer(unittest.TestCase):
    """Author, 2026-12-22: the plan's next question and the way back are easier to find under the answer."""

    def labels(self, at):
        self.assertFalse(at.exception, at.exception)
        return [b.label for b in at.button if b.label.startswith("Next question") or b.label == settings.UI_PLAN_BACK_LABEL]

    def links(self, at):
        """The way-back links on the page: the pinned one and the one under the answer."""
        return [h.proto.body for h in at.get("html") if 'class="ui-plan-link"' in h.proto.body]

    def test_order_goes_on_into_the_next_session_and_skips_repeats(self):
        from src.app import plan_view
        self.assertEqual(plan_view.next_question(TWO, "thanks"), (1, "hello"))
        self.assertEqual(plan_view.next_question(TWO, "hello"), (2, "bye"))
        self.assertIsNone(plan_view.next_question(TWO, "bye"))
        self.assertIsNone(plan_view.next_question(TWO, "not in the plan"))

    def test_a_plan_in_the_chat_can_be_worked_through_from_under_the_answers(self):
        at = AppTest.from_file(APP, default_timeout=120)
        at.session_state["messages"] = [{"role": "assistant", "content": "", "plan": TWO, "plan_key": "plan_c1_1", "sources": [],
                                         "model": "deepseek-flash"}]
        at.run()
        self.assertEqual((self.labels(at), len(self.links(at))), ([], 0))              # just made: nothing to go back to
        next(b for b in at.button if b.label == "thanks").click().run()
        self.assertEqual((self.labels(at), len(self.links(at))), (["Next question: hello"], 1))
        next(b for b in at.button if b.label == "Next question: hello").click().run()
        self.assertEqual(self.labels(at), ["Next question: bye"])
        next(b for b in at.button if b.label == "Next question: bye").click().run()
        self.assertEqual(self.labels(at), [])
        self.assertIn(settings.UI_PLAN_LAST_NOTE, [c.value for c in at.caption])
        self.assertIn("-s2", self.links(at)[-1])                                       # the newest; older answers keep theirs
        self.assertEqual([m["content"] for m in at.session_state["messages"] if m["role"] == "user"], ["thanks", "hello", "bye"])
        at.chat_input[0].set_value("thanks").run()                                     # typed: an ordinary message
        at.run()
        self.assertEqual((self.labels(at), len(self.links(at))), ([], 1 + 3))          # pinned + one under each plan answer

    def test_the_pinned_way_back_appears_once_the_chat_goes_on(self):
        """Author, 2026-12-23: it showed right after a plan was made, with the student already at the plan."""
        at = AppTest.from_file(APP, default_timeout=120)
        at.session_state["messages"] = [{"role": "assistant", "content": "", "plan": TWO, "plan_key": "plan_c1_1", "sources": [],
                                         "model": "deepseek-flash"}]
        at.run()
        self.assertEqual(self.links(at), [])
        at.chat_input[0].set_value("thanks").run()                                     # in the same run already, and after it
        self.assertEqual(len(self.links(at)), 1)
        at.run()
        self.assertEqual(len(self.links(at)), 1)

    def asked(self, at):
        """The questions shown as already asked: (page anchor, text)."""
        import re
        return [m.groups() for h in at.get("html")
                if (m := re.search(r'class="ui-plan-asked" href="#([^"]+)".*<span>(.*)</span></a>', h.proto.body, re.S))]

    def test_an_asked_question_leads_to_its_answer(self):
        """Author, 2026-12-23: coloured once clicked; a second click goes to the answer instead of asking again."""
        at = AppTest.from_file(APP, default_timeout=120)
        at.session_state["messages"] = [{"role": "assistant", "content": "", "plan": TWO, "plan_key": "plan_c1_1", "sources": [],
                                         "model": "deepseek-flash"}]
        at.run()
        self.assertEqual(self.asked(at), [])
        next(b for b in at.button if b.label == "hello").click().run()
        for _ in range(2):                                                               # in the run of the click already, and after it
            self.assertEqual(self.asked(at), [("plan-answer-1", "hello")])
            self.assertEqual(sum('id="plan-answer-1"' in h.proto.body for h in at.get("html")), 1)
            self.assertFalse([b for b in at.button if b.label == "hello"])
            at.run()
        next(b for b in at.button if b.label == "thanks").click().run()
        self.assertEqual(self.labels(at), ["Next question: bye"], "an asked question is not offered again")
        messages = at.session_state["messages"]
        messages[2]["failed"] = True                                                     # no answer: it can be asked again
        at.session_state["messages"] = messages
        at.run()
        self.assertTrue([b for b in at.button if b.label == "hello"])

    def test_the_study_plan_page_opens_the_chat_at_the_answer(self):
        from src.app import plan_view, ui
        at = AppTest.from_file(PLAN_PAGE, default_timeout=120)
        at.session_state["plan_page"] = {"plan": TWO, "sources": [], "key": "plan_page_1", "model": "deepseek-flash"}
        at.session_state["messages"] = talk = [{"role": "user", "content": "thanks"},
                                               {"role": "assistant", "content": "ok", "plan_step": ("plan_page_1", 1, "thanks")}]
        at.run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual([b.key for b in at.button if b.label == "thanks"], ["plan_page_1_s1_q0_asked"])
        with mock.patch.object(ui, "open_here") as scroll:
            chat = AppTest.from_file(APP, default_timeout=120)
            chat.session_state["messages"] = talk
            chat.session_state[plan_view.JUMP] = 0
            chat.run()
            chat.run()
        self.assertEqual((scroll.call_count, len(chat.session_state["messages"])), (1, 2))      # once, and nothing asked again

    def test_a_plan_from_the_study_plan_page_goes_back_to_that_page(self):
        at = AppTest.from_file(APP, default_timeout=120)
        at.session_state["plan_page"] = {"plan": TWO, "sources": [], "key": "plan_page_1", "model": "deepseek-flash"}
        at.session_state["plan_return"] = True
        at.session_state["plan_asked"] = ("plan_page_1", 1, "thanks")
        at.session_state["pending_question"] = "thanks"
        at.run()
        self.assertEqual(self.labels(at), ["Next question: hello", settings.UI_PLAN_BACK_LABEL])
        at.run()
        self.assertEqual(self.labels(at), ["Next question: hello", settings.UI_PLAN_BACK_LABEL])
        at.session_state["plan_page"] = {**at.session_state["plan_page"], "key": "plan_page_2"}       # a new plan replaced it
        at.run()
        self.assertEqual(self.labels(at), [settings.UI_PLAN_BACK_LABEL])                # the pinned button to the new plan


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
