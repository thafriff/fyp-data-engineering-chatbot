"""
Offline tests for the pages that only Developer mode shows (settings.UI_DEV_ONLY_PAGES: Model comparison; author, 2026-12-29).

What must hold: off, the page is not in the sidebar, its link opens Chat, and so does turning the switch off on it; on, it opens as before.
The chat is kept each time. No model is called: every answer function fails the test if anything asks for one.

Run from the project root:  venv\\Scripts\\python tests\\test_developer_pages.py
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
from src.app import landing, ui  # noqa: E402
from src.core import llm  # noqa: E402

APP = str(ROOT / "src" / "app" / "app.py")
PAGE = "pages/3_Model_comparison.py"
TITLE = settings.MODEL_COMPARISON_PAGE_TITLE
CHAT = [{"role": "user", "content": "What is OLAP?"}, {"role": "assistant", "content": "A kept answer.", "failed": True}]


class DeveloperPages(unittest.TestCase):
    def setUp(self):
        for patch in (mock.patch.object(llm, "check_backend", lambda model: (True, "ok")),
                      *(mock.patch.object(llm, name, side_effect=AssertionError("no model may be called"))
                        for name in ("generate", "stream_generate", "complete", "cloud_generate", "cloud_complete", "local_complete_json"))):
            patch.start()
            self.addCleanup(patch.stop)
        self.at = AppTest.from_file(APP, default_timeout=180).run()
        self.at.session_state["messages"] = [dict(m) for m in CHAT]
        self.at.run()

    def switch(self, on: bool) -> None:
        self.at.toggle(key="ui_dev_switch").set_value(on).run()

    def menu(self) -> list[str]:
        """The sidebar's page links and headings, as drawn in one more run."""
        drawn = []
        with mock.patch.object(ui, "section", drawn.append), \
                mock.patch.object(ui.st, "page_link", lambda page, label, icon: drawn.append(label)):
            self.at.run()
        return drawn

    def assert_chat(self) -> None:
        """The chat page is shown, without an error, with the same messages as before."""
        self.assertFalse(self.at.exception, self.at.exception)
        self.assertEqual(len(self.at.chat_input), 1)
        self.assertNotIn(TITLE, [t.value for t in self.at.title])
        self.assertEqual([m["content"] for m in self.at.session_state["messages"]], [m["content"] for m in CHAT])

    def test_the_menu_follows_the_switch(self):
        for on in (False, True, False):
            self.switch(on)
            self.assert_chat()
            menu = self.menu()
            self.assertEqual(TITLE in menu, on)
            self.assertNotIn(settings.UI_ABOUT_LABEL, menu)
            for label in ("Chat", "Study plan", "Quiz", "Topics & sources"):
                self.assertIn(label, menu)

    def test_the_about_heading_stays_when_another_page_is_under_it(self):
        with mock.patch.object(settings, "UI_ABOUT_PAGES", (TITLE, "Topics & sources")):
            menu = self.menu()
        self.assertEqual(menu[menu.index(settings.UI_ABOUT_LABEL) + 1], "Topics & sources")
        self.assertNotIn(TITLE, menu)

    def test_the_link_opens_chat_when_off(self):
        self.at.switch_page(PAGE).run()
        self.assert_chat()

    def test_the_link_opens_chat_and_not_the_landing_page_in_a_new_session(self):
        with mock.patch.object(landing, "from_browser", lambda: True):
            at = AppTest.from_file(APP, default_timeout=180).switch_page(PAGE).run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(len(at.chat_input), 1)

    @unittest.skipUnless(settings.NB04_RESULTS_SUMMARY_FILE.exists(), "needs evaluation/notebook04/results_summary.json")
    def test_on_the_page_opens_and_switching_off_there_leads_to_chat(self):
        self.switch(True)
        self.at.switch_page(PAGE).run()
        self.assertFalse(self.at.exception, self.at.exception)
        self.assertEqual([t.value for t in self.at.title], [TITLE])
        self.switch(False)
        self.assert_chat()


if __name__ == "__main__":
    unittest.main(verbosity=2)
