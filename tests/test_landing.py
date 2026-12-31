"""
Offline tests for the landing page shown first in the app (src/app/landing.py; author, 2026-12-06). Nothing here calls a model.

Run from the project root:  venv\Scripts\python tests\test_landing.py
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
from src.app import landing  # noqa: E402

APP = str(ROOT / "src" / "app" / "app.py")


class Landing(unittest.TestCase):
    def run_app(self, browser: bool) -> AppTest:
        p = mock.patch.object(landing, "from_browser", lambda: browser)
        p.start()
        self.addCleanup(p.stop)
        return AppTest.from_file(APP, default_timeout=180).run()

    def test_packed_page_exists_and_is_self_contained(self):
        html = (ROOT / settings.LANDING_FILE).read_text(encoding="utf-8")
        self.assertIn("window.DECA_EMBED = true", html)
        self.assertNotIn('src="/', html)                     # every asset is inline
        self.assertNotIn("url(/fonts", html)
        for key in settings.LANDING_TARGETS:                 # the page can reach every app page it links to
            self.assertTrue(key == "chat" or f'key: "{key}"' in html or f'key:"{key}"' in html, key)

    def test_model_comparison_is_not_a_feature_but_the_scores_stay(self):
        """Model comparison is for Developer mode only (author, 2026-12-31); the "Five models" results are kept."""
        html = (ROOT / settings.LANDING_FILE).read_text(encoding="utf-8")
        self.assertNotIn("models", settings.LANDING_TARGETS)
        self.assertNotIn("/Model_comparison", html)
        self.assertIn("Five models.", html)
        self.assertIn("DeepSeek (deepseek-flash)", html)

    def test_a_browser_sees_the_landing_page_first(self):
        at = self.run_app(browser=True)
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(len(at.chat_input), 0)                # no chat yet
        self.assertEqual({b.key for b in at.button}, {f"landing_button_{k}{mode}" for k in settings.LANDING_TARGETS for mode in ("", "_light")})

    def test_the_chat_button_opens_the_chat_in_the_same_session(self):
        at = self.run_app(browser=True)
        at.button(key="landing_button_chat").click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(len(at.chat_input), 1)
        self.assertTrue(at.session_state[landing.ENTERED])
        at.run()                                               # later reruns stay on the chat
        self.assertEqual(len(at.chat_input), 1)

    def test_the_design_chosen_on_the_landing_page_is_kept_in_the_app(self):
        for button, dark in (("landing_button_chat_light", False), ("landing_button_chat", True)):
            at = self.run_app(browser=True)
            at.button(key=button).click().run()
            self.assertFalse(at.exception, at.exception)
            self.assertEqual(at.session_state["ui_dark"], dark)
            self.assertEqual(at.toggle(key="ui_dark_switch").value, dark)

    def test_the_packed_page_has_the_light_switch(self):
        html = (ROOT / settings.LANDING_FILE).read_text(encoding="utf-8")
        self.assertIn('id="themeSwitch"', html)
        self.assertIn("data-theme=light", html.replace('"', ""))

    def test_tests_and_the_off_switch_go_straight_to_the_chat(self):
        self.assertEqual(len(self.run_app(browser=False).chat_input), 1)
        with mock.patch.object(settings, "LANDING_ENABLED", False):
            self.assertEqual(len(self.run_app(browser=True).chat_input), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
