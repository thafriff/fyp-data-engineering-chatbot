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

    def test_a_browser_sees_the_landing_page_first(self):
        at = self.run_app(browser=True)
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(len(at.chat_input), 0)                # no chat yet
        self.assertEqual({b.key for b in at.button}, {f"landing_button_{k}" for k in settings.LANDING_TARGETS})

    def test_the_chat_button_opens_the_chat_in_the_same_session(self):
        at = self.run_app(browser=True)
        at.button(key="landing_button_chat").click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(len(at.chat_input), 1)
        self.assertTrue(at.session_state[landing.ENTERED])
        at.run()                                               # later reruns stay on the chat
        self.assertEqual(len(at.chat_input), 1)

    def test_tests_and_the_off_switch_go_straight_to_the_chat(self):
        self.assertEqual(len(self.run_app(browser=False).chat_input), 1)
        with mock.patch.object(settings, "LANDING_ENABLED", False):
            self.assertEqual(len(self.run_app(browser=True).chat_input), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
