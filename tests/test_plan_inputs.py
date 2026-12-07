"""
Offline tests for the Study plan page inputs (display only, author 2026-12-07): "Hours a day" only when Unit = days, numbers without
trailing zeros, the "3 days × 2 hours a day = 6 hours in total" line, and the hidden value never used. No model is called.

Run from the project root:  venv\Scripts\python tests\test_plan_inputs.py
"""

import importlib.util
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"

from streamlit.testing.v1 import AppTest  # noqa: E402

from config import settings  # noqa: E402

PAGE = ROOT / "src" / "app" / "pages" / "1_Study_plan.py"
spec = importlib.util.spec_from_file_location("study_plan_page", PAGE)
page = importlib.util.module_from_spec(spec)
spec.loader.exec_module(page)


class Helpers(unittest.TestCase):
    def test_numbers_have_no_trailing_zeros(self):
        self.assertEqual([page.nice(v) for v in (3.0, 3.5, 45, 0.5, 12.0)], ["3", "3.5", "45", "0.5", "12"])

    def test_days_total_line(self):
        self.assertEqual(page.days_total(3, 2.0), "3 days × 2 hours a day = 6 hours in total")
        self.assertEqual(page.days_total(1, 1.0), "1 day × 1 hour a day = 1 hour in total")
        self.assertEqual(page.days_total(2, 1.5), "2 days × 1.5 hours a day = 3 hours in total")

    def test_hours_a_day_is_ignored_unless_days(self):
        for per_day in (None, 7.5):
            self.assertEqual(page.request_from_form("sql", 3.0, "hours", per_day).minutes, 180)
            self.assertEqual(page.request_from_form("sql", 45.0, "minutes", per_day).minutes, 45)
        days = page.request_from_form("sql", 3.0, "days", 3.0)
        self.assertEqual((days.days, days.minutes_per_day, days.minutes), (3, 180, 540))
        default = page.request_from_form("sql", 3.0, "days", None)
        self.assertEqual(default.minutes_per_day, settings.PLAN_HOURS_PER_DAY * 60)


class Page(unittest.TestCase):
    def setUp(self):
        self.at = AppTest.from_file(str(PAGE), default_timeout=120).run()
        self.assertFalse(self.at.exception, self.at.exception)

    def totals(self):
        return [c.value for c in self.at.caption if "in total" in c.value]

    def test_hours_is_the_default_and_hides_hours_a_day(self):
        self.assertEqual(self.at.selectbox(key="plan_unit").value, "hours")
        self.assertEqual([n.label for n in self.at.number_input], ["Time"])
        self.assertEqual(self.at.number_input[0].value, 3.0)
        self.assertEqual(self.totals(), [])

    def test_days_shows_hours_a_day_and_the_total_at_once(self):
        self.at.selectbox(key="plan_unit").set_value("days").run()
        self.assertEqual([n.label for n in self.at.number_input], ["Time", settings.PLAN_FORM_HOURS_PER_DAY_LABEL])
        self.assertEqual(self.totals(), ["3 days × 2 hours a day = 6 hours in total"])
        self.at.number_input(key="plan_hours_per_day").set_value(1.5).run()
        self.assertEqual(self.totals(), ["3 days × 1.5 hours a day = 4.5 hours in total"])

    def test_minutes_are_whole_numbers_and_hide_hours_a_day(self):
        self.at.selectbox(key="plan_unit").set_value("minutes").run()
        self.assertEqual([n.label for n in self.at.number_input], ["Time"])
        self.assertEqual(self.at.number_input[0].value, 45)
        self.assertIsInstance(self.at.number_input[0].value, int)

    def test_formats_show_no_trailing_zeros(self):
        source = PAGE.read_text(encoding="utf-8")
        self.assertIn('format="%d" if whole else "%g"', source)
        self.assertNotIn("st.form(", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
