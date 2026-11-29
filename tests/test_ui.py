"""
Offline tests of the frontend redesign (2026-11-28): the design tokens and their contrast, the Streamlit theme file, the self-hosted
fonts, the CSS builder, the starter prompts, and the chat page's new display paths (hero, starters, typing indicator, Listen
placeholder). Display only: the real retrieval runs, the local model's stream is faked, no cloud call is made.

Run from the project root:  venv\\Scripts\\python tests\\test_ui.py
"""

import os
import re
import sys
import tomllib
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"

from streamlit.testing.v1 import AppTest  # noqa: E402

from config import settings  # noqa: E402
from src.app import assets, styles, ui  # noqa: E402
from src.core import intent, llm  # noqa: E402

APP = str(ROOT / "src" / "app" / "app.py")
CONFIG = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
T = settings.UI_TOKENS


def luminance(hex_colour: str) -> float:
    channels = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast(a: str, b: str) -> float:
    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


class Tokens(unittest.TestCase):
    def test_every_listed_text_pair_meets_wcag_aa(self):
        for fg, bg in settings.UI_CONTRAST_PAIRS:
            self.assertGreaterEqual(contrast(T[fg], T[bg]), 4.5, f"{fg} on {bg}: {contrast(T[fg], T[bg]):.2f}")

    def test_gold_on_ivory_is_known_to_fail_and_is_not_listed(self):
        self.assertLess(contrast(T["gold"], T["bubble"]), 3.0)      # the dark-mode bubble is ivory
        self.assertNotIn(("gold", "bubble"), settings.UI_CONTRAST_PAIRS)

    def test_tokens_are_hex_colours(self):
        for tokens in (T, settings.UI_TOKENS_LIGHT):
            for name, value in tokens.items():
                self.assertRegex(value, r"^#[0-9A-Fa-f]{6}$", name)


class LightMode(unittest.TestCase):
    """The light design behind the sidebar's Dark mode switch (author's request, 2026-11-28)."""
    L = settings.UI_TOKENS_LIGHT

    def test_same_tokens_as_dark_mode(self):
        self.assertEqual(set(self.L), set(T))
        self.assertEqual(set(settings.UI_SHADOWS["light"]), set(settings.UI_SHADOWS["dark"]))

    def test_every_listed_text_pair_meets_wcag_aa(self):
        for fg, bg in settings.UI_CONTRAST_PAIRS:
            self.assertGreaterEqual(contrast(self.L[fg], self.L[bg]), 4.5, f"{fg} on {bg}: {contrast(self.L[fg], self.L[bg]):.2f}")

    def test_alerts_and_coloured_text_meet_wcag_aa(self):
        for kind, (background, text) in settings.UI_ALERTS_LIGHT.items():
            self.assertGreaterEqual(contrast(text, background), 4.5, kind)
            self.assertGreaterEqual(contrast(text, self.L["bg"]), 4.5, f"{kind} text on the page")

    def test_light_css_only_in_light_mode(self):
        light, dark = styles.design_css(True, mode="light"), styles.design_css(True, mode="dark")
        marker = "Light mode (the sidebar's"
        self.assertIn(marker, light)
        self.assertNotIn(marker, dark)
        self.assertIn(f"--ui-bg: {self.L['bg']};", light)
        self.assertIn(f"--ui-bg: {T['bg']};", dark)
        for kind in ("info", "success", "warning", "error"):
            self.assertIn(settings.UI_ALERTS_LIGHT[kind][0], light)

    def test_no_dark_bold_rule_in_light_mode(self):
        self.assertEqual(styles.dark_bold_css("light"), "")

    def test_base_css_has_no_hard_coded_dark_surfaces(self):
        """Every colour in theme.css comes from a token, so the same rules work on ivory (the gold tints are shared on purpose)."""
        css = styles.THEME_CSS.read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"rgba\((?:12|20|22|30|242), ", css), [])
        self.assertNotIn("--ui-ivory", css)


class ThemeFile(unittest.TestCase):
    """.streamlit/config.toml must use the same colours as settings.UI_TOKENS."""

    def test_theme_matches_the_tokens(self):
        theme = CONFIG["theme"]
        self.assertEqual(theme["base"], "dark")
        pairs = {"primaryColor": "gold", "backgroundColor": "bg", "secondaryBackgroundColor": "surface", "textColor": "text",
                 "borderColor": "border", "linkColor": "gold-hi"}
        for key, token in pairs.items():
            self.assertEqual(theme[key].upper(), T[token].upper(), key)
        self.assertEqual(theme["sidebar"]["backgroundColor"].upper(), T["sidebar"].upper())

    def test_alert_and_coloured_text_meet_wcag_aa(self):
        theme = CONFIG["theme"]
        for colour in ("blue", "green", "yellow", "orange", "red", "violet", "gray"):
            text, background = theme[f"{colour}TextColor"], theme[f"{colour}BackgroundColor"]
            self.assertGreaterEqual(contrast(text, background), 4.5, colour)
            self.assertGreaterEqual(contrast(text, T["bg"]), 4.5, f"{colour} text on the page")    # :orange[...] captions

    def test_default_navigation_hidden_and_static_serving_on(self):
        self.assertFalse(CONFIG["client"]["showSidebarNavigation"])
        self.assertTrue(CONFIG["server"]["enableStaticServing"])

    def test_every_font_file_exists_with_its_licence(self):
        fonts = ROOT / "src" / "app" / "static" / "fonts"
        for face in CONFIG["theme"]["fontFaces"]:
            path = ROOT / "src" / "app" / face["url"].removeprefix("app/")
            self.assertTrue(path.exists(), path)
            self.assertEqual(path.read_bytes()[:4], b"wOF2", path.name)
        for family in ("Inter", "InstrumentSerif", "JetBrainsMono"):
            self.assertIn("SIL OPEN FONT LICENSE", (fonts / f"OFL-{family}.txt").read_text(encoding="utf-8"))

    def test_favicon_exists(self):
        self.assertTrue(Path(ui.PAGE_ICON).exists())


class Css(unittest.TestCase):
    def test_tokens_and_rules_are_in_one_style_block(self):
        css = styles.design_css(True)
        self.assertTrue(css.startswith("<style>") and css.endswith("</style>"))
        for name, value in T.items():
            self.assertIn(f"--ui-{name}: {value};", css)
        self.assertIn("--ui-emblem: url(\"data:image/svg+xml", css)

    def test_reduced_motion_stops_every_animation(self):
        css = styles.design_css(True)
        block = css[css.index("@media (prefers-reduced-motion: reduce)"):]
        self.assertIn("animation-duration: .001ms !important", block)
        self.assertIn("transition-duration: .001ms !important", block)

    def test_coming_soon_switch_removes_the_microphone_slot(self):
        self.assertIn("--ui-mic", styles.design_css(True))
        self.assertIn("stChatInputSubmitButton\"]::before", styles.design_css(True))
        self.assertNotIn("stChatInputSubmitButton\"]::before", styles.design_css(False))

    def test_no_inline_svg_in_html_components(self):
        """st.html strips inline <svg> (seen 2026-11-28), so artwork goes through CSS url() values only."""
        source = (ROOT / "src" / "app" / "ui.py").read_text(encoding="utf-8")
        self.assertNotIn("<svg", source)
        self.assertIn("<svg", assets.emblem_svg())

    def test_values_in_html_are_escaped(self):
        self.assertIn("&lt;b&gt;", ui.typing_html("<b>"))


class Starters(unittest.TestCase):
    """Each starter prompt goes down an existing path (no model call): retrieval above the threshold, the quiz, the planner."""

    @classmethod
    def setUpClass(cls):
        from src.core.rag import RagPipeline
        cls.pipeline = RagPipeline()

    def test_each_starter_routes_as_recorded(self):
        expected = {"Compare": "question_heuristic", "Explain": "question_heuristic", "Quiz me": "quiz", "Plan": "study_plan"}
        with mock.patch.object(intent, "classify", side_effect=AssertionError("starters never need the classifier")):
            for kicker, prompt, _ in settings.UI_STARTERS:
                route = intent.route(prompt, clean=self.pipeline.search_text)
                self.assertEqual(route.path, expected[kicker], prompt)
                if route.path == "question_heuristic":
                    self.assertGreaterEqual(self.pipeline._top_score(prompt), settings.SIMILARITY_THRESHOLD, prompt)


class ChatPage(unittest.TestCase):
    """The real chat page and retrieval, the local model's stream faked (it cites the first retrieved chunk)."""

    def setUp(self):
        def fake_stream(question, chunks, model=None, **kwargs):
            text = f"OLAP is for analysis [{chunks[0].chunk_id}]."
            for i in range(0, len(text), 5):
                yield text[i:i + 5]
        for p in (mock.patch.object(llm, "stream_generate", fake_stream),
                  mock.patch.object(llm, "check_backend", lambda model: (True, "fake backend")),
                  mock.patch.object(llm, "_send_openai", side_effect=AssertionError("no cloud call in this test")),
                  mock.patch.object(llm, "_send_google", side_effect=AssertionError("no cloud call in this test"))):
            p.start()
            self.addCleanup(p.stop)
        self.at = AppTest.from_file(APP, default_timeout=180).run()
        self.assertFalse(self.at.exception, self.at.exception)
        self.at.selectbox[0].set_value(settings.DEV_LLM_MODEL).run()

    def starter_buttons(self):
        return [b for b in self.at.button if b.key and b.key.startswith("ui_starter_")]

    def test_empty_chat_shows_four_starters_and_no_messages(self):
        self.assertEqual(len(self.starter_buttons()), len(settings.UI_STARTERS))
        self.assertEqual(len(self.at.chat_message), 0)

    def test_streamed_answer_is_shown_once_with_numbered_citations(self):
        """Regression (2026-11-28): a typing placeholder in the stream's container left the raw streamed answer (with chunk IDs)
        under the renumbered one."""
        self.at.chat_input[0].set_value("What is OLAP?").run()
        self.assertFalse(self.at.exception, self.at.exception)
        message = self.at.chat_message[-1]
        texts = [m.value for m in message.markdown]
        self.assertEqual(texts[0], "OLAP is for analysis [1].")
        self.assertFalse([t for t in texts if re.search(r"analysis \[S0\d-\d{4}\]", t)], texts)    # the raw streamed version
        self.assertEqual(sum(t.startswith("OLAP is for analysis") for t in texts), 1, texts)
        self.assertEqual(self.starter_buttons(), [], "the starters leave once the chat has a message")

    def test_listen_placeholder_is_disabled_and_survives_a_rerun(self):
        self.at.chat_input[0].set_value("What is OLAP?").run()
        listen = [b for b in self.at.button if b.label == settings.UI_LISTEN_LABEL]
        self.assertEqual(len(listen), 1)
        self.assertTrue(listen[0].disabled)
        self.at.run()
        self.assertEqual(len([b for b in self.at.button if b.label == settings.UI_LISTEN_LABEL]), 1)

    def test_fixed_reply_has_no_listen_placeholder(self):
        self.at.chat_input[0].set_value("hi").run()
        self.assertFalse([b for b in self.at.button if b.label == settings.UI_LISTEN_LABEL])

    def test_a_starter_is_sent_as_if_typed(self):
        compare = next(b for b in self.starter_buttons() if "OLAP and OLTP" in b.label)
        compare.click().run()
        self.assertFalse(self.at.exception, self.at.exception)
        self.assertEqual(self.at.chat_message[0].markdown[0].value, settings.UI_STARTERS[0][1])
        self.assertEqual(len(self.at.chat_message), 2)

    def switch(self):
        return next(t for t in self.at.toggle if t.label == settings.UI_THEME_TOGGLE_LABEL)

    def test_dark_mode_switch_starts_on_and_turns_the_light_design_on(self):
        self.assertTrue(self.switch().value)
        with mock.patch.object(styles, "design_css", wraps=styles.design_css) as css:
            self.switch().set_value(False).run()
        self.assertFalse(self.at.exception, self.at.exception)
        self.assertFalse(self.at.session_state["ui_dark"])
        self.assertEqual(css.call_args.kwargs.get("mode"), "light")
        self.at.run()                                     # the choice survives a rerun
        self.assertFalse(self.switch().value)
        self.switch().set_value(True).run()
        self.assertTrue(self.at.session_state["ui_dark"])

    def test_the_switch_is_on_every_page(self):
        for page in ("1_Study_plan.py", "2_Quiz.py", "3_Model_comparison.py"):
            at = AppTest.from_file(str(ROOT / "src" / "app" / "pages" / page), default_timeout=180).run()
            self.assertFalse(at.exception, (page, at.exception))
            self.assertEqual([t.label for t in at.toggle], [settings.UI_THEME_TOGGLE_LABEL], page)

    def test_no_placeholders_when_switched_off(self):
        with mock.patch.object(settings, "UI_COMING_SOON", False):
            self.at.chat_input[0].set_value("What is OLAP?").run()
        self.assertFalse([b for b in self.at.button if b.label == settings.UI_LISTEN_LABEL])


if __name__ == "__main__":
    unittest.main(verbosity=1)
