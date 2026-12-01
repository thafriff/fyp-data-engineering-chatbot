"""
Offline tests of the "Topics & sources" page (src/app/pages/4_Topics_and_sources.py) and its read-only data (src/core/catalog.py).

- the catalog: nine topic cards and seven source cards whose counts add up to the knowledge base, sections in reading order, the
  plain-text search;
- every example question routes to retrieval and reaches it at TOPICS_EXAMPLE_MIN_SCORE or above (the real embedding model, no LLM),
  and a click opens it in Chat through the same pending_question path as the starter cards;
- the page in all four views, with every network connection refused and every model call made to fail: it must not need either;
- the page and the catalog never import the model, retrieval or upload code, and never open a file for writing.

Run from the project root:  venv\\Scripts\\python tests\\test_topics_page.py
"""

import builtins
import os
import re
import socket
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
from src.core import catalog, intent, llm  # noqa: E402

PAGE = ROOT / "src" / "app" / "pages" / "4_Topics_and_sources.py"
APP = str(ROOT / "src" / "app" / "app.py")
EXAMPLES = [(topic, q) for topic, questions in settings.TOPIC_EXAMPLES.items() for q in questions]


def no_network():
    """Refuse every outgoing connection and DNS lookup, except the loopback address the test runner itself may use."""
    real_connect, real_lookup = socket.socket.connect, socket.getaddrinfo

    def connect(sock, address, *args):
        host = address[0] if isinstance(address, tuple) else address
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise AssertionError(f"network connection attempted: {address}")
        return real_connect(sock, address, *args)

    def lookup(host, *args, **kwargs):
        if host not in ("127.0.0.1", "::1", "localhost", None):
            raise AssertionError(f"DNS lookup attempted: {host}")
        return real_lookup(host, *args, **kwargs)

    return [mock.patch.object(socket.socket, "connect", connect), mock.patch.object(socket, "getaddrinfo", lookup)]


def no_model_calls():
    fail = AssertionError("a model was called")
    return [mock.patch.object(llm, name, side_effect=fail)
            for name in ("_send_openai", "_send_google", "stream_generate", "cloud_complete", "generate")
            if hasattr(llm, name)] + [mock.patch.object(intent, "classify", side_effect=fail)]


class Catalog(unittest.TestCase):
    def test_topic_cards_cover_every_part_once(self):
        cards = catalog.topic_cards()
        self.assertEqual([c["topic"] for c in cards], list(settings.TOPICS) + [settings.TOPIC_OTHER_LABEL])
        self.assertEqual(sum(c["parts"] for c in cards), len(catalog.chunks()))
        for card in cards:
            self.assertEqual(sum(card["difficulty"].values()), card["parts"], card["topic"])
            self.assertEqual(sum(n for _, _, n in card["sources"]), card["parts"], card["topic"])
            self.assertTrue(0 < len(card["keywords"]) <= settings.TOPICS_KEYWORDS_SHOWN, card["topic"])
            self.assertEqual(len(card["examples"]), 3, card["topic"])
            self.assertTrue(card["plain"], card["topic"])

    def test_source_cards_have_licence_link_and_attribution(self):
        cards = catalog.source_cards()
        self.assertEqual([c["id"] for c in cards], list(settings.SOURCES))
        self.assertEqual(sum(c["parts"] for c in cards), len(catalog.chunks()))
        for card in cards:
            self.assertTrue(card["url"].startswith("https://"), card["id"])
            for field in ("licence", "part", "attribution", "short"):
                self.assertTrue(card[field], (card["id"], field))
            self.assertTrue(card["types"] and card["sections"] > 0, card["id"])
        self.assertIn("Code", next(c for c in cards if c["id"] == "S06")["types"])

    def test_sections_in_reading_order_and_their_parts(self):
        rows = catalog.chunks()
        first = rows[0]
        self.assertEqual(catalog.sections(first["source_id"])[0], first["section"])
        parts = catalog.section_chunks(first["source_id"], first["section"])
        self.assertEqual(parts[0]["chunk_id"], first["chunk_id"])
        self.assertTrue(all(p["section"] == first["section"] for p in parts))
        self.assertEqual(sum(len(catalog.section_chunks("S07", s)) for s in catalog.sections("S07")),
                         sum(r["source_id"] == "S07" for r in rows))

    def test_search_matches_titles_and_keywords_as_plain_text(self):
        self.assertEqual(catalog.search("   "), [])
        hits = catalog.search("STAR schema")
        self.assertTrue(hits)
        for hit in hits:
            rows = catalog.section_chunks(hit["source_id"], hit["section"])
            self.assertEqual(hit["parts"], len(rows))
            text = " ".join([hit["section"]] + [k for r in rows for k in r.get("keywords") or []]).lower()
            self.assertIn("star schema", text)
        self.assertLessEqual(len(catalog.search("data")), settings.TOPICS_SEARCH_MAX_RESULTS)
        self.assertEqual(catalog.search("zzqx no such words"), [])


class ExampleQuestions(unittest.TestCase):
    """Like the starter cards: every example goes to retrieval (not small talk, a quiz, a plan or coach mode) and its top chunk is at
    TOPICS_EXAMPLE_MIN_SCORE or above, a margin over SIMILARITY_THRESHOLD, so it is answered rather than given the fallback."""

    @classmethod
    def setUpClass(cls):
        from src.core.rag import RagPipeline
        cls.pipeline = RagPipeline()

    def test_every_example_routes_to_retrieval(self):
        for topic, question in EXAMPLES:
            route = intent.route(question, use_classifier=False)
            self.assertEqual(route.path, "question_heuristic", (topic, question, route.path))

    def test_every_example_reaches_retrieval_above_the_margin(self):
        self.assertGreater(settings.TOPICS_EXAMPLE_MIN_SCORE, settings.SIMILARITY_THRESHOLD)
        for topic, question in EXAMPLES:
            top = self.pipeline.retriever.retrieve(self.pipeline.search_text(question))[0]
            self.assertGreaterEqual(top.score, settings.TOPICS_EXAMPLE_MIN_SCORE, (topic, question, round(top.score, 3)))


class Page(unittest.TestCase):
    """The page itself (AppTest), with no network and every model call made to fail."""

    def setUp(self):
        for p in no_network() + no_model_calls():
            p.start()
            self.addCleanup(p.stop)
        self.at = AppTest.from_file(str(PAGE), default_timeout=120).run()
        self.assertFalse(self.at.exception, self.at.exception)

    def html(self):
        return [h.proto.body for h in self.at.get("html")]

    def show(self, view):
        self.at.session_state["topics_view"] = view
        self.at.run()
        self.assertFalse(self.at.exception, (view, self.at.exception))

    def test_topics_view_has_nine_cards_and_every_example_as_a_button(self):
        titles = [re.search(r'class="ui-card-title">([^<]+)<', h).group(1) for h in self.html() if 'class="ui-card-title"' in h]
        self.assertEqual([t.replace("&amp;", "&") for t in titles], list(settings.TOPICS) + [settings.TOPIC_OTHER_LABEL])
        labels = [b.label for b in self.at.button if b.key and b.key.startswith("topics_ask_")]
        self.assertEqual(labels, [q for _, q in EXAMPLES])
        self.assertTrue(any(settings.TOPICS_NOT_COVERED_TITLE in h for h in self.html()))

    def test_sources_view_has_seven_cards_with_links(self):
        self.show("Sources")
        cards = [h for h in self.html() if 'class="ui-facts"' in h]
        self.assertEqual(len(cards), len(settings.SOURCES))
        for sid, info in settings.TOPICS_SOURCE_INFO.items():
            self.assertTrue(any(f'href="{info["url"]}"' in h and 'rel="noopener noreferrer"' in h for h in cards), sid)

    def test_browse_shows_a_section_with_the_answer_label(self):
        self.show("Browse")
        first = catalog.chunks()[0]
        self.assertEqual(self.at.selectbox[0].value, first["source_id"])
        self.assertEqual(self.at.selectbox[1].value, first["section"])
        self.assertTrue(any(m.value.startswith(f"**[{first['chunk_id']}]** {first['source_name']} · ") for m in self.at.markdown))
        self.at.selectbox[0].set_value("S07").run()           # a new source starts at its first section
        self.assertEqual(self.at.selectbox[1].value, catalog.sections("S07")[0])

    def test_search_then_open_shows_the_section_in_browse(self):
        self.show("Search")
        self.at.text_input[0].set_value("star schema").run()
        opens = [b for b in self.at.button if b.key and b.key.startswith("topics_open_")]
        self.assertTrue(opens)
        hit = catalog.search("star schema")[0]
        opens[0].click().run()
        self.assertFalse(self.at.exception, self.at.exception)
        self.assertEqual(self.at.session_state["topics_view"], "Browse")
        self.assertEqual((self.at.selectbox[0].value, self.at.selectbox[1].value), (hit["source_id"], hit["section"]))

    def test_an_example_click_queues_it_for_the_chat(self):
        topic, question = EXAMPLES[0]
        next(b for b in self.at.button if b.label == question).click().run()
        self.assertFalse(self.at.exception, self.at.exception)
        self.assertEqual(self.at.session_state["pending_question"], question)

    def test_no_file_is_opened_for_writing(self):
        real_open = builtins.open

        def guarded(file, mode="r", *args, **kwargs):
            if any(flag in str(mode) for flag in "wax+"):
                raise AssertionError(f"opened for writing: {file}")
            return real_open(file, mode, *args, **kwargs)

        with mock.patch.object(builtins, "open", guarded):
            for view in settings.TOPICS_PAGE_VIEWS:
                self.show(view)


class ExampleInChat(unittest.TestCase):
    def test_a_queued_example_is_answered_from_retrieval_in_the_chat(self):
        """The chat page picks the queued question up exactly as it does a starter card's (pending_question)."""
        def fake_stream(question, chunks, model=None, **kwargs):
            yield f"An answer [{chunks[0].chunk_id}]."

        with mock.patch.object(llm, "stream_generate", fake_stream), \
                mock.patch.object(llm, "check_backend", lambda model: (True, "fake backend")), \
                mock.patch.object(intent, "classify", side_effect=AssertionError("no classifier for a question")):
            at = AppTest.from_file(APP, default_timeout=240).run()
            at.selectbox[0].set_value(settings.DEV_LLM_MODEL).run()
            question = settings.TOPIC_EXAMPLES["Data Warehousing"][0]
            at.session_state["pending_question"] = question
            at.run()
        self.assertFalse(at.exception, at.exception)
        user, answer = at.session_state["messages"][:2]
        self.assertEqual(user, {"role": "user", "content": question})
        self.assertFalse(answer["used_fallback"])
        self.assertTrue(answer["sources"])


class Isolation(unittest.TestCase):
    def test_page_and_catalog_never_import_model_retrieval_or_upload_code(self):
        banned = re.compile(r"^\s*(?:from|import)\s+[\w.]*\b(?:llm|rag|retriever|uploads|attachments|faiss|sentence_transformers|"
                            r"requests|openai|anthropic|google)\b|from src\.core import .*\b(?:llm|rag|retriever|uploads)\b", re.M)
        for path in (PAGE, ROOT / "src" / "core" / "catalog.py"):
            self.assertIsNone(banned.search(path.read_text(encoding="utf-8")), path.name)

    def test_the_page_is_in_the_navigation(self):
        self.assertIn(("pages/4_Topics_and_sources.py", settings.TOPICS_PAGE_TITLE, settings.TOPICS_PAGE_ICON), settings.UI_NAV)


if __name__ == "__main__":
    unittest.main(verbosity=1)
