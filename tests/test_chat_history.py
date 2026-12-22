"""
Offline tests for the session-only chat history (author, 2026-12-08; src/app/chat_history.py, settings CHAT_HISTORY_*).

Written BEFORE the feature code. What must hold:
- "New chat" keeps the chat being left (if it has a message) and lists it, newest first, titled by its first question (shortened);
- clicking a listed chat reopens it exactly as it was (messages, sources, the follow-up memory, unsent quiz answers) and the current
  chat is marked;
- a follow-up after reopening uses THAT chat's history, not the history of the chat just left;
- at most CHAT_HISTORY_MAX chats are kept (the oldest goes, never the one being opened); the x removes one;
- nothing is written to disk, a database or the browser's storage: a new browser session (a reload) has no chats.
Two layers: the state functions on a plain dict, then the real chat page in AppTest (real retrieval, the local model's stream faked,
no cloud call).

Run from the project root:  venv\\Scripts\\python tests\\test_chat_history.py
"""

import builtins
import inspect
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
os.environ["HF_HUB_OFFLINE"] = "1"

from streamlit.testing.v1 import AppTest  # noqa: E402

from config import settings  # noqa: E402
from src.app import chat_history  # noqa: E402
from src.core import llm  # noqa: E402
from src.core.conversation import Conversation, Exchange  # noqa: E402

APP = str(ROOT / "src" / "app" / "app.py")


def fresh() -> dict:
    state: dict = {}
    chat_history.ensure(state)
    return state


def say(state: dict, question: str, answer: str = "An answer [S01-0001].") -> None:
    """One answered exchange in the current chat, as app.py stores it."""
    state["messages"].append({"role": "user", "content": question})
    state["messages"].append({"role": "assistant", "content": answer, "sources": [{"chunk_id": "S01-0001"}]})
    state["conversation"].exchanges.append(Exchange(question=question, topic_text=question, chunk_ids=["S01-0001"],
                                                    answer=answer))


class State(unittest.TestCase):
    def test_ensure_starts_an_empty_chat_with_no_history(self):
        state = fresh()
        self.assertEqual(state["messages"], [])
        self.assertIsInstance(state["conversation"], Conversation)
        self.assertEqual(chat_history.listing(state), [])

    def test_ensure_keeps_what_is_there(self):
        state = fresh()
        say(state, "What is OLAP?")
        messages, conversation = state["messages"], state["conversation"]
        chat_history.ensure(state)
        self.assertIs(state["messages"], messages)
        self.assertIs(state["conversation"], conversation)

    def test_new_chat_keeps_the_old_one_with_its_first_question_as_title(self):
        state = fresh()
        say(state, "What is OLAP?")
        say(state, "and OLTP?")
        old_messages, old_conversation = state["messages"], state["conversation"]
        chat_history.new_chat(state)
        self.assertEqual(state["messages"], [])
        self.assertIsNot(state["conversation"], old_conversation)
        self.assertEqual(state["conversation"].exchanges, [])
        [entry] = chat_history.listing(state)
        self.assertEqual(entry["title"], "What is OLAP?")
        self.assertFalse(entry["current"])
        self.assertIs(entry["messages"], old_messages)

    def test_an_empty_chat_is_not_kept(self):
        state = fresh()
        chat_history.new_chat(state)
        chat_history.new_chat(state)
        self.assertEqual(chat_history.listing(state), [])

    def test_newest_first(self):
        state = fresh()
        for question in ("first question", "second question", "third question"):
            say(state, question)
            chat_history.new_chat(state)
        self.assertEqual([e["title"] for e in chat_history.listing(state)],
                         ["third question", "second question", "first question"])

    def test_title_is_shortened_at_a_word(self):
        long = "can you please explain the difference between a data lake and a data warehouse in simple words"
        title = chat_history.title_of([{"role": "user", "content": long}])
        self.assertLessEqual(len(title), settings.CHAT_HISTORY_TITLE_CHARS + 1)
        self.assertTrue(title.endswith("…"))
        self.assertTrue(long.startswith(title[:-1].rstrip()))
        self.assertFalse(title[:-1].endswith(" "))
        self.assertEqual(chat_history.title_of([{"role": "user", "content": "  what   is\nOLAP?  "}]), "what is OLAP?")

    def test_title_of_a_chat_that_began_with_files_only(self):
        messages = [{"role": "user", "content": "", "files": [{"name": "notes.pdf", "size": 10}]},
                    {"role": "assistant", "content": "", "upload_lines": []},
                    {"role": "user", "content": "summarise my notes"}]
        self.assertEqual(chat_history.title_of(messages), "summarise my notes")
        self.assertEqual(chat_history.title_of(messages[:2]), settings.CHAT_HISTORY_FILES_TITLE.format(names="notes.pdf"))
        self.assertEqual(chat_history.title_of([]), settings.CHAT_HISTORY_UNTITLED)

    def test_reopen_restores_the_chat_exactly(self):
        state = fresh()
        say(state, "What is OLAP?")
        olap_messages, olap_conversation = state["messages"], state["conversation"]
        snapshot = [dict(m) for m in olap_messages]
        chat_history.new_chat(state)
        say(state, "What is Kafka?")
        olap_id = chat_history.listing(state)[0]["id"]
        chat_history.open_chat(state, olap_id)
        self.assertIs(state["messages"], olap_messages)
        self.assertIs(state["conversation"], olap_conversation)
        self.assertEqual(state["messages"], snapshot)
        self.assertEqual([e.question for e in state["conversation"].exchanges], ["What is OLAP?"])
        listed = chat_history.listing(state)
        self.assertEqual([e["title"] for e in listed], ["What is Kafka?", "What is OLAP?"], "the chat left is kept too")
        self.assertEqual([e["current"] for e in listed], [False, True], "the reopened chat is marked current")

    def test_continuing_a_reopened_chat_keeps_its_new_messages(self):
        state = fresh()
        say(state, "What is OLAP?")
        chat_history.new_chat(state)
        olap_id = chat_history.listing(state)[0]["id"]
        chat_history.open_chat(state, olap_id)
        say(state, "explain it simpler")
        chat_history.new_chat(state)
        [entry] = chat_history.listing(state)
        self.assertEqual(len(entry["messages"]), 4)
        self.assertEqual([e.question for e in entry["conversation"].exchanges], ["What is OLAP?", "explain it simpler"])
        self.assertEqual(entry["title"], "What is OLAP?", "the title stays the first question")

    def test_opening_the_current_chat_changes_nothing(self):
        state = fresh()
        say(state, "What is OLAP?")
        chat_history.new_chat(state)
        olap_id = chat_history.listing(state)[0]["id"]
        chat_history.open_chat(state, olap_id)
        messages = state["messages"]
        chat_history.open_chat(state, olap_id)
        self.assertIs(state["messages"], messages)
        self.assertEqual(len(chat_history.listing(state)), 1)

    def test_opening_an_unknown_chat_changes_nothing(self):
        state = fresh()
        say(state, "What is OLAP?")
        messages = state["messages"]
        chat_history.open_chat(state, 999)
        self.assertIs(state["messages"], messages)

    def test_at_most_ten_kept_and_the_oldest_goes(self):
        state = fresh()
        for n in range(settings.CHAT_HISTORY_MAX + 2):
            say(state, f"question {n}")
            chat_history.new_chat(state)
        titles = [e["title"] for e in chat_history.listing(state)]
        self.assertEqual(len(titles), settings.CHAT_HISTORY_MAX)
        self.assertEqual(titles[0], f"question {settings.CHAT_HISTORY_MAX + 1}")
        self.assertNotIn("question 0", titles)
        self.assertNotIn("question 1", titles)

    def test_the_chat_being_opened_is_never_the_one_dropped(self):
        state = fresh()
        for n in range(settings.CHAT_HISTORY_MAX):
            say(state, f"question {n}")
            chat_history.new_chat(state)
        oldest = chat_history.listing(state)[-1]
        self.assertEqual(oldest["title"], "question 0")
        say(state, "an eleventh chat")               # the current chat is not kept yet: opening the oldest keeps it (11 > 10)
        chat_history.open_chat(state, oldest["id"])
        listed = chat_history.listing(state)
        self.assertEqual(len(listed), settings.CHAT_HISTORY_MAX)
        self.assertIn("question 0", [e["title"] for e in listed])
        self.assertIn("an eleventh chat", [e["title"] for e in listed])
        self.assertNotIn("question 1", [e["title"] for e in listed], "the oldest OTHER chat went")
        self.assertEqual(state["messages"][0]["content"], "question 0")

    def test_remove_drops_one_chat(self):
        state = fresh()
        for question in ("first question", "second question"):
            say(state, question)
            chat_history.new_chat(state)
        first = next(e for e in chat_history.listing(state) if e["title"] == "first question")
        chat_history.remove_chat(state, first["id"])
        self.assertEqual([e["title"] for e in chat_history.listing(state)], ["second question"])

    def test_removing_the_current_chat_starts_an_empty_one(self):
        state = fresh()
        say(state, "What is OLAP?")
        chat_history.new_chat(state)
        olap_id = chat_history.listing(state)[0]["id"]
        chat_history.open_chat(state, olap_id)
        uploads = object()
        state["uploads"] = uploads
        chat_history.remove_chat(state, olap_id)
        self.assertEqual(chat_history.listing(state), [])
        self.assertEqual(state["messages"], [])
        self.assertEqual(state["conversation"].exchanges, [])
        self.assertIs(state["uploads"], uploads, "uploads are the session's files, not part of a chat")
        self.assertNotEqual(chat_history.current_id(state), olap_id)

    def test_new_chat_and_open_do_not_touch_uploads(self):
        state = fresh()
        uploads = object()
        state["uploads"] = uploads
        say(state, "What is OLAP?")
        chat_history.new_chat(state)
        chat_history.open_chat(state, chat_history.listing(state)[0]["id"])
        self.assertIs(state["uploads"], uploads)

    def test_card_keys_differ_between_chats(self):
        """A quiz or plan card keeps its state under its key: two chats must never share one (quiz_3 in both would mix them)."""
        state = fresh()
        first = chat_history.card_key(state, "quiz", 3)
        say(state, "x")
        chat_history.new_chat(state)
        second = chat_history.card_key(state, "quiz", 3)
        self.assertNotEqual(first, second)
        self.assertTrue(first.startswith("quiz_") and second.startswith("quiz_"))
        self.assertNotEqual(chat_history.card_key(state, "plan", 3), second)

    def test_unsent_quiz_answers_come_back_with_the_chat(self):
        """Streamlit forgets the value of a widget that is not drawn, so a chat's quiz choices are kept with the chat."""
        state = fresh()
        key = chat_history.card_key(state, "quiz", 1)
        state["messages"].append({"role": "user", "content": "quiz me on kafka"})
        state["messages"].append({"role": "assistant", "content": "Quiz: kafka", "quiz": {}, "quiz_key": key})
        state[f"{key}_q0"] = "B"
        state[f"{key}_q2"] = "my short answer"
        state[f"{key}_self0_yes"] = True                  # a button: never put back (Streamlit refuses to set a button)
        chat_history.new_chat(state)
        for name in (f"{key}_q0", f"{key}_q2", f"{key}_self0_yes"):
            state.pop(name, None)                         # what Streamlit does to widgets that are no longer drawn
        chat_history.open_chat(state, chat_history.listing(state)[0]["id"])
        self.assertEqual(state[f"{key}_q0"], "B")
        self.assertEqual(state[f"{key}_q2"], "my short answer")
        self.assertNotIn(f"{key}_self0_yes", state)

    def test_no_storage_in_the_code(self):
        """Nothing written to disk, a database, cookies, the URL or the browser's storage."""
        source = inspect.getsource(chat_history)
        for banned in ("open(", "sqlite", "pickle", "json.dump", "localStorage", "sessionStorage", "query_params", "cookies",
                       "components.html", "st.html(\"<script", "write_text", "write_bytes"):
            self.assertNotIn(banned, source, banned)


class ChatPage(unittest.TestCase):
    """The real chat page: the sidebar list, reopening, the follow-up history, the x, and a reload."""

    def setUp(self):
        self.histories: list[list[str]] = []          # per model call: the earlier user turns the model was sent

        def fake_stream(question, chunks, model=None, transform=None, **kwargs):
            messages = [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": question}]
            if transform:
                messages = transform(messages)
            self.histories.append([m["content"] for m in messages[1:-1] if m["role"] == "user"])
            text = f"Answer about {question} [{chunks[0].chunk_id}]."
            for i in range(0, len(text), 7):
                yield text[i:i + 7]
        for p in (mock.patch.object(settings, "SHOW_DEV_INFO", True),      # these tests read the technical lines (Developer mode)
                  mock.patch.object(llm, "stream_generate", fake_stream),
                  mock.patch.object(llm, "check_backend", lambda model: (True, "fake backend")),
                  mock.patch.object(llm, "_send_openai", side_effect=AssertionError("no cloud call in this test")),
                  mock.patch.object(llm, "_send_google", side_effect=AssertionError("no cloud call in this test"))):
            p.start()
            self.addCleanup(p.stop)
        self.at = AppTest.from_file(APP, default_timeout=180).run()
        self.assertFalse(self.at.exception, self.at.exception)
        self.at.selectbox[0].set_value(settings.DEV_LLM_MODEL).run()

    def ask(self, text):
        self.at.chat_input[0].set_value(text).run()
        self.assertFalse(self.at.exception, self.at.exception)

    def click(self, label):
        next(b for b in self.at.button if b.label == label).click().run()
        self.assertFalse(self.at.exception, self.at.exception)

    def chat_buttons(self):
        return [b for b in self.at.sidebar.button if b.key and b.key.startswith("ui_chatopen_")]

    def remove_buttons(self):
        return [b for b in self.at.sidebar.button if b.key and b.key.startswith("ui_chatremove_")]

    def notes(self):
        return [c.value for c in self.at.sidebar.caption]

    def test_no_list_until_a_chat_is_kept(self):
        self.assertEqual(self.chat_buttons(), [])
        self.assertNotIn(settings.CHAT_HISTORY_NOTE, self.notes())
        self.click(settings.DEV_UI_NEW_CHAT_LABEL)       # an empty chat is not kept
        self.assertEqual(self.chat_buttons(), [])

    def test_new_chat_keeps_the_old_one_and_reopen_restores_it(self):
        self.ask("What is OLAP?")
        before = [m.value for m in self.at.chat_message[-1].markdown]
        self.click(settings.DEV_UI_NEW_CHAT_LABEL)
        self.assertEqual(len(self.at.chat_message), 0, "the new chat is empty")
        self.assertEqual([b.label for b in self.chat_buttons()], ["What is OLAP?"])
        self.assertIn(settings.CHAT_HISTORY_NOTE, self.notes())
        self.ask("What is a star schema?")
        self.assertEqual([b.label for b in self.chat_buttons()], ["What is OLAP?"], "the chat in use is listed once it is left")
        self.click("What is OLAP?")
        self.assertEqual(len(self.at.chat_message), 2)
        self.assertEqual(self.at.chat_message[0].markdown[0].value, "What is OLAP?")
        self.assertEqual([m.value for m in self.at.chat_message[-1].markdown], before, "the answer as it was")
        self.assertEqual([b.label for b in self.chat_buttons()], ["What is a star schema?", "What is OLAP?"])
        current = [e["title"] for e in chat_history.listing(self.at.session_state) if e["current"]]
        self.assertEqual(current, ["What is OLAP?"], "the current chat is marked (its row is ui_chatrow_current)")

    def test_follow_up_after_reopening_uses_that_chats_history(self):
        self.ask("What is OLAP?")
        self.click(settings.DEV_UI_NEW_CHAT_LABEL)
        self.ask("What is a star schema?")
        self.click("What is OLAP?")
        self.histories.clear()
        self.ask("can you give an example of it")
        self.assertEqual(self.histories, [["What is OLAP?"]], "the reopened chat's question, not the star schema one")
        self.assertIn(settings.DEV_UI_FOLLOWUP_NOTE, [c.value for c in self.at.chat_message[-1].caption])
        self.click(settings.DEV_UI_NEW_CHAT_LABEL)
        self.click("What is a star schema?")
        self.histories.clear()
        self.ask("can you give an example of it")
        self.assertEqual(self.histories, [["What is a star schema?"]])

    def test_x_removes_a_chat(self):
        self.ask("What is OLAP?")
        self.click(settings.DEV_UI_NEW_CHAT_LABEL)
        self.ask("What is a star schema?")
        self.click(settings.DEV_UI_NEW_CHAT_LABEL)
        labels = [b.label for b in self.remove_buttons()]
        self.assertEqual(labels, [settings.CHAT_HISTORY_REMOVE_LABEL.format(title=t)
                                  for t in ("What is a star schema?", "What is OLAP?")])
        self.click(settings.CHAT_HISTORY_REMOVE_LABEL.format(title="What is OLAP?"))
        self.assertEqual([b.label for b in self.chat_buttons()], ["What is a star schema?"])
        self.click(settings.CHAT_HISTORY_REMOVE_LABEL.format(title="What is a star schema?"))
        self.assertEqual(self.chat_buttons(), [])
        self.assertNotIn(settings.CHAT_HISTORY_NOTE, self.notes(), "no list, no note")

    def test_a_reload_has_no_chats_and_nothing_is_written(self):
        real_open = builtins.open

        def read_only_open(file, mode="r", *args, **kwargs):
            if any(flag in mode for flag in "wax+"):
                raise AssertionError(f"chat history opened {file!r} for writing")
            return real_open(file, mode, *args, **kwargs)

        with tempfile.TemporaryDirectory() as watched:
            with mock.patch.object(builtins, "open", read_only_open), mock.patch.object(tempfile, "tempdir", watched):
                self.ask("What is OLAP?")
                self.click(settings.DEV_UI_NEW_CHAT_LABEL)
                self.ask("What is a star schema?")
                self.click("What is OLAP?")
                self.assertEqual(len(self.chat_buttons()), 2)
            self.assertEqual(os.listdir(watched), [])
        reloaded = AppTest.from_file(APP, default_timeout=180).run()     # a reload = a new browser session
        self.assertFalse(reloaded.exception, reloaded.exception)
        self.assertEqual([b for b in reloaded.sidebar.button if b.key and b.key.startswith("ui_chatopen_")], [])
        self.assertEqual(len(reloaded.chat_message), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
