"""
Session-only chat history (author, 2026-12-08; settings CHAT_HISTORY_*). Display and session state only: no retrieval or model logic.

The chat in use lives where it always has: st.session_state["messages"] (what the page shows) and st.session_state["conversation"]
(the follow-up memory sent to the model, src/core/conversation.py). This module adds:
- "chat_id": the number of the chat in use, and "chat_next_id";
- "recent_chats": the chats kept in this browser session, each {"id", "title", "messages", "conversation", "widgets"}.
"New chat" keeps the chat being left (if it has a message); opening a kept chat puts ITS messages and conversation objects back, so it
continues exactly where it stopped; the x removes one. At most settings.CHAT_HISTORY_MAX are kept.

Nothing is written anywhere: the chats are Python objects in Streamlit's in-memory session state, which a page reload or closing the
tab discards. Uploaded files are not part of a chat (they stay st.session_state["uploads"], the session's files).

A quiz or plan card in a chat keeps its state in session state under its card key (card_key), which includes the chat number so two
chats never share one. Streamlit forgets the value of a widget that is not drawn, so a quiz's unsent choices and typed answers
(the widgets "<card key>..._q<n>") are copied into the chat when it is left and put back when it is reopened.
The state functions take the state mapping as an argument (st.session_state in the app, a plain dict in the tests).
"""

import re
from collections.abc import MutableMapping

import streamlit as st

from config import settings
from src.app import ui
from src.core.conversation import Conversation

# A quiz card's radio / text box (quiz_view: key f"{card}_q{n}"), also inside a plan's checkpoint quiz. Buttons are never stored:
# Streamlit refuses to set a button's value.
_ANSWER_WIDGET = re.compile(r"_q\d+$")


def ensure(state: MutableMapping) -> None:
    """Start the session's first chat if there is none yet; keep whatever is there."""
    state.setdefault("messages", [])
    state.setdefault("conversation", Conversation())
    state.setdefault("recent_chats", [])
    if "chat_id" not in state:
        state["chat_next_id"] = state.get("chat_next_id", 1)
        state["chat_id"] = _next_id(state)


def _next_id(state: MutableMapping) -> int:
    number = state.get("chat_next_id", 1)
    state["chat_next_id"] = number + 1
    return number


def current_id(state: MutableMapping) -> int:
    return state["chat_id"]


def card_key(state: MutableMapping, kind: str, n: int) -> str:
    """The session-state key of a quiz or plan card: unique per chat ("quiz_c2_5"), so reopening a chat shows its own cards."""
    return f"{kind}_c{state['chat_id']}_{n}"


def _shorten(text: str) -> str:
    text = " ".join(text.split())
    limit = settings.CHAT_HISTORY_TITLE_CHARS
    if len(text) <= limit:
        return text
    cut = text[:limit + 1].rsplit(" ", 1)[0] if " " in text[:limit + 1] else text[:limit]
    return cut.rstrip(" ,.;:-") + "…"


def title_of(messages: list[dict]) -> str:
    """The chat's first question (shortened); a chat that so far has only files is titled by their names."""
    for message in messages:
        if message.get("role") == "user" and (message.get("content") or "").strip():
            return _shorten(message["content"])
    names = [f["name"] for m in messages if m.get("role") == "user" for f in m.get("files") or []]
    return _shorten(settings.CHAT_HISTORY_FILES_TITLE.format(names=", ".join(names))) if names else settings.CHAT_HISTORY_UNTITLED


def _entry(state: MutableMapping, chat: int) -> dict | None:
    return next((e for e in state["recent_chats"] if e["id"] == chat), None)


def _card_prefixes(chat: int) -> tuple[str, ...]:
    return f"quiz_c{chat}_", f"plan_c{chat}_"


def _save_current(state: MutableMapping, keep: int | None = None) -> None:
    """Keep the chat in use (if it has a message) in recent_chats, with its unsent quiz answers; then drop the oldest chats over
    the limit, never the chat in use and never `keep` (the one being opened)."""
    if not state["messages"]:
        return
    chat = state["chat_id"]
    widgets = {k: v for k, v in list(state.items())
               if isinstance(k, str) and k.startswith(_card_prefixes(chat)) and _ANSWER_WIDGET.search(k)}
    entry = _entry(state, chat)
    if entry is None:
        entry = {"id": chat}
        state["recent_chats"].append(entry)
    entry.update(title=title_of(state["messages"]), messages=state["messages"], conversation=state["conversation"],
                 widgets=widgets)
    while len(state["recent_chats"]) > settings.CHAT_HISTORY_MAX:
        protected = {keep, state["chat_id"]}
        oldest = min((e for e in state["recent_chats"] if e["id"] not in protected), key=lambda e: e["id"], default=None)
        if oldest is None:
            break
        state["recent_chats"].remove(oldest)


def _start_empty(state: MutableMapping) -> None:
    state["messages"] = []
    state["conversation"] = Conversation()
    state["chat_id"] = _next_id(state)


def new_chat(state: MutableMapping) -> None:
    """New chat: keep the chat being left, then start an empty one (the caller clears the uploads, as before)."""
    _save_current(state)
    _start_empty(state)


def stop_answer(state: MutableMapping) -> None:
    """Stop: put a note where the answer would have been. Marked failed, so a stopped plan question can be asked again; it is not in
    the conversation memory. Nothing is added when the answer was already saved."""
    messages = state["messages"]
    if messages and (messages[-1]["role"] == "user" or "upload_lines" in messages[-1]):
        messages.append({"role": "assistant", "content": settings.UI_STOPPED_NOTE, "failed": True, "stopped": True})


def open_chat(state: MutableMapping, chat: int) -> None:
    """Reopen a kept chat exactly as it was; the chat being left is kept first."""
    entry = _entry(state, chat)
    if entry is None or chat == state["chat_id"]:
        return
    _save_current(state, keep=chat)
    state["messages"] = entry["messages"]
    state["conversation"] = entry["conversation"]
    state["chat_id"] = chat
    for key, value in entry.get("widgets", {}).items():
        state.setdefault(key, value)


def remove_chat(state: MutableMapping, chat: int) -> None:
    """The x: forget a kept chat. Removing the chat in use leaves an empty chat (the session's files stay)."""
    entry = _entry(state, chat)
    if entry is not None:
        state["recent_chats"].remove(entry)
    if chat == state["chat_id"]:
        _start_empty(state)


def listing(state: MutableMapping) -> list[dict]:
    """The kept chats, newest first, each with "current" (it is the chat in use)."""
    return [{**e, "current": e["id"] == state["chat_id"]} for e in sorted(state["recent_chats"], key=lambda e: -e["id"])]


# ---------------------------------------------------------------- the sidebar list (Chat page only)

def _md(text: str) -> str:
    """A typed question shown as a button label (Markdown), with the characters that would format it escaped."""
    return re.sub(r"([\\`*_\[\]<>#|~$])", r"\\\1", text)


def sidebar_list() -> None:
    """Under "New chat": the kept chats (newest first, the current one marked by its row, ui_chatrow_current, styled in theme.css;
    no tooltip, which covered the row above it), each with an x, and the note that they last only until a reload. Drawn only when
    there is a kept chat."""
    state = st.session_state
    chats = listing(state)
    if not settings.CHAT_HISTORY_ENABLED or not chats:
        return
    with st.container(key="ui_recent_chats"):
        ui.section(settings.CHAT_HISTORY_LABEL)
        for chat in chats:
            row = "ui_chatrow_current" if chat["current"] else f"ui_chatrow_{chat['id']}"
            with st.container(key=row, horizontal=True, vertical_alignment="center", gap=None):
                st.button(_md(chat["title"]), key=f"ui_chatopen_{chat['id']}", type="tertiary", width="stretch",
                          icon=":material/chat_bubble:", on_click=open_chat, args=(state, chat["id"]))
                st.button(settings.CHAT_HISTORY_REMOVE_LABEL.format(title=_md(chat["title"])), key=f"ui_chatremove_{chat['id']}",
                          type="tertiary", on_click=remove_chat, args=(state, chat["id"]))
        st.caption(settings.CHAT_HISTORY_NOTE)
