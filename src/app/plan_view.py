"""
The study plan card (feature A), shown in the chat and on the Study plan page. Display only: the plan is built in src/core/study_plan.py.

A header (the topic, the time budget and the number of sessions), then the sessions on a timeline. Each session: its time, goal,
sub-topics (real section titles, under "Read:") with where to read them (source and pages, or section, the source name linking to
its free online copy) and a collapsed "Read this part" with the excerpts themselves (licence-gated; 2026-12-08), the suggested questions as buttons (a click sends the question to the chat),
a quiz checkpoint (feature B, on the chunks of the sessions since the last checkpoint) and the break. Then "If you have more time", a
Markdown download and the Sources list. The card's state lives in st.session_state under its key. The look is in src/app/theme.css
(the ui-plan-head block and the st-key-ui_plan_sessions* timeline).
"""

import html
import re
from collections.abc import Callable

import streamlit as st

from config import settings
from src.app import excerpts, quiz_view, ui
from src.app.shared import show_cited_sources, source_label
from src.core import study_plan

MORE_TIME_SHOWN = 10
ASKED = "plan_asked"             # session state: (card key, session number, question) of a click not answered yet
JUMP = "plan_jump"               # session state: the chat message to scroll to (an asked question clicked on the Study plan page)
SPOT = "plan_spot"               # session state: (card key, session number) of the last question clicked in a plan


def _budget(plan: dict) -> str:
    if plan["mode"] == "days":
        hours = plan["minutes_per_day"] / 60
        assumed = "" if plan["per_day_given"] else " (assumed; say \"3 hours a day\" to change it)"
        return f"{study_plan.plural(plan['days'], 'day')} × {hours:g} h a day{assumed}"
    return f"{plan['budget_minutes']} minutes"


def numbering(plan: dict) -> dict:
    """The plan's citations numbered in order of first appearance, in the shape show_cited_sources expects."""
    ordered = list(dict.fromkeys(i for s in plan["sessions"] for item in s["items"] for i in item["chunk_ids"]))
    return {"cited_ids": ordered, "outside_set": [], "malformed": []}


def compact_ranges(numbers) -> str:
    """Whole numbers as short runs: [1, 2, 3, 5, 7, 8] -> "1-3, 5, 7-8"."""
    runs: list[list[int]] = []
    for n in sorted(set(numbers)):
        if runs and n == runs[-1][1] + 1:
            runs[-1][1] = n
        else:
            runs.append([n, n])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


def _pages_text(pages: list[int]) -> str:
    """"p. 412", "pp. 410-418", "pp. 410-412, 430"; more than PLAN_WHERE_MAX_PAGE_RUNS runs collapse to first-last."""
    pages = sorted(set(pages))
    if len(pages) == 1:
        return f"p. {pages[0]}"
    text = compact_ranges(pages)
    if text.count(",") + 1 > settings.PLAN_WHERE_MAX_PAGE_RUNS:
        text = f"{pages[0]}-{pages[-1]}"
    return f"pp. {text}"


def _md(text: str) -> str:
    """A source name or section shown inside Markdown, with the characters that would format it escaped."""
    return re.sub(r"([\\`*_\[\]<>#|~$])", r"\\\1", text)


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (text or "").lower()))


def _parent_path(section: str, title: str) -> str:
    """Where a sub-topic sits in a source without pages: its section path without the part that repeats the sub-topic's own title,
    at most PLAN_WHERE_MAX_SECTION_LEVELS levels ("03-data-warehouse › Data Warehouse and BigQuery"), each level cut to
    PLAN_WHERE_MAX_LEVEL_CHARS. Empty when the section is the title itself (nothing more to say)."""
    levels = [p.strip() for p in section.split(">") if p.strip()]
    if levels and title and title in _norm(levels[-1]):
        levels = levels[:-1]
    cut = settings.PLAN_WHERE_MAX_LEVEL_CHARS
    levels = [p if len(p) <= cut else p[:cut].rsplit(" ", 1)[0].rstrip(" ,.;:-—") + "…"
              for p in levels[:settings.PLAN_WHERE_MAX_SECTION_LEVELS]]
    return " › ".join(levels)


_TXT_PART = re.compile("^" + re.escape(settings.UPLOAD_TXT_SECTION).replace(r"\{n\}", r"\d+") + "$")


def _numbered_part(chunk: dict) -> bool:
    """A text upload's chunk is labelled only by its number ("part 2"): not a section worth naming."""
    return chunk.get("source_type") == "upload" and bool(_TXT_PART.match(chunk.get("section") or ""))


def source_info(chunk: dict) -> dict | None:
    """The source log entry (settings.TOPICS_SOURCE_INFO) of a course chunk, from its ID ("S04-0210" -> S04); None for an upload."""
    if chunk.get("source_type") == "upload":
        return None
    return settings.TOPICS_SOURCE_INFO.get(str(chunk.get("chunk_id", "")).split("-", 1)[0])


def _linked(name: str, chunk: dict) -> str:
    """A source name as a Markdown link to its free online copy, or plain (escaped) when it has none (an upload)."""
    info = source_info(chunk)
    return f"[{_md(name)}]({info['url']})" if info and info.get("url") else _md(name)


def text_allowed(chunk: dict) -> bool:
    """Whether a chunk's text may be shown in "Read this part": always for the student's own upload; for the course only for the
    sources in settings.PLAN_READ_TEXT_SOURCES (the licence gate)."""
    if chunk.get("source_type") == "upload":
        return True
    return str(chunk.get("chunk_id", "")).split("-", 1)[0] in settings.PLAN_READ_TEXT_SOURCES


def where_to_read(item: dict, by_id: dict, numbers: dict, link: bool = False) -> str:
    """Where to read a sub-topic, instead of a long list of citation numbers (display only, 2026-12-08): per source, its name and
    page range ("OpenStax - Introduction to Computer Science · pp. 410-418"); a source without pages (the wiki, the course notes, a
    Markdown upload) gives its section path when that says more than the sub-topic's own title; a source with neither gets the
    citation numbers as compact runs ("[1-14]"), which match the numbered Sources list under the plan. With link=True a course
    source's name links to its free online copy (settings.TOPICS_SOURCE_INFO); an upload never does."""
    ids = [c for c in item.get("chunk_ids", []) if c in by_id]
    if not ids:
        return ""
    by_source: dict[str, list[dict]] = {}
    for c in ids:
        src = by_id[c]
        name = src.get("file") if src.get("source_type") == "upload" else src.get("source_name")
        by_source.setdefault(name or "", []).append({**src, "chunk_id": c})
    parts, unplaced = [], []
    title = _norm(item.get("title", ""))
    for name, chunks in by_source.items():
        shown_name = _linked(name, chunks[0]) if link else _md(name)
        pages = [c["page"] for c in chunks if isinstance(c.get("page"), int)]
        if pages:
            text = _pages_text(pages)
            # A file plan's "Part 2: pages 6-10" already names its pages: the file name is enough.
            parts.append(shown_name if text.split(" ", 1)[1] in item.get("title", "") else f"{shown_name} · {text}")
            continue
        sections = list(dict.fromkeys(p for c in chunks if not _numbered_part(c) and (p := _parent_path(c.get("section") or "", title))))
        if sections:
            more = f" (+{len(sections) - 1} more)" if len(sections) > 1 else ""
            parts.append(f"{shown_name} · {_md(sections[0])}{more}")
        else:
            parts.append(shown_name)
            unplaced += [c["chunk_id"] for c in chunks]
    shown = parts[:settings.PLAN_WHERE_MAX_SOURCES]
    if len(parts) > len(shown):
        shown.append(f"+{len(parts) - len(shown)} more")
    text = "; ".join(p for p in shown if p)
    if unplaced:
        text += f" [{compact_ranges(numbers[c] for c in unplaced if c in numbers)}]"
    return text


def _read_this_part(item: dict, by_id: dict, numbers: dict) -> None:
    """A collapsed "Read this part" under a sub-topic: the excerpts it was built from (its own chunk IDs, in citation order), each
    under its number, source, section and page, then one licence line per source. A course source outside the licence gate
    (settings.PLAN_READ_TEXT_SOURCES) shows only a link to its free online copy; an upload shows the student's own text."""
    ids = sorted((c for c in dict.fromkeys(item.get("chunk_ids", [])) if c in by_id), key=lambda c: numbers.get(c, 0))
    if not ids:
        return
    with st.expander(settings.PLAN_READ_EXPANDER):
        long_part = len(ids) > settings.UI_SOURCES_SCROLL_AFTER
        box = st.container(height=settings.UI_SOURCES_SCROLL_HEIGHT) if long_part else st.container()
        hidden, licences, uploads = [], {}, []
        for c in ids:
            src = {**by_id[c], "chunk_id": c}
            number = f"[{numbers[c]}] " if c in numbers else ""
            info = source_info(src)
            label = _md(source_label(src))
            if info:                          # the source name leads to the original, on every passage
                label = label.replace(_md(src["source_name"]), _linked(src["source_name"], src), 1)
            box.markdown(f"**{number.strip()}** {label}" if number else label)
            if not text_allowed(src):
                hidden.append(info)
                continue
            excerpts.show_excerpt(box, src, numbers.get(c))     # Markdown formatted, PDF text plain, code as code
            if info:                          # a licence line only for a source whose text was shown
                licences[info["short"]] = info
            elif src.get("file") and src["file"] not in uploads:
                uploads.append(src["file"])
        for info in {i["short"]: i for i in hidden if i}.values():
            box.caption(settings.PLAN_READ_HIDDEN_NOTE.format(link=f"[{_md(info['short'])}]({info['url']})"))
        for info in licences.values():
            box.caption(settings.PLAN_READ_LICENCE.format(attribution=_md(info["attribution"])))
        for name in uploads:
            box.caption(settings.PLAN_READ_UPLOAD_NOTE.format(file=_md(name)))


def checkpoint_chunks(plan: dict, n: int) -> tuple[str, list[str]]:
    """The sub-topic titles and chunk IDs of the sessions since the previous checkpoint, up to session n (most relevant first)."""
    sessions = plan["sessions"]
    start = max((s["n"] for s in sessions if s["checkpoint"] and s["n"] < n), default=0)
    covered = [s for s in sessions if start < s["n"] <= n]
    items = [i for s in covered for i in s["items"] if not i.get("review")]
    if not items:                                      # a review-only checkpoint quizzes the whole plan
        items = [i for s in sessions for i in s["items"] if not i.get("review")]
    titles = ", ".join(dict.fromkeys(i["title"] for i in items))
    return titles, list(dict.fromkeys(c for i in items for c in i["chunk_ids"]))


def anchor(key: str, session: int) -> str:
    """The page anchor of a session's "Ask the chatbot" questions, for the chat's way back (back_link)."""
    return "plan-" + re.sub(r"[^a-z0-9]+", "-", f"{key}-s{session}".lower())


def _ask_from(ask: Callable[[str], None], question: str, key: str, session: int) -> None:
    """A clicked question: remember which session it came from, then send it."""
    st.session_state[SPOT] = (key, session)
    st.session_state[ASKED] = (key, session, question)
    ask(question)


def message_anchor(index: int) -> str:
    """The page anchor of a chat message that asked a plan's question."""
    return f"plan-answer-{index}"


def asked_at(messages: list[dict], key: str, question: str) -> int | None:
    """Where this plan's question was asked in the chat: the index of the student's message (the answer follows it), or None when it was
    not asked yet, its answer failed, or its chat is not the open one. A question clicked just now counts already, so its colour does
    not wait for the next click."""
    for index, message in enumerate(messages):
        step = message.get("plan_step")
        if step and not message.get("failed") and (step[0], step[2]) == (key, question) and index:
            return index - 1
    clicked = st.session_state.get(ASKED)
    return len(messages) if clicked and (clicked[0], clicked[2]) == (key, question) else None


def message_spot(messages: list[dict], index: int) -> None:
    """Inside the student's message: the place an asked question leads to, and the scroll itself when it was clicked on the Study plan
    page."""
    if index + 1 < len(messages) and messages[index + 1].get("plan_step"):
        st.html(f'<span id="{message_anchor(index)}" class="ui-plan-spot ui-msg-spot"></span>')
    if st.session_state.get(JUMP) == index:
        del st.session_state[JUMP]
        st.session_state["plan_jumps"] = st.session_state.get("plan_jumps", 0) + 1
        ui.open_here(f"plan-jump-{st.session_state['plan_jumps']}")


def _question(question: str, key: str, session: int, number: int, ask: Callable[[str], None], messages: list[dict]) -> None:
    """One "Ask the chatbot" question. Not asked yet: a button that asks it. Already asked in this chat (author, 2026-12-23): coloured
    with a tick, and it leads to the question and its answer instead of asking again."""
    index, widget = asked_at(messages, key, question), f"{key}_s{session}_q{number}"
    if index is None:
        st.button(question, key=widget, on_click=_ask_from, args=(ask, question, key, session), icon=":material/forum:")
    elif _plan_of((key,), messages)[1]:        # the plan is in the chat too: a plain page link, no rerun
        st.html(f'<a class="ui-plan-asked" href="#{message_anchor(index)}" target="_self" title="{settings.UI_PLAN_ASKED_HELP}">'
                f'<span aria-hidden="true">✓</span><span>{html.escape(question)}</span></a>')
    else:                                      # the Study plan page: open the chat at that message
        with st.container(key=f"ui_plan_asked_{widget}"):
            if st.button(question, key=f"{widget}_asked", icon=":material/check:", help=settings.UI_PLAN_ASKED_HELP):
                st.session_state[JUMP] = index
                st.session_state[SPOT] = (key, session)
                st.session_state["plan_return"] = True
                st.switch_page("app.py")


def _way_back(key: str, session: int) -> str:
    """The link to a session of a plan in this chat."""
    return f'<a class="ui-plan-link" href="#{anchor(key, session)}" target="_self">↑ {settings.UI_PLAN_BACK_LABEL}</a>'


def back_link(messages: list[dict]) -> str | None:
    """The link back to the study plan in this chat (author, 2026-12-22: a clicked question goes to the bottom, and a long plan had to be
    scrolled back to), or None when the chat has no plan or ends with it. It leads to the session whose question was clicked last, else to the first
    session with questions of the newest plan. A plain page link: it works without a rerun, also while an answer is being written."""
    plans = {m["plan_key"]: m["plan"] for m in messages if m.get("plan")}
    if not plans or messages[-1].get("plan"):      # just made: the student is at the plan (author, 2026-12-23)
        return None
    key, session = st.session_state.get(SPOT) or (None, None)
    if key not in plans:
        key = list(plans)[-1]
        asked = study_plan.distinct_questions(plans[key])
        session = next((s["n"] for s in plans[key]["sessions"] if asked[s["n"]]), None)
    if session is None:
        return None
    return _way_back(key, session)


def take_step(question: str | None) -> tuple | None:
    """The plan step (card key, session, question) that this message answers, or None when it was not clicked in a plan."""
    asked = st.session_state.pop(ASKED, None)
    return asked if asked and question == asked[2] else None


def _plan_of(step: tuple, messages: list[dict]) -> tuple[dict | None, bool]:
    """(the plan a step belongs to, True when it is in this chat): a plan card in the chat, or the Study plan page's current plan."""
    for message in messages:
        if message.get("plan") and message["plan_key"] == step[0]:
            return message["plan"], True
    page = st.session_state.get("plan_page") or {}
    return (page["plan"], False) if page.get("plan") and page.get("key") == step[0] else (None, False)


def next_question(plan: dict, question: str, asked: Callable[[str], bool] = lambda q: False) -> tuple[int, str] | None:
    """(session, question) after this one, in the order the plan shows them, also into the next session, leaving out the ones already
    asked; None after the last."""
    ordered = [(n, q) for n, questions in study_plan.distinct_questions(plan).items() for q in questions]
    place = next((i for i, (_, q) in enumerate(ordered) if q == question), None)
    return next((step for step in ordered[place + 1:] if not asked(step[1])), None) if place is not None else None


def has_step(messages: list[dict]) -> bool:
    """True when the newest message shows the plan buttons (show_step), so the pinned way back is not needed."""
    step = messages[-1].get("plan_step") if messages else None
    return bool(step) and _plan_of(step, messages)[0] is not None


def leave_step(slot, step: tuple, messages: list[dict]) -> None:
    """A new question arrives: the answer that was the newest gives up its "Next question" button and keeps the way back."""
    slot.empty()
    if _plan_of(step, messages)[1]:
        slot.html(_way_back(step[0], step[1]))


def show_step(step: tuple | None, messages: list[dict], index: int, ask: Callable[[str], None], newest: bool = True) -> None:
    """Under the answer to a plan's question (author, 2026-12-22): the plan's next question as a button, and the way back to the plan.
    An older answer (newest False) has the way back only: an asked question in the plan leads there. Nothing when the plan is gone (a
    new plan was made, or the chat was removed)."""
    plan, in_chat = _plan_of(step, messages) if step else (None, False)
    if plan is None:
        return
    key, session, question = step
    with st.container(key=f"ui_planq_step_{index}"):
        following = next_question(plan, question, lambda q: asked_at(messages, key, q) is not None) if newest else None
        if following:
            st.button(settings.UI_PLAN_NEXT_LABEL.format(question=following[1]), key=f"plan_next_{index}", icon=":material/arrow_forward:",
                      on_click=_ask_from, args=(ask, following[1], key, following[0]))
        elif newest:
            st.caption(settings.UI_PLAN_LAST_NOTE)
        if in_chat:                            # the plan is higher up on this page: a plain page link, no rerun
            st.html(_way_back(key, session))
        elif st.button(settings.UI_PLAN_BACK_LABEL, key=f"plan_back_{index}", icon=":material/arrow_back:"):
            st.switch_page(settings.UI_PLAN_BACK_PAGE)


def render(plan: dict, sources: list[dict], key: str, make_quiz: Callable[..., dict],
           ask: Callable[[str], None]) -> None:
    """The whole card. make_quiz(titles, chunk_ids, run) returns {"quiz": ..., "sources": ...} or {"error": ...}; ask(question) sends a
    suggested question to the chat."""
    numbers = {cid: n for n, cid in enumerate(numbering(plan)["cited_ids"], 1)}
    by_id = {src["chunk_id"]: src for src in sources}
    questions = study_plan.distinct_questions(plan)        # a question is offered in one session only
    sessions = len(plan["sessions"])
    title = plan.get("card_title") or plan["topic"]        # card_title: a plan from the student's file
    ui.plan_header(title, (_budget(plan), f"{sessions} session{'s' if sessions != 1 else ''}",
                           f"up to {settings.PLAN_SESSION_MINUTES} min each"))
    if plan.get("note"):
        st.caption(plan["note"])
    with st.container(key=f"ui_plan_sessions_{key}"):
        for s in plan["sessions"]:
            day = f"Day {s['day']} · " if s["day"] else ""
            st.markdown(f"#### {day}Session {s['n']} · {s['minutes']} min")
            if s["goal"]:
                st.markdown(s["goal"])
            if s["items"]:
                st.caption(settings.PLAN_READ_LABEL)
            for item in s["items"]:
                cont = " (continued)" if item.get("continued") else ""
                where = where_to_read(item, by_id, numbers, link=True)
                st.markdown(f"- {item['title']}{cont} · {item['minutes']} min" + (f" · {where}" if where else ""))
                _read_this_part(item, by_id, numbers)
            if questions[s["n"]]:
                st.caption(f'<span id="{anchor(key, s["n"])}" class="ui-plan-spot"></span>Ask the chatbot:', unsafe_allow_html=True)
                with st.container(key=f"ui_planq_{key}_s{s['n']}"):       # left-aligned, also when a question wraps
                    for i, question in enumerate(questions[s["n"]]):
                        _question(question, key, s["n"], i, ask, st.session_state.get("messages", []))
            if s["checkpoint"]:
                _checkpoint(plan, s["n"], key, make_quiz)
            if s["break_after"]:
                st.caption(settings.UI_PLAN_BREAK.format(minutes=s["break_after"]))
    if plan["more_time"]:
        with st.expander(f"If you have more time · {study_plan.plural(len(plan['more_time']), 'more section')}"):
            for m in plan["more_time"][:MORE_TIME_SHOWN]:
                st.markdown(f"- {m['title']}")
            if len(plan["more_time"]) > MORE_TIME_SHOWN:
                st.caption(f"... and {len(plan['more_time']) - MORE_TIME_SHOWN} more.")
    slug = re.sub(r"[^a-z0-9]+", "_", plan["topic"].lower()).strip("_") or "topic"
    st.download_button("Download plan (.md)", study_plan.to_markdown(plan), file_name=f"study_plan_{slug}.md",
                       mime="text/markdown", key=f"{key}_download", icon=":material/download:")
    show_cited_sources(sources, numbering(plan))


def _checkpoint(plan: dict, n: int, key: str, make_quiz: Callable[..., dict]) -> None:
    """A quiz checkpoint: a button, then the quiz card (made once and kept in session state)."""
    state_key = f"{key}_cp{n}"
    made = st.session_state.get(state_key)
    if made is None:
        if st.button("Quiz checkpoint", key=f"{key}_cpbtn{n}", icon=":material/quiz:"):
            titles, chunk_ids = checkpoint_chunks(plan, n)
            slot = st.empty()
            # Stop needs no note here: the checkpoint button simply comes back.
            st.session_state[state_key] = make_quiz(titles, chunk_ids, lambda call: ui.stoppable(
                call, slot, lambda: None, settings.UI_PLAN_CHECKPOINT_WAITING))
            slot.empty()
            st.rerun()
        return
    if made.get("error"):
        st.error(ui.plain(made["error"]))
    else:
        quiz_view.render(made["quiz"], made["sources"], f"{state_key}_quiz")
