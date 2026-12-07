"""
The quiz card (feature B), shown in the chat and on the Quiz page. Display only: the quiz is written and checked in src/core/quiz.py.

Before the student answers: each question in its own card with a "Question 1 of 3 · Multiple choice" label, the options as tiles (a
radio button per multiple-choice item, a text box for the short answer) and a "Check answers" button. After: the score first, then each
multiple-choice answer marked by code (a tick or a cross, never colour alone), the short answer's model answer and key points with two
self-mark buttons, every explanation with its citations renumbered as in chat, and the Sources list. Sources stay hidden until the
student has answered, because they would give the answers away. The card's state lives in st.session_state under its own key, so a
rerun keeps the answers. The look is in src/app/theme.css (the st-key-ui_quiz*, ui_qitem* and ui_score* containers).
"""

import re
from html import escape

import streamlit as st

from config import settings
from src.app.shared import show_cited_sources, show_retrieved
from src.core import citations
from src.core import quiz as quiz_rules

_SEPARATOR = "\n␞\n"      # joins the explanations for one renumbering pass, then splits them again


def renumbered_explanations(quiz: dict) -> tuple[list[str], citations.CitationCheck]:
    """The explanations with their chunk IDs numbered [1], [2] ... across the whole quiz, and the citation check behind it."""
    check = citations.check(_SEPARATOR.join(item["explanation"] for item in quiz["items"]), quiz["chunk_ids"])
    return check.text.split(_SEPARATOR), check


def _state(key: str) -> dict:
    return st.session_state.setdefault(key, {"submitted": False, "answers": {}, "self_marks": {}})


def _question(quiz: dict, n: int) -> None:
    """The question's label ("Question 1 of 3 · Multiple choice") and its text."""
    item = quiz["items"][n]
    kicker = settings.UI_QUIZ_KICKER.format(n=n + 1, total=len(quiz["items"]), kind=settings.UI_QUIZ_KINDS[item["type"]])
    st.html(f'<p class="ui-q-kicker">{escape(kicker)}</p>')
    st.markdown(f"**{item['question']}**")


def _ask(quiz: dict, key: str) -> None:
    """The unanswered card: one form, submitted once."""
    state = _state(key)
    with st.form(f"{key}_form", border=False):
        for n, item in enumerate(quiz["items"]):
            with st.container(border=True, key=f"ui_qitem_{key}_{n}"):
                _question(quiz, n)
                if item["type"] == "mcq":
                    st.radio("Choose one", list(quiz_rules.LETTERS), index=None, key=f"{key}_q{n}", label_visibility="collapsed",
                             format_func=lambda letter, options=item["options"]: f"{letter}. {options[letter]}")
                else:
                    st.text_area("Your answer", key=f"{key}_q{n}", label_visibility="collapsed",
                                 placeholder="Write your answer, then compare it with the model answer.")
        if st.form_submit_button(settings.QUIZ_CHECK_LABEL, type="primary", icon=":material/task_alt:"):
            state["answers"] = {n: st.session_state.get(f"{key}_q{n}") for n in range(len(quiz["items"]))}
            state["submitted"] = True
            st.rerun()


def _summary(quiz: dict, marks: dict, state: dict) -> str:
    """The score line shown above the marked answers."""
    summary = f"**Multiple choice: {sum(marks.values())} of {len(marks)} correct.**"
    shorts = [n for n, item in enumerate(quiz["items"]) if item["type"] == "short"]
    if shorts:
        marked = [state["self_marks"].get(n) for n in shorts]
        summary += (" Short answer: mark it yourself below." if None in marked
                    else f" Short answer: {sum(marked)} of {len(marked)} self-marked as right.")
    return summary


def _reveal(quiz: dict, sources: list[dict], key: str) -> None:
    """The answered card: the score, marks, model answers, explanations and sources."""
    state = _state(key)
    explanations, check = renumbered_explanations(quiz)
    marks = quiz_rules.mark(quiz, state["answers"])
    yes, no = settings.QUIZ_SELF_MARK_LABELS
    with st.container(border=True, key=f"ui_score_{key}"):
        st.markdown(_summary(quiz, marks, state))
    for n, item in enumerate(quiz["items"]):
        with st.container(border=True, key=f"ui_qitem_{key}_{n}"):
            _question(quiz, n)
            given = state["answers"].get(n)
            if item["type"] == "mcq":
                right = f"{item['correct']}. {item['options'][item['correct']]}"
                if given is None:
                    st.warning(f"No answer chosen. Correct answer: {right}", icon=":material/help:")
                elif marks[n]:
                    st.success(f"Correct: {right}", icon=":material/check_circle:")
                else:
                    st.error(f"Your answer: {given}. {item['options'][given]} · Correct answer: {right}", icon=":material/cancel:")
            else:
                st.caption("Your answer")
                st.text(given or "(no answer)")
                st.info(f"Model answer: {item['answer']}", icon=":material/lightbulb:")
                st.markdown("Key points: " + "; ".join(item["key_points"]))
                mark = state["self_marks"].get(n)
                if mark is None:
                    left, right_col = st.columns(2)
                    if left.button(yes, key=f"{key}_self{n}_yes", icon=":material/thumb_up:", width="stretch"):
                        state["self_marks"][n] = True
                        st.rerun()
                    if right_col.button(no, key=f"{key}_self{n}_no", icon=":material/replay:", width="stretch"):
                        state["self_marks"][n] = False
                        st.rerun()
                else:
                    st.caption(f"You marked this: {yes if mark else no}")
            st.caption(explanations[n])
    show_cited_sources(sources, check.to_dict())
    show_retrieved(sources, False)


def show_checks(rounds: list[dict]) -> None:
    """The quiz's check log in a closed expander: every attempt, every question written, whether it passed and why not
    (2026-12-06: a short quiz must be explainable from the app itself)."""
    if not rounds:
        return
    with st.expander(settings.QUIZ_CHECKS_LABEL, icon=":material/fact_check:"):
        for record in rounds:
            st.markdown(settings.QUIZ_CHECKS_ROUND.format(attempt=record["attempt"], mcq=record["requested"].get("mcq", 0),
                                                          short=record["requested"].get("short", 0)))
            lines = [f"- {'Kept' if item.get('used') else 'Passed, not needed' if item.get('passed') else 'Not used'}"
                     f" ({item.get('type') or '?'}): {item.get('question') or '(no question)'}"
                     + ("" if item.get("passed") else f" — {item.get('reason')}") for item in record.get("items", [])]
            st.markdown("\n".join(lines) if lines else "- (no questions could be read from the reply)")


def _md(text: str) -> str:
    """A file name or typed topic shown inside Markdown, with the characters that would format it escaped."""
    return re.sub(r"([\\`*_\[\]<>#|~])", r"\\\1", text)


def render(quiz: dict, sources: list[dict], key: str) -> None:
    """The whole card for one quiz; key keeps its state apart from every other quiz on the page. A quiz with fewer questions than
    its size (3, 5 or 10; settings.QUIZ_SIZES) says so in a visible box, and the check log explains why."""
    with st.container(key=f"ui_quiz_{key}"):
        n = len(quiz["items"])
        if quiz.get("source_file"):            # a quiz from the student's file (file_quiz.py): its own title and note
            on = settings.QUIZ_FILE_INTRO_ON.format(topic=quiz["file_topic"]) if quiz.get("file_topic") else ""
            st.markdown(settings.QUIZ_FILE_INTRO.format(name=_md(quiz["source_file"]), n=n, on=_md(on)))
            fewer = settings.QUIZ_FILE_FEWER_NOTE
        else:
            st.markdown(settings.QUIZ_INTRO.format(topic=quiz["topic"], n=n))
            fewer = settings.QUIZ_FEWER_NOTE
        if n < quiz.get("size", settings.QUIZ_DEFAULT_SIZE):
            st.info(fewer.format(n=n), icon=":material/info:")
        if _state(key)["submitted"]:
            _reveal(quiz, sources, key)
        else:
            _ask(quiz, key)
        show_checks(quiz.get("rounds", []))
