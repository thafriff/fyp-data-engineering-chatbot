"""
"Study plan" page (feature A): inputs around the same planner as the chat ("I have 3 hours to study data warehousing";
RagPipeline.plan_for and src/core/study_plan.py), so both behave identically. It uses the answer model picked in the chat sidebar
(default deepseek-flash). A suggested question opens the chat and is sent there. UI only.
"""

import dataclasses
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

from config import settings  # noqa: E402
from src.app import plan_view, ui  # noqa: E402
from src.app.shared import (answer_model, ask_in_chat, checkpoint_quiz_maker, load_pipeline, reply_caption,  # noqa: E402
                            sources_of)
from src.core import llm  # noqa: E402
from src.core.study_plan import PlanRequest, plural  # noqa: E402

UNITS = {"minutes": 1, "hours": 60, "days": None}


def request_from_form(topic: str, amount: float, unit: str, hours_per_day: float | None) -> PlanRequest:
    """The same PlanRequest the chat parser builds: days mode uses the hours a day given (default PLAN_HOURS_PER_DAY).
    hours_per_day is used only in days mode (the box is hidden otherwise)."""
    if unit == "days":
        hours_per_day = settings.PLAN_HOURS_PER_DAY if hours_per_day is None else hours_per_day
        per_day = round(hours_per_day * 60)
        days = max(1, round(amount))
        return PlanRequest(topic=topic, minutes=days * per_day, mode="days", days=days, minutes_per_day=per_day,
                           per_day_given=hours_per_day != settings.PLAN_HOURS_PER_DAY)
    return PlanRequest(topic=topic, minutes=round(amount * UNITS[unit]), mode="hours")


def nice(number: float) -> str:
    """A time value without trailing zeros: 3, 3.5, 45."""
    return f"{number:g}"


def counted(number: float, word: str) -> str:
    """'1 day', '3 days', '1.5 hours' (study_plan.plural, the same rule as the plan card)."""
    return plural(number, word)


def days_total(days: int, hours_per_day: float) -> str:
    """The line under the inputs in days mode: '3 days × 2 hours a day = 6 hours in total'."""
    return settings.PLAN_FORM_DAYS_TOTAL.format(days=counted(days, "day"), per_day=counted(hours_per_day, "hour"),
                                                total=counted(days * hours_per_day, "hour"))


def time_inputs() -> tuple[float, str, float | None]:
    """The Time, Unit and (days only) Hours a day inputs. Not inside a form, so changing the unit updates the page at once.
    Each unit has its own Time box (key per unit): whole minutes, half hours, whole days. Returns hours a day only in days mode."""
    left, middle, right = st.columns(3)
    unit = middle.selectbox("Unit", list(UNITS), key="plan_unit", **ui.remembered("plan_unit", index=1))
    whole = unit != "hours"
    start = settings.PLAN_FORM_DEFAULTS[unit]
    amount_key = f"plan_amount_{unit}"
    amount = left.number_input("Time", min_value=1 if whole else 0.5, step=settings.PLAN_FORM_STEPS[unit],
                               format="%d" if whole else "%g", key=amount_key, **ui.remembered(amount_key, value=start))
    hours_per_day = None
    if unit == "days":
        hours_per_day = right.number_input(settings.PLAN_FORM_HOURS_PER_DAY_LABEL, min_value=0.5, max_value=12.0, step=0.5,
                                           format="%g", key="plan_hours_per_day",
                                           **ui.remembered("plan_hours_per_day", value=float(settings.PLAN_HOURS_PER_DAY)))
        st.caption(days_total(int(amount), hours_per_day))
    for key in ("plan_unit", amount_key, "plan_hours_per_day"):        # kept as left when the student visits the chat and returns
        if key in st.session_state:
            ui.keep(key)
    return float(amount), unit, hours_per_day


def ask_from_plan(question: str) -> None:
    """A suggested question was clicked: the chat sends it, and shows "Back to your study plan" at its top (the plan stays in
    session state, so it is exactly as the student left it)."""
    ask_in_chat(question)
    st.session_state["plan_return"] = True


def retry_with(request: PlanRequest) -> None:
    """A clicked "Did you mean ...?" suggestion: make the plan on that topic (same time budget) on the next run."""
    st.session_state.plan_page_retry = request


def main() -> None:
    st.set_page_config(page_title=settings.PLAN_PAGE_TITLE, page_icon=ui.PAGE_ICON)
    ui.apply_theme()
    ui.sidebar_nav(settings.PLAN_PAGE_TITLE)
    if not st.session_state.get("pending_question"):      # back on the plan (not the run of a question click, which goes to the
        st.session_state.pop("plan_return", None)         # chat): the chat no longer offers the way back
    ui.page_header(settings.UI_PAGE_EYEBROWS["plan"], settings.PLAN_PAGE_TITLE,
                   settings.UI_PLAN_SUBTITLE.format(minutes=settings.PLAN_SESSION_MINUTES))
    model = answer_model()
    ui.model_note(model)
    if llm.is_cloud_model(model):
        st.caption(settings.DEV_CLOUD_PRIVACY_NOTE.format(host=llm.cloud_host(model)))
    with st.container(border=True, key="plan_inputs"):
        topic = ui.topic_picker("plan", "e.g. star schema, Kafka, SQL joins")
        amount, unit, hours_per_day = time_inputs()
        asked = st.button("Make a plan", type="primary", icon=":material/event_note:")
    if asked and not topic:
        st.info(settings.UI_TOPIC_MISSING)
    request = request_from_form(topic, amount, unit, hours_per_day) if asked and topic else None
    request = st.session_state.pop("plan_page_retry", None) or request     # a "Did you mean ...?" topic was clicked
    if request is not None:
        result = load_pipeline().plan_for(request, model=model)
        slot = st.empty()
        if result.plan_call is None:                   # missing input, limits, the whole field or not in the course
            suggested = dataclasses.replace(request, topic=result.suggestion) if result.suggestion else None
            st.session_state.plan_page = {"message": "".join(result.answer_stream), "suggestion": suggested}
        else:
            if llm.is_cloud_model(model):
                plan = result.plan_call(ui.typing(slot))
            else:
                slot.html(ui.typing_html(settings.PLAN_WAITING_LOCAL))
                plan = result.plan_call()
            count = st.session_state.get("plan_page_count", 0) + 1
            st.session_state.plan_page_count = count
            st.session_state.plan_page = {"plan": plan, "sources": sources_of(result.chunks), "key": f"plan_page_{count}",
                                          "model": model, "assumed": result.assumed}
        slot.empty()
    shown = st.session_state.get("plan_page")
    if shown:
        if shown.get("message"):
            st.info(shown["message"])
            if shown.get("suggestion"):        # "Did you mean ...?" (the same close-term table as the chat)
                st.button(settings.SUGGEST_LABEL.format(question=shown["suggestion"].topic), key="plan_page_suggest",
                          icon=":material/lightbulb:", on_click=retry_with, args=(shown["suggestion"],))
        else:
            if shown.get("assumed"):           # the topic's typo was fixed: "Assuming you mean kafka."
                st.markdown(shown["assumed"])
            plan_view.render(shown["plan"], shown["sources"], shown["key"], checkpoint_quiz_maker(shown["model"]), ask_from_plan)
            st.caption(reply_caption(shown["model"], False))
    else:
        ui.steps(settings.UI_PLAN_STEPS)
    if st.session_state.get("pending_question"):       # a suggested question was clicked: answer it in the chat
        st.switch_page("app.py")


if __name__ == "__main__":       # Streamlit runs a page as __main__
    main()
