"""
The author's usability check as a page: 10 timed tasks, then the 10-heuristic checklist. Runs on this computer only; no model call.

  venv\\Scripts\\streamlit run evaluation\\notebook05\\usability_app.py --server.port 8503      then open http://localhost:8503

Every click is saved at once into usability.json. The texts and the saving are in usability.py. A file name after "--" opens another
record, for testing.
"""
import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import usability as u  # noqa: E402

PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else u.RECORD
PARTS = ("1. Tasks", "2. Checklist", "3. Summary")
YES_NO = {True: "Yes", False: "No"}
STYLE = """<style>
.block-container {padding-top: 1.5rem; max-width: 760px;}
header[data-testid="stHeader"] {display: none;}
button[kind^="primary"]:not(:disabled) p {color: #14120E; font-weight: 600;}
</style>"""


def store(part: str, item: str, field: str, key: str) -> None:
    """Save the value just chosen on the screen."""
    u.update(part, item, {field: st.session_state[key]}, PATH)


def ask(widget, label: str, part: str, item: str, field: str, value, **extra):
    """Draw one input that starts from the saved value and saves itself when it changes."""
    key = f"{item}-{field}"
    if key not in st.session_state:
        st.session_state[key] = value
    return widget(label, key=key, on_change=store, args=(part, item, field, key), **extra)


def start(item: str) -> None:
    """Start the clock. The start time is in the file, so a page refresh does not lose it."""
    u.update("tasks", item, {"started": time.time(), "seconds": None}, PATH)


def stop(item: str, started: float) -> None:
    """Stop the clock and keep the whole seconds."""
    u.update("tasks", item, {"started": None, "seconds": max(1, round(time.time() - started))}, PATH)
    st.session_state.pop(f"{item}-seconds", None)


def cancel(item: str) -> None:
    """Stop the clock without keeping a time (Start was clicked by mistake)."""
    u.update("tasks", item, {"started": None}, PATH)


def picker(label: str, rows: dict, done, state_key: str) -> str:
    """The row of numbers with a tick on the finished ones; opens on the first unfinished one."""
    if state_key not in st.session_state:
        st.session_state[state_key] = next((k for k, row in rows.items() if not done(row)), next(iter(rows)))
    st.progress(sum(map(done, rows.values())) / len(rows), text=f"{sum(map(done, rows.values()))} of {len(rows)} done")
    return st.segmented_control(label, list(rows), key=state_key, required=True, label_visibility="collapsed",
                                format_func=lambda k: f"{k}{' ✓' if done(rows[k]) else ''}")


def next_button(rows: dict, here: str, done, state_key: str, label: str) -> None:
    """Go to the next unfinished item, once this one is finished."""
    names = list(rows)
    at = names.index(here)
    waiting = [k for k in names[at + 1:] + names[:at] if not done(rows[k])]
    if waiting:
        st.button(label, type="primary", disabled=not done(rows[here]), key=f"next-{here}",
                  on_click=lambda: st.session_state.update({state_key: waiting[0]}))
    elif done(rows[here]):
        st.success("This part is finished. Choose the next part at the top.")


def tasks_part(record: dict) -> None:
    """One task at a time: what to do, the clock, and three answers."""
    rows = record["tasks"]
    item = picker("Task", rows, u.task_done, "task")
    task, row = u.TASKS[item], rows[item]
    st.subheader(f"Task {item}: {task['name']}")
    st.markdown("\n".join(f"{n}. {line}" for n, line in enumerate(task["do"], 1)))
    if task["copy"]:
        st.code(task["copy"], language=None)
    st.markdown(f"**Stop when:** {task['goal'][0].lower()}{task['goal'][1:]}")
    if row["started"]:
        st.info("The clock is running. Do the task in the app, then click Stop.")
        left, right, _ = st.columns([1, 1, 2])
        left.button("Stop", type="primary", key=f"{item}-stop", width="stretch", on_click=stop, args=(item, row["started"]))
        right.button("Cancel", key=f"{item}-cancel", width="stretch", on_click=cancel, args=(item,))
        return
    if row["seconds"] is None:
        st.button("Start", type="primary", key=f"{item}-start", on_click=start, args=(item,))
        return
    st.divider()
    ask(st.segmented_control, "Did you reach the goal, with no help and no error?", "tasks", item, "success", row["success"],
        options=[True, False], format_func=YES_NO.get)
    left, right = st.columns(2)
    with left:
        ask(st.number_input, "Steps: your clicks and messages in the app", "tasks", item, "steps", row["steps"], min_value=1, step=1,
            placeholder="count them")
    with right:
        ask(st.number_input, "Time in seconds", "tasks", item, "seconds", row["seconds"], min_value=1, step=1,
            help="From the clock. Change it only if you forgot to click Stop.")
    ask(st.text_area, "Any problem? (optional)", "tasks", item, "problems", row["problems"], height=80)
    next_button(rows, item, u.task_done, "task", "Next task")


def add_issue(item: str, count: int) -> None:
    """Add the problem in the form to the list. The form stays as it is when something is missing."""
    state = st.session_state
    keys = {field: f"{item}-new-{field}-{count}" for field in ("place", "what", "severity")}
    values = {field: state.get(key) for field, key in keys.items()}
    if values["place"] is None or values["severity"] is None or not (values["what"] or "").strip():
        state["form_error"] = item
        return
    state.pop("form_error", None)
    saved = u.load(PATH)["heuristics"][item]["issues"]
    u.update("heuristics", item, {"issues": saved + [{**values, "what": values["what"].strip(), "decision": None}]}, PATH)


def change_issue(item: str, n: int, key: str | None) -> None:
    """Save the decision on problem n, or remove the problem (key None)."""
    saved = u.load(PATH)["heuristics"][item]["issues"]
    if key is None:
        saved.pop(n)
        for name in [k for k in st.session_state if str(k).startswith(f"{item}-decision-")]:      # the numbers have moved
            del st.session_state[name]
    else:
        saved[n]["decision"] = st.session_state[key]
    u.update("heuristics", item, {"issues": saved}, PATH)


def show_issue(item: str, n: int, issue: dict) -> None:
    """One saved problem with its decision, which can be made later."""
    with st.container(border=True):
        st.markdown(f"**{issue['place']}** · severity {issue['severity']} ({u.SEVERITY[issue['severity']]})")
        st.text(issue["what"])
        key = f"{item}-decision-{n}"
        if key not in st.session_state:
            st.session_state[key] = issue["decision"]
        left, right = st.columns([3, 1], vertical_alignment="bottom")
        left.segmented_control("What happens to it? (you can decide later)", u.DECISIONS, key=key, on_change=change_issue, args=(item, n, key))
        right.button("Remove", key=f"{item}-remove-{n}", on_click=change_issue, args=(item, n, None))


def checklist_part(record: dict) -> None:
    """One heuristic at a time: what to look at, in which views, and the problems found."""
    with st.expander("How to see the three views"):
        st.markdown("- **Dark** and **Light**: use the **Dark mode** switch in the app's sidebar.\n"
                    "- **Phone**: in the app, press **F12**, then **Ctrl + Shift + M**, and pick a phone at the top. Press **F12** to leave.")
    rows = record["heuristics"]
    item = picker("Heuristic", rows, u.heuristic_done, "heuristic")
    rule, row = u.HEURISTICS[item], rows[item]
    st.subheader(rule["plain"])
    st.caption(f"{item}: {rule['name']}")
    st.markdown("\n".join(f"- {line}" for line in rule["look"]))
    ask(st.segmented_control, "I looked at it in (click all three when done)", "heuristics", item, "views", row["views"], options=u.VIEWS,
        selection_mode="multi")
    found = ask(st.segmented_control, "Did you find a problem?", "heuristics", item, "found", row["found"], options=[False, True],
                format_func=YES_NO.get)
    if found:
        for n, issue in enumerate(row["issues"]):
            show_issue(item, n, issue)
        count = len(row["issues"])
        with st.form(f"{item}-form-{count}"):                   # a new form after each problem, so it opens empty
            st.markdown("**Add a problem**")
            st.selectbox("Where?", u.PLACES, index=None, key=f"{item}-new-place-{count}")
            st.text_area("What is wrong?", key=f"{item}-new-what-{count}", height=80)
            st.radio("How bad is it?", list(u.SEVERITY), index=None, key=f"{item}-new-severity-{count}",
                     format_func=lambda s: f"{s} = {u.SEVERITY[s]}: {u.SEVERITY_PLAIN[s]}")
            st.form_submit_button("Add problem", on_click=add_issue, args=(item, count))
        if st.session_state.get("form_error") == item:
            st.error("Fill in where, what is wrong and how bad it is.")
    next_button(rows, item, u.heuristic_done, "heuristic", "Next question")


def summary_part(record: dict) -> None:
    """What has been entered so far, as the tables the report needs."""
    numbers = u.summary(record)
    left, middle, right = st.columns(3)
    left.metric("Tasks done", f"{numbers['tasks_done']} of {len(u.TASKS)}")
    middle.metric("Goals reached", f"{numbers['tasks_successful']} of {numbers['tasks_done']}")
    right.metric("Checklist done", f"{numbers['heuristics_done']} of {len(u.HEURISTICS)}")
    st.markdown("**Tasks**")
    st.dataframe([{"#": n, "Task": u.TASKS[n]["name"], "Goal reached": YES_NO.get(r["success"], ""), "Steps": r["steps"],
                   "Time (s)": r["seconds"], "Problems": r["problems"]} for n, r in record["tasks"].items()], hide_index=True)
    st.markdown(f"**Problems found: {numbers['issues']}**")
    found = u.issues(record)
    if found:
        st.dataframe([{"Rule": i["heuristic"], "Where": i["place"], "Problem": i["what"], "Severity": i["severity"],
                       "Decision": i["decision"] or "Not decided"} for i in found], hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Usability check")
    st.markdown(STYLE, unsafe_allow_html=True)
    record = u.load(PATH)
    part = st.segmented_control("Part", PARTS, key="part", default=PARTS[0], required=True, label_visibility="collapsed")
    {PARTS[0]: tasks_part, PARTS[1]: checklist_part, PARTS[2]: summary_part}[part](record)


if __name__ == "__main__":
    main()
