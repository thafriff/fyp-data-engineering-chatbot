"""
The author's blind review sheet as a page: answer, excerpts and scores side by side. Runs on this computer only; no model call.

  venv\\Scripts\\streamlit run evaluation\\notebook05\\review_app.py --server.port 8502      then open http://localhost:8502

Every click is saved at once into review_sheet.md, which stays the one record of the scores. Accuracy and Completeness are worked out from
the author's own marks on the answer points, with the bands written in the sheet's guide. The page never names a system or shows a judge
score. A file name after "--" opens another sheet, for testing.
"""
import os
import re
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import review_sheet as sheet  # noqa: E402

PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else sheet.SHEET
MARK_LABELS = {"covered": "Yes", "partial": "Partly", "missing": "No"}
ANCHORS = {
    "Relevance": ("Does it answer the question?", ("does not answer", "mostly off the question", "partly answers, or drifts",
                                                   "small digressions", "exactly what was asked")),
    "Clarity": ("Is it easy to follow?", ("confusing", "hard to follow", "understandable, but disorganised or heavy",
                                          "a little wordy or untidy", "clear, well structured, simple")),
    "Usefulness": ("Would it help a student?", ("no help", "little help", "must look elsewhere for an important part", "one small gap",
                                                "a student can learn from it directly")),
    "Alignment": ("Does it stay with the excerpts?", ("ignores the excerpts", "mainly outside material", "mixed with outside material",
                                                      "small additions", "uses the excerpts' words and content throughout")),
}
STYLE = """<style>
.block-container {padding: 1.2rem 1.6rem 0.5rem; max-width: 100%;}
header[data-testid="stHeader"] {display: none;}
[data-testid="stLayoutWrapper"]:has(> [class*="st-key-panel-"]) {flex: 0 0 auto !important; height: calc(100vh - 190px) !important;
    min-height: 380px;}
@media (max-width: 900px) {[data-testid="stLayoutWrapper"]:has(> [class*="st-key-panel-"]) {height: auto !important;}}
</style>"""


@st.cache_resource
def load():
    """The registered inputs (questions, answer points, excerpts)."""
    return common.inputs()


def save(question: str, letter: str) -> None:
    """Write what is on the screen into this answer's box, replacing the file in one step."""
    state, entry, item = st.session_state, load()["key"][question], load()["by_id"][question]
    text = PATH.read_text(encoding="utf-8")
    row = sheet.read_scores(text)[0][(question, letter)]
    key = f"{question}-{letter}"
    row["points"] = [state.get(f"{key}-p{n}") for n in range(len(entry["expected_answer_points"]))]
    row["contradiction"] = {"Yes": True, "No": False}.get(state.get(f"{key}-contradiction"))
    row["Accuracy"], row["Completeness"] = sheet.from_points(row["points"], row["contradiction"], entry, item)
    row.update({field: state.get(f"{key}-{field}") for field in ANCHORS}, note=state.get(f"{key}-note") or "")
    draft = PATH.with_name(PATH.name + ".saving")
    draft.write_text(sheet.write_scores(text, question, letter, row), encoding="utf-8")
    os.replace(draft, PATH)


def complete(row: dict) -> bool:
    return all(row[f] is not None for f in sheet.FIELDS) and row["contradiction"] is not None


def go(question: str, letter: str) -> None:
    st.session_state.update(question=question, letter=letter)


def show_scores(question: str, letter: str, row: dict, entry: dict, item: dict) -> None:
    """The scoring panel. Widgets start from the saved values, so nothing is lost when another answer is opened."""
    key, saved = f"{question}-{letter}", {"on_change": save, "args": (question, letter)}
    numbers = {c["chunk_id"]: n for n, c in enumerate(item["chunks"], 1)}

    def choice(label, options, name, value, **extra):
        if f"{key}-{name}" not in st.session_state:
            st.session_state[f"{key}-{name}"] = value
        return st.segmented_control(label, options, key=f"{key}-{name}", **extra, **saved)

    st.markdown("**1. Does the answer say each point?**")
    for n, point in enumerate(entry["expected_answer_points"]):
        kind = "core" if point["core"] else "optional"
        where = f"excerpt {numbers[point['chunk_id']]}" if point["chunk_id"] in numbers else "not in the excerpts"
        choice(f"{point['point']} *({kind}, {where})*", list(sheet.MARKS), f"p{n}", row["points"][n] if n < len(row["points"]) else None,
               format_func=MARK_LABELS.get)
    if entry.get("review_note"):
        st.caption(f"Note for scoring: {entry['review_note']}")
    st.divider()
    st.markdown("**2. Does it say something the excerpts show is wrong?**")
    choice("Contradiction", ["No", "Yes"], "contradiction", {True: "Yes", False: "No"}.get(row["contradiction"]), label_visibility="collapsed")
    accuracy, completeness = st.columns(2)
    accuracy.metric("Accuracy", row["Accuracy"] or "–", help="From your marks on the core points; 2 less for a contradiction.")
    completeness.metric("Completeness", row["Completeness"] or "–", help="From your marks on all points.")
    st.divider()
    st.markdown("**3. Score from 1 (worst) to 5 (best)**")
    for field, (ask, words) in ANCHORS.items():
        value = choice(f"**{field}**: {ask}", [1, 2, 3, 4, 5], field, row[field])
        st.caption(f"{value} = {words[value - 1]}" if value else f"5 = {words[4]}; 3 = {words[2]}; 1 = {words[0]}")
    if f"{key}-note" not in st.session_state:
        st.session_state[f"{key}-note"] = row["note"]
    st.text_area("Note (optional; copy the wrong sentence here if you chose Yes in 2)", key=f"{key}-note", height=80, **saved)


def main() -> None:
    st.set_page_config(page_title="Answer review", layout="wide")
    st.markdown(STYLE, unsafe_allow_html=True)
    if not PATH.exists():
        st.error("There is no review sheet yet. Run review_sheet.py first.")
        return
    data, text = load(), PATH.read_text(encoding="utf-8")
    scores, problems = sheet.read_scores(text)
    if problems:
        st.error("The review sheet has a problem: " + "; ".join(problems))
        return
    order = list(scores)                                       # the order in the file: question by question, A to C
    questions = list(dict.fromkeys(q for q, _ in order))
    waiting = [k for k in order if not complete(scores[k])]
    if "question" not in st.session_state:
        go(*(waiting or order)[0])
    state = st.session_state
    top = st.columns([5, 2, 2, 1.4], vertical_alignment="bottom")
    ready = {q: all(complete(scores[(q, l)]) for l in sheet.LETTERS) for q in questions}
    top[0].segmented_control("Question", questions, key="question", required=True, on_change=lambda: state.update(letter="A"),
                             format_func=lambda q: f"{questions.index(q) + 1}{' ✓' if ready[q] else ''}")
    question = state["question"]
    letter = top[1].segmented_control("Answer", list(sheet.LETTERS), key="letter", required=True,
                                      format_func=lambda l: f"{l}{' ✓' if complete(scores[(question, l)]) else ''}")
    done = len(order) - len(waiting)
    top[2].progress(done / len(order), text=f"{done} of {len(order)} done")
    here = order.index((question, letter))
    after = [k for k in order[here + 1:] + order[:here] if not complete(scores[k])]
    top[3].button("Next answer", type="primary", width="stretch", disabled=not after, on_click=go, args=after[0] if after else (question, letter))
    st.markdown(f"#### {data['questions'][question]}")
    answer = text.split(f"## {question}, answer {letter}\n", 1)[1].split("```text\nSCORES ", 1)[0]
    # Each answer has panels of its own (the keys), so they open scrolled to the top
    left, middle, right = st.columns([1.15, 1, 1])
    with left.container(height=600, key=f"panel-answer-{question}-{letter}"):
        st.markdown(f"**Answer {letter}**")
        st.markdown(answer)
    item = data["by_id"][question]
    with middle.container(height=600, key=f"panel-excerpts-{question}"):
        st.markdown("**Excerpts** (the [1] to [5] in the answer)")
        for tab, chunk in zip(st.tabs([f"  {n}  " for n in range(1, len(item["chunks"]) + 1)]), item["chunks"]):
            tab.caption(chunk["source_name"])
            tab.markdown(re.sub(r"^> ?", "", sheet.excerpt_text(chunk), flags=re.MULTILINE))
    with right.container(height=600, key=f"panel-scores-{question}-{letter}"):
        show_scores(question, letter, scores[(question, letter)], data["key"][question], item)


if __name__ == "__main__":
    main()
