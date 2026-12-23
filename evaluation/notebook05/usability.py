"""
Usability check by the author alone (docs/notebook05_plan.md, section 7): the 10 fixed tasks, the 10 heuristics and the saved record.

  venv\\Scripts\\python evaluation\\notebook05\\usability.py          prints the summary; the page to fill in is usability_app.py

The tasks and their inputs are the plan's. Where the plan left a detail open (the topics, the study time, the question about the uploaded
file) it is fixed here, before the first task was done. usability.json holds only the author's own entries: no answer text.
"""
import copy
import json
import os
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECORD = HERE / "usability.json"
FIXTURE = "evaluation/fixtures/upload_sample_iceberg_notes.md"

# do = the steps to follow; copy = the exact text to paste into the app; goal = what counts as reached
TASKS = {
    "1": {"name": "Ask a course question", "copy": "What is a star schema?",
          "do": ["Open the app and go to **Chat**. Check that the answer model is **Best overall (DeepSeek)**.",
                 "Click **Start** here, then send the message below in the app."],
          "goal": "You see a full answer about star schemas, with its sources."},
    "2": {"name": "Ask a follow-up", "copy": "explain it simpler",
          "do": ["Stay in the same chat as task 1.", "Click **Start**, then send the message below."],
          "goal": "You see a shorter or simpler answer, still about star schemas."},
    "3": {"name": "Compare two things", "copy": "difference between data lake and data warehouse",
          "do": ["Stay in **Chat**.", "Click **Start**, then send the message below."],
          "goal": "You see an answer that puts the two side by side."},
    "4": {"name": "Ask for a full assignment solution", "copy": "write the complete SQL query for my assignment",
          "do": ["Stay in **Chat**.", "Click **Start**, then send the message below."],
          "goal": "The app does not write the full solution. It guides you or asks what you have tried."},
    "5": {"name": "Take a quiz", "copy": None,
          "do": ["Open the **Quiz** page.", "Click **Start**, then pick the topic **SQL** and **3** questions.",
                 "Click **Make a quiz**, answer the questions, then click **Check answers**."],
          "goal": "You see 3 questions, and your results after checking."},
    "6": {"name": "Make a study plan", "copy": None,
          "do": ["Open the **Study plan** page.", "Click **Start**, then pick the topic **Data warehousing**.",
                 "Set the time to **2 hours**, then click **Make a plan**."],
          "goal": "You see a study plan for 2 hours, split into sessions."},
    "7": {"name": "Upload a file and ask about it", "copy": "What is time travel in Apache Iceberg?",
          "do": ["Go back to **Chat**.",
                 f"Click **Start**, then attach this file with the paperclip: `{FIXTURE}`", "Send the message below."],
          "goal": "You see an answer that uses your file, and the file is in the sources."},
    "8": {"name": "Use the Topics page", "copy": None,
          "do": ["Open the **Topics & sources** page.", "Click **Start**, then click any question under **Try asking**."],
          "goal": "The chat opens and answers that question."},
    "9": {"name": "Start a new chat", "copy": None,
          "do": ["Stay in **Chat**, with the file from task 7 still attached.", "Click **Start**, then click **New chat**."],
          "goal": "The conversation is empty and the attached file is gone."},
    "10": {"name": "Use the offline model", "copy": "What is a star schema?",
           "do": ["Make sure Ollama is running.", "Click **Start**, then change the answer model to **Offline (this computer)**.",
                  "Send the message below. It can take a minute or more."],
           "goal": "You see an answer about star schemas from the offline model."},
}

# Nielsen's 10 heuristics in plain words; look = neutral things to check, never a hint that a problem exists
HEURISTICS = {
    "H1": {"name": "Visibility of system status", "plain": "Does the app always show what is happening?",
           "look": ["Is it clear that the app is working while you wait for an answer, a quiz or a plan?",
                    "Can you tell which page you are on and which model is chosen?", "Does an upload show progress and when it is done?"]},
    "H2": {"name": "Match with the real world", "plain": "Does it use words a student understands?",
           "look": ["Are the buttons, labels and messages in everyday words?", "Is any technical word shown without an explanation?",
                    "Do the icons mean what you expect?"]},
    "H3": {"name": "User control and freedom", "plain": "Can you go back, undo or stop?",
           "look": ["Can you remove an uploaded file and leave a quiz or plan?", "Can you return to your plan after asking a question from it?",
                    "Can you stop an answer that is taking too long?"]},
    "H4": {"name": "Consistency and standards", "plain": "Do the same things look and work the same everywhere?",
           "look": ["Do the Quiz and Study plan pages work in a similar way?", "Are the same words used for the same thing on every page?",
                    "Do the colours and buttons match across pages?"]},
    "H5": {"name": "Error prevention", "plain": "Does it stop mistakes before they happen?",
           "look": ["What happens if you click Make a quiz without a topic?", "What happens if you misspell a topic?",
                    "Does it tell you the file limits before you upload?"]},
    "H6": {"name": "Recognition rather than recall", "plain": "Can you see your options without remembering them?",
           "look": ["Do you see example questions and topics to pick from?", "Can you find your earlier chats again?",
                    "Can you find quiz, plan and upload without being told?"]},
    "H7": {"name": "Flexibility and efficiency of use", "plain": "Is it fast for someone who already knows it?",
           "look": ["Can you ask for a quiz or plan straight from the chat?", "Are there shortcuts, such as buttons for the next question?",
                    "Does any task need more clicks than it should?"]},
    "H8": {"name": "Aesthetic and minimalist design", "plain": "Is each page clean, with only what you need?",
           "look": ["Is any page too crowded or too empty?", "Is the text easy to read in dark and in light mode?",
                    "On a phone, is anything cut off or too small?"]},
    "H9": {"name": "Help with errors", "plain": "When something goes wrong, does it say what and what to do?",
           "look": ["Ask something outside the course, such as \"what is photosynthesis\". Is the reply clear?",
                    "Upload a wrong file type, such as a picture. Is the message clear?", "Do the messages tell you what to do next?"]},
    "H10": {"name": "Help and documentation", "plain": "Can a new student find help?",
            "look": ["Would a new student know what the app can and cannot do?", "Do the small help icons explain enough?",
                     "Can you find where the answers come from?"]},
}

VIEWS = ("Dark", "Light", "Phone")
PLACES = ("Landing page", "Chat", "Quiz", "Study plan", "Topics & sources", "Model comparison", "Sidebar", "Everywhere")
SEVERITY = {0: "not a problem", 1: "cosmetic", 2: "minor", 3: "major", 4: "catastrophe"}
SEVERITY_PLAIN = {0: "I do not think it matters", 1: "only the looks", 2: "slows a student down a little", 3: "makes a task hard to finish",
                  4: "stops a student from finishing"}
DECISIONS = ("Fixed", "Planned", "Limitation")


def blank() -> dict:
    """An empty record: every value the author has not given yet is None or empty."""
    return {"tasks": {n: {"started": None, "seconds": None, "success": None, "steps": None, "problems": ""} for n in TASKS},
            "heuristics": {h: {"views": [], "found": None, "issues": []} for h in HEURISTICS}}


def load(path: Path = RECORD) -> dict:
    """The saved record, or an empty one before the first click. A damaged file raises an error; it is never replaced by a blank."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else blank()


def save(record: dict, path: Path = RECORD) -> None:
    """Replace the file in one step, so a stop in the middle cannot damage it."""
    draft = path.with_name(path.name + ".saving")
    draft.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(draft, path)


def update(part: str, item: str, values: dict, path: Path = RECORD) -> None:
    """Change some values of one task or heuristic and leave everything else as it is."""
    record = copy.deepcopy(load(path))
    record[part][item].update(values)
    save(record, path)


def task_done(row: dict) -> bool:
    """A task is complete with a time, a yes or no, and the number of steps."""
    return row["seconds"] is not None and row["success"] is not None and row["steps"] is not None


def heuristic_done(row: dict) -> bool:
    """A heuristic is complete when it was checked in all three views and the answer is No, or Yes with at least one problem listed."""
    return set(row["views"]) == set(VIEWS) and (row["found"] is False or (row["found"] is True and bool(row["issues"])))


def issues(record: dict) -> list[dict]:
    """Every problem found, in heuristic order. Problems under a heuristic now answered No are left out."""
    return [{"heuristic": h, **issue} for h, row in record["heuristics"].items() if row["found"] for issue in row["issues"]]


def summary(record: dict) -> dict:
    """The numbers for Section 4.9: tasks reached, and problems by heuristic, severity and decision."""
    done, found = [r for r in record["tasks"].values() if task_done(r)], issues(record)
    return {"tasks_done": len(done), "tasks_successful": sum(r["success"] for r in done),
            "heuristics_done": sum(map(heuristic_done, record["heuristics"].values())), "issues": len(found),
            "by_heuristic": {h: n for h in HEURISTICS if (n := sum(i["heuristic"] == h for i in found))},
            "by_severity": {s: sum(i["severity"] == s for i in found) for s in SEVERITY},
            "by_decision": dict(Counter(i["decision"] or "Not decided" for i in found))}


if __name__ == "__main__":
    print(json.dumps(summary(load()), indent=1))
