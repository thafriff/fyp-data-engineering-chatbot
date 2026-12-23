"""
The author's blind review sheet (docs/notebook05_plan.md, section 6): 10 registered questions x 3 systems. Free, no model call.

  venv\\Scripts\\python evaluation\\notebook05\\review_sheet.py            write review_sheet.md (never overwrites one)
  venv\\Scripts\\python evaluation\\notebook05\\review_sheet.py --check    how much is filled in, and what looks wrong

review_app.py is the same sheet as a page with buttons; it saves into review_sheet.md.

The sheet quotes answers and course text, so it stays local (Git ignored). It names no system and shows no judge score. The three answers of
a question are called A, B and C in an order drawn per question from the registered seed (order()), so no key file lies next to the sheet.
"""
import argparse
import random
import re
import sys

import common
import run_judging as nb04
from config import settings
from src.app import excerpts

SHEET = settings.NB05_DIR / "review_sheet.md"
LETTERS = "ABC"
FIELDS = ("Accuracy", "Completeness", "Relevance", "Clarity", "Usefulness", "Alignment")
CONTRADICTION = "Contradicts an excerpt (yes/no)"
MARKS = ("covered", "partial", "missing")          # how far the answer states one answer point, as the judges mark it
_FENCE = re.compile(r"^\s*(```|~~~)")
_BLOCK = re.compile(r"^SCORES (Q\d+)-([ABC])[ \t]*\n(.*?)^```", re.DOTALL | re.MULTILINE)

GUIDE = """# Notebook 05: author's review sheet

30 answers: 10 questions, 3 answers each (A, B, C). The systems are hidden, and the letters are mixed again for every question.

**How to fill it in:** type after the colon in each SCORES box, for example `Accuracy: 4`. Whole numbers from 1 to 5. Save the file.
Judge only against the answer points and the excerpts shown here, not your own knowledge and not the web. Do not look at the judges' scores
or the saved answers until all 30 are done. The numbers in an answer, such as [2], are the excerpts of that question.

| Score | 5 | 4 | 3 | 2 | 1 |
|---|---|---|---|---|---|
| **Accuracy**: how many CORE points it states | all | three quarters or more | half or more | fewer than half | none |
| **Completeness**: how many of ALL points it states | all | three quarters or more | half or more | fewer than half | none |
| **Relevance** | exactly what was asked | small digressions | partly answers, or drifts | mostly off the question | does not answer |
| **Clarity** | clear, well structured, simple | a little wordy or untidy | understandable, but disorganised or heavy | hard to follow | confusing |
| **Usefulness** | a student can learn from it directly | one small gap | must look elsewhere for an important part | little help | no help |
| **Alignment** | uses the excerpts' words and content throughout | small additions | mixed with outside material | mainly outside material | ignores the excerpts |

- A point that is only partly stated counts as half a point.
- **Contradiction:** write `yes` only if the answer says something the excerpts say is wrong. Then take 2 off Accuracy (never below 1), and
  copy the sentence into Note. Completeness does not change.
- Skip points marked "not in the excerpts" for Accuracy; they still count for Completeness.
- Do not reward a long answer or a confident tone. Note is optional.
"""


def order(question: str) -> dict[str, str]:
    """Which system is A, B and C for one question. For the comparison after the sheet is complete."""
    systems = sorted(settings.NB05_SYSTEMS)
    random.Random(f"{settings.NB05_SEED}|review|{question}").shuffle(systems)
    return dict(zip(LETTERS, systems))


def _tidy(text: str) -> str:
    """Headings as bold lines and one bullet style, outside code: the sheet keeps its own headings, and bullet marks do not hint at a model."""
    out, code = [], False
    for line in text.splitlines():
        if _FENCE.match(line):
            code = not code
        elif not code:
            line = re.sub(r"^(\s*)[*+-]\s+(?=\S)", r"\1- ", line)
            line = re.sub(r"^#{1,6}\s+(.*?)\s*#*$", lambda m: f"**{m.group(1).replace('**', '')}**", line)
        out.append(line)
    return "\n".join(out + (["```"] if code else []))


def answer_text(answer: str, chunks: list[dict]) -> str:
    """The answer with chunk IDs shown as excerpt numbers 1-5; an ID that is not one of the excerpts stays as written."""
    for number, chunk in enumerate(chunks, 1):
        answer = answer.replace(chunk["chunk_id"], str(number))
    return _tidy(answer)


def excerpt_text(chunk: dict) -> str:
    """One excerpt, laid out as the app shows it to a student, as a quotation."""
    if chunk["source_type"] == "code":
        text = f"~~~~\n{chunk['text']}\n~~~~"
    elif excerpts.is_markdown(chunk):
        text = _tidy(excerpts.excerpt_markdown(chunk["text"]))
    else:
        text = excerpts.pdf_markdown(chunk["text"])
    return "\n".join(f"> {line}" if line.strip() else ">" for line in text.splitlines())      # two spaces at a line's end = a line break


def points_text(entry: dict, item: dict) -> str:
    """The answer-key points with their kind and the excerpt they come from."""
    numbers = {c["chunk_id"]: n for n, c in enumerate(item["chunks"], 1)}
    lines = []
    for n, (point, reachable) in enumerate(zip(entry["expected_answer_points"], nb04.reachable_core_flags(entry, item)), 1):
        where = f"excerpt {numbers[point['chunk_id']]}" if point["chunk_id"] in numbers else "not in the excerpts"
        lines.append(f"{n}. **{'CORE' if point['core'] else 'optional'}** ({where}): {point['point']}")
    return "\n".join(lines)


def form(question: str, letter: str) -> str:
    return "\n".join(["```text", f"SCORES {question}-{letter}", *(f"{f}: " for f in FIELDS), f"{CONTRADICTION}: ", "Note: ", "```"])


def build(data: dict, answers: dict[str, dict]) -> str:
    """The whole sheet. answers: {system: {question ID: answer}}."""
    parts = [GUIDE]
    review = common.read(settings.NB05_SAMPLES_FILE)["review"]
    for number, q in enumerate(review, 1):
        entry, item = data["key"][q], data["by_id"][q]
        parts.append(f"---\n\n# Question {number} of {len(review)} ({q}): {data['questions'][q]}\n\n## Answer points\n\n{points_text(entry, item)}")
        if entry.get("review_note"):
            parts.append(f"**Note for scoring:** {entry['review_note']}")
        parts.append("## Excerpts")
        parts += [f"**Excerpt {n}** ({c['source_name']})\n\n{excerpt_text(c)}" for n, c in enumerate(item["chunks"], 1)]
        for letter, system in order(q).items():
            parts.append(f"## {q}, answer {letter}\n\n{answer_text(answers[system][q], item['chunks'])}\n\n{form(q, letter)}")
    return "\n\n".join(parts) + "\n"


def read_scores(text: str) -> tuple[dict, list[str]]:
    """({(question, letter): {field: value}}, problems). An empty field is None."""
    scores, problems = {}, []
    for question, letter, body in _BLOCK.findall(text):
        values = dict((k.strip(), v.strip()) for k, v in (line.split(":", 1) for line in body.splitlines() if ":" in line))
        row = {"note": values.get("Note", "")}
        for field in FIELDS:
            value = values.get(field, "")
            row[field] = int(value) if value in tuple("12345") else None
            if value and row[field] is None:
                problems.append(f"{question}-{letter} {field}: \"{value}\" is not a whole number from 1 to 5")
        marks = [m.strip() for m in values.get("Points", "").split(",")]
        row["points"] = [m if m in MARKS else None for m in marks] if marks != [""] else []
        said = values.get(CONTRADICTION, "").lower()
        row["contradiction"] = {"yes": True, "y": True, "no": False, "n": False}.get(said)
        if said and row["contradiction"] is None:
            problems.append(f"{question}-{letter} contradiction: write yes or no")
        scores[(question, letter)] = row
    expected = {(q, letter) for q in common.read(settings.NB05_SAMPLES_FILE)["review"] for letter in LETTERS}
    problems += [f"{q}-{letter}: the SCORES box is missing or damaged" for q, letter in sorted(expected - set(scores))]
    return scores, problems


def from_points(marks: list[str | None], contradiction: bool | None, entry: dict, item: dict) -> tuple[int | None, int | None]:
    """(Accuracy, Completeness) worked out from the author's own point marks with the registered bands; None until everything is marked."""
    if len(marks) != len(entry["expected_answer_points"]) or None in marks:
        return None, None
    numbered = dict(enumerate(marks, 1))
    completeness = nb04.coverage_to_accuracy(nb04.core_coverage(numbered, [True] * len(marks)))
    if contradiction is None:
        return None, completeness
    return nb04.accuracy_score(numbered, nb04.reachable_core_flags(entry, item), contradiction), completeness


def write_scores(text: str, question: str, letter: str, row: dict) -> str:
    """The sheet with one SCORES box replaced by row (the shape read_scores returns). Everything else stays byte for byte."""
    said = {True: "yes", False: "no", None: ""}[row["contradiction"]]
    lines = [f"SCORES {question}-{letter}", *(f"{f}: {row[f] or ''}" for f in FIELDS), f"{CONTRADICTION}: {said}"]
    if any(row["points"]):
        lines.append("Points: " + ", ".join(m or "-" for m in row["points"]))
    lines.append("Note: " + " ".join(row["note"].replace("`", "'").split()))
    boxes = [m for m in _BLOCK.finditer(text) if m.group(1, 2) == (question, letter)]
    if len(boxes) != 1:
        raise ValueError(f"the SCORES box of {question}-{letter} is missing or damaged")
    return text[:boxes[0].start()] + "\n".join(lines) + "\n```" + text[boxes[0].end():]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        if not SHEET.exists():
            print("There is no review sheet yet.")
            return 1
        scores, problems = read_scores(SHEET.read_text(encoding="utf-8"))
        gaps = {f"{q}-{letter}": [k for k, v in row.items() if v is None] for (q, letter), row in scores.items()}
        done = [k for k, empty in gaps.items() if not empty]
        print(f"{len(done)} of {len(gaps)} answers complete.")
        for key, empty in gaps.items():
            if 0 < len(empty) < len(FIELDS) + 1:
                print(f"  {key}: still empty: {', '.join(empty)}")
        for problem in problems:
            print(f"  {problem}")
        return 0 if len(done) == len(gaps) and not problems else 1
    if SHEET.exists():
        print("review_sheet.md already exists; nothing was written, so no scores are lost.")
        return 1
    common.check_ready()
    data = common.inputs()
    answers = {s: {k: r["answer"] for k, r in common.read(settings.NB05_RAW_DIR / f"{s.replace(':', '_')}.json")["results"].items()}
               for s in settings.NB05_SYSTEMS}
    SHEET.write_text(build(data, answers), encoding="utf-8")
    print(f"Written: {SHEET.relative_to(settings.PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
