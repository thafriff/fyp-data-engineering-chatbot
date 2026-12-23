"""
The author's blind scores against both judges (docs/notebook05_plan.md, section 6). Reads saved files only; free, no model call.

  venv\\Scripts\\python evaluation\\notebook05\\compare_review.py      prints the figures and writes review_comparison.json (numbers only)

The 30 reviewed answers are inside the cross-check sample, so every answer has three opinions: the author, the main judge and gpt-5.4.
"""
import hashlib
import statistics
import sys

import common
import review_sheet as sheet
from config import settings

OUT = settings.NB05_DIR / "review_comparison.json"
FIELDS = {f: f.lower() for f in sheet.FIELDS}


def agreement(a: list[int], b: list[int]) -> dict:
    """How often two raters give the same score, or one within 1, and the mean of a minus b."""
    gaps = [x - y for x, y in zip(a, b)]
    return {"n": len(gaps), "exact": sum(g == 0 for g in gaps), "within_1": sum(abs(g) <= 1 for g in gaps),
            "mean_difference": round(statistics.mean(gaps), 3)}


def rows(scores: dict, main: dict, cross: dict) -> list[dict]:
    """One row per reviewed answer: its system and the three opinions in the same shape."""
    def judged(result: dict) -> dict:
        points = sorted(result["judgement"]["points"], key=lambda p: p["index"])
        return {**{f: result["scores"][name] for f, name in FIELDS.items()}, "contradiction": result["judgement"]["contradicts_excerpts"],
                "points": [p["mark"] for p in points]}
    out = []
    for (question, letter), row in scores.items():
        key = f"{sheet.order(question)[letter]}|{question}"
        out.append({"question": question, "letter": letter, "system": key.split("|")[0], "author": row,
                    "main": judged(main[key]), "cross": judged(cross[key])})
    return out


def compare(table: list[dict]) -> dict:
    """Agreement per criterion, on the point marks and on contradictions, and the means per system and rater."""
    pairs = {"author_vs_main": ("author", "main"), "author_vs_cross": ("author", "cross"), "main_vs_cross": ("main", "cross")}
    summary = {"answers": len(table), "agreement": {}, "points": {}, "means": {}, "contradictions": {}}
    for name, (a, b) in pairs.items():
        per = {f: agreement([r[a][f] for r in table], [r[b][f] for r in table]) for f in FIELDS}
        per["all"] = agreement([r[a][f] for r in table for f in FIELDS], [r[b][f] for r in table for f in FIELDS])
        summary["agreement"][name] = per
        marks = [(x, y) for r in table for x, y in zip(r[a]["points"], r[b]["points"])]
        summary["points"][name] = {"n": len(marks), "same": sum(x == y for x, y in marks)}
    for rater in ("author", "main", "cross"):
        summary["means"][rater] = {s: {f: round(statistics.mean(r[rater][f] for r in table if r["system"] == s), 2) for f in FIELDS}
                                   for s in settings.NB05_SYSTEMS}
        summary["contradictions"][rater] = [f"{r['system']}|{r['question']}" for r in table if r[rater]["contradiction"]]
    return summary


def main() -> int:
    text = sheet.SHEET.read_text(encoding="utf-8")
    scores, problems = sheet.read_scores(text)
    if problems or any(row[f] is None for row in scores.values() for f in (*sheet.FIELDS, "contradiction")):
        print("The review sheet is not complete; nothing was compared.")
        return 1
    judged = {name: common.read(settings.NB05_JUDGE_DIR / f"{name}.json")["results"] for name in ("rubric", "crosscheck")}
    summary = compare(rows(scores, judged["rubric"], judged["crosscheck"]))
    summary["sheet_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    common.save(OUT, summary)
    for name, per in summary["agreement"].items():
        print(name, {f: f"{v['exact']}/{v['n']} exact, {v['within_1']} within 1, {v['mean_difference']:+}" for f, v in per.items()},
              "points", summary["points"][name])
    for rater, means in summary["means"].items():
        print(rater, means, "contradictions", summary["contradictions"][rater])
    return 0


if __name__ == "__main__":
    sys.exit(main())
