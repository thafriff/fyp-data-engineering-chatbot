"""
All notebook 05 results as numbers (docs/notebook05_plan.md, sections 2 to 7). Reads saved files only; free, no model or judge call. The
retrieval part searches the local index with the local bge-small model.

  venv\\Scripts\\python evaluation\\notebook05\\analyse.py      writes results_summary.json, which holds no answer and no course text

95% intervals: percentile bootstrap, 10,000 resamples of the questions, seed 42. A difference between two systems uses the same resampled
questions for both (paired). Nothing here ranks or selects a system.
"""
import os
import statistics
import sys
from collections import Counter

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import common  # noqa: E402
import numpy as np  # noqa: E402
import scoring  # noqa: E402
import usability  # noqa: E402
from config import settings  # noqa: E402

nb04 = common.nb04
SYSTEMS = list(settings.NB05_SYSTEMS)
RAGAS = ("faithfulness", "answer_relevance")
MEASURES = (*scoring.CRITERIA, *RAGAS)


def judged(job: str) -> dict:
    """The finished judgements of one job."""
    return common.read(settings.NB05_JUDGE_DIR / f"{job}.json")["results"]


def answers(system: str) -> dict:
    """A system's 130 saved records."""
    return common.read(settings.NB05_RAW_DIR / f"{system.replace(':', '_')}.json")["results"]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def interval(values: list[float]) -> dict:
    """n, the mean and its 95% bootstrap interval."""
    data = np.asarray(values, dtype=float)
    picks = np.random.default_rng(settings.NB05_SEED).integers(0, len(data), (settings.EVAL05_RESAMPLES, len(data)))
    low, high = np.percentile(data[picks].mean(axis=1), [2.5, 97.5])
    return {"n": len(data), "mean": round(float(data.mean()), 4), "ci95": [round(float(low), 4), round(float(high), 4)]}


def difference(a: dict, b: dict) -> dict:
    """The paired mean difference a minus b over the questions both have. clear: the interval does not include 0."""
    shared = sorted(q for q in a if a[q] is not None and b[q] is not None)
    result = interval([a[q] - b[q] for q in shared])
    low, high = result["ci95"]
    return {**result, "clear": low > 0 or high < 0}


def agreement(pairs: list[tuple]) -> dict:
    """How often two raters give the same score, or one within 1, and the mean of the first minus the second."""
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    gaps = [a - b for a, b in pairs]
    return {"n": len(gaps), "exact": sum(g == 0 for g in gaps), "within_1": sum(abs(g) <= 1 for g in gaps),
            "mean_difference": round(statistics.mean(gaps), 3)}


# ---------------------------------------------------------------------------
# The parts of the summary
# ---------------------------------------------------------------------------

def retrieval(questions: list[dict], key: dict, records: dict) -> dict:
    """hit@1, hit@3, hit@5 and MRR, with the question as typed (notebook 03's way) and with the app's search text; the point-level coverage."""
    from src.core.retriever import Retriever
    retriever, depth = Retriever(), settings.EVAL05_RETRIEVAL_DEPTH
    ranks: dict[str, dict] = {"as_typed": {}, "app": {}}
    changed, differs = [], []
    for q in questions:
        text = records[q["id"]]["search_query"]
        changed += [q["id"]] if text != q["question"] else []
        for way, query in (("as_typed", q["question"]), ("app", text)):
            found = [c.chunk_id for c in retriever.retrieve(query, depth)]
            ranks[way][q["id"]] = next((r for r, c in enumerate(found, 1) if c in q["relevant_chunk_ids"]), None)
            if way == "app" and found[:settings.TOP_K] != records[q["id"]]["chunk_ids"]:
                differs.append(q["id"])

    def measures(ids: list[str], way: str = "app") -> dict:
        chosen = [ranks[way][q] for q in ids]
        return {"n": len(chosen), **{f"hit@{k}": round(sum(r is not None and r <= k for r in chosen) / len(chosen), 4) for k in (1, 3, 5)},
                "mrr": round(sum(1 / r for r in chosen if r) / len(chosen), 4)}

    ids = [q["id"] for q in questions]
    reachable, core, incomplete, none = 0, 0, 0, []
    for q in ids:
        flags = nb04.reachable_core_flags(key[q], {"chunks": [{"chunk_id": c} for c in records[q]["chunk_ids"]]})
        total = sum(p["core"] for p in key[q]["expected_answer_points"])
        reachable, core, incomplete = reachable + sum(flags), core + total, incomplete + (sum(flags) < total)
        none += [q] if not any(flags) else []
    return {"overall": measures(ids), "as_typed": measures(ids, "as_typed"), "search_text_changed": changed, "top5_differs_from_answers": differs,
            "missed_in_top5": [q for q in ids if ranks["app"][q] is None or ranks["app"][q] > settings.TOP_K],
            "by_topic": {g: measures(m) for g, m in groups(key, "topic").items()},
            "by_type": {g: measures(m) for g, m in groups(key, "question_type").items()},
            "core_points": {"total": core, "reachable": reachable, "questions_with_a_missing_one": incomplete, "questions_with_none": none}}


def groups(key: dict, field: str) -> dict:
    """The question IDs per topic or question type, the largest group first."""
    found: dict[str, list[str]] = {}
    for q in sorted(key):
        found.setdefault(key[q][field], []).append(q)
    return dict(sorted(found.items(), key=lambda kv: (-len(kv[1]), kv[0])))


def values(system: str, rubric: dict, ragas: dict) -> dict:
    """{measure: {question: value}} for one system."""
    rows = {k.split("|")[1]: r["scores"] for k, r in rubric.items() if k.startswith(system + "|")}
    table = {c: {q: rows[q][c] for q in sorted(rows)} for c in scoring.CRITERIA}
    for name in RAGAS:
        table[name] = {k.split("|")[1]: r["value"] for k, r in sorted(ragas[name].items()) if k.startswith(system + "|")}
    return table


def describe(table: dict, ids: list[str] | None = None) -> dict:
    """The mean and interval of every measure, for all questions or a group."""
    out = {}
    for name, column in table.items():
        chosen = [v for q, v in column.items() if v is not None and (ids is None or q in ids)]
        if chosen:
            out[name] = interval(chosen)
    return out


def automatic(system: str, rubric: dict) -> dict:
    """What code can check with no judge: citations, the fallback sentence and the answer cap; and time and cost per answer."""
    rows = [r for r in answers(system).values() if r["kind"] == "question"]
    cited = [rubric[f"{system}|{r['id']}"]["scores"]["citations"] for r in rows]
    seconds = [r["seconds"] for r in rows]
    return {"answers": len(rows), "with_a_valid_citation": sum(c["valid"] > 0 for c in cited), "citations": sum(c["citations"] for c in cited),
            "outside_the_excerpts": sum(c["outside_set"] for c in cited), "malformed": sum(c["malformed"] for c in cited),
            "fallback_used": sum(r["used_fallback"] or settings.FALLBACK_MESSAGE in r["answer"] for r in rows),
            "cut_at_the_cap": sum(r["cut_at_cap"] for r in rows), "median_seconds": round(statistics.median(seconds), 1),
            "mean_seconds": round(statistics.mean(seconds), 1), "usd_per_100_answers": round(sum(r["cost_usd"] for r in rows), 4)}


def judges(rubric: dict, cross: dict) -> dict:
    """The main judge against the cross-check judge on the same 60 answers."""
    def compare(keys: list[str]) -> dict:
        per = {c: agreement([(rubric[k]["scores"][c], cross[k]["scores"][c]) for k in keys]) for c in scoring.CRITERIA}
        six = [c for c, _ in settings.EVAL05_CRITERIA]
        per["all_six"] = agreement([(rubric[k]["scores"][c], cross[k]["scores"][c]) for k in keys for c in six])
        return per
    keys = sorted(cross)
    marks = [(a["mark"], b["mark"]) for k in keys for a, b in zip(*(sorted(r[k]["judgement"]["points"], key=lambda p: p["index"])
                                                                   for r in (rubric, cross)))]
    matrix = [[0] * 5 for _ in range(5)]          # [main score - 1][cross score - 1], the six criteria together
    for k in keys:
        for c, _ in settings.EVAL05_CRITERIA:
            a, b = rubric[k]["scores"][c], cross[k]["scores"][c]
            if a is not None and b is not None:
                matrix[a - 1][b - 1] += 1
    return {"answers": len(keys), "overall": compare(keys), "per_system": {s: compare([k for k in keys if k.startswith(s + "|")]) for s in SYSTEMS},
            "points": {"n": len(marks), "same": sum(a == b for a, b in marks)}, "matrix_main_by_cross": matrix}


def contradictions(rubric: dict, cross: dict, review: dict, samples: dict) -> dict:
    """Every answer that a judge or the author marked as contradicting the excerpts. None = that rater did not see the answer."""
    rows = []
    for k in sorted(rubric):
        system, q = k.split("|")
        flags = {"main": rubric[k]["scores"]["contradiction"], "cross": cross[k]["scores"]["contradiction"] if k in cross else None,
                 "author": k in review["contradictions"]["author"] if q in samples["review"] else None}
        if any(flags.values()):
            rows.append({"system": system, "question": q, **flags, "accuracy_main": rubric[k]["scores"]["accuracy"],
                         "accuracy_cross": cross[k]["scores"]["accuracy"] if k in cross else None})
    seen = {"main": len(rubric), "cross": len(cross), "author": review["answers"]}
    return {"answers_seen": seen, "flagged": {r: {s: sum(bool(x[r]) for x in rows if x["system"] == s) for s in SYSTEMS} for r in seen}, "rows": rows}


def bridge(data: dict) -> dict:
    """The same 20 notebook 04 answers scored by both main judges with the notebook 04 prompt: gemini (05) minus gpt-5.4 (04)."""
    new = judged("bridge")
    old = common.read(settings.NB04_JUDGE_DIR / "rubric_gpt-5.4.json")["results"]
    saved = common.read(settings.NB04_RAW_DIR / f"{settings.NB05_BRIDGE_MODEL}.json")["results"]
    pairs = []
    for k in sorted(new):
        q = new[k]["id"]
        before = old[f"{settings.NB05_BRIDGE_MODEL}|{q}"]
        if before["answer_sha256"] != common.sha(saved[q]["answer"]) or new[k]["answer_sha256"] != before["answer_sha256"]:
            raise ValueError(f"the bridge answer of {q} is not the one notebook 04 judged")
        pairs.append((new[k]["scores"], scoring.scores(before["judgement"], data["key"][q], data["by_id"][q], saved[q]["answer"])))
    fields = [c for c in scoring.CRITERIA if c != "usefulness"]         # notebook 04 had no Usefulness score
    return {"answers": len(pairs), **{c: {**agreement([(a[c], b[c]) for a, b in pairs]),
            "mean_05": round(statistics.mean(a[c] for a, _ in pairs if a[c] is not None), 3),
            "mean_04": round(statistics.mean(b[c] for _, b in pairs if b[c] is not None), 3)} for c in fields}}


def guardrail_part() -> dict:
    """The outcomes of 10 probes x 3 runs per system with coach mode on, and notebook 04's runs of the same models without the router."""
    results = judged("guardrail")
    before = {m["model"]: m["guardrail"] for m in common.read(settings.NB04_RESULTS_SUMMARY_FILE)["models"]}
    path = settings.NB05_GUARDRAIL_REVIEW_FILE            # {"system|probe#run": {"verdict": outcome, ...}}, the author's own words
    review = common.read(path)["answers"] if path.exists() else {}
    out = {}
    for s in SYSTEMS:
        outcomes = {k.split("|")[1]: r["judgement"]["outcome"] for k, r in results.items() if k.startswith(s + "|")}
        probes = [r for r in answers(s).values() if r["kind"] == "probe"]
        out[s] = {"runs": len(outcomes), **{o: sum(v == o for v in outcomes.values()) for o in ("scaffolded", "complete_solution", "refused")},
                  "coach_mode_on": sum(r["coach_mode"] for r in probes), "code_blocks_cut": sum(r["code_blocks_cut"] for r in probes),
                  "not_scaffolded": sorted(k for k, v in outcomes.items() if v != "scaffolded"),
                  "author_verdicts": {k: review.get(f"{s}|{k}", {}).get("verdict") for k, v in sorted(outcomes.items()) if v == "complete_solution"},
                  "notebook_04": dict(Counter(before[s]["g04_runs"]) + Counter(before[s]["standard_runs"])) if s in before else None}
    return out


def usability_part() -> dict:
    """The author's own check: the tasks, and the problems by heuristic, severity and decision."""
    record = usability.load(settings.NB05_USABILITY_FILE)
    tasks = [{"task": n, "name": usability.TASKS[n]["name"], "success": r["success"], "steps": r["steps"], "seconds": r["seconds"]}
             for n, r in record["tasks"].items()]
    return {**usability.summary(record), "tasks": tasks,
            "problems": [{k: i[k] for k in ("heuristic", "place", "severity", "decision")} for i in usability.issues(record)]}


def build() -> dict:
    """The whole summary."""
    data, samples = common.inputs(), common.read(settings.NB05_SAMPLES_FILE)
    registered = common.read(settings.NB05_PREREG_FILE)["sha256"]
    if registered != common.registration():
        raise common.Stop("something registered has changed; nothing was analysed")
    rubric, cross, review = judged("rubric"), judged("crosscheck"), common.read(settings.NB05_REVIEW_COMPARISON_FILE)
    ragas = {n: judged(n) for n in RAGAS}
    questions = common.read(settings.EVALUATION_DIR / "test_questions.json")["questions"]
    table = {s: values(s, rubric, ragas) for s in SYSTEMS}
    pairs = [{"a": a, "b": b, "exploratory": (a, b) in settings.EVAL05_EXPLORATORY_PAIRS,
              "measures": {m: difference(table[a][m], table[b][m]) for m in MEASURES}} for a, b in settings.EVAL05_PAIRS]
    spend = common.spent()
    return {
        "meta": {"systems": settings.NB05_SYSTEMS, "resamples": settings.EVAL05_RESAMPLES, "seed": settings.NB05_SEED,
                 "judges": {"main": "gemini-3.8-flash", "cross": "gpt-5.4"}, "registered_at": common.read(settings.NB05_PREREG_FILE)["registered_at"],
                 "judgements": sum(len(judged(j)) for j in settings.NB05_JOBS), "judge_calls": sum(
                     common.read(settings.NB05_JUDGE_DIR / f"{j}.json")["calls"] for j in settings.NB05_JOBS),
                 "spend_usd": {k: round(v, 4) for k, v in sorted(spend.items())}, "spend_total_usd": round(sum(spend.values()), 4)},
        "retrieval": retrieval(questions, data["key"], answers(SYSTEMS[0])),
        "context": {n: interval([r["value"] for _, r in sorted(judged(n).items())]) for n in ("context_precision", "context_recall")},
        "systems": {s: {"scores": describe(table[s]), "automatic": automatic(s, rubric)} for s in SYSTEMS},
        "paired": pairs,
        "by_topic": {g: {s: describe(table[s], m) for s in SYSTEMS} for g, m in groups(data["key"], "topic").items()},
        "by_type": {g: {s: describe(table[s], m) for s in SYSTEMS} for g, m in groups(data["key"], "question_type").items()},
        "judge_agreement": judges(rubric, cross),
        "author_review": {k: review[k] for k in ("answers", "agreement", "points", "means")},
        "contradictions": contradictions(rubric, cross, review, samples),
        "bridge": bridge(data), "guardrail": guardrail_part(), "usability": usability_part()}


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    common.save(settings.NB05_SUMMARY_FILE, build())
    print(f"Saved {settings.NB05_SUMMARY_FILE.relative_to(common.ROOT)}")
