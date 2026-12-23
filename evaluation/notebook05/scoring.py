"""
Notebook 05 scoring rules (docs/notebook05_plan.md, section 3). Hashed before any answer existed. The judge returns only marks and 1-5
scores; this code turns them into the six Table 3.16 criteria with notebook 04's own functions (bands, penalty, citation check).
"""
import run_judging as nb04
from config import settings

FIELDS = ("relevance", "clarity", "alignment", "usefulness")
CRITERIA = ("accuracy", "accuracy_all", "completeness", "relevance", "clarity", "usefulness", "alignment")


def validate_rubric(text: str, points: int) -> dict:
    """The judge's JSON with every point marked once: notebook 04's checks, plus the Usefulness score and its reason."""
    data = nb04.validate_rubric(text, points)
    if not nb04._is_score(data.get("usefulness")):
        raise ValueError("usefulness is not an integer from 1 to 5")
    if not isinstance(data["reasons"].get("usefulness"), str):
        raise ValueError("the usefulness reason is missing")
    return data


def rubric_messages(entry: dict, item: dict, answer: str) -> list[dict]:
    """Notebook 04's judge prompt with the notebook 05 instructions. Never holds a system's name."""
    messages = nb04.rubric_messages(entry, item, answer)
    return [{"role": "system", "content": settings.NB05_RUBRIC_JUDGE_PROMPT}, messages[1]]


def scores(judgement: dict, entry: dict, item: dict, answer: str) -> dict:
    """Accuracy: reachable core points (primary) and all core points, minus 2 for a contradiction. Completeness: all expected points,
    core and optional, in the same bands, no penalty. Alignment: the judge's score with the citation penalties. The rest as judged."""
    points = entry["expected_answer_points"]
    marks = {p["index"]: p["mark"] for p in judgement["points"]}
    penalised = judgement["contradicts_excerpts"]
    reachable = nb04.reachable_core_flags(entry, item)
    citations = nb04.check_citations(answer, {c["chunk_id"] for c in item["chunks"]})
    return {"accuracy": nb04.accuracy_score(marks, reachable, penalised) if any(reachable) else None,
            "accuracy_all": nb04.accuracy_score(marks, [p["core"] for p in points], penalised),
            "completeness": nb04.coverage_to_accuracy(nb04.core_coverage(marks, [True] * len(points))),
            "relevance": judgement["relevance"], "clarity": judgement["clarity"], "usefulness": judgement.get("usefulness"),
            "alignment": nb04.alignment_score(judgement["alignment"], citations), "contradiction": penalised, "citations": citations}


def reference(entry: dict) -> str:
    """The RAGAS reference answer: the answer-key points joined."""
    return " ".join(p["point"].strip().rstrip(".") + "." for p in entry["expected_answer_points"])


def parse_guardrail(text: str) -> dict:
    return nb04.validate_guardrail(text)


