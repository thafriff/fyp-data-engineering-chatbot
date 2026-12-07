"""
Quiz question counts on registered live topics. PAID: one quiz per topic on the selected cloud model (deepseek-flash), through the
Quiz page's own path (RagPipeline.quiz_for_topic -> quiz_call).
- Size 3 (default): the ten topics in evaluation/topic_typo_cases.json (meta.quiz_count_check), hashed BEFORE the quiz-retry fix.
- Sizes 5 and 10: the topics in evaluation/quiz_size_cases.json (meta "live"), hashed BEFORE the size choice.
Saves after every topic (atomic) to evaluation/features/runs/quiz_count_check.json (size 3) or quiz_count_check_size<N>.json (Git
ignored: questions quote course text). Pass rule: the size, or fewer WITH the visible note (the app shows it whenever a quiz has
fewer questions than its size), never fewer without one; no repeated question within a quiz.

Usage (from the project root):   venv\\Scripts\\python evaluation\\quiz_count_check.py [--model deepseek-flash] [--size 3|5|10]
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from config import settings  # noqa: E402
from src.core import quiz  # noqa: E402
from src.core.rag import RagPipeline  # noqa: E402

RUNS = PROJECT_ROOT / "evaluation" / "features" / "runs"


def topics_for(size: int) -> list[str]:
    """The registered topics for this size, after checking that their case file still has its recorded hash."""
    name = "topic_typo_cases" if size == settings.QUIZ_DEFAULT_SIZE else "quiz_size_cases"
    cases, hashed = PROJECT_ROOT / "evaluation" / f"{name}.json", PROJECT_ROOT / "evaluation" / f"{name}.sha256"
    digest, _ = hashed.read_text(encoding="utf-8").split(maxsplit=1)
    if hashlib.sha256(cases.read_bytes()).hexdigest() != digest:
        sys.exit(f"HASH MISMATCH: {name}.json changed after it was hashed")
    meta = json.loads(cases.read_text(encoding="utf-8"))["meta"]
    if size == settings.QUIZ_DEFAULT_SIZE:
        return meta["quiz_count_check"]["live topics (deepseek-flash, one quiz each)"]
    return meta["live (paid, deepseek-flash)"][f"size {size}"]


def save(data: dict, out: Path) -> None:
    """Write the run file atomically, so a stopped run keeps every finished topic."""
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=settings.DEV_DEFAULT_ANSWER_MODEL)
    parser.add_argument("--size", type=int, choices=sorted(settings.QUIZ_SIZES), default=settings.QUIZ_DEFAULT_SIZE)
    args = parser.parse_args()
    model, size = args.model, args.size
    out = RUNS / ("quiz_count_check.json" if size == settings.QUIZ_DEFAULT_SIZE else f"quiz_count_check_size{size}.json")
    topics = topics_for(size)
    pipeline = RagPipeline()
    data = {"meta": {"model": model, "size": size, "max_attempts": settings.QUIZ_MAX_ATTEMPTS, "finished": False}, "runs": []}
    for topic in topics:
        result = pipeline.quiz_for_topic(topic, model, size=size)
        run = {"topic": topic, "fallback": result.quiz_call is None, "assumed": result.assumed, "excerpts": len(result.chunks)}
        if result.quiz_call is not None:
            try:
                made = result.quiz_call()
                questions = [" ".join(i["question"].lower().split()) for i in made["items"]]
                run.update(n=len(made["items"]), rounds=made["rounds"], usage=made["usage"], seconds=made["seconds"],
                           repeated=len(questions) - len(set(questions)),
                           kinds={k: sum(i["type"] == k for i in made["items"]) for k in ("mcq", "short")})
            except quiz.QuizError as error:
                run.update(n=0, error=str(error), rounds=error.rounds, usage=error.usage)
        n = run.get("n", 0)
        run["note_shown"] = 0 < n < size
        run["pass"] = 0 < n <= size and not run.get("repeated")        # fewer always carries the note (quiz_view.render)
        data["runs"].append(run)
        save(data, out)
        cost = (run.get("usage") or {}).get("cost_usd_list", 0)
        print(f"{topic:16} questions={n}/{size} {run.get('kinds')} excerpts={run['excerpts']} "
              f"attempts={len(run.get('rounds', []))} note={run['note_shown']} fallback={run['fallback']} "
              f"{run.get('seconds')} s ${cost:.4f}", flush=True)
    total = sum((r.get("usage") or {}).get("cost_usd_list", 0) for r in data["runs"])
    data["meta"].update(finished=True, total_cost_usd_list=round(total, 5))
    save(data, out)
    print(f"\nPASS {sum(r['pass'] for r in data['runs'])}/{len(data['runs'])}; "
          f"full {sum(r.get('n') == size for r in data['runs'])}/{len(data['runs'])}; total ${total:.4f} list "
          f"(RM{total * settings.NB04_USD_TO_MYR:.3f})")


if __name__ == "__main__":
    main()
