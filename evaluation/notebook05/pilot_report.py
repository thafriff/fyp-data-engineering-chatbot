"""
Pilot figures from the saved caches: generation counts, real tokens and cost, the measured cost per call, the full-run estimate against
each limit, and the pilot scores. Reads files only; prints no answer text.

  venv\\Scripts\\python evaluation\\notebook05\\pilot_report.py
"""
import statistics

import common
import judge
from config import settings


def main() -> None:
    for system in settings.NB05_SYSTEMS:
        cache = common.read(settings.NB05_RAW_DIR / f"{system.replace(':', '_')}.json")
        records = list(cache["results"].values())
        print(f"{system}: {sum(not r['error'] for r in records)}/130, errors {sum(bool(r['error']) for r in records)}, "
              f"in {sum(r.get('input_tokens') or 0 for r in records)}, out {sum(r.get('output_tokens') or 0 for r in records)}, spend {cache['spend']}")
    need: dict[str, float] = {}
    for name, entry in settings.NB05_JOBS.items():
        job = judge.Job(name)
        calls = job.cache["calls"]
        mean = job.spent / calls if calls else job.per_call
        rest = (entry["calls"] - calls) * mean
        need[job.judge["key"]] = need.get(job.judge["key"], 0.0) + rest
        thinking = sum(r.get("thinking_tokens") or 0 for r in job.cache["replies"].values())
        print(f"{name}: calls {calls}/{entry['calls']}, in/call {job.cache['input_tokens'] / calls if calls else 0:.0f}, out/call "
              f"{job.cache['output_tokens'] / calls if calls else 0:.0f} (thinking {thinking / calls if calls else 0:.0f}), spent ${job.spent:.4f}, "
              f"${mean:.6f}/call{'' if calls else ' (estimate, not in the pilot)'}, full run ${job.spent + rest:.3f} vs 120% stop "
              f"${job.estimate * settings.NB05_JOB_STOP_FACTOR:.3f}, failures {sum(job.cache['failures'].values())}")
    print("spent", common.spent(), "still needed", need)
    print("whole notebook RM", round((sum(common.spent().values()) + sum(need.values())) * settings.NB04_USD_TO_MYR, 2))
    rubric = judge.Job("rubric").cache["results"]
    cross = judge.Job("crosscheck").cache["results"]
    for system in settings.NB05_SYSTEMS:
        rows = {k.split("|")[1]: r["scores"] for k, r in rubric.items() if k.startswith(system + "|")}
        line = {c: [rows[q][c] for q in sorted(rows)] for c in ("accuracy", "completeness", "relevance", "clarity", "usefulness", "alignment")}
        print(system, {c: (v, round(statistics.mean(x for x in v if x is not None), 2)) for c, v in line.items()},
              "contradictions", sum(r["contradiction"] for r in rows.values()))
        for name in ("faithfulness", "answer_relevance"):
            values = [r["value"] for k, r in sorted(judge.Job(name).cache["results"].items()) if k.startswith(system + "|")]
            print("  ", name, values)
        for key, r in cross.items():
            if key.startswith(system + "|"):
                print("   gpt-5.4", key.split("|")[1], {c: r["scores"][c] for c in line}, "| gemini", {c: rows[key.split("|")[1]][c] for c in line})
    for name in ("context_precision", "context_recall"):
        print(name, [r["value"] for _, r in sorted(judge.Job(name).cache["results"].items())])


if __name__ == "__main__":
    main()
