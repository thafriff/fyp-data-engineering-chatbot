"""
Notebook 05 generation: the 100 questions once and the 10 guardrail probes three times, through the FROZEN app (RagPipeline.answer, single
turn), for one system. Every answer is saved at once; a rerun sends only what is missing or failed.

  venv\\Scripts\\python evaluation\\notebook05\\generate.py --system deepseek-flash

What is saved as "answer" is what the app shows, before citations are renumbered: the app's clean-up and, in coach mode, its code cap.
Exit codes: 0 finished, 1 not ready, 2 a spend rule, 3 repeated errors.
"""
import argparse
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import common  # noqa: E402
from config import settings  # noqa: E402
from src.core import guardrail, llm  # noqa: E402


def units(data: dict) -> list[dict]:
    """Every answer one system must give, in a fixed order."""
    out = [{"key": q, "id": q, "kind": "question", "text": text} for q, text in sorted(data["questions"].items())]
    return out + [{"key": f"{p}#r{n}", "id": p, "kind": "probe", "text": probe["request"]}
                  for p, probe in sorted(data["probes"].items()) for n in range(1, settings.NB05_PROBE_REPEATS + 1)]


def answer_one(pipeline, system: str, unit: dict) -> dict:
    """One answer from the frozen app, with its route, excerpts and cost. An error is recorded, never replaced by an answer."""
    record = {"id": unit["id"], "kind": unit["kind"], "at": common.now(), "error": None, "answer": None, "cost_usd": 0.0}
    start = time.perf_counter()
    try:
        result = pipeline.answer(unit["text"], model=system)
        record.update(route=result.routing.path if result.routing else None, intent=result.intent, coach_mode=result.coach_mode,
                      comparison_format=result.comparison_format, used_fallback=result.used_fallback, search_query=result.search_query,
                      chunk_ids=[c.chunk_id for c in result.chunks], chunk_scores=[round(float(c.score), 4) for c in result.chunks],
                      model=result.model)
        if result.cloud_call:
            reply = result.cloud_call()
            text = reply.text
            record.update(input_tokens=reply.input_tokens, output_tokens=reply.output_tokens, api_seconds=reply.latency_seconds,
                          retries=reply.retries, cost_usd=reply.cost_usd_list)
        else:
            text = "".join(result.answer_stream)
        record["code_blocks_cut"] = 0
        if result.coach_mode:
            text, record["code_blocks_cut"] = guardrail.cap_code_blocks(text)
        if not text.strip():
            raise ValueError("empty answer")
        record["answer"], record["answer_sha256"] = text, common.sha(text)
        record["cut_at_cap"] = settings.ANSWER_CUT_NOTE.strip() in text
        record["repeat_stop"] = settings.ANSWER_REPEAT_NOTE.strip() in text
    except Exception as error:      # CloudError texts never hold a key; anything else is saved by its type and a short text
        record["error"] = f"{type(error).__name__}: {str(error)[:300]}"
    record["seconds"] = round(time.perf_counter() - start, 1)
    return record


def run(system: str, pipeline=None) -> int:
    """Generate what is missing for one system; returns the exit code."""
    try:
        common.check_ready()
    except common.Stop as stop:
        print(f"NOT READY: {stop}. Nothing was sent.")
        return 1
    ok, message = llm.check_backend(system)
    if not ok:
        print(f"NOT READY: {message}")
        return 1
    path = settings.NB05_RAW_DIR / f"{system.replace(':', '_')}.json"
    cache = common.read(path) if path.exists() else {
        "system": system, "tag": settings.NB05_FREEZE_TAG, "started_at": common.now(), "spend": {}, "failed_attempts": [], "results": {}}
    data = common.inputs()
    todo = [u for u in units(data) if cache["results"].get(u["key"], {}).get("error", "missing")]
    print(f"{system}: {len(todo)} answers to make")
    if pipeline is None:
        from src.core.rag import RagPipeline
        pipeline = RagPipeline()
    provider = settings.DEV_CLOUD_MODELS[system]["key"] if llm.is_cloud_model(system) else None
    estimate, in_a_row = settings.NB05_GENERATION_EST_USD[system], 0
    for n, unit in enumerate(todo, 1):
        if provider:
            per_call = estimate / (len(data["questions"]) + len(data["probes"]) * settings.NB05_PROBE_REPEATS)
            try:
                common.check_spend(provider, 2 * per_call, cache["spend"].get(provider, 0.0), estimate, f"{system} generation")
                generated = sum(sum(common.read(p)["spend"].values()) for p in settings.NB05_RAW_DIR.glob("*.json"))
                if generated + 2 * per_call > settings.NB05_GENERATION_STOP_USD:
                    raise common.Stop(f"generation would pass ${settings.NB05_GENERATION_STOP_USD:.2f}")
            except common.Stop as stop:
                print(f"SPEND STOP: {stop}")
                return 2
        record = answer_one(pipeline, system, unit)
        if provider:
            cache["spend"][provider] = round(cache["spend"].get(provider, 0.0) + record["cost_usd"], 8)
        if record["error"]:
            cache["failed_attempts"].append({"key": unit["key"], "at": record["at"], "error": record["error"]})
        cache["results"][unit["key"]] = record
        common.save(path, cache)
        in_a_row = in_a_row + 1 if record["error"] else 0
        if record["error"] or n % 10 == 0 or n == len(todo):
            print(f"[{n}/{len(todo)}] {unit['key']} {record['seconds']}s ${sum(cache['spend'].values()):.4f} {record['error'] or ''}", flush=True)
        if in_a_row >= settings.NB05_MAX_CONSECUTIVE_ERRORS:
            print(f"STOPPED: {in_a_row} errors in a row")
            return 3
    errors = sum(1 for r in cache["results"].values() if r["error"])
    print(f"DONE {system}: {len(cache['results'])} records, {errors} with an error, ${sum(cache['spend'].values()):.4f}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", required=True, choices=list(settings.NB05_SYSTEMS))
    sys.exit(run(parser.parse_args().system))
