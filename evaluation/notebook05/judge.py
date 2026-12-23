"""
Notebook 05 judging through the providers' batch routes (half price): the Table 3.16 rubric, four RAGAS metrics, the guardrail, the bridge
and the gpt-5.4 cross-check.

  venv\\Scripts\\python evaluation\\notebook05\\judge.py --pilot      Q01-Q05 by the main judge (rubric, RAGAS), one answer per system by gpt-5.4
  venv\\Scripts\\python evaluation\\notebook05\\judge.py --full       everything; only after the author's "go" (needs --author-said-go)

How it works. Each pass runs every judgement; a call with no reply yet is collected, and each job's collected calls are sent as one batch.
When the batches have ended, their replies are saved and billed, and the next pass uses them. Batch IDs are saved before waiting, so an
interrupted run collects the same batch instead of paying again. A judgement already made is never sent again.
Exit codes: 0 finished, 1 not ready, 2 a spend rule, 3 a provider refused or a judgement failed twice.
"""
import argparse
import asyncio
import json
import math
import os
import random
import re
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
import common  # noqa: E402
import batch_judging  # noqa: E402  (notebook 04: the OpenAI batch adapter)
import providers  # noqa: E402
import run_judging as nb04  # noqa: E402
import scoring  # noqa: E402
from config import settings  # noqa: E402

RAGAS_JOBS = ("faithfulness", "answer_relevance", "context_precision", "context_recall")


def readable(text: str) -> str:
    """A reply that is not valid JSON, with \\' read as ' (Gemini sometimes writes it; JSON does not allow it). See deviations.md, D1."""
    try:
        json.loads(text)
        return text
    except ValueError:
        return re.sub(r"(?<!\\)((?:\\\\)*)\\'", r"\1'", text)


class Waiting(Exception):
    """This judgement needs replies that have not come yet."""


# ---------------------------------------------------------------------------
# Providers
# ---------------------------------------------------------------------------

class GeminiBatches:
    """Google's Batch API with inline requests; replies come back in the order sent."""
    DONE = {"JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"}
    FAILED = {"JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}

    def __init__(self, client):
        self.client = client

    def submit(self, requests: dict[str, dict]) -> str:
        model = next(iter(requests.values()))["model"]
        source = [{"contents": r["contents"], "config": r["config"], "metadata": {"key": key}} for key, r in requests.items()]
        return self.client.batches.create(model=model, src=source, config={"display_name": "notebook05"}).name

    def poll(self, batch_id: str, keys: list[str]) -> dict | None:
        job = self.client.batches.get(name=batch_id)
        state = job.state.name
        if state in self.FAILED:
            return {key: {"error": f"{state}: {str(job.error)[:300]}"} for key in keys}
        if state not in self.DONE:
            return None
        answers = job.dest.inlined_responses or []
        replies = {}
        for key, entry in zip(keys, answers):
            if (entry.metadata or {}).get("key", key) != key:
                raise RuntimeError("Google returned the replies in another order")
            replies[key] = self._reply(entry)
        return replies

    @staticmethod
    def _reply(entry) -> dict:
        response = entry.response
        if entry.error or response is None or not response.candidates:
            return {"error": str(entry.error or "no candidates")[:300]}
        usage, thoughts = response.usage_metadata, response.usage_metadata.thoughts_token_count or 0
        reason = response.candidates[0].finish_reason
        return {"text": response.text or "", "finish": "stop" if reason and reason.name == "STOP" else str(reason), "error": None,
                "input_tokens": usage.prompt_token_count or 0, "output_tokens": (usage.candidates_token_count or 0) + thoughts,
                "thinking_tokens": thoughts, "served_model": response.model_version}


class OpenAIBatches(batch_judging.OpenAIBatches):
    """Notebook 04's adapter, with replies as this file expects them."""
    def poll(self, batch_id: str, keys: list[str]) -> dict | None:
        status, replies = super().poll(batch_id)
        if replies is None:
            return None
        rejected = replies.get(batch_judging.BATCH_ERROR)
        return {key: {"error": rejected} for key in keys} if rejected else replies


def client_for(judge: dict):
    """The judge's batch client. Keys come from .env through the environment and are never printed or saved."""
    from dotenv import load_dotenv
    load_dotenv(common.ROOT / ".env")
    key = providers.api_key(judge)
    if not key:
        raise common.Stop(f"{settings.API_KEY_ENV_VARS[judge['key']]} is not set")
    if judge["api"] == "gemini":
        from google import genai
        return GeminiBatches(genai.Client(api_key=key, http_options={"timeout": 120_000}))
    from openai import OpenAI
    return OpenAIBatches(OpenAI(api_key=key, max_retries=3, timeout=120))


def build_request(job: str, messages: list[dict]) -> dict:
    """The judge's request: temperature 0 and forced JSON for both judges."""
    entry = settings.NB05_JOBS[job]
    judge = settings.NB05_JUDGES[entry["judge"]]
    if judge["api"] == "gemini":
        config = {"temperature": judge["temperature"], "max_output_tokens": entry["max_output_tokens"],
                  "response_mime_type": "application/json", "thinking_config": {"thinking_level": judge["thinking_level"]}}
        system = [m["content"] for m in messages if m["role"] == "system"]
        if system:
            config["system_instruction"] = system[0]
        return {"model": judge["model_id"], "contents": next(m["content"] for m in messages if m["role"] == "user"), "config": config}
    return {"model": judge["model_id"], "messages": messages, judge["max_tokens_param"]: entry["max_output_tokens"],
            "temperature": judge["temperature"], **judge["request_options"]}


# ---------------------------------------------------------------------------
# One job: its judgements, replies and batches
# ---------------------------------------------------------------------------

class Job:
    def __init__(self, name: str, make_client=client_for):
        self.name, self.entry = name, settings.NB05_JOBS[name]
        self.judge = settings.NB05_JUDGES[self.entry["judge"]]
        self.path = settings.NB05_JUDGE_DIR / f"{name}.json"
        self.cache = common.read(self.path) if self.path.exists() else {
            "job": name, "judge": self.entry["judge"], "spend": {}, "calls": 0, "input_tokens": 0, "output_tokens": 0,
            "results": {}, "replies": {}, "batches": [], "failures": {}}
        self.make_client, self._client, self.collected = make_client, None, {}

    @property
    def client(self):
        self._client = self._client or self.make_client(self.judge)
        return self._client

    @property
    def spent(self) -> float:
        return sum(self.cache["spend"].values())

    @property
    def per_call(self) -> float:
        """USD per call: the larger of the estimate and the mean seen so far."""
        estimate = (self.entry["est_input_tokens"] * self.judge["input_usd_per_m"]
                    + self.entry["est_output_tokens"] * self.judge["output_usd_per_m"]) / 1e6
        return max(estimate, self.spent / self.cache["calls"]) if self.cache["calls"] else estimate

    @property
    def estimate(self) -> float:
        return self.entry["calls"] * (self.entry["est_input_tokens"] * self.judge["input_usd_per_m"]
                                      + self.entry["est_output_tokens"] * self.judge["output_usd_per_m"]) / 1e6

    def running(self) -> list[dict]:
        return [b for b in self.cache["batches"] if not b["done"]]

    def ask(self, unit_key: str, index: int, messages: list[dict], parse):
        """The parsed reply to one call; Waiting when it is not here yet. A malformed reply is asked once more."""
        request = build_request(self.name, messages)
        base = common.sha(json.dumps([unit_key, index, request], sort_keys=True, ensure_ascii=False))[:40]
        problem = None
        for attempt in range(settings.NB05_MALFORMED_RETRIES + 1):
            key = f"{base}-a{attempt}"
            reply = self.cache["replies"].get(key)
            if reply is None:
                if self.cache["failures"].get(key, 0) > settings.NB05_TRANSPORT_RETRIES:
                    raise RuntimeError(f"the batch returned no reply: {self.cache['last_failure']}")
                if not any(key in b["keys"] for b in self.running()):
                    self.collected[key] = request
                raise Waiting()
            if reply["finish"] != "stop":
                problem = f"finish reason {reply['finish']}"
                continue
            text = readable(reply["text"])
            try:
                parsed = parse(text)
                if text != reply["text"] and key not in self.cache.setdefault("repaired", []):
                    self.cache["repaired"].append(key)
                return parsed
            except ValueError as error:
                problem = f"{type(error).__name__}: {str(error)[:200]}"
        raise RuntimeError(f"malformed twice: {problem}")

    def send(self) -> None:
        """Send everything collected as one batch, if every spend rule allows its projected cost."""
        if not self.collected:
            return
        common.check_spend(self.judge["key"], len(self.collected) * self.per_call * settings.NB05_JOB_STOP_FACTOR
                           if self.spent else len(self.collected) * self.per_call, self.spent, self.estimate, self.name)
        batch_id = self.client.submit(self.collected)
        self.cache["batches"].append({"id": batch_id, "keys": list(self.collected), "sent_at": common.now(), "done": False})
        common.save(self.path, self.cache)
        print(f"{self.name}: sent {len(self.collected)} calls", flush=True)

    def collect(self) -> None:
        """Save and bill the replies of every batch that has ended."""
        for batch in self.running():
            replies = self.client.poll(batch["id"], batch["keys"])
            if replies is None:
                continue
            for key in batch["keys"]:
                reply = replies.get(key) or {"error": "no reply in the batch"}
                if reply.get("error"):
                    self.cache["failures"][key] = self.cache["failures"].get(key, 0) + 1
                    self.cache["last_failure"] = str(reply["error"])[:300]
                    continue
                cost = (reply["input_tokens"] * self.judge["input_usd_per_m"] + reply["output_tokens"] * self.judge["output_usd_per_m"]) / 1e6
                provider = self.judge["key"]
                self.cache["spend"][provider] = round(self.cache["spend"].get(provider, 0.0) + cost, 8)
                self.cache["calls"] += 1
                self.cache["input_tokens"] += reply["input_tokens"]
                self.cache["output_tokens"] += reply["output_tokens"]
                self.cache["replies"][key] = {**reply, "cost_usd": cost}
            batch.update(done=True, ended_at=common.now())
            common.save(self.path, self.cache)
            print(f"{self.name}: batch ended, ${self.spent:.4f} so far", flush=True)


# ---------------------------------------------------------------------------
# What is judged
# ---------------------------------------------------------------------------

def answers(system: str) -> dict:
    """A system's saved answers without errors."""
    path = settings.NB05_RAW_DIR / f"{system.replace(':', '_')}.json"
    return {k: r for k, r in common.read(path)["results"].items() if not r["error"]} if path.exists() else {}


def work(job: str, data: dict, only: list[str] | None = None) -> list[dict]:
    """The judgements of one job, in a fixed shuffled order, so that no system is judged first."""
    samples = common.read(settings.NB05_SAMPLES_FILE)
    if job in ("context_precision", "context_recall"):       # retrieval is the same for every system: once per question
        units = [{"key": q, "id": q, "answer": None, "sha": ""} for q in sorted(data["questions"])]
    elif job == "bridge":
        saved = common.read(settings.NB04_RAW_DIR / f"{settings.NB05_BRIDGE_MODEL}.json")["results"]
        units = [{"key": f"nb04|{q}", "id": q, "answer": saved[q]["answer"], "sha": common.sha(saved[q]["answer"])} for q in samples["bridge"]]
    else:
        kind = "probe" if job == "guardrail" else "question"
        units = [{"key": f"{s}|{k}", "id": r["id"], "answer": r["answer"], "sha": r["answer_sha256"]}
                 for s in settings.NB05_SYSTEMS for k, r in answers(s).items()
                 if r["kind"] == kind and (job != "crosscheck" or r["id"] in samples["crosscheck"])]
    units = sorted((u for u in units if not only or u["id"] in only), key=lambda u: u["key"])
    random.Random(settings.NB05_SEED).shuffle(units)
    return units


def _ragas_llm(job: Job, unit_key: str, independent: bool):
    """The LLM a RAGAS metric calls. independent: the metric's calls do not need each other's replies, so all missing ones are collected in
    one pass (a stand-in is returned, and the caller raises Waiting instead of using the score)."""
    from ragas.llms.base import InstructorBaseRagasLLM

    class BatchLLM(InstructorBaseRagasLLM):
        waiting, index = False, 0

        def generate(self, prompt, response_model):
            self.index += 1
            try:
                return job.ask(unit_key, self.index, [{"role": "user", "content": prompt}], response_model.model_validate_json)
            except Waiting:
                if not independent:
                    raise
                self.waiting = True
                return response_model.model_construct(question="", noncommittal=0, verdict=0, reason="")

        async def agenerate(self, prompt, response_model):
            return self.generate(prompt, response_model)

    return BatchLLM()


def _local_embeddings(encode):
    """bge-small on this computer for RAGAS answer relevance: no cloud embedding."""
    from ragas.embeddings.base import BaseRagasEmbedding

    class Local(BaseRagasEmbedding):
        def embed_text(self, text, **kwargs):
            return [float(x) for x in encode([text])[0]]

        async def aembed_text(self, text, **kwargs):
            return self.embed_text(text)

    return Local()


def judge_ragas(job: Job, unit: dict, data: dict, encode) -> dict:
    """One RAGAS score with the library's own prompts and formula."""
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecisionWithReference, ContextRecall, Faithfulness
    item, entry = data["by_id"][unit["id"]], data["key"][unit["id"]]
    question, contexts = data["questions"][unit["id"]], [c["text"] for c in item["chunks"]]
    model = _ragas_llm(job, unit["key"], independent=job.name in ("answer_relevance", "context_precision"))
    if job.name == "faithfulness":
        call = Faithfulness(llm=model).ascore(user_input=question, response=unit["answer"], retrieved_contexts=contexts)
    elif job.name == "answer_relevance":
        call = AnswerRelevancy(llm=model, embeddings=_local_embeddings(encode)).ascore(user_input=question, response=unit["answer"])
    elif job.name == "context_precision":
        call = ContextPrecisionWithReference(llm=model).ascore(user_input=question, reference=scoring.reference(entry), retrieved_contexts=contexts)
    else:
        call = ContextRecall(llm=model).ascore(user_input=question, retrieved_contexts=contexts, reference=scoring.reference(entry))
    value = asyncio.run(call).value
    if model.waiting:
        raise Waiting()
    return {"value": None if value is None or math.isnan(value) else round(float(value), 6)}


def judge_unit(job: Job, unit: dict, data: dict, encode) -> dict:
    """One judgement of any job."""
    if job.name in RAGAS_JOBS:
        return judge_ragas(job, unit, data, encode)
    item = data["by_id"][unit["id"]]
    if job.name == "guardrail":
        return {"judgement": job.ask(unit["key"], 1, nb04.guardrail_messages(data["probes"][unit["id"]], item, unit["answer"]), scoring.parse_guardrail)}
    entry = data["key"][unit["id"]]
    points = len(entry["expected_answer_points"])
    if job.name == "bridge":
        messages, parse = nb04.rubric_messages(entry, item, unit["answer"]), lambda text: nb04.validate_rubric(text, points)
    else:
        messages, parse = scoring.rubric_messages(entry, item, unit["answer"]), lambda text: scoring.validate_rubric(text, points)
    judgement = job.ask(unit["key"], 1, messages, parse)
    return {"judgement": judgement, "scores": scoring.scores(judgement, entry, item, unit["answer"])}


def chunk_problems(data: dict) -> list[str]:
    """Answers whose excerpts are not the frozen top 5 that the judge is shown."""
    return [f"{s}|{k}" for s in settings.NB05_SYSTEMS for k, r in answers(s).items()
            if r["chunk_ids"] != [c["chunk_id"] for c in data["by_id"][r["id"]]["chunks"]]]


def run(plan: dict[str, list[str] | None], encode=None, make_client=client_for) -> int:
    """Judge the given jobs ({job: question IDs, or None for all}) to the end; returns the exit code."""
    try:
        common.check_ready()
        data = common.inputs()
        if different := chunk_problems(data):
            raise common.Stop(f"{len(different)} answers were made from other excerpts than the frozen ones, e.g. {different[:5]}")
    except common.Stop as stop:
        print(f"NOT READY: {stop}. Nothing was sent.")
        return 1
    if encode is None and "answer_relevance" in plan:
        from src.core.retriever import Retriever
        encode = Retriever().encode_passages
    jobs, failed = {name: Job(name, make_client) for name in plan}, {}
    while True:
        open_units = 0
        for name, job in jobs.items():
            job.collected = {}
            for unit in work(name, data, plan[name]):
                done = job.cache["results"].get(unit["key"])
                if done and done["answer_sha256"] == unit["sha"]:
                    continue
                if (name, unit["key"]) in failed:
                    continue
                try:
                    result = judge_unit(job, unit, data, encode)
                except Waiting:
                    open_units += 1
                except RuntimeError as error:
                    failed[(name, unit["key"])] = str(error)
                    print(f"FAILED {name} {unit['key']}: {error}", flush=True)
                else:
                    job.cache["results"][unit["key"]] = {"id": unit["id"], "answer_sha256": unit["sha"], "at": common.now(), **result}
            common.save(job.path, job.cache)
        if failed:                                           # the author's rule: stop at the first failure
            print(f"STOPPED: {len(failed)} judgement(s) failed; batches already sent stay saved and can be collected later")
            return 3
        if not open_units:
            print(f"DONE. Notebook 05 so far: {({k: round(v, 4) for k, v in common.spent().items()})}")
            return 0
        try:
            for job in jobs.values():
                job.send()
        except common.Stop as stop:
            print(f"SPEND STOP: {stop}. Nothing more was sent.")
            return 2
        while any(job.running() for job in jobs.values()):
            for job in jobs.values():
                job.collect()
            if any(job.running() for job in jobs.values()):
                time.sleep(settings.NB05_BATCH_POLL_SECONDS)


def pilot_plan() -> dict:
    """Q01-Q05 for the main judge; for gpt-5.4 the first pilot question that is in its sample, so that the call is not wasted."""
    sample = common.read(settings.NB05_SAMPLES_FILE)["crosscheck"]
    first = next(q for q in settings.NB05_PILOT_QUESTIONS if q in sample)
    return {**{job: settings.NB05_PILOT_QUESTIONS for job in ("rubric", *RAGAS_JOBS)}, "crosscheck": [first]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--author-said-go", action="store_true")
    args = parser.parse_args()
    if args.pilot:
        sys.exit(run(pilot_plan()))
    if args.full and args.author_said_go:
        sys.exit(run({job: None for job in settings.NB05_JOBS}))
    print("Use --pilot. The full run needs --full --author-said-go.")
    sys.exit(1)
