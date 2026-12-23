"""
Shared parts of the notebook 05 runners: the frozen-app check, the pre-registration (samples and hashes made before any answer), the
inputs, atomic saving and the spend rules. No model is called here.
"""
import hashlib
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for folder in (ROOT, ROOT / "evaluation" / "notebook04"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import run_generation  # noqa: E402
import run_judging as nb04  # noqa: E402
from config import settings  # noqa: E402

SCORING_FILE = Path(__file__).resolve().parent / "scoring.py"


class Stop(Exception):
    """A rule says that nothing more may be sent."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha(path: Path) -> str:
    """The hash of a text file with LF line ends, so that Git's line-end conversion does not change it."""
    return sha(path.read_text(encoding="utf-8").replace("\r\n", "\n"))


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


save = run_generation.save_cache      # atomic write


# ---------------------------------------------------------------------------
# The frozen app
# ---------------------------------------------------------------------------

def frozen_problems() -> list[str]:
    """Why the app in this folder is not the frozen one: src/ must equal the tag, settings.py may only have text added after it."""
    def git(*args) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8")
    problems = []
    if git("diff", settings.NB05_FREEZE_TAG, "--", "src").strip() or git("ls-files", "--others", "--exclude-standard", "src").strip():
        problems.append("src/ differs from the tag")
    frozen = git("show", f"{settings.NB05_FREEZE_TAG}:config/settings.py").replace("\r\n", "\n").rstrip()
    if not (ROOT / "config" / "settings.py").read_text(encoding="utf-8").replace("\r\n", "\n").startswith(frozen):
        problems.append("the frozen part of settings.py was changed")
    if not sha(settings.SYSTEM_PROMPT).startswith(settings.NB05_SYSTEM_PROMPT_SHA):
        problems.append("SYSTEM_PROMPT changed")
    return problems


# ---------------------------------------------------------------------------
# Samples and pre-registration
# ---------------------------------------------------------------------------

def inputs() -> dict:
    """The questions, the answer key, the probes and the notebook 04 frozen items, each by ID."""
    data = nb04.load_inputs()
    questions = read(settings.EVALUATION_DIR / "test_questions.json")["questions"]
    return {**data, "questions": {q["id"]: q["question"] for q in questions}}


def draw_samples(key: dict) -> dict:
    """crosscheck: 20 questions stratified by type (the notebook 04 rule and seed). review: 10 of those, stratified the same way, the
    seeded draw that covers most topics. bridge: the cross-check questions. Every sample is used for all systems."""
    cross = nb04.crosscheck_questions(key)
    by_type: dict[str, list[str]] = {}
    for q in cross:
        by_type.setdefault(key[q]["question_type"], []).append(q)
    size = settings.NB05_REVIEW_PER_SYSTEM
    share = {t: len(ids) * size / len(cross) for t, ids in by_type.items()}
    counts = {t: int(v) for t, v in share.items()}
    for t in sorted(share, key=lambda t: (share[t] - counts[t], t), reverse=True)[:size - sum(counts.values())]:
        counts[t] += 1
    rng = random.Random(settings.NB05_SEED)
    draws = [sorted(q for t in sorted(by_type) for q in rng.sample(by_type[t], counts[t])) for _ in range(settings.NB05_TOPIC_DRAWS)]
    review = max(draws, key=lambda d: len({key[q]["topic"] for q in d}))       # max keeps the first of equal draws
    return {"seed": settings.NB05_SEED, "systems": list(settings.NB05_SYSTEMS), "crosscheck": cross, "review": review, "bridge": cross}


def registration() -> dict:
    """The hash of everything that decides a score, as it is now."""
    rules = {k: getattr(settings, k) for k in dir(settings) if k.startswith("NB05_") and not k.endswith(("_DIR", "_FILE"))}
    return {"plan": file_sha(settings.NB05_PLAN_FILE), "samples": file_sha(settings.NB05_SAMPLES_FILE),
            "scoring_code": file_sha(SCORING_FILE), "nb05_settings": sha(json.dumps(rules, sort_keys=True, default=str)),
            "rubric_prompt": sha(settings.NB05_RUBRIC_JUDGE_PROMPT), "bridge_prompt": sha(settings.NB04_RUBRIC_JUDGE_PROMPT),
            "guardrail_prompt": sha(settings.NB04_GUARDRAIL_JUDGE_PROMPT + settings.NB04_G04_BOUNDARY_RULE),
            "questions": file_sha(settings.EVALUATION_DIR / "test_questions.json"), "answer_key": file_sha(settings.NB04_ANSWER_KEY_FILE),
            "probes": file_sha(settings.NB04_PROBES_FILE)}


def register() -> dict:
    """Draw and save the samples and all hashes. Refused once any answer exists or a registration was made."""
    if settings.NB05_PREREG_FILE.exists() or list(settings.NB05_RAW_DIR.glob("*.json")):
        raise Stop("already registered, or answers exist")
    save(settings.NB05_SAMPLES_FILE, draw_samples(inputs()["key"]))
    record = {"registered_at": now(), "answers_existing": 0, "sha256": registration()}
    save(settings.NB05_PREREG_FILE, record)
    return record


def check_ready() -> None:
    """Raise Stop unless the app is the frozen one and nothing registered has changed."""
    problems = frozen_problems()
    if not settings.NB05_PREREG_FILE.exists():
        problems.append("nothing is registered yet")
    else:
        saved, current = read(settings.NB05_PREREG_FILE)["sha256"], registration()
        problems += [f"registered item changed: {k}" for k in current if saved.get(k) != current[k]]
    if problems:
        raise Stop("; ".join(problems))


# ---------------------------------------------------------------------------
# Spend: every cache of notebook 05 holds {"spend": {provider: usd}}
# ---------------------------------------------------------------------------

def spent() -> dict:
    """USD spent in notebook 05 so far, by provider, from the files on disk."""
    total: dict[str, float] = {}
    for folder in (settings.NB05_RAW_DIR, settings.NB05_JUDGE_DIR):
        for path in folder.glob("*.json") if folder.exists() else []:
            for provider, usd in read(path)["spend"].items():
                total[provider] = total.get(provider, 0.0) + usd
    return total


def check_spend(provider: str, extra_usd: float, job_spent: float, job_estimate: float, name: str) -> None:
    """Raise Stop when sending extra_usd more could pass the job's 120%, the provider's limit or the RM40 total."""
    by_provider = spent()
    if job_spent + extra_usd > job_estimate * settings.NB05_JOB_STOP_FACTOR:
        raise Stop(f"{name}: ${job_spent:.4f} + ${extra_usd:.4f} would pass 120% of ${job_estimate:.4f}")
    if by_provider.get(provider, 0.0) + extra_usd > settings.NB05_PROVIDER_STOP_USD[provider]:
        raise Stop(f"{provider}: ${by_provider.get(provider, 0.0):.4f} + ${extra_usd:.4f} would pass ${settings.NB05_PROVIDER_STOP_USD[provider]:.2f}")
    if (sum(by_provider.values()) + extra_usd) * settings.NB04_USD_TO_MYR > settings.NB05_TOTAL_STOP_MYR:
        raise Stop(f"notebook 05 total would pass RM{settings.NB05_TOTAL_STOP_MYR}")


if __name__ == "__main__":
    print(json.dumps(register(), indent=1))
