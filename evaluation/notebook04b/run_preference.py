"""Notebook 04b runner: answer preference rating by a simulated student panel (free, local, Ollama only).

Small local models play students (4 rater models x 4 personas = 16 raters) and rate the 5 candidates' SAVED notebook 04
answers from 1 to 5 for how much each would help them learn, with a one-line reason each and a best pick. Nothing here
calls a paid API and nothing in evaluation/notebook04 is written: the raw answer files are only read.

Steps (the notebook calls these functions; the same steps run from the command line):
    python evaluation/notebook04b/run_preference.py prepare     # 30-question sample, author key, author's blind sheet
    python evaluation/notebook04b/run_preference.py pilot       # 2 questions x 16 raters, then a pilot report
    python evaluation/notebook04b/run_preference.py full        # 30 questions x 16 raters (only after the author's go)
Every rating is appended to a .jsonl file as soon as it is made, so a stopped run resumes where it stopped.

All settings are NB04B_* in config/settings.py.
"""

import argparse
import json
import math
import random
import re
import statistics
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import settings  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------- inputs
def load_questions():
    """Question id -> {"question", "type"} from the answer key (which holds question_type) and the frozen questions."""
    questions = json.loads(settings.TEST_QUESTIONS_FILE.read_text(encoding="utf-8"))["questions"]
    types = {a["id"]: a["question_type"]
             for a in json.loads(settings.NB04_ANSWER_KEY_FILE.read_text(encoding="utf-8"))["answers"]}
    return {q["id"]: {"question": q["question"], "type": types[q["id"]]} for q in questions}


def load_answers():
    """Model -> {question id -> saved notebook 04 answer text}. Read only; a missing or failed answer stops the run."""
    answers = {}
    for model in settings.NB04B_CANDIDATES:
        results = json.loads((settings.NB04_RAW_DIR / f"{model}.json").read_text(encoding="utf-8"))["results"]
        answers[model] = {}
        for qid, item in results.items():
            if item.get("kind") != "question":
                continue
            if item.get("error") or not item.get("answer"):
                raise ValueError(f"{model} {qid}: no saved answer")
            answers[model][qid] = item["answer"]
    return answers


# ------------------------------------------------------------------------------------------------------- STEP 1: sample
def make_sample(questions):
    """Stratified random sample: NB04B_SAMPLE_PER_TYPE questions of each type, seed NB04B_SEED, types in settings order.
    Returns a list of {"id", "type"} in sample order (types grouped, ids sorted inside each type)."""
    rng = random.Random(settings.NB04B_SEED)
    sample = []
    for qtype, n in settings.NB04B_SAMPLE_PER_TYPE.items():
        ids = sorted(qid for qid, q in questions.items() if q["type"] == qtype)
        sample += [{"id": qid, "type": qtype} for qid in sorted(rng.sample(ids, n))]
    return sample


def author_orders(sample):
    """The author's letter order per question: models listed in A-E order, one seeded shuffle per question (seed 42)."""
    rng = random.Random(settings.NB04B_SEED)
    orders = {}
    for item in sample:
        models = list(settings.NB04B_CANDIDATES)
        rng.shuffle(models)
        orders[item["id"]] = models
    return orders


def rater_order(rater_id, qid):
    """A rater's own letter order for one question: a NEW seeded shuffle per (rater, question), different from the author's."""
    models = list(settings.NB04B_CANDIDATES)
    random.Random(f"{settings.NB04B_SEED}|{rater_id}|{qid}").shuffle(models)
    return models


def _row_height(text, width_chars):
    """Excel row height (points) that shows wrapped text of this length in a column of width_chars (max 409)."""
    lines = sum(max(1, math.ceil(len(line) / (width_chars * 1.05))) for line in text.split("\n"))
    return min(409, 15 * lines + 6)


def write_author_sheet(sample, questions, answers, orders, path):
    """The author's blind sheet: one row per answer (A-E) under each question, an empty Score column (1-5) and, once per
    question, empty Best answer (A-E) and Note cells. No model name anywhere. Never overwrites a sheet that exists."""
    import xlsxwriter
    if path.exists():
        raise FileExistsError(f"{path} exists; it may hold the author's scores, so it is never overwritten")
    book = xlsxwriter.Workbook(str(path))
    sheet = book.add_worksheet("Rating")          # first sheet: read back by read_author_sheet()
    head = book.add_format({"bold": True, "bg_color": "#dbe8f7", "border": 1, "text_wrap": True, "valign": "top"})
    wrap = book.add_format({"text_wrap": True, "valign": "top", "border": 1})
    fill = book.add_format({"bg_color": "#fff7d6", "border": 1, "align": "center", "valign": "top"})
    note = book.add_format({"bg_color": "#fff7d6", "border": 1, "text_wrap": True, "valign": "top"})
    columns = [("Question ID", 9), ("Question", 30), ("Answer", 7), ("Answer text", 95), ("Score (1-5)", 9),
               ("Best answer (A-E)", 10), ("Note", 30)]
    for col, (name, width) in enumerate(columns):
        sheet.write(0, col, name, head)
        sheet.set_column(col, col, width)
    sheet.freeze_panes(1, 0)
    row = 1
    for item in sample:
        qid, first = item["id"], row
        for letter, model in zip(settings.NB04B_LETTERS, orders[qid]):
            text = answers[model][qid]
            sheet.write(row, 2, letter, wrap)
            sheet.write_string(row, 3, text, wrap)
            sheet.write_blank(row, 4, None, fill)
            sheet.set_row(row, _row_height(text, columns[3][1]))
            row += 1
        last = row - 1
        sheet.merge_range(first, 0, last, 0, qid, wrap)
        sheet.merge_range(first, 1, last, 1, questions[qid]["question"], wrap)
        sheet.merge_range(first, 5, last, 5, None, fill)
        sheet.merge_range(first, 6, last, 6, None, note)
    sheet.data_validation(1, 4, row - 1, 4, {"validate": "integer", "criteria": "between", "minimum": 1, "maximum": 5})
    sheet.data_validation(1, 5, row - 1, 5, {"validate": "list", "source": settings.NB04B_LETTERS})
    guide = book.add_worksheet("How to fill")
    guide.set_column(0, 0, 110)
    for i, line in enumerate([
            "Rate every answer before looking at any panel result.",
            "Score (1-5): how much the answer would help a student learn this topic (1 = not helpful, 5 = very helpful).",
            "Best answer (A-E): the one answer you would most like to learn from (one letter per question).",
            "Note: optional, a few words on why.",
            "The letters are in a random order per question. The key is in author_key_DO_NOT_OPEN.json: do not open it.",
            "Save the file as .xlsx with the same name when you are done."]):
        guide.write(i, 0, line)
    book.close()


def prepare():
    """STEP 1: save the sample, the author's letter key and the author's blind sheet. Re-running keeps existing files."""
    questions, answers = load_questions(), load_answers()
    settings.NB04B_DIR.mkdir(parents=True, exist_ok=True)
    sample = make_sample(questions)
    orders = author_orders(sample)
    if not settings.NB04B_SAMPLE_FILE.exists():
        settings.NB04B_SAMPLE_FILE.write_text(json.dumps(
            {"seed": settings.NB04B_SEED, "per_type": settings.NB04B_SAMPLE_PER_TYPE, "questions": sample},
            indent=2), encoding="utf-8")
    if not settings.NB04B_AUTHOR_KEY_FILE.exists():
        settings.NB04B_AUTHOR_KEY_FILE.write_text(json.dumps(
            {"note": "Letter -> model for author_sheet.xlsx. Do not open before the sheet is filled in.",
             "key": {qid: dict(zip(settings.NB04B_LETTERS, models)) for qid, models in orders.items()}},
            indent=2), encoding="utf-8")
    if not settings.NB04B_AUTHOR_SHEET_FILE.exists():
        write_author_sheet(sample, questions, answers, orders, settings.NB04B_AUTHOR_SHEET_FILE)
    return sample


def read_author_sheet(path=None):
    """The author's filled sheet -> {question id: {"scores": {letter: int or None}, "best": letter or None, "note": str}}.
    Reads the .xlsx with the standard library (first sheet, shared or inline strings), so no extra package is needed."""
    path = Path(path or settings.NB04B_AUTHOR_SHEET_FILE)
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as book:
        shared = []
        if "xl/sharedStrings.xml" in book.namelist():
            for si in ElementTree.fromstring(book.read("xl/sharedStrings.xml")).findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t")))
        root = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
    cells = {}
    for c in root.iter(f"{{{ns['m']}}}c"):
        col, row = re.match(r"([A-Z]+)(\d+)", c.get("r")).groups()
        kind, v = c.get("t"), c.find("m:v", ns)
        if kind == "s" and v is not None:
            value = shared[int(v.text)]
        elif kind == "inlineStr":
            value = "".join(t.text or "" for t in c.iter(f"{{{ns['m']}}}t"))
        else:
            value = v.text if v is not None else None
        cells[(int(row), col)] = value
    sheet, current = {}, None
    for row in sorted({r for r, _ in cells}):
        if row == 1:
            continue
        if cells.get((row, "A")):
            current = cells[(row, "A")].strip()
            sheet[current] = {"scores": {}, "best": None, "note": ""}
            best = (cells.get((row, "F")) or "").strip().upper()
            sheet[current]["best"] = best if best in settings.NB04B_LETTERS else None
            sheet[current]["note"] = (cells.get((row, "G")) or "").strip()
        letter = (cells.get((row, "C")) or "").strip()
        if current and letter in settings.NB04B_LETTERS:
            raw = cells.get((row, "E"))
            score = int(float(raw)) if raw not in (None, "") else None
            sheet[current]["scores"][letter] = score if score in range(1, 6) else None
    return sheet


# ------------------------------------------------------------------------------------------------- STEP 2: raters, prompt
def raters():
    """The 16 raters in run order: every persona of one model before the next model (fewer model swaps on the GPU)."""
    return [{"id": f"{model}|{persona}", "model": model, "persona": persona}
            for model in settings.NB04B_RATER_MODELS for persona in settings.NB04B_PERSONAS]


def build_messages(persona, question, ordered_texts):
    """Chat messages for one rating: the persona as system message, then the question and the 5 answers labelled A-E."""
    blocks = "\n\n".join(settings.NB04B_ANSWER_BLOCK.format(letter=letter, text=text)
                         for letter, text in zip(settings.NB04B_LETTERS, ordered_texts))
    return [{"role": "system", "content": settings.NB04B_SYSTEM_PROMPT.format(persona=settings.NB04B_PERSONAS[persona])},
            {"role": "user", "content": settings.NB04B_USER_PROMPT.format(question=question, answers=blocks)}]


def reply_schema():
    """JSON schema sent as Ollama's "format": a reason and a score 1-5 per letter, and one best letter."""
    one = {"type": "object", "properties": {"reason": {"type": "string"}, "score": {"type": "integer", "enum": [1, 2, 3, 4, 5]}},
           "required": ["reason", "score"]}
    props = {letter: one for letter in settings.NB04B_LETTERS}
    props["best"] = {"type": "string", "enum": list(settings.NB04B_LETTERS)}
    return {"type": "object", "properties": props, "required": [*settings.NB04B_LETTERS, "best"]}


def parse_reply(text):
    """Check one reply. Returns (rating, None) with {"scores": {letter: int}, "reasons": {letter: str}, "best": letter},
    or (None, error message). A reason may not be empty or longer than NB04B_REASON_MAX_CHARS; line breaks become spaces."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError) as error:
        return None, f"not JSON: {error}"
    if not isinstance(data, dict):
        return None, "not a JSON object"
    scores, reasons = {}, {}
    for letter in settings.NB04B_LETTERS:
        item = data.get(letter)
        if not isinstance(item, dict):
            return None, f"{letter}: missing"
        score, reason = item.get("score"), item.get("reason")
        if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
            return None, f"{letter}: score {score!r} is not 1-5"
        if not isinstance(reason, str) or not reason.strip():
            return None, f"{letter}: empty reason"
        reason = " ".join(reason.split())
        if len(reason) > settings.NB04B_REASON_MAX_CHARS:
            return None, f"{letter}: reason longer than {settings.NB04B_REASON_MAX_CHARS} characters"
        scores[letter], reasons[letter] = score, reason
    best = data.get("best")
    if best not in settings.NB04B_LETTERS:
        return None, f"best {best!r} is not A-E"
    return {"scores": scores, "reasons": reasons, "best": best}, None


def call_ollama(model, messages):
    """One Ollama /api/chat call with the JSON schema as format, temperature 0. Returns (reply text, stats)."""
    body = {"model": model, "messages": messages, "stream": False, "format": reply_schema(),
            "keep_alive": settings.NB04B_KEEP_ALIVE,
            "options": {"temperature": settings.NB04B_TEMPERATURE, "seed": settings.NB04B_SEED,
                        "num_ctx": settings.NB04B_NUM_CTX, "num_predict": settings.NB04B_MAX_OUTPUT_TOKENS}}
    if model in settings.NB04B_THINK_OFF_MODELS:
        body["think"] = False
    response = requests.post(f"{settings.OLLAMA_BASE_URL}/api/chat", json=body, timeout=settings.NB04B_TIMEOUT_SECONDS)
    response.raise_for_status()
    data = response.json()
    return data["message"]["content"], {"prompt_tokens": data.get("prompt_eval_count"),
                                        "output_tokens": data.get("eval_count"),
                                        "done_reason": data.get("done_reason")}


def _append(path, record):
    """Append one JSON line and flush it to disk at once (so a stop loses at most the rating in progress)."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path):
    """All records of a .jsonl file ([] if it does not exist)."""
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def rate_one(rater, qid, question, answers, failures_path, call=call_ollama):
    """One rating with up to NB04B_MAX_RETRIES retries on a bad reply; every bad reply is logged to failures_path.
    Returns the rating record, or None when every attempt failed."""
    order = rater_order(rater["id"], qid)
    messages = build_messages(rater["persona"], question["question"], [answers[m][qid] for m in order])
    started = time.perf_counter()
    for attempt in range(1, settings.NB04B_MAX_RETRIES + 2):
        try:
            text, stats = call(rater["model"], messages)
            rating, error = parse_reply(text)
        except requests.RequestException as exc:
            text, stats, rating, error = "", {}, None, f"request failed: {exc}"
        if rating is None and stats.get("done_reason") == "length":
            error = f"{error} (output cut at {settings.NB04B_MAX_OUTPUT_TOKENS} tokens)"
        if rating is not None:
            break
        _append(failures_path, {"question_id": qid, "rater_id": rater["id"], "attempt": attempt,
                                "final": attempt == settings.NB04B_MAX_RETRIES + 1, "error": error,
                                "reply": (text or "")[:1000], "time": datetime.now(timezone.utc).isoformat()})
    else:
        return None
    by_model = {model: {"letter": letter, "score": rating["scores"][letter], "reason": rating["reasons"][letter]}
                for letter, model in zip(settings.NB04B_LETTERS, order)}
    top = max(rating["scores"].values())
    prompt_tokens = stats.get("prompt_tokens") or 0
    return {"question_id": qid, "question_type": question["type"], "rater_id": rater["id"], "rater_model": rater["model"],
            "persona": rater["persona"], "order": order, "ratings": by_model, "best_letter": rating["best"],
            "best_model": order[settings.NB04B_LETTERS.index(rating["best"])],
            "best_is_top": rating["scores"][rating["best"]] == top, "attempts": attempt,
            "seconds": round(time.perf_counter() - started, 2), "prompt_tokens": prompt_tokens,
            "output_tokens": stats.get("output_tokens"),
            "context_ok": prompt_tokens + settings.NB04B_MAX_OUTPUT_TOKENS <= settings.NB04B_NUM_CTX,
            "time": datetime.now(timezone.utc).isoformat()}


class FailureRateStop(RuntimeError):
    """Raised when the share of bad replies goes above NB04B_FAILURE_STOP_RATE (author's rule, 2026-12-15)."""


def failure_rate(ratings_path, failures_path):
    """(bad replies, attempts, rate) over everything saved so far: every attempt is either a bad reply (logged in
    failures_path) or the one good reply of a saved rating."""
    bad = len(read_jsonl(failures_path))
    attempts = bad + len(read_jsonl(ratings_path))
    return bad, attempts, (bad / attempts if attempts else 0.0)


def run(question_ids, ratings_path, failures_path, call=call_ollama, log=print):
    """Rate every (question, rater) pair not yet in ratings_path. Resumes after a stop; failed pairs are tried again.
    Stops (FailureRateStop) when more than NB04B_FAILURE_STOP_RATE of the attempts so far were bad replies, judged once
    at least NB04B_FAILURE_STOP_MIN_ATTEMPTS attempts exist."""
    questions, answers = load_questions(), load_answers()
    Path(ratings_path).parent.mkdir(parents=True, exist_ok=True)
    done = {(r["question_id"], r["rater_id"]) for r in read_jsonl(ratings_path)}
    todo = [(rater, qid) for rater in raters() for qid in question_ids if (qid, rater["id"]) not in done]
    log(f"{len(done)} ratings already saved, {len(todo)} to make")
    for i, (rater, qid) in enumerate(todo, 1):
        record = rate_one(rater, qid, questions[qid], answers, failures_path, call=call)
        if record is None:
            log(f"[{i}/{len(todo)}] {rater['id']} {qid}: FAILED after {settings.NB04B_MAX_RETRIES + 1} attempts")
        else:
            _append(ratings_path, record)
            log(f"[{i}/{len(todo)}] {rater['id']} {qid}: best {record['best_letter']}, {record['seconds']} s, "
                f"attempt {record['attempts']}")
        bad, attempts, rate = failure_rate(ratings_path, failures_path)
        if attempts >= settings.NB04B_FAILURE_STOP_MIN_ATTEMPTS and rate > settings.NB04B_FAILURE_STOP_RATE:
            raise FailureRateStop(f"STOPPED: {bad} bad replies in {attempts} attempts ({rate:.1%}) is above "
                                  f"{settings.NB04B_FAILURE_STOP_RATE:.0%}")
    return read_jsonl(ratings_path)


def sample_ids():
    """The saved sample's question ids, in order (run prepare() first)."""
    return [q["id"] for q in json.loads(settings.NB04B_SAMPLE_FILE.read_text(encoding="utf-8"))["questions"]]


# --------------------------------------------------------------------------------------------------- STEP 3: pilot report
PERSONA_WORDS = {   # words that show a reason is written from this persona's point of view (pilot persona check only)
    "weak": r"step|example|walk|beginner|confus|hard to follow|easy to follow|break(s)? (it )?down",
    "strong": r"short|concise|precise|brief|direct|to the point|padding|lengthy|too long|verbose|efficient|succinct",
    "non_native": r"simple|plain|wording|language|vocabulary|easy (to|words)|hard words|complex (words|sentences)|jargon",
}
_STOP = set("about above after again against answer answers because before being below between could doing during "
            "explain explains explained other their there these those through under until which while would should "
            "student students topic learn learning helps helpful clear clearly provides provide gives good great very "
            "detailed details information".split())


def _content_words(text):
    """Lowercase words of 5+ letters that are not generic rating words."""
    return {w for w in re.findall(r"[a-z]{5,}", text.lower()) if w not in _STOP}


def pilot_report(ratings, failures, question_ids, n_full_questions):
    """Pilot numbers: time per rating, estimated full-run time, JSON failure rate, spread of scores, whether reasons
    mention the answer's content, and the persona check per rater model."""
    answers = load_answers()
    report = {"ratings": len(ratings), "expected": len(question_ids) * len(raters())}
    attempts = sum(r["attempts"] for r in ratings) + sum(1 for f in failures if f["final"])
    bad = len(failures)
    report["json_failures"] = {"bad_replies": bad, "attempts": attempts,
                               "rate": round(bad / attempts, 3) if attempts else None,
                               "pairs_failed_after_retries": sum(1 for f in failures if f["final"])}
    per_model = {}
    for model in settings.NB04B_RATER_MODELS:
        secs = [r["seconds"] for r in ratings if r["rater_model"] == model]
        per_model[model] = round(statistics.mean(secs), 1) if secs else None
    report["seconds_per_rating"] = {"overall": round(statistics.mean(r["seconds"] for r in ratings), 1) if ratings else None,
                                    "per_model": per_model}
    personas = len(settings.NB04B_PERSONAS)
    est = sum(s * personas * n_full_questions for s in per_model.values() if s)
    report["estimated_full_run_minutes"] = round(est / 60)
    report["context_ok"] = all(r["context_ok"] for r in ratings)
    report["max_prompt_tokens"] = max((r["prompt_tokens"] for r in ratings), default=0)
    report["best_is_top_share"] = round(sum(r["best_is_top"] for r in ratings) / len(ratings), 3) if ratings else None
    # Spread: are the 5 scores of a rating all the same, and how many distinct score patterns are there?
    patterns = [tuple(r["ratings"][m]["score"] for m in settings.NB04B_CANDIDATES) for r in ratings]
    report["all_five_scores_equal"] = sum(len(set(p)) == 1 for p in patterns)
    report["distinct_score_patterns"] = len(set(patterns))
    report["score_counts"] = {s: sum(p.count(s) for p in patterns) for s in range(1, 6)}
    # Content: share of reasons that share at least one content word with the answer they rate.
    hits = total = 0
    for r in ratings:
        for model, item in r["ratings"].items():
            total += 1
            hits += bool(_content_words(item["reason"]) & _content_words(answers[model][r["question_id"]]))
    report["reasons_mention_answer_content"] = round(hits / total, 3) if total else None
    report["persona_check"] = persona_check(ratings, question_ids)
    return report


def persona_check(ratings, question_ids):
    """Per rater model: do scores, best picks and reasons differ between personas, and do the reasons use the persona's
    words (weak: steps/examples; strong: short/precise; non_native: simple wording)? A model whose 4 personas give the
    same scores, best pick and reasons on every pilot question is flagged as ignoring the personas."""
    out = {}
    for model in settings.NB04B_RATER_MODELS:
        mine = {(r["question_id"], r["persona"]): r for r in ratings if r["rater_model"] == model}
        if not mine:
            continue
        per_q = {}
        identical_everywhere = True
        for qid in question_ids:
            recs = {p: mine.get((qid, p)) for p in settings.NB04B_PERSONAS}
            if any(v is None for v in recs.values()):
                identical_everywhere = False
                continue
            vec = {p: [r["ratings"][m]["score"] for m in settings.NB04B_CANDIDATES] for p, r in recs.items()}
            why = {p: [r["ratings"][m]["reason"] for m in settings.NB04B_CANDIDATES] for p, r in recs.items()}
            best = {p: r["best_model"] for p, r in recs.items()}
            same_scores = len({tuple(v) for v in vec.values()}) == 1
            same_best = len(set(best.values())) == 1
            same_reasons = len({tuple(v) for v in why.values()}) == 1
            identical_everywhere &= same_scores and same_best and same_reasons
            per_q[qid] = {"weak_scores": vec["weak"], "strong_scores": vec["strong"],
                          "weak_vs_strong_scores_differ": vec["weak"] != vec["strong"],
                          "weak_vs_strong_best_differ": best["weak"] != best["strong"],
                          "all_personas_same_scores": same_scores, "all_personas_same_best": same_best,
                          "all_personas_same_reasons": same_reasons}
        words = {}
        for persona, pattern in PERSONA_WORDS.items():
            own = [item["reason"] for (q, p), r in mine.items() if p == persona for item in r["ratings"].values()]
            avg = [item["reason"] for (q, p), r in mine.items() if p == "average" for item in r["ratings"].values()]
            share = lambda texts: round(sum(bool(re.search(pattern, t, re.I)) for t in texts) / len(texts), 2) if texts else None
            words[persona] = {"own_reasons": share(own), "average_persona_reasons": share(avg)}
        out[model] = {"questions": per_q, "persona_words": words, "ignores_personas": identical_everywhere}
    return out


def pilot():
    """STEP 3: rate the first NB04B_PILOT_QUESTIONS questions with all 16 raters, save the pilot report, return it."""
    ids = sample_ids()[:settings.NB04B_PILOT_QUESTIONS]
    ratings_path = settings.NB04B_PILOT_DIR / "ratings.jsonl"
    failures_path = settings.NB04B_PILOT_DIR / "failures.jsonl"
    ratings = run(ids, ratings_path, failures_path)
    report = pilot_report(ratings, read_jsonl(failures_path), ids, len(sample_ids()))
    (settings.NB04B_PILOT_DIR / "pilot_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def full_order():
    """Full-run question order: NB04B_FULL_RUN_FIRST (one conceptual, one procedural; author 2026-12-15) with all 16
    raters first, then the rest of the sample."""
    ids = sample_ids()
    first = [q for q in settings.NB04B_FULL_RUN_FIRST if q in ids]
    return first, [q for q in ids if q not in first]


def full(log=print):
    """STEP 4 (author's go, 2026-12-15): every sample question x 16 raters into NB04B_RATINGS_FILE, the first
    questions in full before the rest. Re-running resumes."""
    first, rest = full_order()
    run(first, settings.NB04B_RATINGS_FILE, settings.NB04B_FAILURES_FILE, log=log)
    log(f"First questions {', '.join(first)} done with all raters; now the other {len(rest)}")
    return run(first + rest, settings.NB04B_RATINGS_FILE, settings.NB04B_FAILURES_FILE, log=log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["prepare", "pilot", "full"])
    step = parser.parse_args().step
    if step == "prepare":
        print(f"{len(prepare())} questions; files in {settings.NB04B_DIR}")
    elif step == "pilot":
        print(json.dumps(pilot(), indent=2))
    else:
        try:
            print(f"FULL RUN DONE: {len(full(log=lambda *a: print(*a, flush=True)))} ratings saved")
        except FailureRateStop as stop:
            print(stop, flush=True)
            sys.exit(2)
