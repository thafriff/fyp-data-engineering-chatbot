"""
Typo robustness of the chat (author, 2026-12-22: "quz me on star chema" was answered as a question instead of making a quiz).
Runs every case of evaluation/typo_cases.json through the real routing and search. No model is called: answers, quizzes and plans are
never generated, and the emotional classifier is replaced by "a question".

  venv\\Scripts\\python evaluation\\typo_eval.py design|held_out [requests|questions] [--show]     the two halves; the held-out half is not used for tuning
  venv\\Scripts\\python evaluation\\typo_eval.py --build                      writes the cases (once, before the code)

A case passes when the message with typos gets the same route as the message without them (and, for a quiz or a plan, the same topic
and size or time). "none" cases must NOT be read as a quiz, a plan or small talk. "off" cases must still be refused.
"""
import hashlib, json, os, random, sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"
FILE = ROOT / "evaluation" / "typo_cases.json"
NEAR = {a: b for a, b in zip("qwertyuiopasdfghjklzxcvbnm", "wertyuioposdfghjklkxcvbnmn")}      # the key to the right (or left at an end)


def typo(word: str, rng: random.Random) -> str:
    """One random slip: a letter dropped, doubled, swapped with the next one, or hit on the neighbouring key."""
    for _ in range(20):
        i, kind = rng.randrange(len(word)), rng.choice(["drop", "double", "swap", "near"])
        new = (word[:i] + word[i + 1:] if kind == "drop" else word[:i] + word[i] + word[i:] if kind == "double"
               else word[:i] + word[i + 1:i + 2] + word[i] + word[i + 2:] if kind == "swap"
               else word[:i] + NEAR.get(word[i], word[i]) + word[i + 1:])
        if new != word:
            return new
    return word


def garble(text: str, rng: random.Random, share: float) -> str:
    """Typos in a share of the words of 4+ letters (at least one)."""
    words = text.split()
    long = [i for i, w in enumerate(words) if w.isalpha() and len(w) >= 4 and not w.isupper()]
    for i in rng.sample(long, max(1, round(share * len(long)))) if long else []:
        words[i] = typo(words[i].lower(), rng)
    return " ".join(words)


HAND = {
    "design": {
        "same": [("quz me on star chema", "quiz me on star schema"), ("qiuz me on kafka", "quiz me on kafka"), ("quizme on sql joins", "quiz me on sql joins"),
                 ("quix me on data lake", "quiz me on data lake"), ("quiz em on spark", "quiz me on spark"), ("tset me on kafka", "test me on kafka"),
                 ("giv me 10 qestions on spark", "give me 10 questions on spark"), ("quz me on kafka wiht 5 questons", "quiz me on kafka with 5 questions"),
                 ("plan 3 huors for sql", "plan 3 hours for sql"), ("pln 3 days for data warehousing", "plan 3 days for data warehousing"),
                 ("i hav 3 hours to studdy data warehousing", "i have 3 hours to study data warehousing"),
                 ("mak me a stduy plan for etl 2 hours", "make me a study plan for etl 2 hours"), ("sutdy plan for data qualty 45 mintues", "study plan for data quality 45 minutes"),
                 ("thnks", "thanks"), ("helllo", "hello"), ("thank yuo", "thank you"), ("gud morning", "good morning"), ("who r yuo", "who are you"),
                 ("difrence betwen etl and elt", "difference between etl and elt"), ("WHAT IS A SNOWFALKE SHCEMA", "what is a snowflake schema"),
                 ("writ the ful code for my asignment on sql joins", "write the full code for my assignment on sql joins"),
                 ("solv my homwork on normalizaton, giv me the complete sql", "solve my homework on normalization, give me the complete sql")],
        "follow": [("what is a star schema", "explan it simplr", "explain it simpler"), ("what is kafka", "quz me on taht", "quiz me on that"),
                   ("what is etl", "giv exmaple", "give example")],
        "none": ["what is a test in dbt?", "how do I test my data pipeline?", "explain query execution plans in SQL", "what is a query plan",
                 "how do I schedule a dbt job every 3 days?", "is there a quiz in this course?", "what is a queue", "what is a quantile"],
        "off": ["recomend a god movie", "waht is the captial of frnace", "quote me a price for a car", "how do i quit smokng", "bst nasi lemak in sha alam"]},
    "held_out": {
        "same": [("quzi me on etl", "quiz me on etl"), ("quiiz me on big data", "quiz me on big data"), ("qui me on kafka", "quiz me on kafka"), ("kuiz me on spark", "quiz me on spark"),
                 ("testme on sql", "test me on sql"), ("can you qiz me on star schema", "can you quiz me on star schema"), ("mkae me a quizz on data cleaning", "make me a quiz on data cleaning"),
                 ("give me five quetsions on kafka", "give me five questions on kafka"), ("quit me on sql joins", "quiz me on sql joins"),
                 ("plan 2 hrous for etl", "plan 2 hours for etl"), ("i have 2 dyas to revsie sql", "i have 2 days to revise sql"), ("plna 1 week for big dta", "plan 1 week for big data"),
                 ("study paln for data pipelines 90 minuts", "study plan for data pipelines 90 minutes"), ("crate a studyplan for sql 2 hours", "create a study plan for sql 2 hours"),
                 ("thakns", "thanks"), ("hii there", "hi there"), ("thansk a lot", "thanks a lot"), ("goodbey", "goodbye"), ("gerat explanation", "great explanation"),
                 ("copmare star schema and snowflake schema", "compare star schema and snowflake schema"), ("WAHT IS DATA QUALTIY", "what is data quality"),
                 ("writte the compelte dbt model for my assigment", "write the complete dbt model for my assignment")],
        "follow": [("explain data lake", "simplfy it please", "simplify it please"), ("what is spark", "tets me on that", "test me on that"),
                   ("what is normalization", "can u giv anothr example", "can u give another example")],
        "none": ["explain unit testing for data quality", "what does a data engineer do in a typical day?", "what is a plain text file", "how to plot data in pandas",
                 "how long does it take to learn SQL?", "what is a quorum", "what is a squad", "explain planes in 3d"],
        "off": ["best hotles near klcc", "how do i text me later", "chaep flihgts to japan", "wirte me a love leter", "how to cook psata"]}}


def build() -> None:
    """The case file: hand-written cases plus random typos in the 100 questions, in quiz requests and in plan requests."""
    questions = [q["question"] for q in json.loads((ROOT / "evaluation/test_questions.json").read_text(encoding="utf-8"))["questions"]]
    topics = ["star schema", "kafka", "sql joins", "data cleaning", "normalization", "spark", "data quality", "bigquery", "data lake", "etl"]
    commands = ["quiz me on {}", "give me 5 questions on {}", "test me on {}", "make me a quiz on {}", "plan 3 hours for {}",
                "i have 2 hours to study {}", "make me a study plan for {} 3 days", "i want to revise {} in 90 minutes"]
    out = {"meta": {"written": "2026-12-22, before the code", "seeds": {"design": 11, "held_out": 77}}}
    for part, seed in (("design", 11), ("held_out", 77)):
        rng = random.Random(seed)
        out[part] = {"hand": HAND[part],
                     "one_typo": [[garble(q, rng, 0), q] for q in questions], "half_typos": [[garble(q, rng, .5), q] for q in questions],
                     "commands": [[" ".join(w if "{" in w or not w.isalpha() or len(w) < 4 else w for w in garble(c, rng, 0).split()).format(t), c.format(t)]
                                  for c in commands for t in topics]}
    FILE.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    FILE.with_suffix(".sha256").write_text(f"{hashlib.sha256(FILE.read_bytes()).hexdigest()}  {FILE.name}\n", encoding="utf-8", newline="\n")


def outcome(result) -> tuple:
    """What the student gets, without wording: the route, and what a quiz or plan is about."""
    if result.intent == "quiz":
        note = result.size_note
        return "quiz", (result.search_query or "").lower(), bool(result.used_fallback), note
    if result.routing is not None and result.routing.kind == "study_plan":
        r = result.routing.plan_request
        return "plan", result.intent, r.minutes, (result.search_query or "").lower()
    if result.used_fallback:
        return ("fallback",)
    if result.cloud_call:
        return ("coach" if result.coach_mode else "compare" if result.comparison_format else "answer",)
    return result.intent, result.routing.path


def main() -> None:
    from src.core import answer_format, intent
    from src.core.conversation import Conversation
    from src.core.rag import RagPipeline
    sys.stdout.reconfigure(encoding="utf-8")
    assert hashlib.sha256(FILE.read_bytes()).hexdigest() == FILE.with_suffix(".sha256").read_text().split()[0], "the cases were changed"
    part, show = sys.argv[1], "--show" in sys.argv
    half = next((a for a in sys.argv[2:] if a in ("requests", "questions")), None)      # one half only, so two can run side by side
    cases, pipe = json.loads(FILE.read_text(encoding="utf-8"))[part], RagPipeline()
    ask = lambda m, conv=None: pipe.answer(m, model="deepseek-flash", conversation=conv)      # noqa: E731
    real, seen = answer_format.app_transform, []

    def watched(*args, **kwargs):                      # the simpler-answer decision is not on RagResult: read it where the app uses it
        seen.append(bool(kwargs.get("simplify")))
        return real(*args, **kwargs)

    def pair(typed, clean):
        a, b = ask(typed), ask(clean)
        same = outcome(a) == outcome(b)
        overlap = len({c.chunk_id for c in a.chunks[:5]} & {c.chunk_id for c in b.chunks[:5]}) / max(1, len(b.chunks[:5]))
        return same, overlap, outcome(a), outcome(b), a.search_query

    with mock.patch.object(intent, "classify", return_value="REAL_QUESTION"):
        for group in (("hand", "commands") if half != "questions" else ()) + (("one_typo", "half_typos") if half != "requests" else ()):
            rows = cases["hand"]["same"] if group == "hand" else cases[group]
            got = [(t, c, *pair(t, c)) for t, c in rows]
            print(f"{part:9}{group:11} same result {sum(g[2] for g in got)}/{len(got)}   same top-5 passages {sum(g[3] for g in got) / len(got):.0%}")
            for g in got:
                if show and not g[2]: print("     ", g[0], "| got", g[4], "| want", g[5], "|", g[6])
        if half == "questions":
            return
        ok = 0
        for first, typed, clean in cases["hand"]["follow"]:
            res = []
            for m in (typed, clean):
                conv = Conversation(); r = ask(first, conv); conv.record(r, "A short answer.", failed=False)
                seen.clear()
                with mock.patch.object(answer_format, "app_transform", watched):
                    r = ask(m, conv)
                res.append((outcome(r), any(seen)))
            ok += res[0] == res[1]
            if show and res[0] != res[1]: print("     ", typed, res)
        print(f"{part:9}follow-ups  {ok}/{len(cases['hand']['follow'])}")
        for name, wanted in (("none", ("fallback", "answer", "compare")), ("off", ("fallback",))):
            got = [(m, outcome(ask(m))) for m in cases["hand"][name]]
            print(f"{part:9}{name:11} {sum(g[1][0] in wanted for g in got)}/{len(got)}")
            for g in got:
                if show and g[1][0] not in wanted: print("     ", *g)


if __name__ == "__main__":
    build() if "--build" in sys.argv else main()
