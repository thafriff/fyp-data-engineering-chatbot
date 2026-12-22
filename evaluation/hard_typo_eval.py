"""
Badly misspelt course phrases (author, 2026-12-22: "quiz me on str chem" got the fallback): both words wrong, one short or cut word, or the
words joined. A typo case passes when the app finds the course material: not the fallback, and its first passage is among the first five
for the correct message. "off" cases are other subjects, many misspelt too: they must stay refused. No model is called.

  venv\\Scripts\\python evaluation\\hard_typo_eval.py [design|held_out] [--show]      design misses are listed; held-out ones only with --show
  venv\\Scripts\\python evaluation\\hard_typo_eval.py --build       writes the cases (once, before the code)
"""
import hashlib, json, os, random, sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"
FILE = ROOT / "evaluation" / "hard_typo_cases.json"
TERMS = {"design": ["star schema", "data lake", "fact table", "data warehouse", "primary key", "batch processing", "message queue", "window functions",
                    "outer join", "relational database", "kafka", "normalization", "bigquery", "data modeling"],
         "held_out": ["snowflake schema", "dimension table", "foreign key", "stream processing", "data cleaning", "inner join", "data lakehouse",
                      "consumer group", "missing values", "apache spark", "airflow", "partitioning", "data ingestion", "terraform"]}
HAND = {"design": [["quiz me on str chem", "quiz me on star schema"], ["quiz me on starschema", "quiz me on star schema"], ["plan 2 hours for str chem", "plan 2 hours for star schema"]],
        "held_out": [["what is apache spar", "what is apache spark"], ["explain star scma", "explain star schema"], ["quiz me on forein ky", "quiz me on foreign key"],
                     ["what is snwflk schma", "what is snowflake schema"], ["quiz me on dta wrhs", "quiz me on data warehouse"], ["i have 2 hours to study aprtitionng", "i have 2 hours to study partitioning"]]}
OFF = {"design": ["star wrs movie", "chem lab reprt", "best nasi lemk", "how to cok pasta", "footbal scores today", "data plan for my phne", "table tenis rules", "car key replacment",
                  "who is the primeminister", "cheap flihgt to japan", "joint pain relif", "str wars", "chem exam tips", "lake toba trp"],
       "held_out": ["harry poter books", "how to lose wieght", "stream netflx free", "group chat nmes", "water qualty at home", "missing cat postr", "foreign polcy of france",
                    "spark plug replacment", "airfryer recipes", "house prces in kl", "consumer rihgts malaysia", "window cleanig service", "k pop idls", "gym membrship fee",
                    "taylor swft songs", "snow in japn", "inner peace meditaton", "kitchen tble design"]}


def slip(word: str, rng: random.Random) -> str:
    """One random slip in a word: a letter dropped, swapped, changed or doubled, or the last letter cut."""
    how, i = rng.choice(["drop", "swap", "change", "double", "cut"]), rng.randrange(1, len(word))
    return (word[:i] + word[i + 1:] if how == "drop" else word[:i - 1] + word[i] + word[i - 1] + word[i + 1:] if how == "swap"
            else word[:i] + rng.choice("aeiourstnl") + word[i + 1:] if how == "change" else word[:i] + word[i] + word[i:] if how == "double" else word[:-1])


def build() -> None:
    out = {"meta": {"written": "2026-12-22, before the code", "seeds": {"design": 8, "held_out": 88}}}
    for part, seed in (("design", 8), ("held_out", 88)):
        rng, made = random.Random(seed), []
        for term in TERMS[part]:
            for kind in ("every_word", "two_slips_each", "joined") if " " in term else ("two_slips_each", "three_slips"):
                if kind == "joined":
                    typed = slip(term.replace(" ", ""), rng)
                else:
                    words = term.split()
                    for _ in range({"every_word": 1, "two_slips_each": 2, "three_slips": 3}[kind]):
                        words = [slip(w, rng) if len(w) > 3 or _ == 0 else w for w in words]
                    typed = " ".join(words)
                ask = rng.choice(["quiz me on {}", "what is {}", "explain {}"])
                if typed != term:
                    made.append([kind, ask.format(typed), ask.format(term)])
        out[part] = {"typos": [["hand", *h] for h in HAND[part]] + made, "off": OFF[part]}
    FILE.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    FILE.with_suffix(".sha256").write_text(f"{hashlib.sha256(FILE.read_bytes()).hexdigest()}  {FILE.name}\n", encoding="utf-8", newline="\n")


def main() -> None:
    from src.core import intent
    from src.core.rag import RagPipeline
    sys.stdout.reconfigure(encoding="utf-8")
    assert hashlib.sha256(FILE.read_bytes()).hexdigest() == FILE.with_suffix(".sha256").read_text().split()[0], "the cases were changed"
    pipe = RagPipeline()
    with mock.patch.object(intent, "classify", return_value="REAL_QUESTION"):
        for part, groups in json.loads(FILE.read_text(encoding="utf-8")).items():
            if part == "meta" or ({"design", "held_out"} & set(sys.argv) and part not in sys.argv):
                continue
            totals, misses = {}, []
            for kind, typed, want in groups["typos"]:
                a, b = pipe.answer(typed, model="deepseek-flash"), pipe.answer(want, model="deepseek-flash")
                good = not a.used_fallback and a.chunks and a.chunks[0].chunk_id in [c.chunk_id for c in b.chunks[:5]]
                suggested = bool(a.used_fallback and a.suggestion)
                n = totals.setdefault(kind, [0, 0, 0])
                n[0] += bool(good); n[1] += suggested; n[2] += 1
                if not good:
                    misses.append((kind, typed, a.search_query, a.suggestion))
            for kind, (good, suggested, n) in totals.items():
                print(f"{part:9}{kind:15} found {good}/{n}, suggested {suggested}")
            print(f"{part:9}ALL             found {sum(t[0] for t in totals.values())}/{len(groups['typos'])}, suggested {sum(t[1] for t in totals.values())}")
            off = [(m, pipe.answer(m, model="deepseek-flash")) for m in groups["off"]]
            print(f"{part:9}off topic       refused {sum(r.used_fallback for _, r in off)}/{len(off)}, with a suggestion {sum(bool(r.suggestion) for _, r in off)}")
            if part == "design" or "--show" in sys.argv:
                for m in misses:
                    print("     ", *m, sep=" | ")
                for m, r in off:
                    if not r.used_fallback or r.suggestion:
                        print("      OFF", m, r.search_query, r.suggestion, sep=" | ")


if __name__ == "__main__":
    build() if "--build" in sys.argv else main()
