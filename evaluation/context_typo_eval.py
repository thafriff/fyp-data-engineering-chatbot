"""
Typos in course phrases (author, 2026-12-22: "quiz me on star chem" got the fallback; the corrector read "chem" as "them").
A case passes when the typed message is searched with the same text as the correct one. No model is called.

  venv\\Scripts\\python evaluation\\context_typo_eval.py [--show]     design misses are listed; held-out misses only with --show
  venv\\Scripts\\python evaluation\\context_typo_eval.py --build      writes the cases (once, before the code)
"""
import hashlib, json, os, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"
FILE = ROOT / "evaluation" / "context_typo_cases.json"
TERMS = {"design": ["star schema", "data lake", "fact table", "data warehouse", "primary key", "data quality", "batch processing", "data pipeline",
                    "relational database", "window functions", "message queue", "data governance", "machine learning", "outer join", "data modeling"],
         "held_out": ["snowflake schema", "dimension table", "foreign key", "stream processing", "data cleaning", "data ingestion", "inner join",
                      "query optimization", "distributed systems", "big data", "data lakehouse", "consumer group", "schema evolution",
                      "missing values", "apache spark"]}
HAND = {"design": [["quiz me on star chem", "quiz me on star schema"], ["what is star shem", "what is star schema"], ["quiz me on data lak", "quiz me on data lake"]],
        "held_out": [["what is snowflake chem", "what is snowflake schema"], ["explain star scma", "explain star schema"], ["test me on fact tabl", "test me on fact table"],
                     ["what is a data wrhouse", "what is a data warehouse"], ["quiz me on forein ky", "quiz me on foreign key"]]}
# Must be searched exactly as now: other subjects, real words, and correct course wording.
SAME = {"design": ["organic chem notes", "star wars movies", "what is a data leak", "best phone data plan", "chem lab report"],
        "held_out": ["star signs horoscope", "what is chem", "table tennis rules", "lake toba trip", "primary school fees", "join the army", "data plan maxis",
                     "how does kafka work", "what is dbt", "difference between etl and elt"]}


def slip(word: str, kind: str, rng: random.Random) -> str:
    """One word with a typo: its end cut off, vowels left out, or one or two random letter slips."""
    if kind == "cut":
        return word[:-rng.choice([1, 2])] if len(word) > 5 else word[:-1]
    if kind == "vowels":
        spots = [i for i, c in enumerate(word) if i and c in "aeiou"]
        gone = set(rng.sample(spots, min(len(spots), 2 if len(word) > 5 else 1)))
        return "".join(c for i, c in enumerate(word) if i not in gone)
    for _ in range(2 if kind == "two" else 1):
        i, how = rng.randrange(1, len(word)), rng.choice(["drop", "swap", "change", "double"])
        word = (word[:i] + word[i + 1:] if how == "drop" else word[:i - 1] + word[i] + word[i - 1] + word[i + 1:] if how == "swap"
                else word[:i] + rng.choice("abcdefghijklmnopqrstuvwxyz") + word[i + 1:] if how == "change" else word[:i] + word[i] + word[i:])
    return word


def build() -> None:
    out = {"meta": {"written": "2026-12-22, before the code", "seeds": {"design": 5, "held_out": 55}}}
    for part, seed in (("design", 5), ("held_out", 55)):
        rng, made = random.Random(seed), []
        for term in TERMS[part]:
            for kind in ("cut", "vowels", "one", "two"):
                words = term.split()
                i = rng.choice([k for k, w in enumerate(words) if len(w) > 3])
                typed = slip(words[i], kind, rng)
                if typed != words[i]:
                    ask = rng.choice(["quiz me on {}", "what is {}", "explain {}"])
                    made.append([kind, ask.format(" ".join(words[:i] + [typed] + words[i + 1:])), ask.format(term)])
        out[part] = {"hand": HAND[part], "random": made, "same": SAME[part]}
    FILE.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    FILE.with_suffix(".sha256").write_text(f"{hashlib.sha256(FILE.read_bytes()).hexdigest()}  {FILE.name}\n", encoding="utf-8", newline="\n")


def main() -> None:
    from src.core import quiz
    from src.core.rag import RagPipeline
    from src.core.search_text import remove_leading
    sys.stdout.reconfigure(encoding="utf-8")
    assert hashlib.sha256(FILE.read_bytes()).hexdigest() == FILE.with_suffix(".sha256").read_text().split()[0], "the cases were changed"
    pipe = RagPipeline()

    def searched(message: str) -> str:
        """The text the app searches: the topic for a quiz request, the whole message otherwise."""
        topic = quiz.detect(remove_leading(message))
        return pipe.search_text(topic if topic else message).lower()

    for part, groups in json.loads(FILE.read_text(encoding="utf-8")).items():
        if part == "meta":
            continue
        rows = [["hand", *r] for r in groups["hand"]] + groups["random"]
        got = [(kind, typed, searched(typed), searched(want)) for kind, typed, want in rows]
        for kind in ("hand", "cut", "vowels", "one", "two"):
            ofkind = [g for g in got if g[0] == kind]
            print(f"{part:9}{kind:7}{sum(g[2] == g[3] for g in ofkind)}/{len(ofkind)}")
        print(f"{part:9}ALL    {sum(g[2] == g[3] for g in got)}/{len(got)}")
        for text in groups["same"]:
            print(f"{part:9}same   {text!r} -> {searched(text)!r}")
        if part == "design" or "--show" in sys.argv:
            for g in got:
                if g[2] != g[3]:
                    print("     ", *g, sep=" | ")


if __name__ == "__main__":
    build() if "--build" in sys.argv else main()
