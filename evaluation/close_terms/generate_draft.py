"""
DRAFT generator for the close-term table (author's request, 2026-12-06). Reads data/chunks/chunks.json (read-only) and writes a
DRAFT to evaluation/features/runs/close_terms_draft.json (Git ignored): (1) the domain term list (topic names, chunk keywords and
section titles seen >= 10 times; single words must be course words), (2) close terms a student could type by mistake: real-word
slips (letters swapped or rearranged, one letter dropped or doubled, a neighbouring key or a vowel for a vowel; only common English
words that appear < 5 times in the chunks), split words ("pipe line") and hand-added sound-alikes (HAND below), plus the same
swaps inside multi-word terms, and (3) protected pairs (the author's six, related topics, and pairs of course words one letter
apart or made of the same letters).

The draft is NOT used by the chatbot. The author reviewed it row by row (close_terms_review.md, 2026-12-06); the approved result is
config/close_terms.json, whose "meta.decisions" lists every change from the draft. Re-running this script never changes that file.

Usage (from the project root):   venv\Scripts\python evaluation\close_terms\generate_draft.py
"""
import json, re, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "evaluation" / "features" / "runs" / "close_terms_draft.json"
sys.path.insert(0, str(ROOT))
from config import settings
from src.core import course_terms
from spellchecker import SpellChecker

chunks = json.loads(settings.CHUNKS_FILE.read_text(encoding="utf-8"))
course, *_ = course_terms._frequencies()
eng = SpellChecker().word_frequency
texts = [c["text"].lower() for c in chunks]
def phrase_count(p):
    rx = re.compile(rf"\b{re.escape(p)}\b"); return sum(len(rx.findall(t)) for t in texts)

# ---------- 1. domain term list
kw = Counter(k.lower() for c in chunks for k in c["keywords"])
cand = set()
for t in settings.TOPICS:
    for part in re.split(r"[/]", t): cand.add(part.lower().strip())
for k, n in kw.items():
    if n >= 3: cand.add(k)
sec = Counter()
for c in chunks:
    s = re.sub(r"^S\d\d\s*", "", c["section"]).lower()
    for part in re.split(r"\s*[>|:/]\s*", s):
        part = re.sub(r"^[\d.\s]+", "", part).strip(" ?.-()")
        if 1 <= len(part.split()) <= 3 and re.fullmatch(r"[a-z][a-z0-9 \-]+", part): sec[part] += 1
for p, n in sec.items():
    if n >= 3: cand.add(p)
cand |= set(settings.SPELL_PROTECTED_TERMS)
terms = {}
for t in sorted(cand):
    words = t.split()
    if not words or len(t) < 3: continue
    if any(ch.isdigit() or ch == "_" for ch in t): continue
    if len(words) == 1 and not (t in settings.SPELL_PROTECTED_TERMS or (course_terms.is_course_term(t) and kw[t] >= 5)): continue
    if len(words) > 1 and not any(course_terms.is_course_term(w) for w in words): continue
    n = phrase_count(t)
    if n >= 10: terms[t] = n
print("terms", len(terms))

# ---------- 2. close terms
L = "abcdefghijklmnopqrstuvwxyz"
def ed1(w):
    s = [(w[:i], w[i:]) for i in range(len(w)+1)]
    return {a+b[1:] for a,b in s if b} | {a+b[1]+b[0]+b[2:] for a,b in s if len(b)>1} | {a+c+b[1:] for a,b in s if b for c in L} | {a+c+b for a,b in s for c in L}
def inflection(a, b):
    a, b = sorted((a, b), key=len)
    return b in (a+"s", a+"es", a+"d", a+"ed", a+"r", a+"er", a+"ing", a+"ly") or (a.endswith("e") and b == a[:-1]+"ing") or (a.endswith("y") and b == a[:-1]+"ies")
MIN_ENG = 20_000
ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
POS = {c: (r, i) for r, row in enumerate(ROWS) for i, c in enumerate(row)}
def adjacent(a, b):
    (ra, ia), (rb, ib) = POS.get(a, (9, 99)), POS.get(b, (9, 99)); return abs(ra-rb) <= 1 and abs(ia-ib) <= 1
VOWELS = set("aeiou")
def plausible(w, x):
    """A slip a student could really make: letters swapped/rearranged, one letter dropped or doubled, or a neighbouring key /
    a vowel for a vowel."""
    if sorted(w) == sorted(x): return True
    if len(x) == len(w) - 1: return True                               # a letter dropped
    if len(x) == len(w) + 1: return any(x[:i] + x[i+1:] == w and (x[i] == x[i-1] if i else False) for i in range(len(x)))   # doubled
    if len(x) == len(w):
        d = [(a, b) for a, b in zip(w, x) if a != b]
        return len(d) == 1 and (adjacent(*d[0]) or (d[0][0] in VOWELS and d[0][1] in VOWELS))
    return False   # word must be at least this common in general English to be a plausible slip (pyspellchecker counts)
HAND = {  # hand-added sound-alikes (edit distance too large to generate); reviewed by the author
    "query": ["quarry", "querry"], "cache": ["cash", "catch"], "partition": ["petition"], "schema": ["scheme", "skema"],
    "lake": ["leak", "lack"], "queue": ["cue", "que"], "sql": ["sequel"], "data warehouse": ["data where house", "data ware house"],
    "warehouse": ["where house", "ware house"], "kafka": ["kafta", "cafka"], "byte": ["bite"], "key": ["quay"],
    "index": ["indicts"], "row": ["roe"], "load": ["lode", "lowed"], "batch": ["bach", "badge"], "dimension": ["dementia"],
    "normalization": ["normalisation"],   # British spelling: NOT a mistake (kept here only to show it is excluded)
}
close = {}; protected = set()
single = {t for t in terms if " " not in t}
allwords = {w for t in terms for w in t.split()}
for w in sorted(allwords):
    if len(w) < 4 or not w.isalpha(): continue
    near = ed1(w) | {x for x in course if sorted(x) == sorted(w) and x != w}
    for x in near:
        if x == w or inflection(x, w): continue
        if course_terms.is_course_term(x) and course[x] >= 5:
            short, long_ = sorted((w, x), key=len)
            morph = len(short) >= 5 and long_[:len(short) - 2] == short[:len(short) - 2] and len(long_) - len(short) <= 2 or long_[:-2] == short[:-2] and len(short) >= 6
            if not morph and min(course[w], course[x]) >= 10: protected.add(tuple(sorted((w, x))))
            continue
        if eng[x] >= MIN_ENG and phrase_count(x) < 5 and plausible(w, x):
            close.setdefault(w, set()).add(("real-word", x))
for t in single:
    for i in range(3, len(t)-2):
        a, b = t[:i], t[i:]
        if eng[a] >= 5_000 and eng[b] >= 5_000 and len(a) >= 3 and len(b) >= 3 and phrase_count(f'{a} {b}') < 5:
            close.setdefault(t, set()).add(("split", f"{a} {b}"))
for t, xs in HAND.items():
    for x in xs: close.setdefault(t, set()).add(("hand-added", x))
# multiword terms: substitute each word's close word
phrase_close = {}
for t in terms:
    ws = t.split()
    if len(ws) < 2: continue
    for i, w in enumerate(ws):
        for kind, x in close.get(w, ()):
            if kind == "split" or " " in x: continue
            phrase_close.setdefault(t, []).append(" ".join(ws[:i] + [x] + ws[i+1:]))
# ---------- 3. protected pairs (orthographic, found) + the author's semantic ones
GIVEN = [("etl","elt"),("olap","oltp"),("batch","stream"),("fact","dimension"),("star","snowflake"),("data lake","data lakehouse")]
for a,b in [("lake","lakehouse"),("warehouse","lakehouse"),("data mart","data warehouse"),("schema on read","schema on write"),
            ("left join","right join"),("inner join","outer join"),("primary key","foreign key"),("map","reduce"),("producer","consumer"),
            ("partition","partitioning"),("cluster","clustering"),("row","column"),("union","join"),("normalization","denormalization"),
            ("mcar","mnar"),("mar","mcar"),("spark","pyspark"),("hdfs","hdfs"),("streaming","batch"),("1nf","2nf"),("2nf","3nf")]:
    if a != b: GIVEN.append((a,b))
pp = []
for a,b in GIVEN:
    pp.append({"a":a,"b":b,"count_a":phrase_count(a),"count_b":phrase_count(b),"source":"author" if (a,b) in GIVEN[:6] else "proposed (semantic)"})
for a,b in sorted(protected):
    pp.append({"a":a,"b":b,"count_a":course[a],"count_b":course[b],"source":"found (both course words, 1 edit or same letters)"})
out = {"terms": [{"term":t,"count":n} for t,n in sorted(terms.items(), key=lambda kv:-kv[1])],
       "close": [{"term":t,"term_count":phrase_count(t),"typed":x,"kind":k,"typed_count":phrase_count(x)} for t,xs in sorted(close.items()) for k,x in sorted(xs)],
       "phrase_close": [{"term":t,"typed":x,"typed_count":phrase_count(x)} for t,xs in sorted(phrase_close.items()) for x in sorted(set(xs))],
       "protected": pp}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
print({k: len(v) for k,v in out.items()})
