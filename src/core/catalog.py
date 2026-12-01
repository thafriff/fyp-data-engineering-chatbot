"""
The data behind the "Topics & sources" page (author, 2026-12-01): a read-only summary of the knowledge base.

Built from data/chunks/chunks.json (notebook 02's output: each chunk's topic, keywords, difficulty, source, section, page and text) and
config/settings.py only. No embedding model, no FAISS index, no model, no network: plain counting and text matching. Nothing is written
anywhere, and the chunk metadata is used exactly as notebook 02 left it.
"""

import json
from collections import Counter, defaultdict
from functools import lru_cache

from config import settings

TOPIC_ORDER = tuple(settings.TOPICS) + (settings.TOPIC_OTHER_LABEL,)
DIFFICULTIES = tuple(settings.TOPICS_DIFFICULTY_LABELS)


@lru_cache(maxsize=1)
def chunks() -> tuple[dict, ...]:
    """Every chunk of the knowledge base, in notebook 02's order (read once per process)."""
    return tuple(json.loads(settings.CHUNKS_FILE.read_text(encoding="utf-8")))


def _top_keywords(rows, n: int) -> list[str]:
    """The n keywords that label most of these chunks (ties in alphabetical order)."""
    counts = Counter(k for row in rows for k in dict.fromkeys(row.get("keywords") or []))
    return [k for k, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:n]]


def topic_cards() -> list[dict]:
    """One card per topic (the eight course topics, then "Other"): its plain description, number of parts, top keywords, difficulty
    mix, the sources it comes from (most parts first) and its example questions."""
    by_topic = defaultdict(list)
    for row in chunks():
        by_topic[row["topic"]].append(row)
    cards = []
    for topic in TOPIC_ORDER:
        rows = by_topic.get(topic, [])
        sources = Counter(row["source_id"] for row in rows)
        cards.append({
            "topic": topic,
            "plain": settings.TOPIC_PLAIN[topic],
            "parts": len(rows),
            "keywords": _top_keywords(rows, settings.TOPICS_KEYWORDS_SHOWN),
            "difficulty": {level: sum(row["difficulty"] == level for row in rows) for level in DIFFICULTIES},
            "sources": [(sid, settings.TOPICS_SOURCE_INFO[sid]["short"], n) for sid, n in sorted(sources.items(), key=lambda i: (-i[1], i[0]))],
            "examples": tuple(settings.TOPIC_EXAMPLES[topic]),
        })
    return cards


def source_cards() -> list[dict]:
    """One card per source: name, the kinds of material it gives (textbook, course notes, code ...), the licence, the part used, the
    link and attribution as shown on the page, and how many parts and sections it adds, with its main topics."""
    by_source = defaultdict(list)
    for row in chunks():
        by_source[row["source_id"]].append(row)
    cards = []
    for sid, source in settings.SOURCES.items():
        rows = by_source.get(sid, [])
        kinds = Counter(row["source_type"] for row in rows)
        info = settings.TOPICS_SOURCE_INFO[sid]
        cards.append({
            "id": sid,
            "name": source["name"],
            "short": info["short"],
            "types": [settings.TOPICS_SOURCE_TYPE_LABELS.get(kind, kind) for kind, _ in kinds.most_common()],
            "licence": info["licence"],
            "part": info["part"],
            "url": info["url"],
            "attribution": info["attribution"],
            "parts": len(rows),
            "sections": len(sections(sid)),
            "topics": [topic for topic, _ in Counter(row["topic"] for row in rows).most_common(4)],
        })
    return cards


@lru_cache(maxsize=None)
def sections(source_id: str) -> tuple[str, ...]:
    """A source's section titles in reading order (the order of their first part in the knowledge base)."""
    return tuple(dict.fromkeys(row["section"] for row in chunks() if row["source_id"] == source_id))


def section_chunks(source_id: str, section: str) -> list[dict]:
    """The parts of one section, in reading order."""
    return [row for row in chunks() if row["source_id"] == source_id and row["section"] == section]


def search(query: str) -> list[dict]:
    """Sections whose title or keywords contain the query (case-insensitive plain text; no embeddings). One result per section: its
    source, the topic most of its parts have, the matching keywords and its number of parts. Title matches come first."""
    needle = " ".join(query.lower().split())
    if not needle:
        return []
    found = {}
    for row in chunks():                       # first pass: which sections match, and on which keywords
        hit_keywords = [k for k in row.get("keywords") or [] if needle in k.lower()]
        in_title = needle in row["section"].lower()
        if in_title or hit_keywords:
            entry = found.setdefault((row["source_id"], row["section"]), {"in_title": False, "keywords": {}})
            entry["in_title"] = entry["in_title"] or in_title
            entry["keywords"].update(dict.fromkeys(hit_keywords))
    whole = defaultdict(list)
    for row in chunks():                       # second pass: every part of a matching section, for its size and topic
        if (row["source_id"], row["section"]) in found:
            whole[(row["source_id"], row["section"])].append(row)
    results = []
    for (sid, section), entry in found.items():
        rows = whole[(sid, section)]
        results.append({"source_id": sid, "source_name": rows[0]["source_name"], "section": section, "in_title": entry["in_title"],
                        "keywords": list(entry["keywords"]), "parts": len(rows),
                        "topic": Counter(row["topic"] for row in rows).most_common(1)[0][0]})
    results.sort(key=lambda e: (not e["in_title"], -len(e["keywords"]), e["source_id"], e["section"]))
    return results[:settings.TOPICS_SEARCH_MAX_RESULTS]
