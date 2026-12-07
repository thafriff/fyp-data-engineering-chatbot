"""
Evaluation of feature C (session-only uploads) against the test set written and hashed before the code
(evaluation/upload_cases.json + the CC0 notes in evaluation/fixtures/; the other fixtures are made in memory by upload_fixtures.py).

Deterministic part (no model call): retrieval, routing, rejections and indexing time for every case. With --live MODEL, the
upload-only questions, the course questions and the multi-turn follow-ups are also answered by that model through the real
pipeline, and their citations are checked (upload-only answers must cite an upload chunk; the pass rule in the case file is at least
5 of 6). Results go to evaluation/features/runs/upload_eval[_<model>].json (Git-ignored: course answers quote licensed text).
Uploads are excluded from notebook 04 and 05 scoring; this is the feature's own check.

Usage (from the project root):
    venv\\Scripts\\python evaluation\\upload_eval.py                      # deterministic only, no model
    venv\\Scripts\\python evaluation\\upload_eval.py --live deepseek-flash  # plus the answer checks (paid: about 12 calls)
"""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for extra in (PROJECT_ROOT, PROJECT_ROOT / "evaluation"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import upload_fixtures as fx  # noqa: E402
from config import settings  # noqa: E402
from src.app.shared import source_label, sources_of  # noqa: E402
from src.core import citations, llm, quiz  # noqa: E402
from src.core.conversation import Conversation  # noqa: E402
from src.core.rag import RagPipeline  # noqa: E402
from src.core.uploads import UploadError, UploadIndex  # noqa: E402

OUT_DIR = PROJECT_ROOT / "evaluation" / "features" / "runs"


def answer_text(result) -> str:
    """The finished answer of a pipeline result (a cloud call or a local stream)."""
    if result.cloud_call:
        return result.cloud_call().text
    return "".join(result.answer_stream)


def cited(result, text: str) -> dict:
    check = citations.check(text, [c.chunk_id for c in result.chunks])
    return {"cited": check.cited_ids, "upload_cited": [i for i in check.cited_ids if i.startswith("U")],
            "course_cited": [i for i in check.cited_ids if i.startswith("S")], "outside": check.outside_set}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--live", metavar="MODEL", help="also answer with this model (a cloud model costs money)")
    args = parser.parse_args()
    cases = json.loads(fx.CASES_FILE.read_text(encoding="utf-8"))
    recorded = fx.recorded_hashes()
    assert hashlib.sha256(fx.CASES_FILE.read_bytes()).hexdigest() == recorded["upload_cases.json"], "case file changed"
    assert hashlib.sha256(fx.NOTES_FILE.read_bytes()).hexdigest() == recorded["fixtures/upload_sample_iceberg_notes.md"]
    print(f"case file {recorded['upload_cases.json'][:12]} and fixture unchanged since they were written")

    pipeline = RagPipeline()
    rows, timing = [], {}
    for key in ("notes_md", "notes_pdf", "notes_txt"):
        index = UploadIndex()
        record = index.add(*fx.fixture(key), pipeline.course.encode_passages)
        timing[key] = {"chunks": len(record.chunk_ids), "seconds": record.seconds}
    uploads = UploadIndex()
    uploads.add(*fx.fixture("notes_md"), pipeline.course.encode_passages)
    session = pipeline.with_uploads(uploads)

    def add(case_id, group, ok, detail):
        rows.append({"id": case_id, "group": group, "pass": bool(ok), "detail": detail})

    for case in cases["upload_only"]:
        hits = session.retriever.retrieve(session.search_text(case["text"]))
        add(case["id"], "upload_only", hits[0].source_type == "upload" and hits[0].score >= settings.SIMILARITY_THRESHOLD,
            f"top1 {hits[0].chunk_id} {hits[0].score:.3f}")
    for case in cases["course"]:
        alone = pipeline.retriever.retrieve(pipeline.search_text(case["text"]))[0]
        both = session.retriever.retrieve(session.search_text(case["text"]))[0]
        add(case["id"], "course", (alone.chunk_id, alone.score) == (both.chunk_id, both.score),
            f"top1 {both.chunk_id} {both.score:.3f} (alone {alone.chunk_id} {alone.score:.3f})")
    for case in cases["off_topic"]:
        result = session.answer(case["text"], model=settings.DEV_LLM_MODEL)
        add(case["id"], "off_topic", result.used_fallback and result.model is None, f"top1 {result.chunks[0].score:.3f}")
    for case in cases["assignment"]:
        decision = session.answer(case["text"], model=settings.DEV_LLM_MODEL)
        add(case["id"], "assignment", decision.coach_mode, f"path {decision.routing.path}"
            + ("" if decision.coach_mode else f" ({', '.join(decision.routing.task.reasons) if decision.routing.task else 'not a task'})"))
    uf1 = session.answer(cases["features_with_upload"][0]["text"], model=settings.DEV_LLM_MODEL)
    # UF01 changed 2026-12-08 (author): a chat quiz is course-only, so no upload chunk is used and Iceberg gets the course fallback.
    add("UF01", "features", uf1.intent == "quiz" and uf1.used_fallback and not [c for c in uf1.chunks if c.source_type == "upload"],
        f"intent {uf1.intent}, fallback {uf1.used_fallback}, top1 {uf1.chunks[0].chunk_id}")
    uf2 = session.answer(cases["features_with_upload"][1]["text"], model=settings.DEV_LLM_MODEL)
    add("UF02", "features", uf2.intent == "study_plan" and all(c.chunk_id.startswith("S") for c in uf2.chunks),
        f"intent {uf2.intent}, {len(uf2.chunks)} chunks, all course")
    uf3 = session.answer("hi")
    add("UF03", "features", uf3.intent == "small_talk", f"intent {uf3.intent}")
    for case in cases["rejections"]:
        index = UploadIndex()
        if case["id"] == "UR06":
            for key in ("notes_md", "notes_pdf", "notes_txt"):
                index.add(*fx.fixture(key), lambda texts: pipeline.course.encode_passages(texts))
        name, data = fx.fixture(case["fixture"])
        try:
            record = index.add(name, data, pipeline.course.encode_passages)
            message = record.note or "accepted"
        except UploadError as error:
            message = str(error)
        add(case["id"], "rejections", case["message_contains"] in message, message)
    pdf_index = UploadIndex()
    pdf_index.add(*fx.fixture("notes_pdf"), pipeline.course.encode_passages)
    pdf_hits = [h for h in pipeline.with_uploads(pdf_index).retriever.retrieve("How does time travel work in Iceberg?")
                if h.source_type == "upload"]
    label = source_label(sources_of(pdf_hits)[0])
    add("LABEL", "session", label.startswith("Your file · iceberg_notes.pdf · p. "), label)

    live = []
    if args.live:
        model = args.live
        for group in ("upload_only", "course"):
            for case in cases[group]:
                result = session.answer(case["text"], model=model)
                text = answer_text(result) if not result.used_fallback else ""
                info = cited(result, text) if text else {"cited": [], "upload_cited": [], "course_cited": [], "outside": []}
                ok = bool(info["upload_cited"]) if group == "upload_only" else bool(info["course_cited"])
                live.append({"id": case["id"], "group": group, "pass": ok, "fallback": result.used_fallback, **info,
                             "words": len(text.split())})
        for case in cases["multiturn"]:
            conversation = Conversation()
            first = session.answer(case["turns"][0], model=model, conversation=conversation)
            conversation.record(first, answer_text(first))
            second = session.answer(case["turns"][1], model=model, conversation=conversation)
            text = answer_text(second)
            info = cited(second, text)
            live.append({"id": case["id"], "group": "multiturn", "pass": second.search_mode == "combined" and bool(info["upload_cited"]),
                         "search": second.search_mode, **info, "words": len(text.split())})

    print("\nIndexing time (real embedding):", ", ".join(f"{k} {v['chunks']} parts {v['seconds']:.2f} s" for k, v in timing.items()))
    for group in dict.fromkeys(r["group"] for r in rows):
        mine = [r for r in rows if r["group"] == group]
        print(f"{group:12s} {sum(r['pass'] for r in mine):2d} of {len(mine):2d} pass")
        for r in mine:
            if not r["pass"]:
                print(f"   FAIL {r['id']}: {r['detail']}")
    if live:
        print(f"\nLive answers with {args.live}:")
        for group in ("upload_only", "course", "multiturn"):
            mine = [r for r in live if r["group"] == group]
            print(f"{group:12s} {sum(r['pass'] for r in mine):2d} of {len(mine):2d} cite as expected")
            for r in mine:
                if not r["pass"]:
                    print(f"   MISS {r['id']}: cited {r['cited']} fallback={r.get('fallback')}")
        ok = sum(r["pass"] for r in live if r["group"] == "upload_only")
        print(f"pass rule (at least 5 of 6 upload-only answers cite the upload): {'MET' if ok >= 5 else 'NOT MET'}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", args.live) if args.live else ""    # "qwen3.5:2b": a colon is not allowed on Windows
    out = OUT_DIR / (f"upload_eval_{safe}.json" if args.live else "upload_eval.json")
    out.write_text(json.dumps({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "model": args.live, "timing": timing,
                               "deterministic": rows, "live": live}, indent=1), encoding="utf-8")
    print(f"\nwritten {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
