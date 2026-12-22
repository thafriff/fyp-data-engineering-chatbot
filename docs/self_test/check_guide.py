"""Free check of the self-test guide: every printed message goes through the real routing and search. The answer itself is never
generated (RagResult.cloud_call / quiz_call / plan_call are not called), so nothing is paid."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "docs/self_test")]
from config import settings
from src.core import answer_format, uploads
from src.core.conversation import Conversation
from src.core.rag import RagPipeline
from guide_tests import CHAT, UPLOAD

sys.stdout.reconfigure(encoding="utf-8")
MODEL = settings.DEV_DEFAULT_ANSWER_MODEL
pipe = RagPipeline()

def route(r, message):
    if r.intent and str(r.intent).startswith(("plan_",)): return r.intent
    if r.quiz_call: return "quiz"
    if r.plan_call: return "plan"
    if r.used_fallback: return "suggest" if r.suggestion else "fallback"
    if r.cloud_call:
        return "coach" if r.coach_mode else "compare" if r.comparison_format else \
               "simplify" if answer_format.detect_simplify(message) else "answer"
    return r.intent

part = sys.argv[1] if len(sys.argv) > 1 else "chat"      # chat | upload | questions; then optional test ids
only = set(sys.argv[2:])
bad = 0
if part == "chat":
    for tid, msgs, want in CHAT:
        if only and tid not in only: continue
        conv = Conversation()
        for m in ([msgs] if isinstance(msgs, str) else msgs):
            r = pipe.answer(m, model=MODEL, conversation=conv)
            reply = "A short answer." if r.cloud_call else "".join(r.answer_stream)
            conv.record(r, reply, failed=False)
        got = route(r, m); ok = got == want; bad += not ok
        print("ok  " if ok else "DIFF", tid, "| want", want, "| got", got, "|", r.suggestion or r.assumed or r.size_note or "", "|", m,
              "" if r.cloud_call or r.quiz_call or r.plan_call else "=> " + reply[:150])
elif part == "upload":
    index = uploads.UploadIndex()
    name = "upload_sample_iceberg_notes.md"
    index.add(name, (ROOT / "evaluation/fixtures" / name).read_bytes(), pipe.course.encode_passages)
    mine = pipe.with_uploads(index)
    for tid, m, want in UPLOAD:
        r = mine.answer(m, model=MODEL)
        got = "fallback" if r.used_fallback else "file" if r.chunks[0].chunk_id.startswith("U") else "course"
        bad += got != want; print("ok  " if got == want else "DIFF", tid, want, got, [c.chunk_id for c in r.chunks])
else:
    for q in json.load(open(ROOT / "evaluation/test_questions.json", encoding="utf-8"))["questions"]:
        if not pipe.answer(q["question"], model=MODEL).cloud_call: bad += 1; print("DIFF", q["id"])
print(part, "different:", bad)
