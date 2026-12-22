"""
A new quiz size asked for after a quiz ("i want 5 question"; author, 2026-12-22). Runs evaluation/quiz_followup_cases.json through the
real routing and search. No model is called: quizzes and answers are not generated.

  venv\\Scripts\\python evaluation\\quiz_followup_eval.py            "i want 5 question" after a quiz
  venv\\Scripts\\python evaluation\\quiz_followup_eval.py wording    "10 questions on spark" (quiz_wording_cases.json)
"""
import hashlib, json, os, sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"
FILE = ROOT / "evaluation" / ("quiz_wording_cases.json" if "wording" in sys.argv else "quiz_followup_cases.json")


def main() -> None:
    from src.core import intent, quiz
    from src.core.conversation import Conversation
    from src.core.rag import RagPipeline
    sys.stdout.reconfigure(encoding="utf-8")
    assert hashlib.sha256(FILE.read_bytes()).hexdigest() == FILE.with_suffix(".sha256").read_text().split()[0], "the cases were changed"
    pipe, sizes = RagPipeline(), []

    def ask(message, chat):
        """One turn as the app does it: a quiz is not recorded, an answer is."""
        result = pipe.answer(message, model="deepseek-flash", conversation=chat)
        if result.quiz_call is None:
            chat.record(result, "A short answer.")
        return result

    def got(result):
        if result.quiz_call is None:
            return [result.intent if result.intent == "quiz_ask" else "other", "", 0]
        with mock.patch.object(quiz, "make_quiz", side_effect=lambda *a, size=3, **k: sizes.append(size)):
            result.quiz_call()
        return ["quiz", result.quiz_topic.lower().removeprefix("what is a ").removeprefix("what is "), sizes[-1]]

    with mock.patch.object(intent, "classify", return_value="REAL_QUESTION"):
        for part, cases in json.loads(FILE.read_text(encoding="utf-8")).items():
            if part == "meta":
                continue
            passed = 0
            for case in cases:
                chat = Conversation()
                for turn in case["turns"]:
                    ask(turn, chat)
                found = got(ask(case["message"], chat))
                passed += found == case["want"]
                if found != case["want"]:
                    print(f"  FAIL {case['id']} {case['message']!r}: {found}, wanted {case['want']}")
            print(f"{part}: {passed}/{len(cases)}")


if __name__ == "__main__":
    main()
