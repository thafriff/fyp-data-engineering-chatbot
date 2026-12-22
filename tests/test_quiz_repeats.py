"""
Offline tests for repeated quiz questions (author's bug, 2026-12-22: one offline quiz asked "which Spark library is for distributed
machine learning" three times in slightly different words). NOTHING HERE CALLS A MODEL. The pairs were written before the fix.

Run from the project root:  venv\\Scripts\\python tests\\test_quiz_repeats.py
"""

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from src.core import quiz  # noqa: E402


def mcq(question, answer="MLlib"):
    """A multiple-choice item whose correct option is the given answer."""
    return {"type": "mcq", "question": question, "options": {"A": "one", "B": "two", "C": answer, "D": "four"}, "correct": "C",
            "explanation": "Because.", "chunk_ids": ["X-1"]}


def short(question):
    """A short-answer item."""
    return {"type": "short", "question": question, "answer": "An answer.", "key_points": ["a point"], "explanation": "Because.",
            "chunk_ids": ["X-1"]}


SPARK = [mcq("Which library in Spark is designed for distributed machine learning?"),
         mcq("Which library within the Apache Spark ecosystem is specifically designed to provide distributed machine learning "
             "capabilities?"),
         mcq("Which library within the Apache Spark ecosystem is specifically designed for distributed machine learning capabilities?")]

REPEATS = [(SPARK[0], SPARK[1]), (SPARK[0], SPARK[2]), (SPARK[1], SPARK[2]),
           (short("How does Spark handle streaming data?"), short("How does Spark handle the streaming data?")),
           (short("What is a star schema in a data warehouse?"), short("In a data warehouse, what is a star schema?")),
           (mcq("What is the main purpose of a fact table?", "It stores measures"),
            mcq("What is the main purpose of a fact table in a star schema?", "It stores measures"))]

DIFFERENT = [(SPARK[0], mcq("Which library in Spark is designed for distributed graph processing?", "GraphX")),
             (mcq("Which join keeps all rows from the left table?", "LEFT JOIN"),
              mcq("Which join keeps all rows from the right table?", "RIGHT JOIN")),
             (mcq("Which Spark library provides classification algorithms?"), SPARK[0]),
             (short("What is a data lake?"), short("When is a data lake used?")),
             (short("What is Spark?"), short("How does Spark handle streaming data?")),
             (short("What is a fact table in a star schema?"), short("What is a dimension table in a star schema?")),
             (short("What are the advantages of a star schema?"), short("What are the disadvantages of a star schema?"))]


class Pairs(unittest.TestCase):
    def test_reworded_repeats_are_caught_both_ways(self):
        for a, b in REPEATS:
            self.assertTrue(quiz.same_question(a, b) and quiz.same_question(b, a), (a["question"], b["question"]))

    def test_different_questions_are_kept(self):
        for a, b in DIFFERENT:
            self.assertFalse(quiz.same_question(a, b) or quiz.same_question(b, a), (a["question"], b["question"]))


class Making(unittest.TestCase):
    def test_the_authors_quiz_keeps_one_copy_and_retries_for_the_rest(self):
        """The three Spark copies become one, and the second try is told about all of them and can fill the gap."""
        new = mcq("Which Spark library processes graphs?", "GraphX")
        replies = [SPARK + [short("How does Spark handle streaming data?")], [new], []]     # the third and last try gives nothing
        sent = []

        def generate(messages, *_):
            sent.append(messages[-1]["content"])
            return json.dumps({"questions": replies[len(sent) - 1]}), None

        with mock.patch.object(quiz, "_generate", generate), mock.patch.object(quiz, "check_item", lambda *_: None):
            made = quiz.make_quiz("spark", [], "qwen3.5:2b", lambda q: [], size=5)
        questions = [i["question"] for i in made["items"]]
        self.assertEqual(questions, [SPARK[0]["question"], new["question"], "How does Spark handle streaming data?"])
        self.assertEqual([i["reason"] for i in made["rounds"][0]["items"]].count("repeats a question already kept"), 2)
        self.assertIn(SPARK[1]["question"], sent[1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
