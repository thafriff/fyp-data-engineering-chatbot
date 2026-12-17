"""Tests for evaluation/notebook04b/analyse_preference.py on made-up ratings (no model call, no saved run needed).

Run: venv\\Scripts\\python evaluation\\notebook04b\\test_analyse_preference.py
"""

import random
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import friedmanchisquare

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import settings  # noqa: E402
import analyse_preference as ap  # noqa: E402
import run_preference as rp  # noqa: E402

MODELS = ap.MODELS


def fake_ratings(question_ids, score_of):
    """One rating per (question, rater); score_of(qid, rater, model) gives the score. Letters follow the rater's order."""
    out = []
    for rater in rp.raters():
        for q in question_ids:
            order = rp.rater_order(rater["id"], q)
            ratings = {m: {"letter": settings.NB04B_LETTERS[order.index(m)], "score": score_of(q, rater, m), "reason": "x"}
                       for m in MODELS}
            out.append({"question_id": q, "rater_id": rater["id"], "rater_model": rater["model"],
                        "persona": rater["persona"], "ratings": ratings, "best_is_top": True})
    return out


class KendallW(unittest.TestCase):
    def test_perfect_agreement_is_one(self):
        self.assertAlmostEqual(ap.kendall_w([[5, 4, 3, 2, 1]] * 16), 1.0)

    def test_opposite_raters_give_zero(self):
        self.assertAlmostEqual(ap.kendall_w([[5, 4, 3, 2, 1], [1, 2, 3, 4, 5]]), 0.0)

    def test_matches_friedman_with_ties(self):
        rng = random.Random(1)
        for _ in range(20):
            scores = np.array([[rng.randint(2, 5) for _ in range(5)] for _ in range(16)])
            if any(len(set(row)) == 1 for row in scores):
                continue
            chi2 = friedmanchisquare(*scores.T).statistic            # tie-corrected; W = chi2 / (m (n - 1))
            self.assertAlmostEqual(ap.kendall_w(scores), chi2 / (16 * 4), places=10)

    def test_all_ties_is_nan(self):
        self.assertTrue(np.isnan(ap.kendall_w([[4, 4, 4, 4, 4]] * 3)))


class Numbers(unittest.TestCase):
    ids = ["Q01", "Q02", "Q03"]

    def test_means_wins_and_shared_ties(self):
        # Q01: model 0 best; Q02: model 1 best; Q03: models 0 and 1 tie.
        best = {"Q01": {0}, "Q02": {1}, "Q03": {0, 1}}
        ratings = fake_ratings(self.ids, lambda q, r, m: 5 if MODELS.index(m) in best[q] else 3)
        per_q = ap.question_means(ratings, self.ids)
        self.assertEqual(per_q.shape, (3, 5))
        wins, winners = ap.win_counts(per_q)
        self.assertEqual(wins.tolist(), [1.5, 1.5, 0, 0, 0])
        self.assertEqual(winners[2], MODELS[:2])

    def test_bootstrap_is_seeded_and_brackets_the_mean(self):
        rng = np.random.default_rng(0)
        per_q = rng.uniform(2, 5, size=(30, 5))
        first, second = ap.bootstrap_means(per_q), ap.bootstrap_means(per_q)
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)
        mean, low, high = first
        self.assertTrue(np.all(low <= mean) and np.all(mean <= high))

    def test_check_complete(self):
        ratings = fake_ratings(self.ids, lambda q, r, m: 3)
        self.assertEqual(ap.check_complete(ratings, self.ids), ([], []))
        missing, duplicated = ap.check_complete(ratings[1:] + ratings[:1] * 2, self.ids)
        self.assertEqual((len(missing), len(duplicated)), (0, 1))
        missing, _ = ap.check_complete(ratings[1:], self.ids)
        self.assertEqual(len(missing), 1)

    def test_position_and_group_means(self):
        ratings = fake_ratings(self.ids, lambda q, r, m: 5 if r["persona"] == "weak" else 3)
        position = ap.position_means(ratings)
        self.assertEqual(sum(p["n"] for p in position.values()), len(ratings) * 5)
        by_persona = ap.mean_by(ratings, "persona")
        self.assertEqual(by_persona["weak"], [5.0] * 5)
        self.assertEqual(by_persona["strong"], [3.0] * 5)
        self.assertEqual(len(ap.mean_by(ratings, "rater_id")), 16)

    def test_author_comparison(self):
        summary = {"winners_per_question": {"Q01": [MODELS[0]], "Q02": [MODELS[1], MODELS[2]], "Q03": [MODELS[3]]}}
        key = {q: dict(zip(settings.NB04B_LETTERS, MODELS)) for q in self.ids}     # A = MODELS[0], B = MODELS[1], ...
        sheet = {"Q01": {"best": "A", "scores": {"A": 5}}, "Q02": {"best": "C", "scores": {}},
                 "Q03": {"best": None, "scores": {}}}
        result = ap.author_comparison(summary, sheet=sheet, key=key)
        self.assertEqual(result["questions_compared"], 2)
        self.assertEqual(result["agreement"], 2)                  # Q02: the author's C is one of the tied panel picks
        self.assertEqual(result["missing_best_pick"], ["Q03"])
        self.assertEqual(np.sum(result["matrix"]), 2)
        self.assertEqual(result["matrix"][2][1], 0.5)
        self.assertEqual(result["agreement_strict"], 1)           # Q02 is a panel tie, so it does not count strictly
        self.assertEqual(result["author_wins"][MODELS[0]], 1)

    def test_rater_subset_check_uses_only_the_kept_models(self):
        # rater model 0 loves MODELS[0], every other rater model loves MODELS[1]
        first = settings.NB04B_RATER_MODELS[0]
        ratings = fake_ratings(self.ids, lambda q, r, m: 5 if m == MODELS[0 if r["model"] == first else 1] else 2)
        check = ap.rater_subset_check(ratings, self.ids, {"only first": [first], f"without {first}":
                                                          [x for x in settings.NB04B_RATER_MODELS if x != first]})
        self.assertEqual(list(check)[0], "all four (full panel)")
        self.assertEqual(check["only first"]["top_model"], MODELS[0])
        self.assertEqual(check["only first"]["models"][MODELS[0]]["wins"], len(self.ids))
        self.assertEqual(check["only first"]["ratings"], len(self.ids) * len(settings.NB04B_PERSONAS))
        self.assertEqual(check[f"without {first}"]["top_model"], MODELS[1])
        self.assertEqual(check[f"without {first}"]["models"][MODELS[1]]["mean"], 5.0)
        self.assertFalse(check[f"without {first}"]["top_overlaps_next"])


if __name__ == "__main__":
    unittest.main()
