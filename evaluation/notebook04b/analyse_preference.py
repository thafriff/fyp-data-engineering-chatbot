"""Notebook 04b STEP 5: analysis and figures from the saved panel ratings (no model call of any kind).

    python evaluation/notebook04b/analyse_preference.py            # panel analysis + 4 figures + results_summary.json
    python evaluation/notebook04b/analyse_preference.py --author   # ALSO the author-vs-panel comparison (only once the
                                                                   # author says the blind sheet is done)

Methods fixed in the author's brief (2026-12-15) before the full run:
- per model: mean score with a 95% bootstrap interval (10,000 resamples over questions, seed 42); win count (best answer of a
  question = highest mean over the 16 raters, ties shared); mean score per persona and per rater model;
- agreement: Kendall's W per question across the 16 raters, with the tie correction, reported as mean and median;
- position check: mean score by display position A-E;
- author vs panel: the author's best pick against the panel's best pick (agreement % and a 5 x 5 matrix).
All settings are NB04B_* / NB04_FIGURE_* in config/settings.py.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import settings  # noqa: E402
import run_preference as rp  # noqa: E402

MODELS = list(settings.NB04B_CANDIDATES)
PERSONA_LABELS = {"weak": "Weak", "average": "Average", "strong": "Strong", "non_native": "Non-native"}


# ------------------------------------------------------------------------------------------------------------- numbers
def check_complete(ratings, question_ids):
    """The analysis needs every (question, rater) pair exactly once; returns the missing and duplicated pairs."""
    seen = defaultdict(int)
    for r in ratings:
        seen[(r["question_id"], r["rater_id"])] += 1
    wanted = {(q, rater["id"]) for q in question_ids for rater in rp.raters()}
    return sorted(wanted - set(seen)), sorted(k for k, n in seen.items() if n > 1)


def question_means(ratings, question_ids):
    """Array [question, model] of the mean score over the raters of that question."""
    sums, counts = np.zeros((len(question_ids), len(MODELS))), np.zeros((len(question_ids), len(MODELS)))
    index = {q: i for i, q in enumerate(question_ids)}
    for r in ratings:
        for j, model in enumerate(MODELS):
            sums[index[r["question_id"]], j] += r["ratings"][model]["score"]
            counts[index[r["question_id"]], j] += 1
    return sums / counts


def bootstrap_means(per_question):
    """Per model: mean over questions and its percentile bootstrap interval (resampling questions with replacement)."""
    rng = np.random.default_rng(settings.NB04B_SEED)
    n = per_question.shape[0]
    picks = rng.integers(0, n, size=(settings.NB04B_BOOTSTRAP_RESAMPLES, n))
    boots = per_question[picks].mean(axis=1)                   # [resample, model]
    tail = (1 - settings.NB04B_BOOTSTRAP_INTERVAL) / 2 * 100
    low, high = np.percentile(boots, [tail, 100 - tail], axis=0)
    return per_question.mean(axis=0), low, high


def win_counts(per_question):
    """Per model: questions won (highest mean over the raters); a tie of k models gives each 1/k. Also the winners."""
    wins = np.zeros(len(MODELS))
    winners = []
    for row in per_question:
        top = np.flatnonzero(np.isclose(row, row.max()))
        wins[top] += 1 / len(top)
        winners.append([MODELS[j] for j in top])
    return wins, winners


def kendall_w(score_matrix):
    """Kendall's W for m raters (rows) ranking n items (columns), with the tie correction:
    W = 12 S / (m^2 (n^3 - n) - m * sum_j T_j),  S = sum_i (R_i - mean R)^2,  T_j = sum over tie groups (t^3 - t).
    Higher score = better rank; tied scores share the mean rank. NaN when every rater ties every item."""
    scores = np.asarray(score_matrix, dtype=float)
    m, n = scores.shape
    ranks = np.vstack([rankdata(-row) for row in scores])
    totals = ranks.sum(axis=0)
    s = float(((totals - totals.mean()) ** 2).sum())
    ties = 0.0
    for row in scores:
        _, sizes = np.unique(row, return_counts=True)
        ties += float((sizes ** 3 - sizes).sum())
    denominator = m ** 2 * (n ** 3 - n) - m * ties
    return 12 * s / denominator if denominator else float("nan")


def agreement(ratings, question_ids):
    """Kendall's W per question across the raters (rows: raters, columns: the 5 models)."""
    per_q = {}
    for q in question_ids:
        rows = [[r["ratings"][m]["score"] for m in MODELS] for r in ratings if r["question_id"] == q]
        per_q[q] = kendall_w(rows)
    return per_q


def mean_by(ratings, key):
    """{group: [mean score per model]} for the given rating field (persona, rater_model or rater_id)."""
    groups = defaultdict(lambda: [[] for _ in MODELS])
    for r in ratings:
        for j, model in enumerate(MODELS):
            groups[r[key]][j].append(r["ratings"][model]["score"])
    return {g: [float(np.mean(v)) for v in cols] for g, cols in groups.items()}


def position_means(ratings):
    """Mean score and count by the display letter the rater saw (position bias check)."""
    scores = defaultdict(list)
    for r in ratings:
        for item in r["ratings"].values():
            scores[item["letter"]].append(item["score"])
    return {letter: {"mean": float(np.mean(scores[letter])), "n": len(scores[letter])} for letter in settings.NB04B_LETTERS}


def rater_subset_check(ratings, question_ids, subsets=None):
    """Robustness check: the same per-model mean (95% bootstrap interval, same seed) and wins, recomputed from only the
    ratings of the rater models kept in each subset (settings.NB04B_RATER_SUBSETS; the full panel first, for reference).
    top_overlaps_next = the top model's interval overlaps the runner-up's (the lead is not clear)."""
    subsets = {"all four (full panel)": list(settings.NB04B_RATER_MODELS),
               **(subsets if subsets is not None else settings.NB04B_RATER_SUBSETS)}
    out = {}
    for label, kept in subsets.items():
        chosen = [r for r in ratings if r["rater_model"] in kept]
        per_question = question_means(chosen, question_ids)
        mean, low, high = bootstrap_means(per_question)
        wins, _ = win_counts(per_question)
        order = np.argsort(-mean, kind="stable")
        top, nxt = order[0], order[1]
        out[label] = {"kept": list(kept), "ratings": len(chosen),
                      "models": {m: {"mean": round(float(mean[j]), 4), "ci_low": round(float(low[j]), 4),
                                     "ci_high": round(float(high[j]), 4), "wins": round(float(wins[j]), 3)}
                                 for j, m in enumerate(MODELS)},
                      "top_model": MODELS[top], "runner_up": MODELS[nxt],
                      "top_lead": round(float(mean[top] - mean[nxt]), 4),
                      "top_overlaps_next": bool(low[top] <= high[nxt])}
    return out


def panel_summary(ratings, failures, question_ids):
    """Every aggregate number of STEP 5 (no answer text, no reasons): safe to save and commit."""
    per_question = question_means(ratings, question_ids)
    mean, low, high = bootstrap_means(per_question)
    wins, winners = win_counts(per_question)
    w = agreement(ratings, question_ids)
    w_values = np.array([v for v in w.values() if not np.isnan(v)])
    by_type = defaultdict(list)
    types = {q: t for q, t in ((x["id"], x["type"]) for x in json.loads(
        settings.NB04B_SAMPLE_FILE.read_text(encoding="utf-8"))["questions"])}
    for i, q in enumerate(question_ids):
        by_type[types[q]].append(per_question[i])
    attempts = len(ratings) + len(failures)
    return {
        "meta": {"ratings": len(ratings), "questions": len(question_ids), "raters": len(rp.raters()),
                 "rater_models": settings.NB04B_RATER_MODELS, "personas": list(settings.NB04B_PERSONAS),
                 "bad_replies": len(failures), "attempts": attempts,
                 "bad_reply_rate": round(len(failures) / attempts, 4) if attempts else None,
                 "best_is_top_share": round(float(np.mean([r["best_is_top"] for r in ratings])), 4),
                 "bootstrap": {"resamples": settings.NB04B_BOOTSTRAP_RESAMPLES, "seed": settings.NB04B_SEED,
                               "interval": settings.NB04B_BOOTSTRAP_INTERVAL, "unit": "question"}},
        "models": {m: {"mean": round(float(mean[j]), 4), "ci_low": round(float(low[j]), 4),
                       "ci_high": round(float(high[j]), 4), "wins": round(float(wins[j]), 3)}
                   for j, m in enumerate(MODELS)},
        "winners_per_question": dict(zip(question_ids, winners)),
        "mean_by_type": {t: dict(zip(MODELS, np.round(np.mean(rows, axis=0), 4).tolist())) for t, rows in by_type.items()},
        "mean_by_persona": {p: dict(zip(MODELS, np.round(v, 4).tolist())) for p, v in mean_by(ratings, "persona").items()},
        "mean_by_rater_model": {g: dict(zip(MODELS, np.round(v, 4).tolist()))
                                for g, v in mean_by(ratings, "rater_model").items()},
        "mean_by_rater": {g: dict(zip(MODELS, np.round(v, 4).tolist())) for g, v in mean_by(ratings, "rater_id").items()},
        "kendall_w": {"per_question": {q: (round(v, 4) if not np.isnan(v) else None) for q, v in w.items()},
                      "mean": round(float(w_values.mean()), 4), "median": round(float(np.median(w_values)), 4),
                      "min": round(float(w_values.min()), 4), "max": round(float(w_values.max()), 4)},
        "position": position_means(ratings),
        "rater_subsets": rater_subset_check(ratings, question_ids),
    }


def author_comparison(summary, sheet=None, key=None):
    """The author's best pick against the panel's best pick per question. The panel's pick is the highest mean; when
    the panel ties, the author agrees if the pick is one of the tied models, and the matrix splits the count."""
    sheet = sheet if sheet is not None else rp.read_author_sheet()
    key = key if key is not None else json.loads(settings.NB04B_AUTHOR_KEY_FILE.read_text(encoding="utf-8"))["key"]
    matrix = np.zeros((len(MODELS), len(MODELS)))
    agree, strict, used, missing = 0, 0, 0, []
    author_wins = {m: 0 for m in MODELS}
    for q, panel in summary["winners_per_question"].items():
        best = (sheet.get(q) or {}).get("best")
        if best is None:
            missing.append(q)
            continue
        author_model = key[q][best]
        used += 1
        author_wins[author_model] += 1
        agree += author_model in panel                       # ties counted: the pick is one of the panel's tied best
        strict += panel == [author_model]                    # strict: the panel has one best and it is the pick
        for p in panel:
            matrix[MODELS.index(author_model), MODELS.index(p)] += 1 / len(panel)
    author_scores = defaultdict(list)
    for q, item in sheet.items():
        for letter, score in item["scores"].items():
            if score is not None and q in key:
                author_scores[key[q][letter]].append(score)
    return {"questions_compared": used, "missing_best_pick": missing,
            "agreement_strict": strict, "agreement_strict_share": round(strict / used, 4) if used else None,
            "agreement": agree, "agreement_share": round(agree / used, 4) if used else None,
            "panel_ties": sum(len(p) > 1 for p in summary["winners_per_question"].values()),
            "author_wins": author_wins, "matrix": matrix.round(3).tolist(),
            "matrix_rows": "author's best", "matrix_columns": "panel's best",
            "author_mean_score": {m: round(float(np.mean(v)), 4) for m, v in author_scores.items()}}


# ------------------------------------------------------------------------------------------------------------- figures
def _style():
    plt.rcParams.update({"font.family": settings.NB04_FIGURE_FONT, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})


def _blues():
    return LinearSegmentedColormap.from_list("blues", [settings.NB04_FIGURE_BLUE_LIGHT, settings.NB04_FIGURE_BLUE_DARK])


def _save(fig, name):
    settings.NB04B_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = settings.NB04B_FIGURES_DIR / name
    fig.savefig(path, dpi=settings.NB04_FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def win_count_figure(summary):
    """Bars: questions won per model (ties shared), value on each bar."""
    wins = [summary["models"][m]["wins"] for m in MODELS]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    bars = ax.bar(MODELS, wins, color=settings.NB04_FIGURE_BLUE_DARK, width=0.6)
    for bar, value in zip(bars, wins):
        ax.text(bar.get_x() + bar.get_width() / 2, value + max(wins) * 0.02, f"{value:g}", ha="center", va="bottom")
    ax.set_ylabel(f"Questions won (of {summary['meta']['questions']})")
    ax.set_ylim(0, max(wins) * 1.15)
    ax.tick_params(axis="x", labelsize=9)
    return _save(fig, "win_count.png")


def mean_score_figure(summary):
    """Mean score per model with its 95% bootstrap interval; value next to each point."""
    mean = [summary["models"][m]["mean"] for m in MODELS]
    low = [summary["models"][m]["ci_low"] for m in MODELS]
    high = [summary["models"][m]["ci_high"] for m in MODELS]
    y = np.arange(len(MODELS))[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.errorbar(mean, y, xerr=[np.subtract(mean, low), np.subtract(high, mean)], fmt="o",
                color=settings.NB04_FIGURE_BLUE_DARK, ecolor="#7a9cc6", capsize=4, markersize=6)
    for yi, m, h in zip(y, mean, high):
        ax.text(h + 0.03, yi, f"{m:.2f}", va="center")
    ax.set_yticks(y, MODELS)
    ax.set_xlabel("Mean score (1-5) with 95% bootstrap interval")
    ax.set_xlim(min(low) - 0.2, max(high) + 0.3)
    return _save(fig, "mean_score_ci.png")


def heatmap(rows, row_labels, name, height):
    """Single-hue blue heatmap of mean scores, value on every cell; colour range = the data range."""
    data = np.asarray(rows)
    vmin, vmax = np.floor(data.min() * 10) / 10, np.ceil(data.max() * 10) / 10
    fig, ax = plt.subplots(figsize=(8, height))
    ax.imshow(data, cmap=_blues(), vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            dark = (data[i, j] - vmin) / (vmax - vmin or 1) > 0.55
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if dark else "#1a1a1a")
    ax.set_xticks(range(len(MODELS)), MODELS, fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(row_labels)), row_labels, fontsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    ax.annotate(f"Mean score (1-5). Darker = higher; colour runs from {vmin:.1f} to {vmax:.1f}.", (0, -0.03),
                xycoords="axes fraction", ha="left", va="top", fontsize=8.5, color="#555555")
    return _save(fig, name)


def author_matrix_figure(comparison):
    """5 x 5 matrix: author's best pick (rows) against the panel's best pick (columns); the diagonal is agreement."""
    data = np.asarray(comparison["matrix"])
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.imshow(data, cmap=_blues(), vmin=0, vmax=max(data.max(), 1))
    for i in range(len(MODELS)):
        for j in range(len(MODELS)):
            value = data[i, j]
            ax.text(j, i, f"{value:g}", ha="center", va="center", fontweight="bold" if i == j else "normal",
                    color="white" if value > data.max() * 0.55 else "#1a1a1a")
    ax.set_xticks(range(len(MODELS)), MODELS, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(MODELS)), MODELS, fontsize=9)
    ax.set_xlabel("Panel's best answer")
    ax.set_ylabel("Author's best answer")
    # the note sits under the x label (axes fraction, offset in points) so it never runs into the rotated model names
    ax.annotate(f"Same pick on {comparison['agreement']} of {comparison['questions_compared']} questions "
                f"({comparison['agreement_share']:.0%}). Panel ties are split.", xy=(0, 0), xycoords="axes fraction",
                xytext=(0, -88), textcoords="offset points", ha="left", va="top", fontsize=8.5, color="#555555")
    return _save(fig, "author_vs_panel_matrix.png")


def main(with_author=False):
    """STEP 5: check the run is complete, write results_summary.json and the figures. The author comparison only with
    with_author (the author's say-so that the sheet is done)."""
    _style()
    ids = rp.sample_ids()
    ratings = rp.read_jsonl(settings.NB04B_RATINGS_FILE)
    failures = rp.read_jsonl(settings.NB04B_FAILURES_FILE)
    missing, duplicated = check_complete(ratings, ids)
    if missing or duplicated:
        print(f"NOT COMPLETE: {len(missing)} missing, {len(duplicated)} duplicated (question, rater) pairs")
        return 1
    summary = panel_summary(ratings, failures, ids)
    paths = [win_count_figure(summary), mean_score_figure(summary),
             heatmap([[summary["mean_by_persona"][p][m] for m in MODELS] for p in settings.NB04B_PERSONAS],
                     [PERSONA_LABELS[p] for p in settings.NB04B_PERSONAS], "persona_heatmap.png", 2.6),
             heatmap([[summary["mean_by_rater"][r["id"]][m] for m in MODELS] for r in rp.raters()],
                     [f"{r['model']} / {PERSONA_LABELS[r['persona']]}" for r in rp.raters()], "rater_heatmap.png", 6.4)]
    if with_author:
        summary["author_vs_panel"] = author_comparison(summary)
        paths.append(author_matrix_figure(summary["author_vs_panel"]))
    elif settings.NB04B_SUMMARY_FILE.exists():   # keep an earlier author comparison when re-running the panel part
        earlier = json.loads(settings.NB04B_SUMMARY_FILE.read_text(encoding="utf-8")).get("author_vs_panel")
        if earlier:
            summary["author_vs_panel"] = earlier
    settings.NB04B_SUMMARY_FILE.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for path in [settings.NB04B_SUMMARY_FILE, *paths]:
        print("Saved", Path(path).relative_to(settings.PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--author", action="store_true", help="also compare with the author's filled sheet")
    sys.exit(main(parser.parse_args().author))
