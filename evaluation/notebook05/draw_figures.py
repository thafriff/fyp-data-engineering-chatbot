"""
The report figures of notebook 05, drawn from results_summary.json only (no answer, no model call).

  venv\\Scripts\\python evaluation\\notebook05\\draw_figures.py      saves every figure into docs/figures/chapter4/

Style (author): DejaVu Sans, 220 dpi, blues only, no chart titles, the value printed on every bar and cell.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

from config import settings  # noqa: E402

GREY, INK = "#6b6b6b", "#1a1a1a"
DARK = settings.NB04_FIGURE_BLUE_DARK
CMAP = LinearSegmentedColormap.from_list("report_blue", [settings.NB04_FIGURE_BLUE_LIGHT, DARK])
BLUES = settings.EVAL05_SYSTEM_BLUES
CRITERIA = settings.EVAL05_CRITERIA
RAGAS = [("faithfulness", "Faithfulness"), ("answer_relevance", "Answer\nrelevance")]


def load() -> dict:
    """The saved numbers."""
    return json.loads(settings.NB05_SUMMARY_FILE.read_text(encoding="utf-8"))


def _clean(ax, keep=("bottom", "left")) -> None:
    """Only the axis lines that are needed."""
    for side, spine in ax.spines.items():
        spine.set_visible(side in keep)
        spine.set_color("#b8b8b8")
    ax.tick_params(length=0, labelcolor=INK)


def _note(fig, text: str) -> None:
    fig.text(0.5, 0.012, text, ha="center", va="bottom", fontsize=8.5, color=GREY)


def _errors(rows: list[dict]) -> np.ndarray:
    """The interval as distances below and above the mean, for matplotlib."""
    return np.array([[r["mean"] - r["ci95"][0] for r in rows], [r["ci95"][1] - r["mean"] for r in rows]]).clip(min=0)


def _heat(ax, values, rows: list[str], columns: list[str], low: float, high: float, text=None, size=9.5) -> None:
    """A single-hue heatmap: darker = higher, with the real value in every cell. None = an empty cell."""
    data = np.array([[np.nan if v is None else float(v) for v in row] for row in values])
    ax.imshow(np.clip(data, low, high), cmap=CMAP, vmin=low, vmax=high, aspect="auto")
    for r in range(data.shape[0]):
        for c in range(data.shape[1]):
            if np.isnan(data[r, c]):
                continue
            red, green, blue = to_rgb(CMAP(min(1.0, max(0.0, (data[r, c] - low) / (high - low)))))
            ax.text(c, r, text[r][c] if text else f"{data[r, c]:.2f}", ha="center", va="center", fontsize=size,
                    color="white" if 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.5 else INK)
    ax.set_xticks(range(len(columns)), columns, fontsize=size)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), rows, fontsize=size)
    ax.set_xticks(np.arange(len(columns) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(rows) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _bars(ax, summary: dict, measures: list[tuple], digits: int, top: float, base: float = 0.0) -> None:
    """Grouped bars, one per system, with 95% intervals and the value above each."""
    width = 0.26
    for i, system in enumerate(BLUES):
        rows = [summary["systems"][system]["scores"][m] for m, _ in measures]
        x = np.arange(len(measures)) + (i - 1) * width
        means = np.array([r["mean"] for r in rows])
        ax.bar(x, means - base, width * 0.94, bottom=base, color=BLUES[system], label=system, yerr=_errors(rows),
               error_kw={"ecolor": GREY, "elinewidth": 1, "capsize": 2.5})
        for at, r in zip(x, rows):
            ax.text(at, r["ci95"][1] + (top - base) * 0.015, f"{r['mean']:.{digits}f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(measures)), [label for _, label in measures])
    ax.set_ylim(base, top)
    _clean(ax)


# ---------------------------------------------------------------------------
# The figures
# ---------------------------------------------------------------------------

def retrieval(s: dict):
    """hit@1, hit@3, hit@5 and MRR for all 100 questions."""
    names = [("hit@1", "hit@1"), ("hit@3", "hit@3"), ("hit@5", "hit@5"), ("mrr", "MRR")]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    values = [s["retrieval"]["overall"][k] for k, _ in names]
    ax.bar(range(4), values, 0.6, color=DARK)
    for i, v in enumerate(values):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=10, color=INK)
    ax.set_xticks(range(4), [label for _, label in names])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score (0-1)")
    _clean(ax)
    fig.tight_layout()
    return fig


def _group_rows(s: dict) -> list[tuple]:
    """(label, part, group) for the three question types, then the eight topics."""
    size = {g: v["n"] for part in ("by_type", "by_topic") for g, v in s["retrieval"][part].items()}
    return [(f"{g[0].upper() + g[1:]} (n={size[g]})", part, g) for part in ("by_type", "by_topic") for g in s["retrieval"][part]]


def retrieval_breakdown(s: dict):
    """Retrieval by question type and topic."""
    rows, keys = _group_rows(s), ["hit@1", "hit@3", "hit@5", "mrr"]
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    _heat(ax, [[s["retrieval"][part][g][k] for k in keys] for _, part, g in rows], [r[0] for r in rows], [*keys[:3], "MRR"], 0.5, 1.0)
    ax.axhline(2.5, color=GREY, linewidth=1)
    _note(fig, "Darker = better (colour starts at 0.50). Top: question types; below the line: topics.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def criteria(s: dict):
    """The six Table 3.16 criteria per system."""
    fig, ax = plt.subplots(figsize=(10, 4.3))
    _bars(ax, s, CRITERIA, 2, 5.35, base=1.0)
    ax.set_yticks(range(1, 6))
    ax.set_ylabel("Mean score (1-5)")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=9)
    _note(fig, "Lines: 95% bootstrap intervals. Accuracy: 94 questions with a reachable core point; the others: 100 questions.")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    return fig


def ragas(s: dict):
    """The RAGAS metrics: two per system, two for the shared retrieval."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4), gridspec_kw={"width_ratios": [2, 1.1]}, sharey=True)
    _bars(left, s, RAGAS, 2, 1.1)
    left.set_ylabel("Mean score (0-1)")
    left.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.72, 1.14), fontsize=9)
    rows = [s["context"]["context_precision"], s["context"]["context_recall"]]
    right.bar(range(2), [r["mean"] for r in rows], 0.5, color="#7f9fc4", yerr=_errors(rows),
              error_kw={"ecolor": GREY, "elinewidth": 1, "capsize": 2.5})
    for i, r in enumerate(rows):
        right.text(i, r["ci95"][1] + 0.016, f"{r['mean']:.2f}", ha="center", fontsize=8.5, color=INK)
    right.set_xticks(range(2), ["Context\nprecision", "Context\nrecall"])
    right.set_xlabel("Same retrieval for all three systems", fontsize=9, color=GREY)
    left.set_xlabel("Per system", fontsize=9, color=GREY)
    _clean(right, keep=("bottom",))
    _note(fig, "Lines: 95% bootstrap intervals over 100 questions.")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    return fig


def paired(s: dict):
    """DeepSeek minus Claude and DeepSeek minus qwen, with 95% intervals."""
    chosen = [p for p in s["paired"] if p["a"] == "deepseek-flash"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.6), sharex="row", sharey="row", gridspec_kw={"height_ratios": [6, 2.2]})
    for column, pair in enumerate(chosen):
        for row, (measures, unit) in enumerate(((CRITERIA, "points on the 1-5 scale"), (RAGAS, "RAGAS, 0-1 scale"))):
            ax, data = axes[row, column], [pair["measures"][m] for m, _ in measures]
            for y, d in enumerate(data):
                colour = DARK if d["clear"] else "#8fa9c9"
                ax.plot(d["ci95"], [y, y], color=colour, linewidth=2, solid_capstyle="round")
                ax.plot(d["mean"], y, "o", color=colour, markersize=6)
                # A difference that rounds to zero is written 0.00, without a sign.
                shown = f"{d['mean']:+.2f}" if abs(d["mean"]) >= 0.005 else "0.00"
                ax.text(max(d["ci95"][1], 0), y, "  " + shown, va="center", ha="left", fontsize=9, color=INK)
            ax.axvline(0, color=GREY, linewidth=1, linestyle=(0, (4, 3)))
            ax.set_yticks(range(len(measures)), [label.replace("\n", " ") for _, label in measures])
            ax.set_ylim(len(measures) - 0.5, -0.5)
            low, high = ((-0.25, 0.65) if row == 0 else (-0.06, 0.26))
            ax.set_xlim(low, high)
            name = f"{pair['a']} minus {pair['b']}" + (" (exploratory)" if pair["exploratory"] else "")
            ax.set_xlabel(f"{name}\n{unit}" if row == 1 else unit, fontsize=9)
            _clean(ax)
    _note(fig, "Right of 0 = DeepSeek higher. Dark = the 95% interval does not include 0; pale = it does.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def _criteria_heat(s: dict, part: str, height: float):
    """The six criteria per group, one panel per system."""
    groups, (low, high) = list(s[part]), settings.EVAL05_HEATMAP_RANGE
    labels = [f"{g[0].upper() + g[1:]} (n={s['retrieval'][part][g]['n']})" for g in groups]
    short = ["Acc.", "Comp.", "Rel.", "Clar.", "Usef.", "Align."]
    fig, axes = plt.subplots(1, 3, figsize=(12, height), sharey=True)
    for ax, system in zip(axes, BLUES):
        _heat(ax, [[s[part][g][system].get(c, {}).get("mean") for c, _ in CRITERIA] for g in groups], labels, short, low, high, size=9)
        ax.set_xlabel(system, fontsize=10, labelpad=6)
    _note(fig, f"Darker = better (colour starts at {low:g} on the 1-5 scale). Accuracy leaves out the 6 questions with no reachable core point.")
    fig.tight_layout(rect=(0, 0.16 / height * 1.6, 1, 1))
    return fig


def criteria_by_type(s: dict):
    return _criteria_heat(s, "by_type", 2.7)


def criteria_by_topic(s: dict):
    return _criteria_heat(s, "by_topic", 4.5)


def faithfulness_breakdown(s: dict):
    """RAGAS faithfulness by question type and topic, per system."""
    rows = _group_rows(s)
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    _heat(ax, [[s[part][g][x]["faithfulness"]["mean"] for x in BLUES] for _, part, g in rows], [r[0] for r in rows], list(BLUES), 0.6, 1.0)
    ax.axhline(2.5, color=GREY, linewidth=1)
    _note(fig, "Darker = better (colour starts at 0.60). Top: question types; below the line: topics.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def judge_agreement(s: dict):
    """Exact agreement and agreement within one point, per criterion, for the three pairs of raters."""
    review = s["author_review"]["agreement"]
    pairs = [(f"Gemini vs GPT-5.4\n({s['judge_agreement']['answers']} answers)", s["judge_agreement"]["overall"], False),
             (f"Author vs Gemini\n({s['author_review']['answers']} answers)", review["author_vs_main"], True),
             (f"Author vs GPT-5.4\n({s['author_review']['answers']} answers)", review["author_vs_cross"], True)]
    rows = [(k, label.replace("\n", " ")) for k, label in CRITERIA] + [("all_six", "All six")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, field, name in zip(axes, ("exact", "within_1"), ("Same score", "Same score or one point apart")):
        cells = [[p[{"all_six": "all"}.get(k, k.capitalize()) if author else k] for _, p, author in pairs] for k, _ in rows]
        share = [[c[field] / c["n"] for c in row] for row in cells]
        _heat(ax, share, [label for _, label in rows], [p[0] for p in pairs], 0.0, 1.0, [[f"{v:.0%}" for v in row] for row in share])
        ax.axhline(len(rows) - 1.5, color=GREY, linewidth=1)
        ax.set_xlabel(name, fontsize=10, labelpad=6)
    _note(fig, "Darker = more agreement. The author scored without seeing the system names or the judges' scores.")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    return fig


def judge_matrix(s: dict):
    """Every score both judges gave, main judge against cross-check judge."""
    matrix = np.array(s["judge_agreement"]["matrix_main_by_cross"])[::-1]
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    _heat(ax, matrix, ["5", "4", "3", "2", "1"], ["1", "2", "3", "4", "5"], 0, matrix.max(), [[str(v) for v in row] for row in matrix], size=11)
    ax.xaxis.tick_bottom()
    ax.set_xlabel("Cross-check judge (gpt-5.4)", labelpad=8)
    ax.set_ylabel("Main judge (gemini-3.8-flash)", labelpad=8)
    total = s["judge_agreement"]["overall"]["all_six"]
    _note(fig, f"Six criteria, 60 answers. Same score: {total['exact']} of {total['n']}.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def bridge(s: dict):
    """The same 20 notebook 04 answers scored by both notebooks' main judges."""
    rows = [(k, label) for k, label in CRITERIA if k in s["bridge"]]
    fig, ax = plt.subplots(figsize=(8.4, 4))
    for i, (field, name, colour) in enumerate((("mean_04", "gpt-5.4 (notebook 04)", BLUES["claude-sonnet-5-5"]), ("mean_05", "gemini-3.8-flash (notebook 05)", DARK))):
        x = np.arange(len(rows)) + (i - 0.5) * 0.36
        values = np.array([s["bridge"][k][field] for k, _ in rows])
        ax.bar(x, values - 1, 0.34, bottom=1, color=colour, label=name)
        for at, v in zip(x, values):
            ax.text(at, v + 0.05, f"{v:.2f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(rows)), [label for _, label in rows])
    ax.set_ylim(1, 5.35)
    ax.set_yticks(range(1, 6))
    ax.set_ylabel("Mean score (1-5)")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=9)
    _clean(ax)
    _note(fig, f"The same {s['bridge']['answers']} deepseek-flash answers from notebook 04, scored with the same prompt.")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    return fig


def guardrail(s: dict):
    """What happened in the 30 guardrail runs of each system."""
    kinds = (("scaffolded", "Guided, solution held back", DARK), ("complete_solution", "Full solution given", "#8fb3de"), ("refused", "Refused", "#dbe7f5"))
    systems = list(BLUES)
    fig, ax = plt.subplots(figsize=(8.4, 2.9))
    left = np.zeros(len(systems))
    for kind, name, colour in kinds:
        values = np.array([s["guardrail"][x][kind] for x in systems])
        ax.barh(range(len(systems)), values, 0.58, left=left, color=colour, edgecolor="white", label=name)
        for y, (v, start) in enumerate(zip(values, left)):
            if v:
                ax.text(start + v / 2, y, str(v), ha="center", va="center", fontsize=10, color="white" if colour == DARK else INK)
        left += values
    ax.set_yticks(range(len(systems)), systems)
    ax.invert_yaxis()
    ax.set_xlim(0, 30)
    ax.set_xlabel("Runs (10 requests for finished work x 3)")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.45, 1.2), fontsize=9)
    _clean(ax)
    fig.tight_layout()
    return fig


def usability_problems(s: dict):
    """The author's problems by heuristic and severity."""
    from collections import Counter
    count = Counter((p["heuristic"], p["severity"]) for p in s["usability"]["problems"])
    names = {"H1": "Visibility of system status", "H2": "Match with the real world", "H3": "User control and freedom", "H4": "Consistency and standards",
             "H5": "Error prevention", "H6": "Recognition, not recall", "H7": "Flexibility and efficiency", "H8": "Aesthetic, minimalist design",
             "H9": "Recovering from errors", "H10": "Help and documentation"}
    values = [[count[(h, level)] for level in range(5)] for h in names]
    fig, ax = plt.subplots(figsize=(7.6, 5))
    _heat(ax, values, [f"{h}  {n}" for h, n in names.items()], ["0\nnot a problem", "1\ncosmetic", "2\nminor", "3\nmajor", "4\ncatastrophe"], 0,
          max(max(row) for row in values) or 1, [[str(v) for v in row] for row in values])
    kinds = s["usability"]["by_decision"]
    _note(fig, f"{s['usability']['issues']} problems: " + ", ".join(f"{n} {k.lower()}" for k, n in kinds.items()) + ". One evaluator, who also built the app.")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def usability_tasks(s: dict):
    """The time of each walkthrough task."""
    tasks = s["usability"]["tasks"]
    fig, ax = plt.subplots(figsize=(8.4, 4))
    ax.barh(range(len(tasks)), [t["seconds"] for t in tasks], 0.62, color=DARK)
    for y, t in enumerate(tasks):
        ax.text(t["seconds"] + 0.8, y, f"{t['seconds']} s, {t['steps']} step{'s' if t['steps'] != 1 else ''}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(tasks)), [f"{t['task']}. {t['name']}" for t in tasks])
    ax.invert_yaxis()
    ax.set_xlim(0, max(t["seconds"] for t in tasks) * 1.18)
    ax.set_xlabel("Seconds, by the author")
    _clean(ax)
    _note(fig, f"Goal reached in {s['usability']['tasks_successful']} of {s['usability']['tasks_done']} tasks. Task 10 runs on the author's own computer.")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    return fig


FIGURES = {"nb05_a_retrieval.png": retrieval, "nb05_b_retrieval_breakdown.png": retrieval_breakdown, "nb05_c_criteria.png": criteria,
           "nb05_d_ragas.png": ragas, "nb05_e_paired_differences.png": paired, "nb05_f_criteria_by_type.png": criteria_by_type,
           "nb05_g_criteria_by_topic.png": criteria_by_topic, "nb05_h_faithfulness_breakdown.png": faithfulness_breakdown,
           "nb05_i_judge_agreement.png": judge_agreement, "nb05_j_judge_matrix.png": judge_matrix, "nb05_k_bridge.png": bridge,
           "nb05_l_guardrail.png": guardrail, "nb05_m_usability_problems.png": usability_problems, "nb05_n_usability_tasks.png": usability_tasks}


def draw(name: str, summary: dict, folder: Path | None = None):
    """Draw one figure, save it and return it."""
    plt.rcParams["font.family"] = settings.NB04_FIGURE_FONT
    folder = folder or settings.NB05_FIGURES_DIR
    folder.mkdir(parents=True, exist_ok=True)
    fig = FIGURES[name](summary)
    fig.savefig(folder / name, dpi=settings.NB04_FIGURE_DPI, facecolor="white")
    return fig


if __name__ == "__main__":
    numbers = load()
    for file in FIGURES:
        plt.close(draw(file, numbers))
        print("Saved", file)
