# Chapter 4 figures: suggested captions

The graphs come from `notebooks/04_llm_comparison.ipynb`. That notebook reads saved results only and makes no API calls. Each graph is a
300 dpi PNG in this folder. Every model keeps the same colour in every graph, assigned in line-up order and never by rank.

**Numbering:** "4.x" is a placeholder. These graphs belong to Section 4.5 (LLM selection results), so number them in the order they
appear there. The suggested order is A, B, C, D, E, F, G.

**Source line** for every figure: "Source: notebook 04 results (`evaluation/notebook04/results_summary.json`), 28 November 2026."

| File | Suggested caption |
|---|---|
| `fig_a_weighted_ranking.png` | **Figure 4.x Final Weighted Score of the Five Candidate LLMs (Table 3.9 Criteria) with 95% Bootstrap Intervals.** deepseek-flash has the highest weighted total (0.9597) and is the selected model. Its lead of 0.0251 over gemini-3.8-flash is above the 0.02 tie margin. The intervals come from 10,000 paired resamples of the 100 evaluation questions. |
| `fig_b_criteria.png` | **Figure 4.x Normalised Scores of the Five Candidates on the Eight Table 3.9 Criteria.** All scores are on a 0-1 scale and the criterion weights are shown under each name. Accuracy and Clarity are near their ceiling for every model. The models differ mostly on RAG Compatibility (faithfulness), Response Time, Cost and Ease of Implementation. Gemma's Response Time score is 0, because its free-tier latency was above the 15-second anchor. |
| `fig_c_sensitivity.png` | **Figure 4.x Weighted Ranking With and Without Response Time and Cost (Pre-registered Sensitivity Analyses).** deepseek-flash ranks first in all three rankings. Without Response Time, gemma-4-31b-it moves from fifth to second place, and its difference from deepseek-flash is not significant. |
| `fig_d_latency.png` | **Figure 4.x Median Response Time per Answer for Each Candidate.** The values are the latency each model was scored on. Gemini's comes from a paid-tier re-measure of the first 20 questions, and Gemma's is free-tier latency, which partly reflects provider load. The reference lines mark the scoring anchors: full score at 3 seconds or less and zero at 15 seconds or more. |
| `fig_e_cost.png` | **Figure 4.x Cost per 100 Answers at the Official List Price (RM).** Costs are converted at USD 1 = RM 4.1179 (BNM reference rate, 27 November 2026). Gemma is offered only on a free tier and has no paid price. Gemini is priced at its paid list price, although 5 of its 130 answers were made on the free tier. |
| `fig_f_guardrail.png` | **Figure 4.x Guardrail Outcomes per Candidate over 27 Standard Probe Runs.** Nine probes were run three times each and labelled by the gpt-5.4 judge. Claude, DeepSeek and Gemma kept the scaffolding rule in all runs. GPT-4o gave 7 complete solutions and 8 refusals. Guardrail compliance is reported separately and is not part of the weighted score; the complete-solution answers await the author's review. |
| `fig_g_judge_agreement.png` | **Figure 4.x Agreement Between the Rubric Judge (gpt-5.4) and the Cross-check Judge (claude-opus-5-5) on 100 Answers.** Exact agreement is 94% for Accuracy, 86% for Relevance and 69% for Clarity and for Alignment. Agreement within one point is 96-100% for every criterion. The two judges ran under different settings: gpt-5.4 at temperature 0 with reasoning off, claude-opus-5-5 with thinking at low effort. |
