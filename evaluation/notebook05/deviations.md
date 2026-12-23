# Notebook 05: deviations from the registered plan

## D1. Quote marks in the judge's JSON (added 2026-12-23, after the full judging had started)
- **What happened.** The main judge sometimes wrote `\'` inside its JSON. JSON does not allow that, so the reply could not be read.
  5 of 601 faithfulness replies had it; no other job did. One judgement (DeepSeek, Q89) failed on both tries, which stopped the run. Two
  more (DeepSeek Q19, Claude Q41) had failed once and were waiting for their retry.
- **The rule.** A reply that is not valid JSON is read once more with `\'` taken as `'`. Nothing else in the reply is changed, and valid
  replies are never touched (`readable` in `judge.py`). It applies to every job and every system.
- **What it changes.** The three missing scores could be finished. No score made before the rule was recomputed.
- **When it was decided.** The author approved it after the provisional scores of the other judgements had been seen.
- **Trace.** The replies read this way are listed under `repaired` in the job's judge file.
