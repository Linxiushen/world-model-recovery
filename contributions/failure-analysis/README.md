# Recorded terminal-motion diagnostic

This post hoc descriptive analysis examines all 630 learned-policy episodes,
including failures. It cannot change the frozen primary result or control code.
Run from the repository root only after all seven learned-policy runs complete:

```bash
.venv/bin/python contributions/failure-analysis/analyze.py
```

It counts failed episodes whose final 15 actually applied actions are zero,
and residual-policy failures ending with a forecast residual below the calibrated
threshold. Applied zero actions can result from clipping; the logs do not prove
that the planner requested zero. A low residual is a prediction observation, not
a task-progress guarantee. Alarm eligibility additionally requires enough history.
This analysis does not attribute a causal failure mechanism or tune a new policy.

Inputs, analyzer hash and all 630 rows accompany the summary. Do not treat the
same task repeated across policies or training seeds as independent data.
