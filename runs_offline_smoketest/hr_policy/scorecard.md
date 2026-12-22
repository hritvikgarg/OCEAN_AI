# Per-iteration scorecard

Decisions use the **dev** split only. **Holdout** is never seen by the optimizer, so it shows whether fixes generalise.

| Iter | Version | Changes | Dev | Holdout | Failure categories (dev+holdout) | Decision |
|---|---|---|---|---|---|---|
| 0 | v1 | baseline | 17/18 (94%) | 6/6 (100%) | {'prompt_defect': 1} | - |
| 1 | candidate v2 | fix_prompt_rule | 17/18 (94%) -> 17/18 (94%) | 6/6 (100%) -> 6/6 (100%) | {'prompt_defect': 1} | reverted: dev score did not improve |
| 2 | - | - | - | - | - | stopped: no applicable targeted fix left |