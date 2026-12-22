# Per-iteration scorecard

Decisions use the **dev** split only. **Holdout** is never seen by the optimizer, so it shows whether fixes generalise.

| Iter | Version | Changes | Dev | Holdout | Failure categories (dev+holdout) | Decision |
|---|---|---|---|---|---|---|
| 0 | v1 | baseline | 18/18 (100%) | 6/6 (100%) | {} | - |
| 1 | - | - | - | - | - | stopped: all dev cases pass |