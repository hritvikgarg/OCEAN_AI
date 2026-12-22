# Iteration log

## Iteration 0: baseline

- Dev: 17/18 (94%)
- Holdout: 6/6 (100%)
- Failure categories: {'prompt_defect': 1}

## Iteration 1 (candidate v2): REVERTED

- Dev score: {'passed': 17, 'mean_fact_recall': 0.9722} -> {'passed': 17, 'mean_fact_recall': 0.9722}
- Holdout: 6/6 (100%) -> 6/6 (100%)
- Fixed cases: none
- Newly broken cases: none
- Tokens used: 0, time: 0.0s

### Change `fix_prompt_rule` (category: prompt_defect)

- **What changed:** added rule: Answer with the specific figures, time limits, eligibility conditions and exceptions stated in the passages rather than a general summary.
- **Why:** answers omitted facts that were present in the retrieved context
- **Failures it targeted:** c16
- **Diff:**
  - `system_prompt_sections.extra_rules`: `[]` -> `['Answer with the specific figures, time limits, eligibility conditions and exceptions stated in the passages rather than a general summary.']`

## Iteration 2: stopped

no applicable targeted fix left
