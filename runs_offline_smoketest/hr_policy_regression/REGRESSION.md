# Regression report

Old run: `runs_offline_smoketest/hr_policy`; new documents: `demos/hr_policy/docs_v2_for_regression`

- Old eval set on the regenerated agent: 22/24 pass (old agent on old documents: 23/24)
- Broke: 1; newly passing: 0

Cases that broke usually mean a document changed the fact the old case expects; check whether the old expectation is now outdated (eval maintenance) or the agent regressed (agent defect).

| Case | Category | Diagnosis | Question |
|---|---|---|---|
| c06 | prompt_defect | context had the facts but the answer omitted or changed them | Under "Annual Leave": a maximum of how many unused annual leave days can be carried forwar |