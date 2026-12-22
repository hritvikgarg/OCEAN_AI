# Offline smoke test (no language model)

These artifacts come from `bash scripts/run_demos.sh x y offline`: the complete pipeline on both demos with **no model at all**. Every stage used its deterministic fallback (template questions and prompts, heuristic eval drafts, extractive answers, deterministic judging).

They prove the factory runs end to end and show the artifact format. They are **not** a quality measurement: the extractive fallback answers questions that the heuristic generator derived from the same sentences, so scores are inflated. Real-model runs go in `runs/`.
