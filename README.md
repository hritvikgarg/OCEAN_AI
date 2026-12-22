# ForgeAI: the agent that builds agents

ForgeAI takes a one-paragraph brief and a folder of documents and, unattended, produces a **working, tested agent**: requirements, a declarative agent definition (system prompt, retrieval parameters, tools, output contract), an auto-generated eval set, a per-iteration scorecard and an honest report of what still fails and why.

It is built for a small, imperfect local model (default `qwen2.5:7b` via Ollama). The guiding idea: **every stage that uses the LLM is wrapped in deterministic checks that catch it lying**, and every LLM step has a validated fallback, so a bad model reply degrades one stage instead of corrupting the run.

> Setup, commands and the review-day procedure are in **[HowToUse.md](HowToUse.md)**. To start the web UI, double-click `start_ui.bat` on Windows or run `python ui.py`.

**Status of the evidence:** this package contains offline results only (`runs_offline_smoketest/`, no language model). They show that the pipeline runs, not that the agents are good. Create the real-model results in `runs/` with `scripts/run_demos`.

## Pipeline

```
brief + docs
   |
   v
1 Intake interviewer ---- <=5 questions (CLI, or answered from requester notes when unattended)
   |                       -> requirements.json / requirements.md
2 Groundability guard --- every must-answer topic checked against the documents and tool registry;
   |                       unsupported ones are flagged and turned into refusals
3 Agent generator ------- tools (evidence-gated), retrieval params, output contract,
   |                       2-3 candidate system prompts
4 Eval generator -------- >=20 cases from the documents: answerable, multi-document, ambiguous,
   |                       out-of-scope, tool cases; every draft validated; dev/holdout split
   |   (prompt tournament: candidates scored on dev, winner becomes v1)
5 Judge ----------------- deterministic checks + LLM fact judge with bias defences
6 Critic-optimizer ------ classify failures -> targeted fix -> re-run, max 3 iterations, keep only
   |                       if dev improves; holdout never used for decisions
7 Report ---------------- scorecard, iteration log, REPORT.md (what still fails and why)
8 chat.py --------------- generic runner that loads any agent_definition.json
```

## Where the pipeline distrusts itself

| Risk | Check |
|---|---|
| Intake LLM invents preferences | Unattended answers may only come from the requester's notes; otherwise "no preference" is recorded as an assumption |
| Brief asks for something the documents cannot support | Groundability guard: IDF-weighted coverage, out-of-vocabulary subject terms, missing key phrases, plus an LLM verdict; the more conservative reading wins. Tool-backed topics count only if the CSV actually holds that data |
| Factory attaches tools "just in case" | A tool needs keyword evidence in the requirements (negations like "no weather data" ignored), CSV tools need a CSV, and the LLM's vote cannot add a tool without evidence |
| Eval generator writes untestable cases | Key facts must literally occur in the source passage and carry their unit ("24 days", never a bare "24"); answer-leaking and near-duplicate questions are rejected; out-of-scope drafts the documents actually cover are rejected; tool-case answers are computed from the data, not by the LLM |
| Optimizer overfits the tests | Dev/holdout split by evidence: cases that share a source passage, CSV record or parent question always land on the same side, and REPORT.md states the result of that check; decisions use dev only; holdout reported every iteration |
| Optimizer smuggles answers into the prompt | New rules and synonyms containing any eval key fact are rejected; synonyms must exist in the corpus vocabulary |
| Agent cites passages it never saw | Runtime drops citations not in the provided chunks and records a contract violation |
| Agent invents figures | Judge flags any number in the answer that is absent from the retrieved context, tool results and question |
| LLM judge position bias | Facts judged twice, forward and reversed order; disagreement gives no credit and is counted |
| LLM judge verbosity bias | Per-fact checklist ("is fact X stated?"), never a quality score; answer truncated |
| LLM judge hallucination | Every "yes" must quote the answer; the quote is verified |
| Self-preference | Separate `--judge-model`; refusal, grounding and number checks never use an LLM; report states when judge and agent share a model |
| Factory claims success | REPORT.md lists every failing case with its category and diagnosis, dev vs holdout gap, rejected drafts and judge disagreement counts |

## Failure categories and targeted fixes

| Category (judge) | Diagnosis rule | Fixes the optimizer can apply |
|---|---|---|
| retrieval_miss | expected facts not in the retrieved chunks | query expansion (LLM synonyms, vocabulary-checked), wider `top_k`, smaller chunks, lower coverage gate |
| wrong_refusal | refused although context had the answer / answered a must-refuse question | lower gate + "answer when relevant" rule / new refusal topics (checked not to block covered material) + stricter gate |
| hallucination | numbers absent from sources, or citations never provided | strict grounding rule, temperature 0 |
| prompt_defect | context had the facts but the answer dropped them; missing citations; needed tools not used | one LLM-written general rule (leak-checked), citation rule, tool-use policy |

Each fix is a small diff to the definition, logged with what changed, why, the failures it targeted and before/after scores. Up to two fixes from different categories per iteration; a candidate that does not improve the dev score is reverted, and two consecutive reverts stop the loop early.

## Repository layout

```
forge.py                 CLI: build | eval | regress
chat.py                  generic chat runner for any agent_definition.json
ui.py, start_ui.bat      local web UI: build, inspect and chat in the browser
forgeai/
  llm.py                 Ollama / OpenAI-compatible / offline backends, token budget accounting
  docs.py                PDF/MD/TXT/CSV/DOCX/JSON loading, section-aware chunking
  retrieval.py           BM25 + coverage score (the refusal gate)
  tools.py               registry: csv_lookup, calculator, weather (open-meteo), current_date
  intake.py              interview, requirements, groundability guard
  generator.py           tool selection, retrieval params, system prompt candidates, definition
  agent_runtime.py       runtime: topic gate, tool loop, retrieval, coverage gate, contract validation
  evalgen.py             eval set generation + validation + dev/holdout split
  judge.py               deterministic checks + defended LLM judge + failure classification
  optimizer.py           critic-optimizer loop and targeted fixes
  report.py              requirements.md, scorecard.md, iteration_log.md, REPORT.md
  factory.py             orchestration, eval-only and regression modes
  webui.py, web/         web UI server (standard library) and page
  prompts/*.txt          every prompt the factory uses (including the eval generation prompts)
demos/hr_policy/         brief, requester notes, 3 policy PDFs, revised docs for regression, synthesis prompt
demos/ship_spares/       brief, requester notes, catalogue CSV + 4 PDFs, synthesis prompt
baselines/               hand-written HR agent (factory vs human stretch goal)
scripts/                 run_demos.bat / .sh, compare_baseline.py, make_demo_pdfs.py
tests/                   unit + end-to-end tests (offline and scripted fake LLM)
runs/                    real-model runs; empty until you run scripts/run_demos or build in the UI
runs_offline_smoketest/  the same pipeline run with no model at all (proves end-to-end wiring)
```

## Stretch goals implemented

- **Prompt tournament**: template baseline plus two LLM-written prompts scored on the dev split (`tournament.json`, report section).
- **Budget enforcement**: token budget per run (`--budget-tokens`), per-stage token and latency accounting in `run_meta.json`, early stop when iterations stop paying for themselves.
- **Human checkpoint**: `--review` pauses after requirements so the requester can edit `requirements.json`.
- **Factory vs human baseline**: `baselines/hr_policy_human/agent_definition.json` scored on the factory's eval set; `BASELINE_COMPARISON.md`.
- **Regression mode**: `forge.py regress` regenerates the agent on changed documents and re-runs the old eval set (`REGRESSION.md`); demo uses a revised leave policy.
- **Web UI**: `ui.py`, for this computer only.
- Not implemented: hosting.

## Honest limitations

- Retrieval is BM25 only; vocabulary gaps are bridged by the optimizer's synonym map, not embeddings.
- Eval cases come from the same documents the agent reads, so they test grounding and refusal, not document correctness.
- Questions about today's date or live weather are not auto-tested because their answers change.
- The optimizer has not yet been shown to improve an agent with a real model. In the offline HR run its one change was reverted; `tests/test_fixes.py` shows it recovering from a deliberately broken retrieval setting.
- Offline test questions are document sentences with one fact replaced by "how many days", "what amount" and so on. They are clear, but close to the source wording.
- The offline smoke-test numbers are not quality numbers: the extractive fallback answers questions that the heuristic generator derived from the same sentences.

## Documents

The demo documents are synthetic (fictional company "Bluewake Shipping"), written by an LLM from the prompts committed in `demos/*/SYNTHESIS_PROMPT.md`.
