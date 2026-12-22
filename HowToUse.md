# How to use ForgeAI

Run every command from the project folder. On macOS and Linux, use `python3` instead of `python` and `/` instead of `\` in paths.

## 1. Set up

1. Install Python 3.10 or newer.
2. Install the one dependency: `python -m pip install -r requirements.txt`
3. For real runs, install [Ollama](https://ollama.com/download), start it, and pull two models:

   ```
   ollama pull qwen2.5:7b
   ollama pull llama3.2:3b
   ```

   The first builds and runs the agent. The second is the judge, so the agent does not grade itself.

## 2. Use the web UI

On Windows, double-click `start_ui.bat`. It creates `.venv` and installs the dependency the first time. On any system you can run:

```
python ui.py
```

The browser opens at http://127.0.0.1:8765. Only your own computer can reach it.

1. Click **HR policy** or **ship spares** to fill in a demo, or write a brief and add your own documents.
2. Choose the engine. **Ollama** gives real results. **No model** only checks that the pipeline works.
3. Click **Build agent** and follow the stages.
4. Open the finished run to see its results, chat with the agent, read every test case, and download the folder.

Under **More options** you can pause to edit the requirements, change the number of test cases, or compare with an earlier run after the documents change. Real runs are saved in `runs/`; runs without a model go to `runs_offline_smoketest/`.

## 3. Use the command line

Produce all the demonstration results at once (both demos, the human baseline and the regression check):

```
scripts\run_demos.bat                       Windows
bash scripts/run_demos.sh                   macOS / Linux
```

Both accept an agent model and a judge model, for example `scripts\run_demos.bat qwen2.5:7b llama3.2:3b`.

Single steps:

```
python forge.py build --brief demos\hr_policy\brief.txt --docs demos\hr_policy\docs --answers demos\hr_policy\requester_notes.md --out runs\hr_policy --judge-model llama3.2:3b
python chat.py runs\hr_policy\agent_definition.json --show-sources
python forge.py eval --definition baselines\hr_policy_human\agent_definition.json --evals runs\hr_policy\evals\eval_set.json --out runs\hr_policy_human_baseline_results.json --judge-model llama3.2:3b
python scripts\compare_baseline.py runs\hr_policy runs\hr_policy_human_baseline_results.json
python forge.py regress --run runs\hr_policy --docs demos\hr_policy\docs_v2_for_regression --answers demos\hr_policy\requester_notes.md --out runs\hr_policy_regression --judge-model llama3.2:3b
```

| Option | Effect |
|---|---|
| `--interactive` | asks you the intake questions |
| `--interview FILE.json` | uses questions you already answered |
| `--review` | pauses so you can edit `requirements.json` |
| `--strict-groundability` | stops if the documents do not support a requested topic |
| `--n-cases`, `--max-iters`, `--seed` | test cases (24), improvement rounds (3, the maximum), random seed (7) |
| `--no-tournament` | skips comparing system prompts, which saves time |
| `--budget-tokens` | stops improving when the token budget is spent |
| `--overwrite` | replaces an existing output folder |
| `--backend openai --base-url URL` | uses any OpenAI-compatible server; put the key in `OPENAI_API_KEY` |
| `--backend offline` | uses no model |

## 4. Review day

Before:

1. Run `scripts\run_demos.bat` and check that `runs\hr_policy\REPORT.md` and `runs\ship_spares\REPORT.md` exist and name the models you used.
2. Read the failing cases in both reports, so you can explain each one.
3. Run the tests: `python -m unittest discover -s tests`
4. Do a full build in the UI on the review computer, and note how long it takes.

During:

1. Start Ollama, then `start_ui.bat`.
2. Build an agent from the reviewer's brief and documents. While it runs, open a demo run you prepared.
3. Show **Results**: development against holdout, what still fails, and which requests the documents do not support.
4. Show **Chat**: one answer with its sources, and one question the agent declines.

## 5. If something goes wrong

| Message | What to do |
|---|---|
| Cannot reach Ollama | start the Ollama app, or run `ollama serve` |
| Model is not pulled | run `ollama pull` with the name in the message |
| cannot use port 8765 | run `python ui.py --port 9000` |
| No text found in a PDF | the PDF is a scan; run OCR on it first |
| Output folder is not empty | choose another `--out`, or add `--overwrite` |
| Builds are very slow | use a smaller model, or turn off the prompt comparison under **More options** |
