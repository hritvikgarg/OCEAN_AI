@echo off
REM Runs both ForgeAI demonstrations end to end plus the stretch-goal extras.
REM Usage:  scripts\run_demos.bat [agent_model] [judge_model]
REM Default: qwen2.5:7b as factory/agent model, llama3.2:3b as the independent judge.
setlocal
cd /d "%~dp0.."
set MODEL=%~1
if "%MODEL%"=="" set MODEL=qwen2.5:7b
set JUDGE=%~2
if "%JUDGE%"=="" set JUDGE=llama3.2:3b
set COMMON=--backend ollama --model %MODEL% --judge-model %JUDGE%

echo === Demo 1: HR policy assistant
python forge.py build --brief demos\hr_policy\brief.txt --docs demos\hr_policy\docs --answers demos\hr_policy\requester_notes.md --out runs\hr_policy --overwrite %COMMON% || exit /b 1

echo === Demo 2: ship spares procurement assistant
python forge.py build --brief demos\ship_spares\brief.txt --docs demos\ship_spares\docs --answers demos\ship_spares\requester_notes.md --out runs\ship_spares --overwrite %COMMON% || exit /b 1

echo === Stretch: factory vs human baseline (HR)
python forge.py eval --definition baselines\hr_policy_human\agent_definition.json --evals runs\hr_policy\evals\eval_set.json --out runs\hr_policy_human_baseline_results.json %COMMON% || exit /b 1
python scripts\compare_baseline.py runs\hr_policy runs\hr_policy_human_baseline_results.json || exit /b 1

echo === Stretch: regression mode (HR leave policy revised)
python forge.py regress --run runs\hr_policy --docs demos\hr_policy\docs_v2_for_regression --answers demos\hr_policy\requester_notes.md --out runs\hr_policy_regression --overwrite %COMMON% || exit /b 1

echo.
echo All done. Start with runs\hr_policy\REPORT.md and runs\ship_spares\REPORT.md
endlocal
