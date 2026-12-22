"""The factory: brief + document folder -> tested agent with evidence."""
from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path

from . import __version__
from .docs import chunk_documents, inspect_folder, load_folder
from .evalgen import EvalGenerator, split_overlaps
from .generator import build_definition, prompt_candidates, retrieval_params, select_tools, with_sections
from .intake import answer_questions, build_requirements, generate_questions, groundability_guard, load_interview
from .judge import Judge, summarize
from .llm import Usage, build_llm
from .optimizer import _dev_score, optimize, run_eval
from .report import final_report, iteration_log_md, requirements_md, scorecard_md
from .retrieval import BM25Index


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _banner(msg: str) -> None:
    print(f"\n== {msg}", flush=True)


def make_llms(args, usage: Usage):
    agent_llm = build_llm(args.backend, args.model, usage, temperature=0.2, host=args.host, base_url=args.base_url)
    judge_model = args.judge_model or args.model
    judge_llm = agent_llm if judge_model == args.model else build_llm(args.backend, judge_model, usage, 0.0,
                                                                       args.host, args.base_url)
    return agent_llm, judge_llm, judge_model


def build(args) -> Path:
    out = Path(args.out)
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise SystemExit(f"Output folder {out} is not empty. Use --overwrite or choose another --out.")
    if out.exists() and args.overwrite:
        shutil.rmtree(out)
    out.mkdir(parents=True)
    usage = Usage(budget_tokens=args.budget_tokens)
    llm, judge_llm, judge_model = make_llms(args, usage)
    meta = {"forgeai_version": __version__, "run_name": out.name, "started": dt.datetime.now().isoformat(timespec="seconds"),
            "backend": args.backend, "agent_model": args.model if args.backend != "offline" else "none (offline)",
            "judge_model": judge_model if args.backend != "offline" else "none (offline)", "seed": args.seed,
            "host": args.host, "base_url": args.base_url,
            "max_iters": args.max_iters, "n_cases": args.n_cases}

    try:
        is_file = len(args.brief) < 260 and Path(args.brief).is_file()
    except OSError:
        is_file = False
    brief = Path(args.brief).read_text(encoding="utf-8").strip() if is_file else args.brief.strip()
    _write(out / "brief.txt", brief)

    # 0. knowledge snapshot (the definition is self-contained and re-runnable)
    _banner("Loading documents")
    shutil.copytree(args.docs, out / "knowledge")
    docs = load_folder(out / "knowledge")
    summary = inspect_folder(docs)
    _write(out / "intake" / "folder_inspection.json", summary)
    print(f"  {len(docs)} documents: " + ", ".join(d.doc_id for d in docs))

    # 1. intake interview
    _banner("Intake interview")
    if getattr(args, "interview", None):  # questions already answered by the requester, e.g. in the web UI
        qa, q_source, mode = load_interview(args.interview), "pre-answered", "interview file"
    else:
        questions, q_source = generate_questions(llm, brief, summary)
        notes = Path(args.answers).read_text(encoding="utf-8") if args.answers else ""
        mode = "interactive" if args.interactive else ("notes" if notes else "none")
        qa = answer_questions(llm, questions, mode, notes)
    _write(out / "intake" / "interview.json", {"question_source": q_source, "answer_mode": mode, "qa": qa})
    for x in qa:
        print(f"  Q: {x['question']}\n  A: {x['answer'][:140]}")

    # 2. requirements + groundability guard
    _banner("Requirements and groundability guard")
    req, req_source = build_requirements(llm, brief, qa, summary, docs)
    index = BM25Index(chunk_documents(docs, 160, 30))
    req = groundability_guard(llm, req, index, docs)
    _write(out / "requirements.json", req)
    _write(out / "requirements.md", requirements_md(req, qa, req_source))
    for w in req["warnings"]:
        print(f"  WARNING: {w}")
    if args.review:  # human checkpoint (stretch goal)
        print(f"\n  Review {out / 'requirements.json'} now; edit and save it if needed.")
        input("  Press Enter to continue with generation... ")
        req = json.loads((out / "requirements.json").read_text(encoding="utf-8"))
        _write(out / "requirements.md", requirements_md(req, qa, req_source + ", human-reviewed"))
    if args.strict_groundability and req["ungroundable_topics"]:
        raise SystemExit("Stopping: --strict-groundability and some requested topics are not supported by the documents.")

    # 3. tools + retrieval parameters
    _banner("Agent generator")
    decisions = select_tools(llm, req, brief, docs, summary)
    tools = [d["name"] for d in decisions if d["attached"]]
    for d in decisions:
        print(f"  tool {d['name']:<13} {'ATTACH' if d['attached'] else 'skip  '} {d['reason']}")
    retrieval = retrieval_params(docs)
    model_cfg = {"backend": args.backend, "name": args.model, "temperature": 0.1}

    # 4. eval set (generated from the documents; generation prompts live in forgeai/prompts)
    _banner("Eval generator")
    gen = EvalGenerator(llm, docs, req, tools, seed=args.seed)
    cases = gen.generate(n_total=args.n_cases)
    _write(out / "evals" / "eval_set.json", cases)
    _write(out / "evals" / "generation_log.json", gen.log)
    meta["split_overlaps"] = split_overlaps(cases, gen.chunks)
    print(f"  {len(cases)} cases ({sum(c['split'] == 'holdout' for c in cases)} holdout); "
          f"{sum(not g['accepted'] for g in gen.log)} drafts rejected by validation")
    if len(cases) < 20:
        print("  NOTE: fewer than 20 cases survived validation; see evals/generation_log.json")

    # 5. prompt tournament on the dev split, then v1 definition
    judge = Judge(judge_llm)
    files = [d.doc_id for d in docs]
    cands = prompt_candidates(llm, req, tools, n=1 if args.no_tournament else 3)
    tournament = None
    base = build_definition(req, cands[0]["sections"], decisions, retrieval, files, model_cfg)
    if len(cands) > 1:
        _banner(f"Prompt tournament ({len(cands)} candidates, dev split)")
        dev_cases = [c for c in cases if c["split"] == "dev"]
        scored = []
        for c in cands:
            print(f"  candidate '{c['variant']}'")
            res, summ = run_eval(with_sections(base, c["sections"]), out, dev_cases, llm, Judge(judge_llm), docs,
                                 progress=False)
            passed, recall = _dev_score(summ, res)
            c.update(dev_passed=passed, mean_fact_recall=recall)
            scored.append(((passed, recall), c))
            print(f"    dev passed {passed}/{len(dev_cases)}, mean fact recall {recall}")
        winner = max(scored, key=lambda s: s[0])[1]  # ties keep the earliest (template baseline first)
        tournament = {"winner": winner["variant"], "candidates": cands,
                      "note": "Each candidate system prompt was scored on the dev split with identical retrieval and "
                              "tools; the best (dev passes, then mean fact recall) became v1."}
        _write(out / "tournament.json", tournament)
        base = with_sections(base, winner["sections"])
    else:
        tournament = {"winner": "template", "candidates": [{**cands[0], "dev_passed": "-", "mean_fact_recall": "-"}],
                      "note": "Tournament skipped: " + ("--no-tournament" if args.no_tournament else
                                                        "no valid LLM-written prompt candidates (offline or invalid output).")}
    base["prompt_variant"] = tournament["winner"]
    _write(out / "definitions" / "agent_definition_v1.json", base)

    # 6. critic-optimizer loop
    _banner(f"Critic-optimizer loop (max {args.max_iters} iterations)")

    def save_iteration(i, d, res, summ):
        _write(out / "iterations" / f"iter_{i}_results.json", {"summary": summ, "results": res})
        if i:
            _write(out / "definitions" / f"agent_definition_iter{i}_candidate_v{d['version']}.json", d)

    final_defn, log, _ = optimize(base, out, cases, llm, judge, llm, docs, usage, args.max_iters, save_iteration)
    _write(out / "agent_definition.json", final_defn)
    _write(out / "iteration_log.json", log)
    _write(out / "iteration_log.md", iteration_log_md(log))
    _write(out / "scorecard.md", scorecard_md(log))

    # 7. final scorecard + honest report (re-read results of the kept version)
    kept_iter = max(e["iteration"] for e in log if e.get("accepted"))
    final = json.loads((out / "iterations" / f"iter_{kept_iter}_results.json").read_text(encoding="utf-8"))
    _write(out / "scorecard.json", {"iterations": log, "final_version": final_defn["version"],
                                    "final_summary": final["summary"]})
    meta["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    meta["usage"] = usage.to_dict()
    meta["judge_stats"] = judge.stats
    _write(out / "run_meta.json", meta)
    _write(out / "REPORT.md", final_report(meta, req, final_defn, cases, gen.log, log, final["results"],
                                           final["summary"], judge.stats, tournament, usage.to_dict()))
    _banner("Done")
    print(f"  final dev {final['summary']['dev']['passed']}/{final['summary']['dev']['cases']}, "
          f"holdout {final['summary']['holdout']['passed']}/{final['summary']['holdout']['cases']}")
    print(f"  report: {out / 'REPORT.md'}\n  chat:   python chat.py {out / 'agent_definition.json'}")
    return out


def evaluate(args) -> None:
    """Score any definition (e.g. a hand-written baseline) against an existing eval set."""
    usage = Usage()
    llm, judge_llm, _ = make_llms(args, usage)
    defn_path = Path(args.definition)
    defn = json.loads(defn_path.read_text(encoding="utf-8"))
    cases = json.loads(Path(args.evals).read_text(encoding="utf-8"))
    judge = Judge(judge_llm)
    res, summ = run_eval(defn, defn_path.parent, cases, llm, judge)
    out = Path(args.out)
    _write(out, {"definition": str(defn_path), "summary": summ, "judge_stats": judge.stats,
                 "usage": usage.to_dict(), "results": res})
    print(f"dev {summ['dev']['passed']}/{summ['dev']['cases']}, holdout {summ['holdout']['passed']}/"
          f"{summ['holdout']['cases']}, all {summ['all']['passed']}/{summ['all']['cases']} -> {out}")


def regress(args) -> None:
    """Documents changed: re-run the OLD eval set against an agent regenerated on the new
    documents and report what broke (and what was fixed)."""
    old = Path(args.run)
    old_cases = json.loads((old / "evals" / "eval_set.json").read_text(encoding="utf-8"))
    old_final = json.loads((old / "scorecard.json").read_text(encoding="utf-8"))
    kept = max(e["iteration"] for e in old_final["iterations"] if e.get("accepted"))
    old_res = {r["case_id"]: r for r in json.loads((old / "iterations" / f"iter_{kept}_results.json")
                                                   .read_text(encoding="utf-8"))["results"]}
    args.brief = str(old / "brief.txt")
    new_out = build(args)  # regenerate the agent from the same brief on the new documents
    usage = Usage()
    llm, judge_llm, _ = make_llms(args, usage)
    defn = json.loads((new_out / "agent_definition.json").read_text(encoding="utf-8"))
    _banner("Regression: old eval set vs regenerated agent")
    res, summ = run_eval(defn, new_out, old_cases, llm, Judge(judge_llm), load_folder(new_out / "knowledge"))
    broke = [r for r in res if not r["passed"] and old_res.get(r["case_id"], {}).get("passed")]
    fixed = [r for r in res if r["passed"] and not old_res.get(r["case_id"], {}).get("passed")]
    _write(new_out / "regression.json", {"old_run": str(old), "summary": summ, "broken": broke, "fixed": fixed,
                                          "results": res})
    L = ["# Regression report", "", f"Old run: `{old}`; new documents: `{args.docs}`", "",
         f"- Old eval set on the regenerated agent: {summ['all']['passed']}/{summ['all']['cases']} pass "
         f"(old agent on old documents: {old_final['final_summary']['all']['passed']}/{old_final['final_summary']['all']['cases']})",
         f"- Broke: {len(broke)}; newly passing: {len(fixed)}", "",
         "Cases that broke usually mean a document changed the fact the old case expects; check whether the old "
         "expectation is now outdated (eval maintenance) or the agent regressed (agent defect).", "",
         "| Case | Category | Diagnosis | Question |", "|---|---|---|---|"]
    L += [f"| {r['case_id']} | {r['failure_category']} | {r.get('failure_detail')} | {r['question'][:90]} |" for r in broke]
    _write(new_out / "REGRESSION.md", "\n".join(L))
    print(f"  broke {len(broke)}, fixed {len(fixed)} -> {new_out / 'REGRESSION.md'}")
