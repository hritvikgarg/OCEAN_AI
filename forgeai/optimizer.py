"""Stage 6: critic-optimizer loop.

run evals -> group dev failures by category -> apply targeted fixes to the definition
(never a full regeneration) -> re-run -> keep the change only if the dev score improves.
The holdout split is evaluated every iteration but never used for decisions, so the report
can show whether a fix generalised or merely fit the dev cases.
"""
from __future__ import annotations

import copy
import json
import time

from .agent_runtime import Agent
from .generator import assemble_prompt
from .judge import Judge, summarize
from .llm import BaseLLM
from .retrieval import BM25Index
from .textutil import normalize, prompt, tokenize


# ------------------------------------------------------------------ evaluation
def run_eval(defn: dict, base_dir, cases: list[dict], agent_llm: BaseLLM, judge: Judge, docs=None,
             progress: bool = True) -> tuple[list[dict], dict]:
    agent = Agent(defn, base_dir, agent_llm, docs=docs)
    results = []
    for i, case in enumerate(cases, 1):
        resp = agent.ask(case["question"])
        res = judge.judge(case, resp)
        res["latency_s"] = resp["trace"].get("latency_s")
        res["retrieved_chunks"] = [h["chunk_id"] for h in resp["trace"].get("retrieved", [])]
        res["max_coverage"] = resp["trace"].get("max_coverage")
        results.append(res)
        if progress:
            print(f"    [{i:02d}/{len(cases)}] {'PASS' if res['passed'] else 'FAIL'} {case['id']} {case['type']}", flush=True)
    return results, summarize(results)


def _dev_score(summary: dict, results: list[dict]) -> tuple:
    dev = [r for r in results if r["split"] == "dev"]
    recall = sum(r.get("checks", {}).get("fact_recall", 1.0 if r["passed"] else 0.0) for r in dev) / max(1, len(dev))
    return summary["dev"]["passed"], round(recall, 4)


def diff_definitions(a: dict, b: dict, prefix: str = "") -> list[dict]:
    changes = []
    keys = sorted(set(a) | set(b))
    for k in keys:
        if k in ("changelog", "system_prompt", "version"):
            continue
        path = f"{prefix}.{k}" if prefix else k
        va, vb = a.get(k), b.get(k)
        if isinstance(va, dict) and isinstance(vb, dict):
            changes += diff_definitions(va, vb, path)
        elif va != vb:
            changes.append({"path": path, "before": _short(va), "after": _short(vb)})
    return changes


def _short(v):
    s = json.dumps(v, ensure_ascii=True)
    return v if len(s) <= 300 else s[:300] + "..."


# ------------------------------------------------------------------ fixes
class Optimizer:
    def __init__(self, llm: BaseLLM, docs, all_key_facts: list[str]):
        self.llm = llm
        self.docs = docs
        self.key_facts = [normalize(f) for f in all_key_facts if len(normalize(f)) > 2]
        self.tried: set[str] = set()
        from .docs import chunk_documents
        self._vocab_index = BM25Index(chunk_documents(docs, 160, 30))

    def _leaks(self, text: str) -> bool:
        t = normalize(text)
        return any(f in t for f in self.key_facts)

    def _add_rule(self, d: dict, rule: str) -> bool:
        rules = d["system_prompt_sections"].setdefault("extra_rules", [])
        if any(set(tokenize(rule)) == set(tokenize(r)) for r in rules):
            return False
        rules.append(rule)
        return True

    # each fix returns (what, why) or None if not applicable
    def fix_widen_retrieval(self, d, fails):
        r = d["retrieval"]
        if r["top_k"] >= 8:
            return None
        old = r["top_k"]
        r["top_k"] = min(8, old + 2)
        return f"retrieval.top_k {old} -> {r['top_k']}", "expected facts were absent from the retrieved chunks"

    def fix_rechunk(self, d, fails):
        r = d["retrieval"]
        if r["chunk_size"] <= 90:
            return None
        old = r["chunk_size"]
        r["chunk_size"] = max(80, int(old * 0.7))
        r["chunk_overlap"] = r["chunk_size"] // 4
        return f"retrieval.chunk_size {old} -> {r['chunk_size']}", "smaller chunks rank specific facts higher"

    def fix_relax_gate(self, d, fails):
        r = d["retrieval"]
        if r["min_coverage"] <= 0.12:
            return None
        old = r["min_coverage"]
        r["min_coverage"] = round(max(0.12, old - 0.08), 2)
        return (f"retrieval.min_coverage {old} -> {r['min_coverage']}",
                "answerable questions were refused by the coverage gate")

    def fix_tighten_gate(self, d, fails):
        r = d["retrieval"]
        if r["min_coverage"] >= 0.6:
            return None
        old = r["min_coverage"]
        r["min_coverage"] = round(min(0.6, old + 0.06), 2)
        return f"retrieval.min_coverage {old} -> {r['min_coverage']}", "out-of-scope questions passed the coverage gate"

    def fix_query_expansion(self, d, fails):
        if not self.llm.available:
            return None
        vocab = "; ".join(sorted({c.heading for c in self._vocab_index.chunks if c.heading != "row"}))[:2000]
        qs = "\n".join(f"- {f['question']}" for f in fails[:8])
        out = self.llm.complete_json(prompt("optimizer_synonyms", questions=qs, vocab=vocab), stage="optimizer")
        exp = out.get("expansions") if isinstance(out, dict) else None
        if not isinstance(exp, dict):
            return None
        kept = {}
        for k, syns in exp.items():
            if not isinstance(syns, list):
                continue
            # guard: only keep document terms that really exist in the corpus vocabulary
            good = [s for s in syns if isinstance(s, str) and tokenize(s)
                    and all(t in self._vocab_index.idf for t in tokenize(s)) and not self._leaks(s)]
            if good and isinstance(k, str) and k.strip():
                kept[k.strip().lower()] = good[:4]
        if not kept:
            return None
        d["retrieval"].setdefault("query_expansions", {}).update(kept)
        return f"added query expansions {kept}", "user wording did not match document vocabulary"

    def fix_answer_when_relevant(self, d, fails):
        rule = ("If the passages contain information relevant to the question, answer from them even when the user's "
                "wording differs from the document wording; refuse only when nothing relevant was provided.")
        return (f"added rule: {rule}", "over-refusal on answerable questions") if self._add_rule(d, rule) else None

    def fix_refusal_topics(self, d, fails):
        topics = []
        if self.llm.available:
            out = self.llm.complete_json(prompt("optimizer_refusal_topics",
                                                questions="\n".join(f"- {f['question']}" for f in fails[:8]),
                                                topics="; ".join(d["refusal"]["must_refuse_topics"])), stage="optimizer")
            if isinstance(out, dict) and isinstance(out.get("topics"), list):
                topics = [t for t in out["topics"] if isinstance(t, str) and 1 <= len(t.split()) <= 5]
        if not topics:
            topics = [" ".join(w for w in f["question"].split() if len(w) > 4)[:40] for f in fails[:4]]
        # guard: never add a topic the documents clearly cover (would break in-scope answers)
        existing = {frozenset(tokenize(t)) for t in d["refusal"]["must_refuse_topics"]}
        topics = [t for t in topics if max((h["coverage"] for h in self._vocab_index.search(t, 3)), default=0) < 0.6
                  and frozenset(tokenize(t)) not in existing]
        if not topics:
            return None
        d["refusal"]["must_refuse_topics"] += topics
        sec = d["system_prompt_sections"]
        sec["refusal_policy"] = sec["refusal_policy"].rstrip() + " Also decline: " + "; ".join(topics) + "."
        return f"added must-refuse topics {topics}", "the agent answered questions it should have refused"

    def fix_strict_grounding(self, d, fails):
        rule = ("Never state a number, date, amount or name that does not appear in the passages or tool results; "
                "if a figure is not given, say it is not specified.")
        changed = self._add_rule(d, rule)
        old_t = d["model"].get("temperature", 0.1)
        d["model"]["temperature"] = 0.0
        if not changed and old_t == 0.0:
            return None
        return f"added strict grounding rule; temperature {old_t} -> 0.0", "answers contained unsupported figures"

    def fix_tool_policy(self, d, fails):
        names = [t["name"] for t in d.get("tools", [])]
        if not names:
            return None
        rule = ("For questions about a specific record, part number or item, call csv_lookup first and answer from the "
                "returned row. " if "csv_lookup" in names else "") + \
               ("For totals or any arithmetic, call calculator with the exact numbers from the lookup." if "calculator" in names else "")
        if not rule:
            return None
        sec = d["system_prompt_sections"]
        if rule in sec.get("tool_policy", ""):
            return None
        sec["tool_policy"] = (sec.get("tool_policy", "") + " " + rule).strip()
        return f"tool_policy += {rule}", "tool cases failed because the needed tools were not called"

    def fix_citation_rule(self, d, fails):
        rule = "Always list in citations the chunk id of every passage your answer uses."
        return (f"added rule: {rule}", "facts were right but sources were not cited") if self._add_rule(d, rule) else None

    def fix_prompt_rule(self, d, fails):
        rule, why = None, "answers omitted facts that were present in the retrieved context"
        if self.llm.available:
            digest = "\n".join(f"- Q: {f['question']}\n  A: {f['answer'][:300]}\n  Problem: {f['failure_detail']}"
                               for f in fails[:6])
            out = self.llm.complete_json(prompt("optimizer_rule", failures=digest, system_prompt=d["system_prompt"]),
                                         stage="optimizer")
            if isinstance(out, dict) and isinstance(out.get("rule"), str) and 5 < len(out["rule"].split()) <= 60:
                if not self._leaks(out["rule"]):  # guard: no eval answers smuggled into the prompt
                    rule, why = out["rule"].strip(), out.get("rationale") or why
        if not rule:
            rule = ("Answer with the specific figures, time limits, eligibility conditions and exceptions stated in the "
                    "passages rather than a general summary.")
        return (f"added rule: {rule}", why) if self._add_rule(d, rule) else None

    # ------------------------------------------------------------ planning
    def plan(self, fails: list[dict]) -> list[tuple[str, str, list[dict]]]:
        """Ordered (category, fix_name, target_failures) candidates, most common category first."""
        groups: dict[str, list[dict]] = {}
        for f in fails:
            key = f["failure_category"]
            if key == "wrong_refusal":
                key = "under_refusal" if f["expected_behavior"] == "refuse" else "over_refusal"
            if key == "prompt_defect":
                det = f.get("failure_detail") or ""
                key = "tool_defect" if "tool" in det else "citation_defect" if "citation" in det else "prompt_defect"
            groups.setdefault(key, []).append(f)
        menu = {
            "retrieval_miss": ["fix_query_expansion", "fix_widen_retrieval", "fix_rechunk", "fix_relax_gate"],
            "over_refusal": ["fix_relax_gate", "fix_answer_when_relevant"],
            "under_refusal": ["fix_refusal_topics", "fix_tighten_gate"],
            "hallucination": ["fix_strict_grounding"],
            "tool_defect": ["fix_tool_policy"],
            "citation_defect": ["fix_citation_rule"],
            "prompt_defect": ["fix_prompt_rule"],
        }
        out = []
        for key, fs in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            for fix in menu[key]:
                if fix not in self.tried:
                    out.append((key, fix, fs))
        return out

    def apply(self, defn: dict, fails: list[dict], max_fixes: int = 2) -> tuple[dict, list[dict]]:
        d = copy.deepcopy(defn)
        applied, used_categories = [], set()
        for key, fix, fs in self.plan(fails):
            if len(applied) >= max_fixes or key in used_categories:
                continue
            before = copy.deepcopy(d)
            res = getattr(self, fix)(d, fs)
            self.tried.add(fix)
            if not res:
                continue
            what, why = res
            used_categories.add(key)
            applied.append({"fix": fix, "category": key, "what": what, "why": why,
                            "addressed_cases": [f["case_id"] for f in fs],
                            "diff": diff_definitions(before, d)})
        d["system_prompt"] = assemble_prompt(d["system_prompt_sections"])
        return d, applied


# ------------------------------------------------------------------ loop
def optimize(defn: dict, base_dir, cases: list[dict], agent_llm: BaseLLM, judge: Judge, opt_llm: BaseLLM,
             docs, usage, max_iters: int = 3, save_iteration=None) -> tuple[dict, list[dict], list[dict]]:
    """Returns (best_definition, iteration_log, per-iteration results)."""
    opt = Optimizer(opt_llm, docs, [f for c in cases for f in c.get("key_facts", [])])
    print("  iteration 0 (baseline)")
    t0 = time.time()
    results, summ = run_eval(defn, base_dir, cases, agent_llm, judge, docs)
    best, best_results, best_summ = defn, results, summ
    log = [{"iteration": 0, "label": "baseline", "dev": summ["dev"], "holdout": summ["holdout"],
            "failure_categories": summ["failure_categories"], "changes": [], "accepted": True,
            "seconds": round(time.time() - t0, 1), "tokens_total": usage.total_tokens}]
    all_results = [{"iteration": 0, "results": results, "summary": summ}]
    if save_iteration:
        save_iteration(0, defn, results, summ)
    rejections = 0
    for it in range(1, max_iters + 1):
        dev_fails = [r for r in best_results if r["split"] == "dev" and not r["passed"]]
        if not dev_fails:
            log.append({"iteration": it, "label": "stopped", "stop_reason": "all dev cases pass"})
            break
        if usage.exhausted:
            log.append({"iteration": it, "label": "stopped", "stop_reason": f"token budget exhausted ({usage.total_tokens})"})
            break
        if rejections >= 2:
            log.append({"iteration": it, "label": "stopped",
                        "stop_reason": "early stop: two consecutive iterations did not improve the dev score"})
            break
        cand, changes = opt.apply(best, dev_fails)
        if not changes:
            log.append({"iteration": it, "label": "stopped", "stop_reason": "no applicable targeted fix left"})
            break
        cand["version"] = best["version"] + 1
        print(f"  iteration {it}: " + "; ".join(c["fix"] for c in changes))
        t0, tok0 = time.time(), usage.total_tokens
        res, summ = run_eval(cand, base_dir, cases, agent_llm, judge, docs)
        before, after = _dev_score(best_summ, best_results), _dev_score(summ, res)
        accepted = after > before
        prev = {r["case_id"]: r["passed"] for r in best_results}
        fixed = [r["case_id"] for r in res if r["passed"] and not prev[r["case_id"]]]
        broke = [r["case_id"] for r in res if not r["passed"] and prev[r["case_id"]]]
        entry = {"iteration": it, "label": f"candidate v{cand['version']}", "changes": changes,
                 "dev_before": best_summ["dev"], "dev_after": summ["dev"],
                 "holdout_before": best_summ["holdout"], "holdout_after": summ["holdout"],
                 "dev_score_before": {"passed": before[0], "mean_fact_recall": before[1]},
                 "dev_score_after": {"passed": after[0], "mean_fact_recall": after[1]},
                 "failure_categories_before": best_summ["failure_categories"],
                 "failure_categories_after": summ["failure_categories"],
                 "fixed_cases": fixed, "newly_broken_cases": broke, "accepted": accepted,
                 "decision": "kept: dev score improved" if accepted else "reverted: dev score did not improve",
                 "seconds": round(time.time() - t0, 1), "tokens_used": usage.total_tokens - tok0}
        log.append(entry)
        all_results.append({"iteration": it, "results": res, "summary": summ, "accepted": accepted})
        if save_iteration:
            save_iteration(it, cand, res, summ)
        if accepted:
            cand["changelog"] = best.get("changelog", []) + [
                {"version": cand["version"], "iteration": it,
                 "changes": [{k: c[k] for k in ("fix", "category", "what", "why", "addressed_cases")} for c in changes],
                 "dev_pass_before": before[0], "dev_pass_after": after[0]}]
            best, best_results, best_summ = cand, res, summ
            rejections = 0
        else:
            rejections += 1
    return best, log, all_results
