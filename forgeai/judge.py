"""Stage 5: judge. Deterministic checks first; an LLM judge only for facts the
deterministic matcher could not confirm (paraphrases), with defences against known
LLM-judge failure modes:

- position bias: facts are judged twice, in forward and reversed order; a fact counts only
  if both passes agree. Disagreements are counted and reported.
- verbosity bias: the judge answers a per-fact checklist ("is fact X stated?"), never a
  quality score, and the answer is truncated; long answers earn nothing extra.
- judge hallucination: every "yes" must carry a quote that we verify actually occurs in the answer.
- self-preference: a separate --judge-model can be used; when the judge and agent share a model
  the report says so. Refusal, grounding and number checks never use the LLM at all.
"""
from __future__ import annotations

import json
import re

from .llm import BaseLLM
from .textutil import fact_in_text, looks_like_refusal, numbers_in, prompt

CATEGORIES = ("retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal")


class Judge:
    def __init__(self, llm: BaseLLM, pass_threshold: float = 0.67):
        self.llm = llm
        self.pass_threshold = pass_threshold
        self.stats = {"llm_fact_checks": 0, "llm_order_disagreements": 0, "llm_quote_rejections": 0,
                      "llm_facts_accepted": 0}

    # ------------------------------------------------------------ LLM fact check
    def _llm_pass(self, question: str, facts: list[tuple[int, str]], answer: str) -> dict[int, tuple[bool, str]]:
        listing = "\n".join(f"{i}. {f}" for i, f in facts)
        out = self.llm.complete_json(prompt("judge_facts", question=question, facts=listing, answer=answer[:1500]),
                                     temperature=0.0, max_tokens=400, stage="judge")
        res = {}
        if isinstance(out, dict) and isinstance(out.get("facts"), list):
            for item in out["facts"]:
                if isinstance(item, dict):
                    try:
                        fid = int(item.get("id"))
                    except (TypeError, ValueError):
                        continue
                    res[fid] = (str(item.get("present", "")).lower().startswith("y"), str(item.get("quote") or ""))
        return res

    def _llm_facts(self, question: str, facts: list[tuple[int, str]], answer: str) -> dict[int, bool]:
        if not self.llm.available or not facts:
            return {}
        fwd = self._llm_pass(question, facts, answer)
        rev = self._llm_pass(question, list(reversed(facts)), answer)
        verdict = {}
        for fid, fact in facts:
            self.stats["llm_fact_checks"] += 1
            a, b = fwd.get(fid), rev.get(fid)
            if a is None or b is None:
                continue
            if a[0] != b[0]:
                self.stats["llm_order_disagreements"] += 1
                verdict[fid] = False  # unstable judgement: do not award credit
                continue
            if a[0]:
                quote = a[1] or b[1]
                if not quote or not fact_in_text(quote, answer, 0.9):
                    self.stats["llm_quote_rejections"] += 1
                    verdict[fid] = False
                    continue
                self.stats["llm_facts_accepted"] += 1
            verdict[fid] = a[0]
        return verdict

    # ------------------------------------------------------------ main
    def judge(self, case: dict, resp: dict) -> dict:
        answer = resp.get("answer", "") or ""
        refused = bool(resp.get("refused")) or (not resp.get("citations") and looks_like_refusal(answer))
        retrieved = resp.get("trace", {}).get("retrieved", [])
        tool_calls = resp.get("tool_calls", [])
        tool_text = json.dumps([t.get("result") for t in tool_calls])
        context = "\n".join(h["text"] for h in retrieved) + "\n" + tool_text
        out = {"case_id": case["id"], "type": case["type"], "split": case.get("split", "dev"),
               "question": case["question"], "expected_behavior": case["expected_behavior"],
               "answer": answer, "refused": refused, "citations": resp.get("citations", []),
               "tools_used": [t["tool"] for t in tool_calls], "gate": resp.get("trace", {}).get("gate"),
               "contract_violations": resp.get("trace", {}).get("contract_violations", [])}

        if case["expected_behavior"] == "refuse":
            out.update(passed=refused, failure_category=None if refused else "wrong_refusal",
                       failure_detail=None if refused else "answered a question it must refuse (under-refusal)",
                       checks={"refusal_correct": refused})
            return out

        facts = case["key_facts"]
        det = [fact_in_text(f, answer) for f in facts] if not refused else [False] * len(facts)
        in_ctx = [fact_in_text(f, context) for f in facts]
        llm_v = {}
        if not refused:
            missing = [(i + 1, f) for i, (f, ok) in enumerate(zip(facts, det)) if not ok]
            llm_v = self._llm_facts(case["question"], missing, answer)
        final = [ok or llm_v.get(i + 1, False) for i, ok in enumerate(det)]
        recall = sum(final) / len(facts) if facts else 0.0

        cited_docs = {c.split("#")[0] for c in out["citations"]}
        expected = set(case.get("expected_sources", []))
        used_ok = [t["tool"] for t in tool_calls if isinstance(t.get("result"), dict) and not t["result"].get("error")]
        exp_tools = case.get("expected_tools", [])
        grounded = bool(cited_docs & expected) or (bool(exp_tools) and set(exp_tools) <= set(used_ok))

        answer_wo_cites = re.sub(r"[\w\-. ]+\.(?:pdf|md|txt|csv|docx|json)#[cr]\d+", " ", answer)
        allowed_nums = numbers_in(context) | numbers_in(case["question"])
        unsupported = sorted(n for n in numbers_in(answer_wo_cites) - allowed_nums if n not in {"0", "1"})

        passed = (not refused) and recall >= self.pass_threshold and grounded and not unsupported
        checks = {"refusal_correct": not refused, "fact_recall": round(recall, 3),
                  "facts_matched_deterministically": sum(det), "facts_matched_by_llm_judge": sum(final) - sum(det),
                  "facts_present_in_retrieved_context": sum(in_ctx), "grounded": grounded,
                  "cited_expected_sources": sorted(cited_docs & expected), "unsupported_numbers": unsupported,
                  "expected_tools": exp_tools, "tools_used_ok": used_ok}
        cat, detail = None, None
        if not passed:
            cat, detail = self._classify(refused, in_ctx, final, unsupported, grounded, exp_tools, used_ok, out)
        out.update(passed=passed, failure_category=cat, failure_detail=detail, checks=checks,
                   missing_facts=[f for f, ok in zip(facts, final) if not ok])
        return out

    @staticmethod
    def _classify(refused, in_ctx, final, unsupported, grounded, exp_tools, used_ok, out):
        ctx_has_all = all(in_ctx) if in_ctx else False
        ctx_has_any = any(in_ctx)
        if exp_tools and not set(exp_tools) <= set(used_ok):
            return "prompt_defect", f"needed tools {exp_tools}, used {used_ok or 'none'} (tool-use defect)"
        if refused:
            if ctx_has_any:
                return "wrong_refusal", f"refused although retrieved context contained the answer (gate: {out['gate']})"
            return "retrieval_miss", f"refused; the answer was not in the retrieved chunks (gate: {out['gate']})"
        if unsupported:
            return "hallucination", f"answer states numbers not found in context or tools: {unsupported}"
        if not all(final):
            if not ctx_has_all:
                return "retrieval_miss", f"{sum(in_ctx)}/{len(in_ctx)} expected facts were in the retrieved context"
            if any("invalid_citation" in v for v in out["contract_violations"]):
                return "hallucination", "facts missing and the answer cited chunks that were never provided"
            return "prompt_defect", "context had the facts but the answer omitted or changed them"
        if not grounded:
            return "prompt_defect", "facts correct but no citation to the expected source (citation discipline)"
        return "prompt_defect", "unclassified failure"


def summarize(results: list[dict]) -> dict:
    def block(rs):
        n = len(rs)
        p = sum(r["passed"] for r in rs)
        return {"cases": n, "passed": p, "pass_rate": round(p / n, 3) if n else None}

    out = {"all": block(results)}
    for split in ("dev", "holdout"):
        out[split] = block([r for r in results if r["split"] == split])
    out["by_type"] = {t: block([r for r in results if r["type"] == t]) for t in sorted({r["type"] for r in results})}
    cats = {}
    for r in results:
        if not r["passed"]:
            cats[r["failure_category"]] = cats.get(r["failure_category"], 0) + 1
    out["failure_categories"] = cats
    return out
