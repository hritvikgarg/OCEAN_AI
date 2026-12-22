"""Generic agent runtime: loads ANY ForgeAI agent definition and answers questions.

Pipeline per question: refusal-topic gate -> tool loop -> retrieval -> coverage gate ->
LLM answer under the output contract -> contract validation. Without an LLM it falls back
to an extractive answerer so the definition is always runnable.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .docs import chunk_documents, load_folder
from .llm import BaseLLM
from .retrieval import BM25Index
from .textutil import looks_like_refusal, prompt, split_sentences, tokenize
from .tools import run_tool, tool_specs

CONTRACT_SUFFIX = ("\n\nOUTPUT FORMAT:\nAlways reply with a single JSON object: "
                   '{"answer": str, "citations": [chunk ids], "refused": bool, "confidence": "high|medium|low"}.')

_ID_RE = re.compile(r"\b[A-Z]{2,}[A-Z0-9]*[-_/]?\d{2,}[A-Z0-9\-]*\b")
_QTY_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:x\s|units?|pcs|pieces|nos?\b|sets?|each|off\b)", re.I)
_EXPR_RE = re.compile(r"\d[\d.,]*\s*[*x/+\-]\s*\d[\d.,]*(?:\s*[*x/+\-]\s*\d[\d.,]*)*")


class Agent:
    def __init__(self, definition: dict, base_dir: str | Path, llm: BaseLLM, docs=None):
        self.defn = definition
        self.base_dir = Path(base_dir)
        self.llm = llm
        r = definition["retrieval"]
        if docs is None:
            docs = load_folder(self.base_dir / definition["knowledge"]["documents_dir"])
        self.docs = docs
        self.chunks = chunk_documents(docs, r["chunk_size"], r["chunk_overlap"])
        self.index = BM25Index(self.chunks)
        self.tool_names = [t["name"] for t in definition.get("tools", [])]
        self.tool_ctx = {"tables": {d.doc_id: d.rows for d in docs if d.kind == "csv"}}

    @classmethod
    def from_file(cls, path: str | Path, llm: BaseLLM) -> "Agent":
        path = Path(path)
        return cls(json.loads(path.read_text(encoding="utf-8")), path.parent, llm)

    # ------------------------------------------------------------ gates
    def _refuse_topic(self, question: str) -> str | None:
        q = set(tokenize(question))
        for topic in self.defn["refusal"].get("must_refuse_topics", []):
            t = set(tokenize(topic))
            if len(t) >= 1 and len(q & t) / len(t) >= (1.0 if len(t) <= 2 else 0.67):
                return topic
        return None

    # ------------------------------------------------------------ tools
    def _heuristic_tool_calls(self, question: str) -> list[dict]:
        calls = []
        if "csv_lookup" in self.tool_names:
            ids = _ID_RE.findall(question)
            for i in ids[:2]:
                calls.append({"tool": "csv_lookup", "args": {"query": i}})
        if "current_date" in self.tool_names and re.search(r"\b(today|days until|how long until|current date|this week)\b",
                                                             question, re.I):
            calls.append({"tool": "current_date", "args": {}})
        if "weather" in self.tool_names and re.search(r"\b(weather|forecast|wind|temperature)\b", question, re.I):
            m = re.search(r"\b(?:in|at|for|near)\s+([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)?)", question)
            if m:
                calls.append({"tool": "weather", "args": {"location": m.group(1)}})
        if "calculator" in self.tool_names:
            m = _EXPR_RE.search(question)
            if m:
                calls.append({"tool": "calculator", "args": {"expression": m.group(0)}})
        return calls

    def _derived_calc(self, question: str, results: list[dict]) -> dict | None:
        """quantity x unit price when a lookup returned a single priced record."""
        if "calculator" not in self.tool_names:
            return None
        q = _QTY_RE.search(question)
        if not q:
            return None
        for r in results:
            matches = r["result"].get("matches") if isinstance(r.get("result"), dict) else None
            if r["tool"] == "csv_lookup" and matches:
                row = matches[0]["row"]
                for k, v in row.items():
                    if re.search(r"price|cost|rate", k, re.I):
                        try:
                            price = float(str(v).replace(",", "").strip("$ "))
                        except ValueError:
                            continue
                        return {"tool": "calculator", "args": {"expression": f"{q.group(1)} * {price}"}}
        return None

    def _tool_loop(self, question: str) -> list[dict]:
        if not self.tool_names:
            return []
        results: list[dict] = []
        if self.llm.available:
            for _ in range(3):
                shown = json.dumps([{k: r[k] for k in ("tool", "args", "result")} for r in results])[:3000] or "none"
                d = self.llm.complete_json(prompt("tool_router", tools=tool_specs(self.tool_names), question=question,
                                                  results=shown), temperature=0.0, max_tokens=200, stage="agent_tools")
                if not isinstance(d, dict) or d.get("action") != "call":
                    break
                name = d.get("tool")
                if name not in self.tool_names:
                    results.append({"tool": str(name), "args": d.get("args", {}), "result": {"error": "tool not attached"},
                                    "router": "llm"})
                    break
                args = d.get("args") if isinstance(d.get("args"), dict) else {}
                if any(r["tool"] == name and r["args"] == args for r in results):
                    break  # repeated call: stop looping
                results.append({"tool": name, "args": args, "result": run_tool(name, args, self.tool_ctx), "router": "llm"})
            if results:
                return results
        for c in self._heuristic_tool_calls(question):
            results.append({**c, "result": run_tool(c["tool"], c["args"], self.tool_ctx), "router": "heuristic"})
        extra = self._derived_calc(question, results)
        if extra:
            results.append({**extra, "result": run_tool(extra["tool"], extra["args"], self.tool_ctx), "router": "heuristic"})
        return results

    # ------------------------------------------------------------ answering
    def _refusal(self, reason: str, trace: dict) -> dict:
        trace["gate"] = reason
        return {"answer": self.defn["refusal"]["message"], "citations": [], "refused": True,
                "confidence": "high", "tool_calls": trace.pop("_tools", []), "trace": trace}

    def _extractive(self, question: str, hits: list[dict], tools: list[dict]) -> dict:
        q = set(tokenize(question))
        scored = []
        for rank, h in enumerate(hits[:3]):
            for s in split_sentences(h["text"]):
                overlap = len(q & set(tokenize(s)))
                if overlap:
                    scored.append((overlap - rank * 0.25, s, h["chunk_id"]))
        scored.sort(key=lambda x: -x[0])
        parts, cites = [], []
        for t in tools:
            res = t["result"]
            if isinstance(res, dict) and res.get("matches"):
                parts.append("Record: " + "; ".join(f"{k}: {v}" for k, v in res["matches"][0]["row"].items()) + ".")
            elif isinstance(res, dict) and "result" in res:
                parts.append(f"Calculation: {res['expression']} = {res['result']}.")
            elif isinstance(res, dict) and "date" in res:
                parts.append(f"Today is {res['weekday']}, {res['date']}.")
        for _, s, cid in scored[:2]:
            parts.append(s if s.endswith((".", "!", "?")) else s + ".")
            if cid not in cites:
                cites.append(cid)
        return {"answer": " ".join(parts) or self.defn["refusal"]["message"], "citations": cites,
                "refused": not parts, "confidence": "medium"}

    def _validate(self, out, provided: set[str], has_tools: bool, violations: list[str]) -> dict:
        if not isinstance(out, dict) or not isinstance(out.get("answer"), str):
            violations.append("non_json_or_missing_answer")
            return None
        refused = out.get("refused")
        refused = refused if isinstance(refused, bool) else str(refused).lower() == "true"
        cites_in = out.get("citations") or []
        if isinstance(cites_in, str):
            cites_in = [cites_in]
        if not refused and not cites_in and looks_like_refusal(out["answer"]) and len(out["answer"]) < 260:
            refused = True
            violations.append("refusal_not_flagged")
        cites = []
        for c in cites_in:
            cid = c.get("chunk_id") or c.get("id") or c.get("source") if isinstance(c, dict) else str(c)
            cid = str(cid).strip("[] ")
            if cid in provided:
                cites.append(cid)
            else:
                violations.append(f"invalid_citation:{cid}")
        if not refused and not cites and not has_tools:
            violations.append("uncited_answer")
        conf = out.get("confidence") if out.get("confidence") in ("high", "medium", "low") else "medium"
        return {"answer": out["answer"].strip(), "citations": cites if not refused else [],
                "refused": refused, "confidence": conf}

    def ask(self, question: str, history: list[dict] | None = None) -> dict:
        t0 = time.time()
        r = self.defn["retrieval"]
        trace = {"retrieved": [], "max_coverage": 0.0, "gate": "passed", "contract_violations": [], "mode": None}
        topic = self._refuse_topic(question)
        if topic:
            trace["latency_s"] = round(time.time() - t0, 2)
            return self._refusal(f"refused_topic:{topic}", trace)

        tools = self._tool_loop(question)
        good_tools = [t for t in tools if isinstance(t["result"], dict) and not t["result"].get("error")
                      and t["result"].get("match_count", 1) != 0]
        query = question
        if history and len(question.split()) < 7:
            query = history[-1]["question"] + " " + question
        hits = self.index.search(query, top_k=r["top_k"], expansions=r.get("query_expansions"))
        trace["retrieved"] = [{k: h[k] for k in ("chunk_id", "doc_id", "coverage", "score", "text")} for h in hits]
        trace["max_coverage"] = max((h["coverage"] for h in hits), default=0.0)
        trace["_tools"] = tools
        if trace["max_coverage"] < r["min_coverage"] and not good_tools:
            trace["latency_s"] = round(time.time() - t0, 2)
            return self._refusal("refused_low_coverage", trace)

        provided = {h["chunk_id"] for h in hits}
        result = None
        if self.llm.available:
            context = "\n\n".join(f"[{h['chunk_id']}] {h['text']}" for h in hits) or "(none)"
            tool_txt = json.dumps([{k: t[k] for k in ("tool", "args", "result")} for t in tools], indent=1)[:4000] \
                if tools else "(none)"
            hist = ""
            if history:
                hist = "RECENT CONVERSATION:\n" + "\n".join(
                    f"User: {h['question']}\nAssistant: {h['answer']}" for h in history[-2:]) + "\n\n"
            user = prompt("agent_answer", context=context, tools=tool_txt, question=question, history=hist)
            out = self.llm.complete_json(user, system=self.defn["system_prompt"] + CONTRACT_SUFFIX,
                                         temperature=self.defn["model"].get("temperature", 0.1),
                                         max_tokens=700, stage="agent_answer")
            result = self._validate(out, provided, bool(good_tools), trace["contract_violations"])
            trace["mode"] = "llm"
        if result is None:
            result = self._extractive(question, hits, good_tools)
            trace["mode"] = "extractive"
        trace["latency_s"] = round(time.time() - t0, 2)
        trace.pop("_tools", None)
        return {**result, "tool_calls": tools, "trace": trace}
