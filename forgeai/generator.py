"""Stage 3: agent generator. Produces a declarative, self-contained agent definition."""
from __future__ import annotations

import copy
import json

from .docs import Document, summary_text
from .llm import BaseLLM
from .textutil import prompt
from .tools import REGISTRY, tool_evidence, tool_specs

SCHEMA_VERSION = "1.0"

OUTPUT_CONTRACT = {
    "format": "json",
    "schema": {
        "answer": "string: the reply shown to the user",
        "citations": "list of chunk ids (e.g. 'leave_policy.pdf#c3') that support the answer",
        "refused": "boolean: true if the agent declined",
        "confidence": "one of high | medium | low",
    },
    "rules": [
        "Every non-refused answer cites at least one provided chunk id or uses a tool result.",
        "Citations must be chunk ids that were actually provided in the context.",
        "Refusals set refused=true, cite nothing, and redirect the user.",
    ],
}

PROMPT_VARIANTS = {
    "template": "deterministic template (baseline)",
    "concise": "concise and friendly; short direct answers",
    "strict": "strict and cautious; emphasise exact figures, conditions and exceptions, refuse whenever unsure",
}

SECTION_ORDER = ("role", "grounding_rules", "refusal_policy", "tool_policy", "style", "extra_rules")


# ------------------------------------------------------------------ system prompt
def template_sections(req: dict, tools: list[str]) -> dict:
    refuse = "; ".join(req.get("must_refuse_topics", [])) or "anything outside the documents"
    return {
        "role": f"You are {req['agent_name']}, an assistant for {req['audience']}. {req.get('purpose', '')} "
                f"You cover: {'; '.join(req.get('must_answer_topics', []))}.",
        "grounding_rules": "Answer only from the context passages and tool results you are given. "
                           "Copy numbers, durations, amounts and conditions exactly as written. "
                           "If the passages only partly answer the question, say what they cover and what they do not. "
                           "Cite the chunk id of every passage you used.",
        "refusal_policy": f"Politely decline questions about: {refuse}. Also decline anything the context does not "
                          "cover instead of guessing, and point the user to the responsible team.",
        "tool_policy": ("Use tools only when needed: " + ", ".join(tools) + ". Never invent tool results.") if tools else "",
        "style": f"Tone: {req.get('tone', 'professional')}. Keep answers short: one to four sentences or a short list.",
        "extra_rules": [],
    }


def assemble_prompt(sections: dict) -> str:
    parts = []
    titles = {"role": "ROLE", "grounding_rules": "GROUNDING RULES", "refusal_policy": "REFUSAL POLICY",
              "tool_policy": "TOOL POLICY", "style": "STYLE", "extra_rules": "ADDITIONAL RULES"}
    for key in SECTION_ORDER:
        val = sections.get(key)
        if not val:
            continue
        if isinstance(val, list):
            val = "\n".join(f"- {v}" for v in val)
        parts.append(f"{titles[key]}:\n{val.strip()}")
    return "\n\n".join(parts)


def _valid_sections(s) -> bool:
    if not isinstance(s, dict):
        return False
    for k in ("role", "grounding_rules", "refusal_policy", "style"):
        v = s.get(k)
        if isinstance(v, list):
            v = " ".join(map(str, v))
        if not isinstance(v, str) or not (10 < len(v) < 2000):
            return False
    return "declin" in str(s["refusal_policy"]).lower() or "refus" in str(s["refusal_policy"]).lower() \
        or "not able" in str(s["refusal_policy"]).lower()


def prompt_candidates(llm: BaseLLM, req: dict, tools: list[str], n: int = 3) -> list[dict]:
    """Template baseline plus up to n-1 LLM-written variants (prompt tournament entrants)."""
    base = template_sections(req, tools)
    cands = [{"variant": "template", "sections": base, "source": "template"}]
    req_text = json.dumps(_public_req(req), indent=1)
    for variant in list(PROMPT_VARIANTS)[1:n]:
        out = llm.complete_json(prompt("system_prompt_writer", requirements=req_text, variant=PROMPT_VARIANTS[variant]),
                                temperature=0.5, max_tokens=900, stage="generator")
        if _valid_sections(out):
            sec = {k: (" ".join(map(str, out[k])) if isinstance(out[k], list) else str(out[k])).strip()
                   for k in ("role", "grounding_rules", "refusal_policy", "style")}
            sec["tool_policy"] = base["tool_policy"]  # tool usage policy stays deterministic
            sec["extra_rules"] = []
            cands.append({"variant": variant, "sections": sec, "source": "llm"})
    return cands


def _public_req(req: dict) -> dict:
    keys = ("agent_name", "purpose", "scope", "audience", "tone", "must_answer_topics", "must_refuse_topics",
            "capabilities_needed", "ungroundable_topics")
    return {k: req.get(k) for k in keys}


# ------------------------------------------------------------------ tools
def select_tools(llm: BaseLLM, req: dict, brief: str, docs: list[Document], folder_summary: dict) -> list[dict]:
    """Attach a tool iff the requirements give keyword evidence for it, csv tools only when a
    CSV exists, and the LLM (when available) agrees unless evidence is strong (>=2 hits)."""
    has_csv = any(d.kind == "csv" for d in docs)
    evidence_text = " ".join([brief, req.get("purpose", ""), req.get("scope", ""),
                              " ".join(req.get("capabilities_needed", [])),
                              " ".join(req.get("must_answer_topics", []))])
    out = llm.complete_json(prompt("tool_selection", requirements=json.dumps(_public_req(req), indent=1),
                                   folder=summary_text(folder_summary), tools=tool_specs(list(REGISTRY))),
                            stage="generator")
    llm_votes = {}
    if isinstance(out, dict) and isinstance(out.get("tools"), list):
        for t in out["tools"]:
            if isinstance(t, dict) and t.get("name") in REGISTRY:
                llm_votes[t["name"]] = t.get("reason", "")
    decisions = []
    for name, spec in REGISTRY.items():
        hits = tool_evidence(name, evidence_text)
        llm_yes = name in llm_votes
        if spec["requires_csv"] and not has_csv:
            attach, why = False, "no CSV table in the document folder"
        elif not hits:
            attach = False
            why = "no evidence in requirements" + (" (LLM proposed it; rejected as unjustified)" if llm_yes else "")
        elif llm.available and not llm_yes and len(hits) < 2:
            attach, why = False, f"weak evidence ({', '.join(hits)}) and LLM did not select it"
        else:
            attach = True
            why = f"evidence: {', '.join(hits[:4])}" + (f"; LLM: {llm_votes[name]}" if llm_yes else "")
        decisions.append({"name": name, "attached": attach, "reason": why})
    return decisions


# ------------------------------------------------------------------ retrieval params
def retrieval_params(docs: list[Document]) -> dict:
    text_docs = [d for d in docs if d.kind != "csv"]
    sec_lens = [len(b.split()) for d in text_docs for _, b in d.sections] or [150]
    median = sorted(sec_lens)[len(sec_lens) // 2]
    chunk = 120 if median < 120 else 180 if median < 400 else 240
    top_k = 4 + (1 if len(docs) > 3 else 0) + (1 if any(d.kind == "csv" for d in docs) else 0)
    return {"method": "bm25", "chunk_size": chunk, "chunk_overlap": chunk // 4, "top_k": min(top_k, 6),
            "min_coverage": 0.3, "query_expansions": {},
            "rationale": f"median section length {median} words; {len(docs)} documents"}


# ------------------------------------------------------------------ definition
def build_definition(req: dict, sections: dict, tool_decisions: list[dict], retrieval: dict,
                     knowledge_files: list[str], model: dict) -> dict:
    tools = [{"name": d["name"], "reason": d["reason"]} for d in tool_decisions if d["attached"]]
    return {
        "schema_version": SCHEMA_VERSION,
        "name": req["agent_name"],
        "description": req.get("purpose", ""),
        "generated_by": "ForgeAI",
        "version": 1,
        "model": model,
        "system_prompt_sections": sections,
        "system_prompt": assemble_prompt(sections),
        "knowledge": {"documents_dir": "knowledge", "files": knowledge_files},
        "retrieval": retrieval,
        "tools": tools,
        "tool_decisions": tool_decisions,
        "refusal": {
            "message": "I'm sorry, that is outside what I can answer from the documents I have. "
                       "Please contact the responsible team for help with this.",
            "must_refuse_topics": req.get("must_refuse_topics", []),
        },
        "output_contract": OUTPUT_CONTRACT,
        "changelog": [],
    }


def with_sections(defn: dict, sections: dict) -> dict:
    d = copy.deepcopy(defn)
    d["system_prompt_sections"] = sections
    d["system_prompt"] = assemble_prompt(sections)
    return d
