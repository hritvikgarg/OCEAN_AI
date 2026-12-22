"""Stage 1 and 2: intake interview, requirements document and groundability guard."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .docs import Document, summary_text
from .llm import BaseLLM
from .retrieval import BM25Index
from .textutil import prompt, tokenize
from .tools import REGISTRY, tool_evidence

MAX_QUESTIONS = 5
NO_PREFERENCE = "No preference stated; use best judgement."

FALLBACK_QUESTIONS = [
    "Who exactly will use this assistant, and what do they usually need from it?",
    "Which topics must the assistant always be able to answer?",
    "Which topics or requests must it refuse or redirect elsewhere?",
    "What tone should it use?",
    "Does it need to do anything beyond answering from the documents, such as look up records, calculate totals, or check today's date?",
]


# ------------------------------------------------------------------ interview
def generate_questions(llm: BaseLLM, brief: str, folder_summary: dict) -> tuple[list[str], str]:
    out = llm.complete_json(prompt("intake_questions", brief=brief, folder=summary_text(folder_summary),
                                   max_q=MAX_QUESTIONS), stage="intake")
    qs = out.get("questions") if isinstance(out, dict) else None
    qs = [q.strip() for q in (qs or []) if isinstance(q, str) and len(q.strip()) > 8]
    if len(qs) >= 2:
        return qs[:MAX_QUESTIONS], "llm"
    return FALLBACK_QUESTIONS[:MAX_QUESTIONS], "template"


# question intent -> words that typically label the matching line in requester notes
_INTENTS = [
    (r"\bwho\b|\busers?\b|audience", r"users?|audience|who"),
    (r"refuse|redirect|decline|must not|avoid", r"refuse|decline|avoid|not answer"),
    (r"topics|always be able|must answer|cover", r"must cover|must answer|topics|cover"),
    (r"\btone\b|sound|style", r"tone|style"),
    (r"beyond|calculat|look ?up|tools?|date|live data", r"calculat|look ?up|live data|tools?|dates?"),
]


def _notes_answer_heuristic(notes: str, question: str) -> str:
    q = set(tokenize(question))
    lines = [ln.strip(" -*") for ln in notes.splitlines() if ln.strip()]
    best, best_score = None, 0.0
    for line in lines:
        label = line.split(":", 1)[0].lower() if ":" in line[:40] else line[:40].lower()
        score = len(q & set(tokenize(line))) * 0.5
        for q_pat, l_pat in _INTENTS:
            if re.search(q_pat, question, re.I) and re.search(l_pat, label, re.I):
                score += 3
                break
        if score > best_score:
            best, best_score = line, score
    return best if best and best_score >= 1 else NO_PREFERENCE


def answer_questions(llm: BaseLLM, questions: list[str], mode: str, notes: str = "") -> list[dict]:
    """mode: 'interactive' (real requester on the CLI), 'notes' (requester absent, answers
    drawn only from their notes file), or 'none' (fully unattended, no notes)."""
    qa = []
    for i, q in enumerate(questions, 1):
        if mode == "interactive":
            print(f"\n[ForgeAI intake {i}/{len(questions)}] {q}")
            ans = input("> ").strip() or NO_PREFERENCE
            src = "requester"
        elif mode == "notes" and notes:
            out = llm.complete_json(prompt("simulated_requester", notes=notes, question=q), stage="intake")
            ans = out.get("answer", "").strip() if isinstance(out, dict) else ""
            src = "requester_notes (llm)"
            if not ans:
                ans, src = _notes_answer_heuristic(notes, q), "requester_notes (heuristic)"
        else:
            ans, src = NO_PREFERENCE, "unanswered"
        qa.append({"question": q, "answer": ans, "answer_source": src})
    return qa


def load_interview(path) -> list[dict]:
    """Questions the requester already answered: [{"question": ..., "answer": ...}]."""
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    return [{"question": str(x["question"]), "answer": str(x.get("answer") or "").strip() or NO_PREFERENCE,
             "answer_source": "requester" if str(x.get("answer") or "").strip() else "unanswered"}
            for x in items[:MAX_QUESTIONS]]


# ------------------------------------------------------------------ requirements
_LIST_KEYS = ("must_answer_topics", "must_refuse_topics", "capabilities_needed", "assumptions")


def _split_list(text: str) -> list[str]:
    parts = re.split(r";|,|\band\b|\n|\u2022", text)
    return [p.strip(" .:-*") for p in parts if 2 < len(p.strip(" .:-*")) < 80]


def _heuristic_requirements(brief: str, qa: list[dict], docs: list[Document]) -> dict:
    answers = "\n".join(x["answer"] for x in qa)
    both = brief + "\n" + answers

    def labelled(labels):
        found = []
        for line in both.splitlines():
            m = re.match(r"\s*(?:[-*]\s*)?(" + labels + r")\s*[:\-]\s*(.+)", line, re.I)
            if m:
                found += _split_list(m.group(2))
        return found

    m = re.search(r"(?:assistant|agent|bot|chatbot)\s+(?:that|which|to)\s+(.+?)(?:\.|$)", brief, re.I)
    purpose = (m.group(0) if m else brief.split(".")[0]).strip()
    aud = re.search(r"\bfor\s+([a-z][a-z \-]{3,60}?)(?:[.,;]|\s+(?:who|that|with|so)\b|$)", brief, re.I)
    tone = labelled("tone")
    must = labelled("must answer|must cover|topics|cover")
    m2 = re.search(r"(?:about|covering|including|such as|on)\s+([^.]+)", brief, re.I)
    if m2:
        must += _split_list(m2.group(1))
    if len(must) < 4:
        heads = [h for d in docs if d.kind != "csv" for h, _ in d.sections]
        must += [re.sub(r"^\d+(\.\d+)*\.?\s*", "", h) for h in heads][: 8 - len(must)]
    refuse = labelled("must refuse|refuse|do not answer|should not answer|avoid") or [
        "topics unrelated to the documents", "personal opinions or speculation"]
    caps = []  # the requester's own sentences that ask for a tool-like capability
    for sent in re.split(r"(?<=[.;])\s+", answers):
        label = sent.split(":", 1)[0].lower() if ":" in sent[:30] else ""
        if re.search(r"tone|users?|audience|refuse|cover|answer", label):
            continue
        if any(tool_evidence(t, sent) for t in REGISTRY):
            caps.append(sent.strip(" .;"))
    subject = re.search(r"answers?\s+([A-Za-z][\w\- ]{1,30}?)\s+questions", brief, re.I) or \
        re.search(r"questions\s+(?:about|on|regarding)\s+([^.,;(]{3,40})", brief, re.I)
    name = (subject.group(1).strip() if subject else "Document")
    name = " ".join(w if w.isupper() else w.capitalize() for w in name.split()) + " Assistant"
    return {
        "agent_name": name,
        "purpose": purpose,
        "scope": f"Answers questions grounded in the provided documents for {aud.group(1) if aud else 'its users'}. "
                 "Anything not covered by the documents is declined.",
        "audience": aud.group(1).strip() if aud else "general staff",
        "tone": tone[0] if tone else "professional, clear and concise",
        "must_answer_topics": _dedupe(must)[:20],
        "must_refuse_topics": _dedupe(refuse)[:8],
        "capabilities_needed": caps,
        "assumptions": ["Requirements extracted heuristically (no LLM available or LLM output invalid)."],
    }


def _dedupe(items: list[str]) -> list[str]:
    seen, out = set(), []
    for it in items:
        k = " ".join(tokenize(it))
        if k and k not in seen:
            seen.add(k)
            out.append(it.strip())
    return out


def _valid_requirements(r) -> bool:
    if not isinstance(r, dict):
        return False
    for k in ("agent_name", "scope", "audience", "tone"):
        if not isinstance(r.get(k), str) or not r[k].strip():
            return False
    return isinstance(r.get("must_answer_topics"), list) and len(r["must_answer_topics"]) >= 2


def build_requirements(llm: BaseLLM, brief: str, qa: list[dict], folder_summary: dict,
                       docs: list[Document]) -> tuple[dict, str]:
    transcript = "\n".join(f"Q: {x['question']}\nA: {x['answer']}" for x in qa)
    r = llm.complete_json(prompt("requirements", brief=brief, transcript=transcript,
                                 folder=summary_text(folder_summary)), max_tokens=1200, stage="requirements")
    source = "llm"
    if not _valid_requirements(r):
        r, source = _heuristic_requirements(brief, qa, docs), "heuristic"
    for k in _LIST_KEYS:
        v = r.get(k) or []
        r[k] = _dedupe([str(x) for x in v if str(x).strip()]) if isinstance(v, list) else _split_list(str(v))
    r.setdefault("purpose", r["scope"].split(".")[0])
    return r, source


# ------------------------------------------------------------------ groundability guard
SUPPORT_HI, SUPPORT_LO = 0.6, 0.34
_RANK = {"unsupported": 0, "partial": 1, "supported": 2}


_LOOKUP_WORDS = {"catalogu", "catalog", "lookup", "look", "search", "find", "table", "record", "list", "detail",
                 "information", "info", "query", "check", "data"}


def _tool_backing(item: str, docs: list[Document]) -> tuple[list[str], str]:
    """Which registry tools can genuinely serve this item? A data lookup counts only if the
    item's subject matter exists in the CSV tables (columns or values), so 'compare with
    market prices' is NOT backed by a catalogue that has no market data."""
    tables = [d for d in docs if d.kind == "csv"]
    backed, why = [], []
    for name, spec in REGISTRY.items():
        hits = tool_evidence(name, item)
        if not hits:
            continue
        if spec["requires_csv"]:
            if not tables:
                continue
            vocab = set(tokenize(" ".join(c for t in tables for c in t.columns) + " " + " ".join(t.text for t in tables)))
            terms = set(tokenize(item)) - _LOOKUP_WORDS
            share = len(terms & vocab) / len(terms) if terms else 0.0
            if share < 0.5:
                why.append(f"{name}: only {share:.0%} of the item's terms exist in the CSV data")
                continue
        backed.append(name)
    return backed, "; ".join(why)


def groundability_guard(llm: BaseLLM, req: dict, index: BM25Index, docs: list[Document]) -> dict:
    """Check every must-answer topic and capability against the documents and the tool registry.
    Unsupported items are removed from scope and turned into explicit refusals, so the
    generated agent cannot 'hallucinate the gap away'."""
    report, warnings, items, seen = [], [], [], set()
    for kind, values in (("topic", req["must_answer_topics"]), ("capability", req.get("capabilities_needed", []))):
        for item in values:
            key = " ".join(tokenize(item))
            if key in seen:
                continue
            seen.add(key)
            tools, note = _tool_backing(item, docs)
            if tools:
                report.append({"item": item, "kind": kind, "status": "tool-backed", "tools": tools, "coverage": None,
                               "evidence": [], "llm_verdict": None, "reason": f"served by tool(s): {', '.join(tools)}"})
            else:
                items.append((kind, item, note))

    bigrams = set()
    for c in index.chunks:
        t = tokenize(c.text)
        bigrams.update(zip(t, t[1:]))
    for kind, item, note in items:
        hits = index.search(item, top_k=3)
        cov = max((h["coverage"] for h in hits), default=0.0)
        terms = set(tokenize(item))
        oov = [t for t in terms if t not in index.idf]  # words that never occur in the documents
        det = "supported" if cov >= SUPPORT_HI else "partial" if cov >= SUPPORT_LO else "unsupported"
        toks = tokenize(item)
        item_bigrams = set(zip(toks, toks[1:]))
        if terms and len(oov) / len(terms) >= 0.5:
            det = "unsupported"  # generic words matched, but the subject itself is absent
        elif oov and det != "supported" and item_bigrams and not (item_bigrams & bigrams):
            det = "unsupported"  # e.g. 'medical insurance claim limits': words occur, the subject never does
        if oov:
            note = "; ".join(x for x in (note, f"terms absent from documents: {', '.join(sorted(oov))}") if x)
        passages = "\n\n".join(f"[{h['chunk_id']}] {h['text'][:700]}" for h in hits) or "(no passages found)"
        out = llm.complete_json(prompt("groundability_check", topic=item, passages=passages), stage="groundability")
        verdict = out.get("verdict") if isinstance(out, dict) and out.get("verdict") in _RANK else None
        if verdict is None:
            final = det
        elif det == "unsupported" and verdict == "supported":
            final = "partial"  # model claims support with no lexical evidence: do not trust fully
        else:
            final = min(det, verdict, key=_RANK.get)  # otherwise take the more conservative reading
        reason = out.get("reason") if isinstance(out, dict) else None
        report.append({"item": item, "kind": kind, "status": final, "coverage": round(cov, 3),
                       "deterministic": det, "llm_verdict": verdict,
                       "reason": "; ".join(x for x in (reason, note) if x) or None,
                       "evidence": [h["chunk_id"] for h in hits]})

    ungroundable = [r["item"] for r in report if r["status"] == "unsupported"]
    partial = [r["item"] for r in report if r["status"] == "partial"]
    if ungroundable:
        warnings.append("NOT SUPPORTED BY DOCUMENTS (moved to refusals; the agent will decline these): "
                        + "; ".join(ungroundable))
    if partial:
        warnings.append("PARTIALLY SUPPORTED (agent answers only what the documents state): " + "; ".join(partial))
    req["must_answer_topics"] = [t for t in req["must_answer_topics"] if t not in ungroundable]
    req["capabilities_needed"] = [c for c in req.get("capabilities_needed", []) if c not in ungroundable]
    req["must_refuse_topics"] = _dedupe(req["must_refuse_topics"] + ungroundable)
    req["ungroundable_topics"] = ungroundable
    req["partially_supported_topics"] = partial
    req["groundability"] = report
    req["warnings"] = warnings
    return req
