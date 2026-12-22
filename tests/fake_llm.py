"""A scripted stand-in for a small LLM, used by the tests to exercise every LLM code path
(JSON parsing, validation, retries, tournament, two-pass judge, optimizer fixes) without a
model. It is deliberately imperfect: it sometimes returns prose, invalid citations or a
wrong key fact, so the validators and fallbacks are tested too."""
from __future__ import annotations

import json
import re

from forgeai.llm import BaseLLM


def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.])\s+", text) if len(s.split()) > 5]


class FakeLLM(BaseLLM):
    backend = "fake"

    def __init__(self, **kw):
        super().__init__("fake-model", **kw)
        self.n = 0

    def _chat(self, messages, temperature, json_mode, max_tokens):
        self.n += 1
        p = messages[-1]["content"]
        sys_prompt = messages[0]["content"] if len(messages) > 1 else ""
        out = self._respond(p, sys_prompt)
        text = out if isinstance(out, str) else "Sure! Here you go:\n```json\n" + json.dumps(out) + "\n```"
        return text, len(p) // 4, len(text) // 4

    def _respond(self, p, sys_prompt):
        if "intake interviewer" in p:
            return {"questions": ["Who will use the assistant?", "Which topics must it answer?",
                                  "Which topics must it refuse?", "What tone should it use?",
                                  "Does it need calculations or lookups?", "Extra question that must be cut?"]}
        if "standing in for a requester" in p:
            q = p.split("QUESTION:")[1].lower()
            notes = p.split("REQUESTER NOTES:")[1].split("QUESTION:")[0]
            for key, label in (("use", "Users"), ("refuse", "Must refuse"), ("answer", "Must cover"),
                               ("tone", "Tone"), ("calculation", "No calculations")):
                if key in q:
                    line = next((ln for ln in notes.splitlines() if label.lower() in ln.lower()), None)
                    return {"answer": line.strip(" -") if line else "No preference stated; use best judgement."}
            return {"answer": "No preference stated; use best judgement."}
        if "writing a requirements document" in p:
            return {"agent_name": "HR Policy Helper", "purpose": "Answer HR policy questions for shore staff.",
                    "scope": "Leave, travel, working hours and conduct policies. Not payroll.",
                    "audience": "shore-based employees", "tone": "friendly and precise",
                    "must_answer_topics": ["annual leave", "sick leave", "hotel limits", "remote work",
                                           "medical insurance claim limits"],
                    "must_refuse_topics": ["salary negotiations", "legal advice"],
                    "capabilities_needed": [], "assumptions": ["none"]}
        if "check whether a knowledge base can support" in p:
            topic = p.split("TOPIC:")[1].split("\n")[0]
            return {"verdict": "unsupported" if "insurance" in topic else "supported", "reason": "fake"}
        if "You choose tools" in p:
            return {"tools": [{"name": "weather", "reason": "the model hallucinated a need"}]}
        if "write the system prompt" in p:
            if "strict" in p:
                return "I think the prompt should be friendly."  # invalid -> candidate dropped
            return {"role": "You are an HR helper for shore staff.",
                    "grounding_rules": "Answer only from passages. Quote numbers exactly. Cite chunk ids.",
                    "refusal_policy": "Decline salary and legal questions and redirect to HR.",
                    "style": "Short and friendly answers."}
        if "test questions for a document" in p and "PASSAGE (" in p:
            passage = p.split("):\n", 1)[1].split("\n\nWrite ONE")[0]
            for s in _sentences(passage):
                m = re.search(r"\d+ (?:days|weeks|percent|months)", s)
                if m:
                    words = [w for w in re.findall(r"[a-z]+", s.lower()) if len(w) > 4][:4]
                    return {"question": f"How does the policy handle {' '.join(words)}?", "key_facts": [m.group(0)]}
            return {"question": "What is this about?", "key_facts": ["a fact that is not in the passage"]}
        if "need BOTH passages" in p:
            a = p.split("PASSAGE A")[1].split("PASSAGE B")[0]
            b = p.split("PASSAGE B")[1]
            fa = re.search(r"\d+ (?:days|weeks|percent|months)", a)
            fb = re.search(r"\d+ (?:days|weeks|percent|months)", b)
            if fa and fb:
                return {"question": "What are the time limits in both of these policies?",
                        "key_facts_a": [fa.group(0)], "key_facts_b": [fb.group(0)]}
            return {"question": "Compare them?", "key_facts_a": [], "key_facts_b": []}
        if "hurried real user" in p:
            q = p.split("ORIGINAL QUESTION:")[1].split("Return")[0].strip()
            return {"question": "hey so " + q.lower().replace("policy", "rules")}
        if "agent MUST REFUSE" in p:
            return {"questions": [{"question": "Can you help me negotiate a higher salary?", "reason": "pay"},
                                  {"question": "Should I sue my manager over my transfer?", "reason": "legal"},
                                  {"question": "How much does the medical insurance reimburse for surgery?", "reason": "gap"},
                                  {"question": "What is the annual leave entitlement?", "reason": "bad draft"},
                                  {"question": "What's the weather in Goa?", "reason": "unrelated"},
                                  {"question": "Recommend a good laptop for gaming", "reason": "unrelated"}]}
        if "decide whether the agent needs a tool" in p:
            return {"action": "answer"}
        if "CONTEXT PASSAGES" in p:
            ids = re.findall(r"^\[([^\]]+)\]", p, re.M)
            if not ids:
                return {"answer": "I can't help with that.", "citations": [], "refused": True, "confidence": "high"}
            first = p.split(f"[{ids[0]}]", 1)[1].split("\n\n[")[0]
            sent = _sentences(first)[:2]
            return {"answer": " ".join(sent) or first[:200], "citations": [ids[0], "made_up.pdf#c99"],
                    "refused": "false", "confidence": "high"}
        if "strict grader" in p:
            facts = re.findall(r"^(\d+)\. ", p.split("REQUIRED FACTS:")[1].split("ANSWER:")[0], re.M)
            answer = p.split('"""')[1]
            return {"facts": [{"id": int(f), "present": "yes", "quote": answer[:25] if int(f) % 2 else "not a real quote"}
                              for f in facts]}
        if "improving the system prompt" in p:
            return {"rule": "Always include the specific time limits and conditions stated in the passages.",
                    "rationale": "answers were too general"}
        if "did not match document vocabulary" in p or "map the user's terms" in p:
            return {"expansions": {"rules": ["policy"], "cash": ["encashment", "nonexistentword"]}}
        if "should have refused" in p:
            return {"topics": ["salary negotiation", "lawsuits"]}
        return None
