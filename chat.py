#!/usr/bin/env python3
"""Generic chat runner: loads ANY ForgeAI agent definition and chats with it.

  python chat.py runs/hr_policy/agent_definition.json
  python chat.py runs/hr_policy/agent_definition.json --question "How many days of annual leave do I get?"
  python chat.py DEF.json --show-sources      # print retrieved chunks and tool calls
"""
from __future__ import annotations

import argparse
import json
import sys

from forgeai.agent_runtime import Agent
from forgeai.llm import Usage, build_llm


def show(resp: dict, sources: bool) -> None:
    tag = " [refused]" if resp["refused"] else ""
    print(f"\nAgent{tag}: {resp['answer']}")
    if resp["citations"]:
        print(f"  sources: {', '.join(resp['citations'])}")
    for t in resp.get("tool_calls", []):
        print(f"  tool {t['tool']}({json.dumps(t['args'])}) -> {json.dumps(t['result'])[:200]}")
    if sources:
        tr = resp["trace"]
        print(f"  gate={tr['gate']} max_coverage={tr['max_coverage']} mode={tr['mode']} latency={tr.get('latency_s')}s")
        for h in tr["retrieved"]:
            print(f"    {h['chunk_id']} cov={h['coverage']} :: {h['text'][:110]}")
        if tr["contract_violations"]:
            print(f"  contract violations: {tr['contract_violations']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Chat with a ForgeAI-generated agent")
    ap.add_argument("definition", help="path to agent_definition.json")
    ap.add_argument("--question", help="ask one question and exit")
    ap.add_argument("--backend", default=None, help="override backend (default: from the definition)")
    ap.add_argument("--model", default=None, help="override model (default: from the definition)")
    ap.add_argument("--host", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--show-sources", action="store_true")
    ap.add_argument("--json", action="store_true", help="print the raw output-contract JSON")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # never crash on a non-ASCII model reply (Windows consoles)
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

    with open(args.definition, encoding="utf-8") as f:
        defn = json.load(f)
    backend = args.backend or defn["model"]["backend"]
    model = args.model or defn["model"]["name"]
    try:
        llm = build_llm(backend, model, Usage(), defn["model"].get("temperature", 0.1), args.host, args.base_url)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    agent = Agent.from_file(args.definition, llm)
    tools = ", ".join(t["name"] for t in defn.get("tools", [])) or "none"
    print(f"{defn['name']} (v{defn['version']}, {backend}:{model}, tools: {tools})")

    def ask(q, history):
        resp = agent.ask(q, history)
        if args.json:
            print(json.dumps({k: resp[k] for k in ("answer", "citations", "refused", "confidence")}, indent=2))
        else:
            show(resp, args.show_sources)
        return resp

    if args.question:
        ask(args.question, None)
        return 0
    print("Type a question (or 'exit').")
    history = []
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in ("exit", "quit", ":q"):
            break
        if q:
            resp = ask(q, history)
            history.append({"question": q, "answer": resp["answer"]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
