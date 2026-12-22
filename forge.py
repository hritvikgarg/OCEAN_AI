#!/usr/bin/env python3
"""ForgeAI command line.

  python forge.py build   --brief BRIEF --docs FOLDER --out runs/NAME [options]
  python forge.py eval    --definition DEF.json --evals EVALS.json --out RESULT.json
  python forge.py regress --run runs/OLD --docs NEW_FOLDER --out runs/NEW
"""
from __future__ import annotations

import argparse
import sys

from forgeai.factory import build, evaluate, regress


def _llm_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--backend", default="ollama", choices=["ollama", "openai", "offline"],
                   help="LLM backend (default ollama; 'offline' runs deterministic fallbacks only)")
    p.add_argument("--model", default="qwen2.5:7b", help="agent / factory model (default qwen2.5:7b)")
    p.add_argument("--judge-model", default=None, help="separate judge model (recommended, avoids self-preference)")
    p.add_argument("--host", default=None, help="Ollama host (default http://localhost:11434 or $OLLAMA_HOST)")
    p.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (or $OPENAI_BASE_URL)")


def _build_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--docs", required=True, help="folder of documents (.pdf .md .txt .csv .docx .json)")
    p.add_argument("--out", required=True, help="output run folder")
    p.add_argument("--answers", default=None, help="requester notes file; used to answer intake questions unattended")
    p.add_argument("--interview", default=None,
                   help='JSON file of answered intake questions: [{"question": "...", "answer": "..."}]')
    p.add_argument("--interactive", action="store_true", help="ask the intake questions on the command line")
    p.add_argument("--review", action="store_true", help="human checkpoint: pause to edit requirements.json")
    p.add_argument("--strict-groundability", action="store_true", help="abort if any requested topic is unsupported")
    p.add_argument("--max-iters", type=int, default=3, help="optimizer iterations (max 3)")
    p.add_argument("--n-cases", type=int, default=24, help="target eval cases (minimum 20 recommended)")
    p.add_argument("--budget-tokens", type=int, default=2000000,
                   help="token budget for the run; optimizer stops early when exhausted (0 = unlimited)")
    p.add_argument("--no-tournament", action="store_true", help="skip the system-prompt tournament")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--overwrite", action="store_true", help="replace an existing output folder")
    _llm_args(p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="forge", description="ForgeAI: the agent that builds agents")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="brief + documents -> tested agent")
    b.add_argument("--brief", required=True, help="brief text file, or the brief itself in quotes")
    _build_args(b)

    e = sub.add_parser("eval", help="score a definition against an eval set")
    e.add_argument("--definition", required=True)
    e.add_argument("--evals", required=True)
    e.add_argument("--out", required=True, help="results JSON path")
    _llm_args(e)

    r = sub.add_parser("regress", help="documents changed: re-run the old eval set on a regenerated agent")
    r.add_argument("--run", required=True, help="previous run folder")
    _build_args(r)

    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # never crash on a non-ASCII model reply (Windows consoles)
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args.max_iters = min(3, getattr(args, "max_iters", 3))
    try:
        {"build": build, "eval": evaluate, "regress": regress}[args.cmd](args)
    except RuntimeError as exc:  # backend not reachable, missing model, etc.
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
