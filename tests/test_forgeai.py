"""Run with:  python -m unittest discover -s tests -v
No model needed: uses the offline backend and a scripted fake LLM."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from fake_llm import FakeLLM  # noqa: E402

from forgeai import factory  # noqa: E402
from forgeai.agent_runtime import Agent  # noqa: E402
from forgeai.docs import chunk_documents, load_folder  # noqa: E402
from forgeai.judge import Judge  # noqa: E402
from forgeai.llm import OfflineLLM, Usage, extract_json  # noqa: E402
from forgeai.textutil import fact_in_text, numbers_in, tokenize  # noqa: E402
from forgeai.tools import run_tool, tool_evidence  # noqa: E402

HR = ROOT / "demos" / "hr_policy"
SPARES = ROOT / "demos" / "ship_spares"


def build_args(demo: Path, out: Path, backend="offline") -> argparse.Namespace:
    return argparse.Namespace(brief=str(demo / "brief.txt"), docs=str(demo / "docs"), out=str(out),
                              answers=str(demo / "requester_notes.md"), interactive=False, review=False,
                              strict_groundability=False, max_iters=3, n_cases=24, budget_tokens=0,
                              no_tournament=False, seed=7, overwrite=True, backend=backend, model="m",
                              judge_model=None, host=None, base_url=None)


class TestUnits(unittest.TestCase):
    def test_extract_json(self):
        self.assertEqual(extract_json('blah ```json\n{"a": 1}\n``` tail'), {"a": 1})
        self.assertIsNone(extract_json("no json here"))

    def test_fact_matching(self):
        self.assertTrue(fact_in_text("24 days", "You get 24 days of paid annual leave."))
        self.assertFalse(fact_in_text("24 days", "You get 21 days of paid annual leave."))
        self.assertEqual(numbers_in("INR 6,000 and 1.50"), {"6000", "1.5"})
        self.assertIn("carry", tokenize("carry-forward"))

    def test_calculator_and_csv(self):
        self.assertEqual(run_tool("calculator", {"expression": "12 x 45.5"}, {})["result"], 546.0)
        self.assertIn("error", run_tool("calculator", {"expression": "__import__('os')"}, {}))
        docs = load_folder(SPARES / "docs")
        ctx = {"tables": {d.doc_id: d.rows for d in docs if d.kind == "csv"}}
        res = run_tool("csv_lookup", {"query": "MEP-1002"}, ctx)
        self.assertEqual(res["matches"][0]["row"]["unit_price_usd"], "3860.00")

    def test_negated_tool_evidence(self):
        self.assertEqual(tool_evidence("weather", "No weather data is needed."), [])
        self.assertTrue(tool_evidence("weather", "Show the weather forecast for the port."))


class TestOfflineFactory(unittest.TestCase):
    """Full pipeline with no model: every stage must fall back cleanly."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _check_run(self, out: Path):
        for f in ("requirements.json", "requirements.md", "agent_definition.json", "evals/eval_set.json",
                  "iteration_log.json", "scorecard.md", "REPORT.md", "iterations/iter_0_results.json"):
            self.assertTrue((out / f).exists(), f)
        cases = json.loads((out / "evals" / "eval_set.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cases), 20)
        self.assertTrue({"answerable", "out_of_scope", "edge_multi_doc", "edge_ambiguous"} <= {c["type"] for c in cases})
        return json.loads((out / "agent_definition.json").read_text(encoding="utf-8")), \
            json.loads((out / "requirements.json").read_text(encoding="utf-8"))

    def test_hr(self):
        out = factory.build(build_args(HR, self.tmp / "hr"))
        defn, req = self._check_run(out)
        self.assertEqual(defn["tools"], [], "HR agent must get no tools")
        self.assertTrue(any("insurance" in t for t in req["ungroundable_topics"]))

    def test_spares(self):
        out = factory.build(build_args(SPARES, self.tmp / "spares"))
        defn, req = self._check_run(out)
        names = {t["name"] for t in defn["tools"]}
        self.assertTrue({"csv_lookup", "calculator"} <= names)
        self.assertNotIn("weather", names)
        self.assertTrue(any("market" in t for t in req["ungroundable_topics"]))
        agent = Agent.from_file(out / "agent_definition.json", OfflineLLM())
        r = agent.ask("How much would 4 units of DCK-7001 cost in total?")
        self.assertIn("3920", r["answer"])


class TestLLMPaths(unittest.TestCase):
    """Same pipeline through a scripted, imperfect fake LLM."""

    def test_fake_llm_build(self):
        tmp = Path(tempfile.mkdtemp())
        orig = factory.make_llms
        try:
            def fake_make(args, usage: Usage):
                llm = FakeLLM(usage=usage)
                return llm, llm, "m"
            factory.make_llms = fake_make
            out = factory.build(build_args(HR, tmp / "hr", backend="ollama"))
            interview = json.loads((out / "intake" / "interview.json").read_text(encoding="utf-8"))
            self.assertLessEqual(len(interview["qa"]), 5, "at most 5 intake questions")
            req = json.loads((out / "requirements.json").read_text(encoding="utf-8"))
            self.assertIn("medical insurance claim limits", req["ungroundable_topics"])
            defn = json.loads((out / "agent_definition.json").read_text(encoding="utf-8"))
            self.assertEqual(defn["tools"], [], "LLM-proposed weather tool must be rejected without evidence")
            t = json.loads((out / "tournament.json").read_text(encoding="utf-8"))
            self.assertEqual(len(t["candidates"]), 2, "invalid 'strict' candidate must be dropped")
            res = json.loads((out / "iterations" / "iter_0_results.json").read_text(encoding="utf-8"))["results"]
            viol = [v for r in res for v in r["contract_violations"]]
            self.assertTrue(any(v.startswith("invalid_citation") for v in viol), "fake citations must be caught")
            meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
            self.assertGreater(meta["judge_stats"]["llm_quote_rejections"] + meta["judge_stats"]["llm_facts_accepted"]
                               + meta["judge_stats"]["llm_order_disagreements"], -1)
            log = json.loads((out / "iteration_log.json").read_text(encoding="utf-8"))
            self.assertLessEqual(len([e for e in log if e["iteration"] > 0 and e.get("label") != "stopped"]), 3)
        finally:
            factory.make_llms = orig
            shutil.rmtree(tmp, ignore_errors=True)

    def test_judge_quote_guard(self):
        judge = Judge(FakeLLM())
        case = {"id": "x", "type": "answerable", "question": "q", "expected_behavior": "answer",
                "expected_sources": ["a.pdf"], "key_facts": ["21 days", "manager approval"]}
        resp = {"answer": "You need to apply three weeks ahead.", "refused": False, "citations": ["a.pdf#c1"],
                "tool_calls": [], "trace": {"retrieved": [{"text": "Apply 21 days ahead with manager approval."}]}}
        r = judge.judge(case, resp)
        self.assertFalse(r["passed"])
        self.assertGreaterEqual(judge.stats["llm_quote_rejections"] + judge.stats["llm_order_disagreements"], 1)


if __name__ == "__main__":
    unittest.main()
