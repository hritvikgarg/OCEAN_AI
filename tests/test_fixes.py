"""Eval-set independence, fact quality, optimizer recovery and the web UI server. No model needed."""
from __future__ import annotations

import base64
import copy
import json
import shutil
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from fake_llm import FakeLLM  # noqa: E402

from forgeai.docs import chunk_documents, load_folder  # noqa: E402
from forgeai.evalgen import EvalGenerator, complete_fact, is_bare_number, split_overlaps  # noqa: E402
from forgeai.judge import Judge  # noqa: E402
from forgeai.llm import OfflineLLM, Usage  # noqa: E402
from forgeai.optimizer import optimize  # noqa: E402
from forgeai.webui import make_server  # noqa: E402

SMOKE = ROOT / "runs_offline_smoketest"


def generate(demo: str, seed: int, llm=None):
    docs = load_folder(ROOT / "demos" / demo / "docs")
    req = json.loads((SMOKE / demo / "requirements.json").read_text(encoding="utf-8"))
    tools = ["csv_lookup", "calculator"] if demo == "ship_spares" else []
    gen = EvalGenerator(llm or OfflineLLM(), docs, req, tools, seed)
    return gen, gen.generate()


class TestEvalSet(unittest.TestCase):
    def test_dev_and_holdout_never_share_evidence(self):
        for demo in ("hr_policy", "ship_spares"):
            for seed in range(20):
                gen, cases = generate(demo, seed)
                self.assertEqual(split_overlaps(cases, gen.chunks), [], (demo, seed))
                held = [c for c in cases if c["split"] == "holdout"]
                self.assertTrue(0.15 <= len(held) / len(cases) <= 0.45, (demo, seed, len(held)))
                self.assertGreaterEqual(len({c["type"] for c in held}), 4, (demo, seed))

    def test_overlap_check_detects_a_shared_passage(self):
        chunks = chunk_documents(load_folder(ROOT / "demos" / "hr_policy" / "docs"), 160, 30)
        a, b = chunks[0].chunk_id, chunks[1].chunk_id
        cases = [{"id": "x", "split": "dev", "source_chunks": [a]}, {"id": "y", "split": "holdout", "source_chunks": [a, b]}]
        self.assertEqual(split_overlaps(cases, chunks), [["x", "y"]])

    def test_document_facts_are_never_bare_numbers(self):
        for demo in ("hr_policy", "ship_spares"):
            for llm in (None, FakeLLM()):
                _, cases = generate(demo, 7, llm)
                for c in cases:
                    if c["type"] != "tool":  # CSV values are checked against one looked-up record
                        self.assertFalse(any(is_bare_number(f) for f in c["key_facts"]), c)

    def test_bare_number_gets_its_unit_only_when_unambiguous(self):
        self.assertEqual(complete_fact("24", "Staff earn 24 days of leave."), "24 days")
        self.assertEqual(complete_fact("5", "Up to 5 days, or 5 weeks abroad."), "5")


class TestOptimizer(unittest.TestCase):
    def test_recovers_from_a_seeded_retrieval_defect(self):
        """Break a working agent (one tiny chunk retrieved); the loop must diagnose it and improve dev."""
        run = SMOKE / "hr_policy"
        docs = load_folder(run / "knowledge")
        cases = json.loads((run / "evals" / "eval_set.json").read_text(encoding="utf-8"))
        defn = json.loads((run / "agent_definition.json").read_text(encoding="utf-8"))
        broken = copy.deepcopy(defn)
        broken["retrieval"].update(top_k=1)
        llm = OfflineLLM()
        best, log, _ = optimize(broken, run, cases, llm, Judge(llm), llm, docs, Usage(), 3)
        kept = [e for e in log if e["iteration"] and e.get("accepted")]
        self.assertTrue(kept, log)
        self.assertGreater(kept[-1]["dev_after"]["passed"], log[0]["dev"]["passed"])
        self.assertGreater(best["retrieval"]["top_k"], 1)


class TestWebUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        shutil.copytree(ROOT / "demos", cls.tmp / "demos")
        cls.server = make_server(0, cls.tmp)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.app.shutdown()
        cls.server.shutdown()
        cls.server.server_close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def call(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, None if body is None else json.dumps(body).encode(),
                                     {"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_build_with_uploaded_documents_review_and_chat(self):
        docs = [{"name": "../" + p.name, "data": base64.b64encode(p.read_bytes()).decode()}
                for p in (ROOT / "demos" / "hr_policy" / "docs").iterdir()]
        code, draft = self.call("/api/draft", {"files": docs})
        self.assertEqual(code, 200, draft)
        code, r = self.call("/api/build", {**draft, "name": "t1", "backend": "offline", "review": True,
                                           "brief": "An assistant that answers HR policy questions about leave and travel.",
                                           "interview": [{"question": "Tone?", "answer": "Tone: friendly"}]})
        self.assertEqual((code, r.get("run_id")), (200, "runs_offline_smoketest/t1"), r)
        reviewed = False
        for _ in range(150):
            job = self.call("/api/job")[1]
            if job["state"] == "review" and not reviewed:
                topics = job["requirements"]["must_refuse_topics"] + ["pet insurance"]
                self.assertEqual(self.call("/api/job/continue", {"must_refuse_topics": topics})[0], 200)
                reviewed = True
            if job["state"] in ("done", "failed"):
                break
            time.sleep(0.2)
        self.assertEqual(job["state"], "done", job["output"])
        run = self.call("/api/run?id=" + r["run_id"])[1]
        self.assertIn("pet insurance", run["definition"]["refusal"]["must_refuse_topics"])
        a = self.call("/api/chat", {"id": r["run_id"], "question": "How many days of paid sick leave per calendar year?"})[1]
        self.assertIn("12 days", a["answer"])
        self.assertTrue(self.call("/api/chat", {"id": r["run_id"], "question": "Do you offer pet insurance?"})[1]["refused"])

    def test_rejects_bad_requests(self):
        self.assertEqual(self.call("/api/run?id=runs/../demos")[0], 400)
        self.assertEqual(self.call("/api/runs", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(self.call("/api/build", {}, {"Origin": "https://evil.example"})[0], 403)
        self.assertEqual(self.call("/api/build", {"name": "../x", "brief": "b", "demo": "hr_policy", "backend": "offline"})[0], 400)
        self.assertEqual(self.call("/api/draft", {"files": [{"name": "a.exe", "data": ""}]})[0], 400)


if __name__ == "__main__":
    unittest.main()
