"""Local web UI server (standard library only).

Builds run as a `forge.py` subprocess, exactly as on the command line, so the UI adds no second
code path. Everything else reads the artifacts a run leaves in its folder.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
import sys
import threading
import urllib.request
import uuid
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .agent_runtime import Agent
from .docs import SUPPORTED, inspect_folder, load_folder
from .intake import generate_questions
from .llm import Usage, build_llm

ROOT = Path(__file__).resolve().parent.parent
PAGE = Path(__file__).parent / "web" / "index.html"
RUN_ROOTS = ("runs", "runs_offline_smoketest")
MAX_BODY = 80 * 1024 * 1024
REVIEW_PROMPT = "Press Enter to continue with generation..."
BACKENDS = ("ollama", "openai", "offline")


class UserError(Exception):
    """A problem the person can fix; shown as is in the browser."""


def _read(path: Path, default=None):
    if not path.is_file():
        return default
    text = path.read_text(encoding="utf-8")
    return json.loads(text) if path.suffix == ".json" else text


class Job:
    """One factory run in a subprocess, with its console output captured."""

    def __init__(self, cmd: list[str], run_id: str, cwd: Path, env: dict):
        self.run_id, self.output, self.cancelled = run_id, "", False
        self.proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT)
        self.reader = threading.Thread(target=self._pump, daemon=True)
        self.reader.start()

    def _pump(self) -> None:
        while data := self.proc.stdout.read1(4096):
            self.output += data.decode("utf-8", errors="replace").replace("\r\n", "\n")
        self.proc.wait()

    @property
    def state(self) -> str:
        if self.reader.is_alive():
            return "review" if self.output.rstrip().endswith(REVIEW_PROMPT) else "running"
        return "cancelled" if self.cancelled else "done" if self.proc.returncode == 0 else "failed"

    @property
    def active(self) -> bool:
        return self.state in ("running", "review")

    def resume(self) -> None:
        self.output += "\n"
        self.proc.stdin.write(b"\n")
        self.proc.stdin.flush()

    def cancel(self) -> None:
        if self.active:
            self.cancelled = True
            self.proc.terminate()


class App:
    def __init__(self, root: Path = ROOT):
        self.root = Path(root)
        self.lock = threading.Lock()
        self.job: Job | None = None
        self.agents: dict = {}

    def shutdown(self) -> None:
        if self.job:
            self.job.cancel()

    # ------------------------------------------------------------ paths
    def run_dir(self, run_id: str) -> Path:
        base, _, name = str(run_id).partition("/")
        if base not in RUN_ROOTS or not re.fullmatch(r"[A-Za-z0-9][\w\-]*", name):
            raise UserError("Unknown run.")
        path = self.root / base / name
        if not path.is_dir():
            raise UserError("Run not found.")
        return path

    def _source(self, body: dict) -> dict:
        """Where the documents (and, for demos, brief and notes) come from."""
        demo, draft = body.get("demo"), body.get("draft")
        if demo:
            if demo not in self.demos():
                raise UserError("Unknown demo.")
            return {"docs": self.root / "demos" / demo / "docs"}
        if draft and re.fullmatch(r"[0-9a-f]{12}", str(draft)):
            docs = self.root / "ui_uploads" / draft / "docs"
            if docs.is_dir():
                return {"docs": docs}
        raise UserError("Add at least one document first.")

    def demos(self) -> dict:
        out = {}
        for d in sorted((self.root / "demos").glob("*")):
            if (d / "docs").is_dir() and (d / "brief.txt").is_file():
                out[d.name] = {"brief": _read(d / "brief.txt").strip(), "notes": _read(d / "requester_notes.md", ""),
                               "files": sorted(p.name for p in (d / "docs").iterdir() if p.is_file())}
        return out

    # ------------------------------------------------------------ GET
    def status(self, q: dict) -> dict:
        host = (q.get("host") or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        host = host if host.startswith("http") else "http://" + host
        info = {"reachable": False, "models": [], "host": host}
        try:
            with urllib.request.urlopen(host + "/api/tags", timeout=3) as resp:
                info["models"] = sorted(m["name"] for m in json.load(resp).get("models", []))
                info["reachable"] = True
        except Exception:
            pass
        return {"ollama": info, "demos": self.demos(), "supported": sorted(SUPPORTED)}

    def runs(self, q: dict) -> list[dict]:
        out = []
        for base in RUN_ROOTS:
            for d in (self.root / base).glob("*"):
                if not (d / "brief.txt").is_file():
                    continue
                meta, card = _read(d / "run_meta.json", {}), _read(d / "scorecard.json")
                defn = _read(d / "agent_definition.json", {})
                out.append({"id": f"{base}/{d.name}", "name": d.name, "title": defn.get("name") or d.name,
                            "complete": bool(card), "backend": meta.get("backend"), "model": meta.get("agent_model"),
                            "started": meta.get("started", ""), "summary": card and card["final_summary"]})
        return sorted(out, key=lambda r: r["started"], reverse=True)

    def run(self, q: dict) -> dict:
        d = self.run_dir(q.get("id", ""))
        its = {}
        for f in sorted((d / "iterations").glob("iter_*_results.json")):
            its[f.name.split("_")[1]] = _read(f)["results"]
        return {"id": q["id"], "meta": _read(d / "run_meta.json"), "requirements": _read(d / "requirements.json"),
                "definition": _read(d / "agent_definition.json"), "cases": _read(d / "evals" / "eval_set.json", []),
                "scorecard": _read(d / "scorecard.json"), "iterations": its,
                "reports": {p.stem: _read(p) for p in sorted(d.glob("*.md"))}}

    def job_state(self, q: dict) -> dict:
        job = self.job
        if not job:
            return {"state": "none"}
        state, since = job.state, int(q.get("since") or 0)
        out = {"state": state, "run_id": job.run_id, "output": job.output[since:], "offset": len(job.output)}
        if state == "review":
            out["requirements"] = _read(self.run_dir(job.run_id) / "requirements.json")
        return out

    def archive(self, run_id: str) -> tuple[str, bytes]:
        d, buf = self.run_dir(run_id), io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(x for x in d.rglob("*") if x.is_file()):
                z.write(p, f"{d.name}/{p.relative_to(d).as_posix()}")
        return f"{d.name}.zip", buf.getvalue()

    # ------------------------------------------------------------ POST
    def draft(self, body: dict) -> dict:
        files = body.get("files") or []
        if not files:
            raise UserError("Add at least one document first.")
        draft = uuid.uuid4().hex[:12]
        folder = self.root / "ui_uploads" / draft / "docs"
        folder.mkdir(parents=True)
        for f in files:
            name = re.sub(r"[^\w.\- ()]+", "_", re.split(r"[\\/]", str(f.get("name", "")))[-1]).strip(". ")
            if Path(name).suffix.lower() not in SUPPORTED:
                raise UserError(f"{name or 'That file'} is not a supported type ({', '.join(sorted(SUPPORTED))}).")
            if (folder / name).exists():
                raise UserError(f"Two files are both named {name}. Rename one of them.")
            (folder / name).write_bytes(base64.b64decode(f.get("data", "")))
        self._inspect(folder)  # fail now, not halfway through a build
        return {"draft": draft}

    @staticmethod
    def _inspect(folder: Path) -> dict:
        try:
            docs = load_folder(folder)
        except Exception as exc:
            raise UserError(f"The documents could not be read: {exc}") from exc
        empty = [d.doc_id for d in docs if not d.text.strip()]
        if empty:
            raise UserError(f"No text found in {', '.join(empty)}. Scanned PDFs need OCR first.")
        return inspect_folder(docs)

    @staticmethod
    def _engine(body: dict) -> dict:
        backend = body.get("backend")
        if backend not in BACKENDS:
            raise UserError("Choose an engine.")
        if body.get("api_key"):
            os.environ["OPENAI_API_KEY"] = str(body["api_key"])  # memory only, never written to disk
        model = str(body.get("model") or "").strip()
        if backend != "offline" and not model:
            raise UserError("Enter a model name.")
        return {"backend": backend, "model": model or "none", "judge_model": str(body.get("judge_model") or "").strip(),
                "host": str(body.get("host") or "").strip(), "base_url": str(body.get("base_url") or "").strip()}

    def questions(self, body: dict) -> dict:
        summary = self._inspect(self._source(body)["docs"])
        e = self._engine(body)
        llm = build_llm(e["backend"], e["model"], Usage(), host=e["host"] or None, base_url=e["base_url"] or None)
        qs, source = generate_questions(llm, str(body.get("brief") or ""), summary)
        return {"questions": qs, "source": source}

    def build(self, body: dict) -> dict:
        name = str(body.get("name") or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9][\w\-]{0,59}", name):
            raise UserError("Run names use letters, digits, - and _ only.")
        brief, old = str(body.get("brief") or "").strip(), body.get("regress_against")
        if not brief and not old:
            raise UserError("Write a brief first.")
        docs, e = self._source(body)["docs"], self._engine(body)
        base = "runs_offline_smoketest" if e["backend"] == "offline" else "runs"
        out = self.root / base / name
        if (out / "scorecard.json").exists():
            raise UserError(f"A finished run named {name} already exists. Choose another name.")
        with self.lock:
            if self.job and self.job.active:
                raise UserError("A build is already running. Wait for it to finish or cancel it.")
            inputs = self.root / "ui_uploads" / uuid.uuid4().hex[:12]
            inputs.mkdir(parents=True)
            cmd = [sys.executable, "-u", str(ROOT / "forge.py"), "regress" if old else "build", "--docs", str(docs),
                   "--out", str(out), "--backend", e["backend"], "--model", e["model"]]
            if old:
                old_dir = self.run_dir(old)
                if not (old_dir / "scorecard.json").exists():
                    raise UserError("The earlier run did not finish, so there is nothing to compare with.")
                cmd += ["--run", str(old_dir)]
            else:
                (inputs / "brief.txt").write_text(brief, encoding="utf-8")
                cmd += ["--brief", str(inputs / "brief.txt")]
            if body.get("interview"):
                (inputs / "interview.json").write_text(json.dumps(body["interview"]), encoding="utf-8")
                cmd += ["--interview", str(inputs / "interview.json")]
            elif str(body.get("notes") or "").strip():
                (inputs / "notes.md").write_text(body["notes"], encoding="utf-8")
                cmd += ["--answers", str(inputs / "notes.md")]
            for flag in ("judge_model", "host", "base_url"):
                if e[flag]:
                    cmd += ["--" + flag.replace("_", "-"), e[flag]]
            for key, lo, hi in (("max_iters", 0, 3), ("n_cases", 20, 80), ("seed", 0, 10**9)):
                if body.get(key) not in (None, ""):
                    try:
                        value = int(body[key])
                    except (TypeError, ValueError):
                        raise UserError(f"{key.replace('_', ' ')} must be a whole number.") from None
                    cmd += ["--" + key.replace("_", "-"), str(min(hi, max(lo, value)))]
            for key in ("review", "no_tournament", "strict_groundability"):
                if body.get(key):
                    cmd.append("--" + key.replace("_", "-"))
            if out.exists():  # leftovers of a failed or cancelled run with this name
                cmd.append("--overwrite")
            env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
            self.agents.clear()
            self.job = Job(cmd, f"{base}/{name}", self.root, env)
        return {"run_id": self.job.run_id}

    def job_continue(self, body: dict) -> dict:
        job = self.job
        if not job or job.state != "review":
            raise UserError("Nothing is waiting for review.")
        path = self.run_dir(job.run_id) / "requirements.json"
        req = _read(path)
        for key in ("must_answer_topics", "must_refuse_topics"):
            if isinstance(body.get(key), list):
                req[key] = [str(t).strip() for t in body[key] if str(t).strip()]
        for key in ("audience", "tone"):
            if str(body.get(key) or "").strip():
                req[key] = str(body[key]).strip()
        if not req["must_answer_topics"]:
            raise UserError("Keep at least one topic the agent must answer.")
        path.write_text(json.dumps(req, indent=2, ensure_ascii=False), encoding="utf-8")
        job.resume()
        return {"ok": True}

    def job_cancel(self, body: dict) -> dict:
        if self.job:
            self.job.cancel()
        return {"ok": True}

    def chat(self, body: dict) -> dict:
        question = str(body.get("question") or "").strip()
        if not question:
            raise UserError("Type a question.")
        d = self.run_dir(body.get("id", ""))
        if not (d / "agent_definition.json").is_file():
            raise UserError("This run has no finished agent.")
        model, meta = _read(d / "agent_definition.json")["model"], _read(d / "run_meta.json", {})
        backend = "offline" if body.get("offline") else model["backend"]
        key = (str(d), backend)
        if key not in self.agents:
            llm = build_llm(backend, model["name"], Usage(), model.get("temperature", 0.1), meta.get("host"),
                            meta.get("base_url"))
            self.agents[key] = Agent.from_file(d / "agent_definition.json", llm)
        history = [{"question": str(h["question"]), "answer": str(h["answer"])} for h in (body.get("history") or [])[-4:]]
        resp = self.agents[key].ask(question, history or None)
        return {**resp, "backend": backend}


GET = {"/api/status": App.status, "/api/runs": App.runs, "/api/run": App.run, "/api/job": App.job_state}
POST = {"/api/draft": App.draft, "/api/questions": App.questions, "/api/build": App.build,
        "/api/job/continue": App.job_continue, "/api/job/cancel": App.job_cancel, "/api/chat": App.chat}


class Handler(BaseHTTPRequestHandler):
    server_version = "ForgeAI"

    def log_message(self, *args) -> None:
        pass

    def _send(self, code: int, data: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        headers = {"Content-Type": ctype, "Content-Length": str(len(data)), "Cache-Control": "no-store",
                   "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", **(extra or {})}
        for k, v in headers.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

    def _local(self) -> bool:
        """Only pages served by this server may call it: rejects DNS rebinding and other sites' requests."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        origin = self.headers.get("Origin")
        return host in ("127.0.0.1", "localhost") and \
            (origin is None or urlparse(origin).netloc == self.headers.get("Host"))

    def _call(self, fn, arg) -> None:
        try:
            self._json(200, fn(self.server.app, arg))
        except (UserError, RuntimeError) as exc:  # RuntimeError: backend unreachable, model not pulled
            self._json(400, {"error": str(exc)})
        except Exception as exc:
            self._json(500, {"error": f"Unexpected error: {type(exc).__name__}: {exc}"})

    def do_GET(self) -> None:
        if not self._local():
            return self._json(403, {"error": "forbidden"})
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/":
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if url.path == "/api/zip":
            try:
                name, data = self.server.app.archive(q.get("id", ""))
            except UserError as exc:
                return self._json(404, {"error": str(exc)})
            return self._send(200, data, "application/zip", {"Content-Disposition": f'attachment; filename="{name}"'})
        if url.path in GET:
            return self._call(GET[url.path], q)
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        if not self._local() or "application/json" not in (self.headers.get("Content-Type") or ""):
            return self._json(403, {"error": "forbidden"})
        if length > MAX_BODY:
            self.close_connection = True
            return self._json(413, {"error": "The documents are too large (limit about 60 MB in total)."})
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return self._json(400, {"error": "invalid JSON"})
        fn = POST.get(urlparse(self.path).path)
        if not fn or not isinstance(body, dict):
            return self._json(404, {"error": "not found"})
        self._call(fn, body)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, address reuse would let two copies of the UI share one port silently.
    allow_reuse_address = sys.platform != "win32"


def make_server(port: int = 8765, root: Path = ROOT) -> Server:
    server = Server(("127.0.0.1", port), Handler)
    server.app = App(root)
    return server
