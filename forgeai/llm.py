"""LLM backends.

Design rule for the whole factory: an LLM call may return None (backend offline,
timeout, unparseable output). Every caller must validate what it gets and fall back
to a deterministic path, so a small, imperfect model can never silently corrupt a stage.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


@dataclass
class Usage:
    """Token / latency accounting shared by every backend used in one factory run."""

    budget_tokens: int = 0  # 0 = unlimited
    calls: int = 0
    failed_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    by_stage: dict = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def exhausted(self) -> bool:
        return bool(self.budget_tokens) and self.total_tokens >= self.budget_tokens

    def record(self, stage: str, prompt_toks: int, completion_toks: int, secs: float, ok: bool) -> None:
        self.calls += 1
        self.failed_calls += 0 if ok else 1
        self.prompt_tokens += prompt_toks
        self.completion_tokens += completion_toks
        self.seconds += secs
        s = self.by_stage.setdefault(stage, {"calls": 0, "tokens": 0, "seconds": 0.0})
        s["calls"] += 1
        s["tokens"] += prompt_toks + completion_toks
        s["seconds"] = round(s["seconds"] + secs, 2)

    def to_dict(self) -> dict:
        return {
            "budget_tokens": self.budget_tokens,
            "calls": self.calls,
            "failed_calls": self.failed_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "seconds": round(self.seconds, 1),
            "by_stage": self.by_stage,
        }


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def extract_json(text: str | None):
    """Pull the first JSON object/array out of a model response (fences, prose, etc.)."""
    if not text:
        return None
    text = re.sub(r"```(?:json)?", "", text).strip()
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(text[i:])
                return obj
            except json.JSONDecodeError:
                continue
    return None


class BaseLLM:
    backend = "base"
    available = True

    def __init__(self, model: str, temperature: float = 0.2, usage: Usage | None = None, timeout: int = 300):
        self.model = model
        self.temperature = temperature
        self.usage = usage or Usage()
        self.timeout = timeout

    # subclasses implement _chat -> (text, prompt_tokens, completion_tokens)
    def _chat(self, messages, temperature, json_mode, max_tokens):  # pragma: no cover
        raise NotImplementedError

    def complete(self, prompt: str, system: str | None = None, temperature: float | None = None,
                 json_mode: bool = False, max_tokens: int = 900, stage: str = "misc") -> str | None:
        if not self.available:
            return None
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        t0 = time.time()
        try:
            text, pt, ct = self._chat(messages, self.temperature if temperature is None else temperature,
                                      json_mode, max_tokens)
            self.usage.record(stage, pt, ct, time.time() - t0, True)
            return text
        except Exception as exc:  # network errors, timeouts, bad responses
            self.usage.record(stage, _estimate_tokens(prompt), 0, time.time() - t0, False)
            self._last_error = str(exc)
            return None

    def complete_json(self, prompt: str, system: str | None = None, temperature: float | None = None,
                      max_tokens: int = 900, retries: int = 1, stage: str = "misc"):
        for attempt in range(retries + 1):
            p = prompt if attempt == 0 else prompt + "\n\nYour previous reply was not valid JSON. Reply with valid JSON only."
            obj = extract_json(self.complete(p, system, temperature, True, max_tokens, stage))
            if obj is not None:
                return obj
        return None

    def describe(self) -> dict:
        return {"backend": self.backend, "model": self.model, "temperature": self.temperature}


def _post_json(url: str, payload: dict, headers: dict, timeout: int) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class OllamaLLM(BaseLLM):
    backend = "ollama"

    def __init__(self, model: str, host: str | None = None, **kw):
        super().__init__(model, **kw)
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        if not self.host.startswith("http"):
            self.host = "http://" + self.host

    def check(self) -> None:
        try:
            with urllib.request.urlopen(self.host + "/api/tags", timeout=10) as resp:
                tags = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(f"Cannot reach Ollama at {self.host} ({exc}). Start it with 'ollama serve'.")
        names = {m.get("name", "") for m in tags.get("models", [])}
        if self.model not in names and f"{self.model}:latest" not in names:
            raise RuntimeError(f"Model '{self.model}' is not pulled. Run: ollama pull {self.model}")

    def _chat(self, messages, temperature, json_mode, max_tokens):
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens, "num_ctx": 8192},
        }
        if json_mode:
            payload["format"] = "json"
        out = _post_json(self.host + "/api/chat", payload, {}, self.timeout)
        text = out.get("message", {}).get("content", "")
        return text, out.get("prompt_eval_count", 0) or 0, out.get("eval_count", 0) or 0


class OpenAICompatLLM(BaseLLM):
    """Any OpenAI-compatible endpoint (LM Studio, vLLM, llama.cpp server, Groq, ...)."""

    backend = "openai"

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None, **kw):
        super().__init__(model, **kw)
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "http://localhost:1234/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "not-needed")

    def check(self) -> None:
        if self.complete("Reply with OK.", max_tokens=5, stage="healthcheck") is None:
            raise RuntimeError(f"Cannot reach OpenAI-compatible endpoint {self.base_url}: {getattr(self, '_last_error', '')}")

    def _chat(self, messages, temperature, json_mode, max_tokens):
        payload = {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        out = _post_json(self.base_url + "/chat/completions", payload,
                         {"Authorization": f"Bearer {self.api_key}"}, self.timeout)
        text = out["choices"][0]["message"]["content"]
        u = out.get("usage") or {}
        return text, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)


class OfflineLLM(BaseLLM):
    """No model at all. Every stage runs its deterministic fallback. Used for smoke tests and CI."""

    backend = "offline"
    available = False

    def __init__(self, model: str = "none", **kw):
        super().__init__(model, **kw)

    def check(self) -> None:
        return None

    def _chat(self, messages, temperature, json_mode, max_tokens):
        raise RuntimeError("offline backend")


def build_llm(backend: str, model: str, usage: Usage, temperature: float = 0.2,
              host: str | None = None, base_url: str | None = None, check: bool = True) -> BaseLLM:
    backend = (backend or "ollama").lower()
    if backend == "ollama":
        llm = OllamaLLM(model, host=host, temperature=temperature, usage=usage)
    elif backend in ("openai", "openai-compat", "lmstudio"):
        llm = OpenAICompatLLM(model, base_url=base_url, temperature=temperature, usage=usage)
    elif backend == "offline":
        llm = OfflineLLM(usage=usage)
    else:
        raise ValueError(f"Unknown backend '{backend}'. Use ollama, openai or offline.")
    if check:
        llm.check()
    return llm
