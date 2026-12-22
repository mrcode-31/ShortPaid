"""Language model access. Three interchangeable back ends, chosen by SHORTPAID_LLM:

  claude   Anthropic API (needs credentials); used by default when ANTHROPIC_API_KEY is set
  local    a GGUF model through llama.cpp, no data leaves the machine
  none     no language model; clause reading falls back to patterns
"""
from __future__ import annotations

import json
import os
import re
import threading

from .minilm import MODELS

GGUF = os.environ.get("SHORTPAID_GGUF", str(MODELS / "qwen2.5-3b" / "model.gguf"))


class LLMError(RuntimeError):
    pass


class Claude:
    name = "claude-opus-5-6"

    def __init__(self):
        import anthropic
        self.a = anthropic
        self.client = anthropic.Anthropic()

    def json(self, system, messages, schema):
        a = self.a
        try:
            r = self.client.beta.messages.create(
                model=self.name, max_tokens=16000, system=system, messages=messages,
                output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        except a.AuthenticationError as e:
            raise LLMError("the Anthropic API rejected the credentials") from e
        except a.RateLimitError as e:
            raise LLMError("the Anthropic API is rate limiting requests") from e
        except a.APIStatusError as e:
            raise LLMError(f"the Anthropic API returned an error ({e.status_code})") from e
        except a.APIConnectionError as e:
            raise LLMError("could not reach the Anthropic API") from e
        if r.stop_reason != "end_turn":
            raise LLMError(f"the model stopped early ({r.stop_reason})")
        return json.loads(next(b.text for b in r.content if b.type == "text"))


class Local:
    def __init__(self, path=GGUF):
        from llama_cpp import Llama
        self.name = os.path.basename(os.path.dirname(path))
        self.m = Llama(path, n_ctx=4096, n_threads=int(os.environ.get("SHORTPAID_THREADS", os.cpu_count() or 4)), verbose=False)
        self.lock = threading.Lock()

    def json(self, system, messages, schema):
        with self.lock:
            r = self.m.create_chat_completion([{"role": "system", "content": system}, *messages], temperature=0, max_tokens=500,
                                              response_format={"type": "json_object", "schema": schema})
        try:
            return json.loads(r["choices"][0]["message"]["content"])
        except json.JSONDecodeError as e:
            raise LLMError("the local model returned incomplete JSON") from e


def default():
    kind = os.environ.get("SHORTPAID_LLM") or ("claude" if os.environ.get("ANTHROPIC_API_KEY") else "local" if os.path.exists(GGUF) else "none")
    if kind == "claude":
        return Claude()
    return Local() if kind == "local" else None


PII = [
    (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"), "[PAN]"), (re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"), "[AADHAAR]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"), (re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)"), "[PHONE]"),
    (re.compile(r"(?im)^(.*\b(?:patient|insured|policy ?holder|proposer|member)(?:'s)? name\b\s*[:\-]?\s*).+$"), r"\1[NAME]"),
    (re.compile(r"(?i)\b(uhid|mrn|policy no\.?|policy number|claim no\.?|ip no\.?)\s*[:\-]?\s*[\w/-]*\d[\w/-]*"), r"\1 [ID]"),
]


def redact(text: str) -> str:
    """Remove identifiers before any text is sent to a language model."""
    for rx, sub in PII:
        text = rx.sub(sub, text)
    return text
