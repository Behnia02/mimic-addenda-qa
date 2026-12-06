"""Client for a local Ollama server (standard library only).

Why this module exists
----------------------
MIMIC text may be processed only on the machine that holds the data (PhysioNet data use agreement; demo concept,
section 8). Ollama can also forward requests to its cloud through the same local API ("cloud models"), so a local
address alone is not enough. Every run therefore starts with ``preflight``, and every request goes through
``chat_json``, which refuses anything that is not a local, downloaded model.

Rules enforced here
-------------------
1. Host: loopback only (127.0.0.1, localhost, ::1), plain http. Checked before any request is sent.
2. Model: the name must not contain "cloud", the model must be listed by ``/api/tags`` with a size above zero
   (downloaded), and no remote field may be set. The digest is returned so that every run records the exact weights.
3. Output: structured output (JSON schema in ``format``), checked again here against the same schema, because a
   valid answer is what the callers rely on.
4. Length: the prompt is refused before sending if a conservative estimate (2.5 characters per token) exceeds 80 %
   of the context window, and an answer is refused if the reported token counts fill the window. Ollama does not
   report silent truncation itself.
5. One retry for transient failures (network, timeout, server error, invalid JSON, schema mismatch). No retry for
   client errors (for example an unknown model) or refused input.

The settings (temperature 0, fixed seed, explicit context window) aim at repeatable answers. Answers are still stored
by the caller, because a model on a GPU is not guaranteed to be deterministic.

Cloud features must also be disabled in the Ollama installation (``"disable_ollama_cloud": true`` in
``~/.ollama/server.json`` or ``OLLAMA_NO_CLOUD=1``). This module cannot read the server's settings; rule 2 is the
check at run time.
"""
from __future__ import annotations

import hashlib
import json
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from urllib.parse import urlsplit

CLIENT_VERSION = "llm-client-v1"

DEFAULT_HOST = "http://127.0.0.1:11434"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

DEFAULT_OPTIONS = {"temperature": 0, "seed": 20261205, "num_ctx": 8192, "num_predict": 1024}
DEFAULT_TIMEOUT_S = 120
DEFAULT_KEEP_ALIVE = "10m"
CHARS_PER_TOKEN_LOWER_BOUND = 2.5   # English text is about 4 characters per token; 2.5 over-counts on purpose
PROMPT_SHARE_OF_CONTEXT = 0.8       # room for the answer and the chat template


class LLMError(RuntimeError):
    """Base class. ``reason`` is a short code stored with the item status."""

    reason = "llm_error"


class PreflightError(LLMError):
    reason = "preflight"


class InputTooLongError(LLMError):
    reason = "too_long"


class ContextFullError(LLMError):
    reason = "context_full"


class ResponseError(LLMError):
    reason = "invalid_response"


class TransportError(LLMError):
    reason = "transport"


# --- Host and model checks ----------------------------------------------------------------------

def check_host(host: str) -> str:
    """Return the host URL without a trailing slash, or raise PreflightError if it is not a local http address."""
    parts = urlsplit(host)
    if not parts.scheme == "http":
        raise PreflightError(f"host must use http on this machine, got scheme '{parts.scheme}'")
    if parts.hostname not in LOOPBACK_HOSTS:
        raise PreflightError(f"host must be a loopback address {sorted(LOOPBACK_HOSTS)}, got '{parts.hostname}'")
    if parts.username or parts.password or parts.path not in ("", "/") or parts.query or parts.fragment:
        raise PreflightError("host must be a plain address such as http://127.0.0.1:11434")
    return host.rstrip("/")


def check_model_name(model: str) -> str:
    if not model or not model.strip():
        raise PreflightError("model name is empty")
    if "cloud" in model.lower():
        raise PreflightError(f"cloud models are not allowed: '{model}'")
    return model


def _names(entry: dict) -> set[str]:
    out = set()
    for key in ("name", "model"):
        value = entry.get(key)
        if value:
            out.add(value)
            if ":" not in value.split("/")[-1]:
                out.add(value + ":latest")
    return out


def _wanted(model: str) -> set[str]:
    return {model} if ":" in model.split("/")[-1] else {model, model + ":latest"}


# --- HTTP ----------------------------------------------------------------------------------------

def _request(host: str, path: str, body: dict | None, timeout: float) -> dict:
    url = check_host(host) + path
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="GET" if body is None else "POST",
                                 headers={"Content-Type": "application/json"})
    # No proxy: a proxy setting in the environment must never route local requests elsewhere.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:300]
        err = (TransportError if e.code >= 500 else ResponseError)(f"HTTP {e.code} from {path}: {detail}")
        err.status = e.code
        raise err from None
    except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as e:
        raise TransportError(f"no answer from {path}: {e}") from None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        raise TransportError(f"{path} did not return JSON") from None


# --- Preflight -----------------------------------------------------------------------------------

def preflight(model: str, host: str = DEFAULT_HOST, timeout: float = 10) -> dict:
    """Check host and model before a run. Returns what the run record stores."""
    host = check_host(host)
    check_model_name(model)
    try:
        version = _request(host, "/api/version", None, timeout).get("version")
        tags = _request(host, "/api/tags", None, timeout).get("models", [])
    except LLMError as e:
        raise PreflightError(f"Ollama is not reachable at {host}: {e}") from None
    matches = [m for m in tags if _names(m) & _wanted(model)]
    if not matches:
        raise PreflightError(f"model '{model}' is not downloaded (ollama pull {model})")
    entry = matches[0]
    if any(entry.get(k) for k in ("remote_host", "remote_model")):
        raise PreflightError(f"model '{model}' is a remote model")
    if not entry.get("size", 0) > 0:
        raise PreflightError(f"model '{model}' has no local weights (size 0): remote or incomplete")
    if not entry.get("digest"):
        raise PreflightError(f"model '{model}' has no digest")
    return {"host": host, "ollama_version": version, "model": model,
            "digest": entry["digest"], "size_bytes": entry["size"], "client_version": CLIENT_VERSION}


# --- Schema check (the subset of JSON Schema the item schemas use) --------------------------------

def schema_errors(value, schema: dict, path: str = "$") -> list[str]:
    """Errors of ``value`` against ``schema``. Supported: type, enum, properties, required,
    additionalProperties (false), items, minItems, maxItems, minLength, maxLength."""
    errors: list[str] = []
    expected = schema.get("type")
    checks = {"object": lambda v: isinstance(v, dict), "array": lambda v: isinstance(v, list),
              "string": lambda v: isinstance(v, str), "boolean": lambda v: isinstance(v, bool),
              "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
              "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
              "null": lambda v: v is None}
    if expected is not None:
        types = expected if isinstance(expected, list) else [expected]
        unknown = [t for t in types if t not in checks]
        if unknown:
            raise ValueError(f"unsupported schema type {unknown}")
        if not any(checks[t](value) for t in types):
            return [f"{path}: expected {expected}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: not one of {schema['enum']}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing '{key}'")
        if schema.get("additionalProperties") is False:
            errors += [f"{path}: unexpected '{k}'" for k in value if k not in props]
        for key, sub in props.items():
            if key in value:
                errors += schema_errors(value[key], sub, f"{path}.{key}")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: more than {schema['maxItems']} items")
        if "items" in schema:
            for i, item in enumerate(value):
                errors += schema_errors(item, schema["items"], f"{path}[{i}]")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: shorter than {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: longer than {schema['maxLength']}")
    return errors


# --- Chat with structured output ------------------------------------------------------------------

@dataclass
class ChatResult:
    content: dict
    raw: str
    prompt_eval_count: int | None
    eval_count: int | None
    total_duration_ns: int | None
    attempts: int
    request_sha256: str
    errors_before_success: list[str] = field(default_factory=list)


def estimated_max_tokens(messages: list[dict]) -> int:
    """Conservative (high) token estimate of the prompt."""
    chars = sum(len(m.get("content", "")) for m in messages)
    return int(chars / CHARS_PER_TOKEN_LOWER_BOUND) + 1


def chat_json(model: str, messages: list[dict], schema: dict, *, host: str = DEFAULT_HOST,
              options: dict | None = None, think: bool | None = None, timeout: float = DEFAULT_TIMEOUT_S,
              retries: int = 1, keep_alive: str = DEFAULT_KEEP_ALIVE) -> ChatResult:
    """One structured-output call. Raises an LLMError subclass on failure (the caller records ``e.reason``).

    ``think`` is sent only when set: ``False`` switches off the thinking mode of models that have one. Whether a
    model accepts the field is checked in the model choice, not assumed here.
    """
    host = check_host(host)
    check_model_name(model)
    opts = {**DEFAULT_OPTIONS, **(options or {})}
    limit = int(opts["num_ctx"] * PROMPT_SHARE_OF_CONTEXT)
    if estimated_max_tokens(messages) > limit:
        raise InputTooLongError(f"prompt may exceed {limit} tokens (estimate {estimated_max_tokens(messages)})")

    body = {"model": model, "messages": messages, "stream": False, "format": schema,
            "options": opts, "keep_alive": keep_alive}
    if think is not None:
        body["think"] = think
    request_sha256 = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()

    failures: list[str] = []
    for attempt in range(1, retries + 2):
        try:
            resp = _request(host, "/api/chat", body, timeout)
        except ResponseError:
            raise                       # client error (for example unknown model): retrying does not help
        except TransportError as e:
            failures.append(str(e))
            if attempt <= retries:
                time.sleep(1)
                continue
            raise TransportError(f"failed after {attempt} attempts: {failures[-1]}") from None

        raw = (resp.get("message") or {}).get("content", "")
        p_count, e_count = resp.get("prompt_eval_count"), resp.get("eval_count")
        if p_count is not None and e_count is not None and p_count + e_count >= opts["num_ctx"]:
            raise ContextFullError(f"context window full ({p_count} + {e_count} >= {opts['num_ctx']})")
        if resp.get("done_reason") == "length":
            raise ContextFullError("answer stopped at the token limit")
        try:
            content = json.loads(raw)
            problems = schema_errors(content, schema)
        except json.JSONDecodeError:
            problems = ["answer is not JSON"]
        if not problems:
            return ChatResult(content=content, raw=raw, prompt_eval_count=p_count, eval_count=e_count,
                              total_duration_ns=resp.get("total_duration"), attempts=attempt,
                              request_sha256=request_sha256, errors_before_success=failures)
        failures.append("; ".join(problems[:3]))
        if attempt > retries:
            raise ResponseError(f"answer does not match the schema after {attempt} attempts: {failures[-1]}")
    raise AssertionError("unreachable")
