"""Ollama client: host and model checks, structured output, retries and length checks.

Runs against a fake Ollama server on 127.0.0.1 (no Ollama, no model, no network). Texts are made up.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from addenda.demo import llm_client as C

SCHEMA = {
    "type": "object",
    "properties": {"points": {"type": "array", "items": {
        "type": "object",
        "properties": {"quote": {"type": "string", "minLength": 1}},
        "required": ["quote"], "additionalProperties": False}}},
    "required": ["points"], "additionalProperties": False,
}
MESSAGES = [{"role": "user", "content": "Return the points."}]
LOCAL = {"name": "qwen3:8b", "model": "qwen3:8b", "size": 5_200_000_000, "digest": "abc123"}


class FakeOllama:
    """Answers /api/version, /api/tags and /api/chat from queues set by the test."""

    def __init__(self):
        self.tags = [LOCAL]
        self.chat_replies = []          # each: (status, body_dict) or ("sleep", seconds)
        self.requests = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                fake.requests.append(("GET", self.path, None))
                if self.path == "/api/version":
                    self._send(200, {"version": "0.40.21"})
                elif self.path == "/api/tags":
                    self._send(200, {"models": fake.tags})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(("POST", self.path, body))
                kind, value = fake.chat_replies.pop(0)
                if kind == "sleep":
                    threading.Event().wait(value)
                    self._send(200, {})
                else:
                    self._send(kind, value)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.host = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(self, content, prompt=50, out=20, done_reason="stop"):
        raw = content if isinstance(content, str) else json.dumps(content)
        return (200, {"message": {"role": "assistant", "content": raw}, "prompt_eval_count": prompt,
                      "eval_count": out, "total_duration": 1000, "done_reason": done_reason})


@pytest.fixture
def fake():
    f = FakeOllama()
    yield f
    f.server.shutdown()


# --- host and model ---------------------------------------------------------------------------------

@pytest.mark.parametrize("host", ["http://127.0.0.1:11434", "http://localhost:11434", "http://[::1]:11434"])
def test_loopback_hosts_accepted(host):
    assert C.check_host(host) == host


@pytest.mark.parametrize("host", ["http://10.0.0.5:11434", "https://127.0.0.1:11434", "http://ollama.com",
                                  "http://127.0.0.1.example.com:11434", "http://user@127.0.0.1:11434",
                                  "http://127.0.0.1:11434/api"])
def test_other_hosts_refused(host):
    with pytest.raises(C.PreflightError):
        C.check_host(host)


def test_non_local_host_refused_before_any_request(fake):
    with pytest.raises(C.PreflightError):
        C.chat_json("qwen3:8b", MESSAGES, SCHEMA, host="http://192.168.1.20:11434")
    assert fake.requests == []


@pytest.mark.parametrize("name", ["deepseek-v3.1:671b-cloud", "gpt-oss:120b-cloud", "gemma4:cloud", "Cloud/x"])
def test_cloud_names_refused(name, fake):
    with pytest.raises(C.PreflightError):
        C.preflight(name, host=fake.host)
    with pytest.raises(C.PreflightError):
        C.chat_json(name, MESSAGES, SCHEMA, host=fake.host)
    assert not any(r[0] == "POST" for r in fake.requests)


def test_preflight_returns_version_and_digest(fake):
    info = C.preflight("qwen3:8b", host=fake.host)
    assert info["ollama_version"] == "0.40.21"
    assert info["digest"] == "abc123" and info["size_bytes"] > 0


def test_preflight_accepts_implicit_latest_tag(fake):
    fake.tags = [{**LOCAL, "name": "llama3.1:latest", "model": "llama3.1:latest"}]
    assert C.preflight("llama3.1", host=fake.host)["model"] == "llama3.1"


@pytest.mark.parametrize("entry, reason", [
    ({**LOCAL, "size": 0}, "size 0"),
    ({**LOCAL, "remote_host": "https://ollama.com:443"}, "remote"),
    ({**LOCAL, "digest": ""}, "digest"),
])
def test_preflight_refuses_non_local_or_incomplete_models(fake, entry, reason):
    fake.tags = [entry]
    with pytest.raises(C.PreflightError, match=reason):
        C.preflight("qwen3:8b", host=fake.host)


def test_preflight_refuses_missing_model(fake):
    fake.tags = []
    with pytest.raises(C.PreflightError, match="not downloaded"):
        C.preflight("qwen3:8b", host=fake.host)


def test_preflight_when_server_down():
    with pytest.raises(C.PreflightError, match="not reachable"):
        C.preflight("qwen3:8b", host="http://127.0.0.1:9", timeout=2)


# --- chat ---------------------------------------------------------------------------------------------

def test_valid_answer_and_request_settings(fake):
    fake.chat_replies = [fake.answer({"points": [{"quote": "small effusion"}]})]
    res = C.chat_json("qwen3:8b", MESSAGES, SCHEMA, host=fake.host, think=False)
    assert res.content == {"points": [{"quote": "small effusion"}]} and res.attempts == 1
    _, path, body = fake.requests[-1]
    assert path == "/api/chat"
    assert body["stream"] is False and body["format"] == SCHEMA and body["think"] is False
    assert body["options"]["temperature"] == 0 and body["options"]["num_ctx"] == 8192
    assert "seed" in body["options"]


def test_think_not_sent_unless_set(fake):
    fake.chat_replies = [fake.answer({"points": []})]
    C.chat_json("qwen3:8b", MESSAGES, SCHEMA, host=fake.host)
    assert "think" not in fake.requests[-1][2]


def test_empty_list_is_a_valid_answer(fake):
    fake.chat_replies = [fake.answer({"points": []})]
    assert C.chat_json("qwen3:8b", MESSAGES, SCHEMA, host=fake.host).content == {"points": []}


def test_invalid_json_then_valid_is_retried_once(fake):
    fake.chat_replies = [fake.answer("not json"), fake.answer({"points": []})]
    res = C.chat_json("qwen3:8b", MESSAGES, SCHEMA, host=fake.host)
    assert res.attempts == 2 and res.errors_before_success == ["answer is not JSON"]


def test_schema_mismatch_twice_fails(fake):
    bad = {"points": [{"quote": "x", "extra": 1}]}
    fake.chat_replies = [fake.answer(bad), fake.answer(bad)]
    with pytest.raises(C.ResponseError, match="schema"):
        C.chat_json("qwen3:8b", MESSAGES, SCHEMA, host=fake.host)


def test_server_error_retried_then_fails(fake):
    fake.chat_replies = [(500, {"error": "boom"}), (500, {"error": "boom"})]
    with pytest.raises(C.TransportError):
        C.chat_json("qwen3:8b", MESSAGES, SCHEMA, host=fake.host)
    assert sum(r[0] == "POST" for r in fake.requests) == 2


def test_client_error_not_retried(fake):
    fake.chat_replies = [(404, {"error": "model not found"})]
    with pytest.raises(C.ResponseError):
        C.chat_json("qwen3:8b", MESSAGES, SCHEMA, host=fake.host)
    assert sum(r[0] == "POST" for r in fake.requests) == 1


def test_timeout_retried_then_fails(fake):
    fake.chat_replies = [("sleep", 2), ("sleep", 2)]
    with pytest.raises(C.TransportError):
        C.chat_json("qwen3:8b", MESSAGES, SCHEMA, host=fake.host, timeout=0.5)


def test_full_context_is_an_error(fake):
    fake.chat_replies = [fake.answer({"points": []}, prompt=8100, out=92)]
    with pytest.raises(C.ContextFullError):
        C.chat_json("qwen3:8b", MESSAGES, SCHEMA, host=fake.host)


def test_answer_cut_at_token_limit_is_an_error(fake):
    fake.chat_replies = [fake.answer({"points": []}, done_reason="length")]
    with pytest.raises(C.ContextFullError):
        C.chat_json("qwen3:8b", MESSAGES, SCHEMA, host=fake.host)


def test_too_long_prompt_refused_before_sending(fake):
    long_messages = [{"role": "user", "content": "word " * 5000}]      # 25,000 characters
    with pytest.raises(C.InputTooLongError):
        C.chat_json("qwen3:8b", long_messages, SCHEMA, host=fake.host)
    assert fake.requests == []


def test_error_reasons_are_short_codes():
    assert {C.PreflightError.reason, C.InputTooLongError.reason, C.ContextFullError.reason,
            C.ResponseError.reason, C.TransportError.reason} == {
        "preflight", "too_long", "context_full", "invalid_response", "transport"}


# --- schema subset --------------------------------------------------------------------------------------

def test_schema_errors_cover_the_supported_keywords():
    s = {"type": "object", "required": ["k", "b"], "additionalProperties": False,
         "properties": {"k": {"type": "string", "enum": ["one", "none"], "maxLength": 4},
                        "b": {"type": "boolean"},
                        "n": {"type": "array", "minItems": 1, "maxItems": 2, "items": {"type": "integer"}}}}
    assert C.schema_errors({"k": "one", "b": True, "n": [1]}, s) == []
    errors = C.schema_errors({"k": "three", "b": 1, "n": [], "z": 0}, s)
    assert any("not one of" in e for e in errors)
    assert any("expected boolean" in e for e in errors)
    assert any("fewer than" in e for e in errors)
    assert any("unexpected 'z'" in e for e in errors)
    assert C.schema_errors({"k": "one"}, s) == ["$: missing 'b'"]


def test_unsupported_schema_type_is_a_programming_error():
    with pytest.raises(ValueError):
        C.schema_errors(1, {"type": "tuple"})
