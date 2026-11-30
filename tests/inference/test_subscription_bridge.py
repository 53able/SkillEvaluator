# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The OpenAI-compatible subscription bridge over a signed-in CLI."""

from __future__ import annotations

import http.client
import json
import os
import socket
import stat
import threading

import pytest
from click.testing import CliRunner

from skillevaluator.bridge_command import load_or_create_token
from skillevaluator.inference import LLMClient, LLMClientError, LLMClientRefusedError
from skillevaluator.inference import subscription_bridge as bridge
from skillevaluator.inference.cli_backend import SubscriptionCLIError
from skillevaluator.inference.types import EmptyLLMResponseError
from skillevaluator.provider_config import ProviderConfig

TOKEN = "test-bridge-token"


def _provider(model: str = "default") -> ProviderConfig:
    return ProviderConfig(
        provider="claude-cli",
        model=model,
        api_key=None,
        base_url=None,
        litellm_model=f"claude-cli/{model}",
        cli_path="/usr/bin/false",
    )


@pytest.fixture
def served(monkeypatch):
    """Start a bridge whose CLI turn is a recorded fake; yield ``(port, calls, set_reply)``."""
    calls: list[dict] = []
    reply: dict = {"value": ("OK", "claude-sonnet-5-5")}

    def fake_complete(config, system_prompt, turns, *, response_schema=None, timeout=None):
        calls.append({"system": system_prompt, "turns": turns, "schema": response_schema, "model": config.model})
        value = reply["value"]
        if isinstance(value, BaseException):
            raise value
        return value

    monkeypatch.setattr(bridge, "complete_with_cli", fake_complete)
    server = bridge.create_bridge_server(_provider(), token=TOKEN, model="sonnet", max_concurrency=2, turn_timeout=5)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1], calls, lambda value: reply.__setitem__("value", value)
    finally:
        server.shutdown()
        server.server_close()


def _request(
    port: int, method: str, path: str, body: object = None, *, token: str | None = TOKEN, raw: bytes | None = None
):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    connection.request(method, path, body=data, headers=headers)
    response = connection.getresponse()
    payload = response.read()
    connection.close()
    return response.status, payload


def _chat(messages, **extra):
    return {"model": "anything", "messages": messages, **extra}


def test_health_needs_no_token_but_api_does(served):
    port, calls, _ = served
    assert _request(port, "GET", "/healthz", token=None)[0] == 200
    assert _request(port, "GET", "/v1/models", token=None)[0] == 401
    status, body = _request(port, "POST", "/v1/chat/completions", _chat([{"role": "user", "content": "x"}]), token="no")
    assert status == 401
    assert json.loads(body)["error"]["code"] == "invalid_api_key"
    assert calls == []


def test_models_lists_the_served_model(served):
    port, _, _ = served
    status, body = _request(port, "GET", "/v1/models")
    assert status == 200
    assert json.loads(body)["data"] == [{"id": "sonnet", "object": "model", "created": 0, "owned_by": "claude-cli"}]


def test_chat_completion_forwards_system_turns_and_schema(served):
    port, calls, _ = served
    schema = {"type": "object", "properties": {"verdict": {"type": "string"}}}
    messages = [
        {"role": "system", "content": "Judge strictly."},
        {"role": "developer", "content": [{"type": "text", "text": "Return JSON."}]},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "noted"},
        {"role": "user", "content": [{"type": "text", "text": "sec"}, {"type": "text", "text": "ond"}]},
    ]
    status, body = _request(
        port,
        "POST",
        "/v1/chat/completions",
        _chat(messages, response_format={"type": "json_schema", "json_schema": {"name": "j", "schema": schema}}),
    )
    assert status == 200
    payload = json.loads(body)
    assert payload["object"] == "chat.completion"
    assert payload["model"] == "claude-sonnet-5-5"
    assert payload["choices"][0]["message"] == {"role": "assistant", "content": "OK"}
    assert payload["choices"][0]["finish_reason"] == "stop"
    (call,) = calls
    assert call["system"] == "Judge strictly.\n\nReturn JSON."
    assert call["turns"] == [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "noted"},
        {"role": "user", "content": "second"},
    ]
    assert call["schema"] == schema
    assert call["model"] == "sonnet"  # the bridge's model, not the client's


def test_stream_returns_one_delta_and_done(served):
    port, _, _ = served
    status, body = _request(
        port, "POST", "/v1/chat/completions", _chat([{"role": "user", "content": "x"}], stream=True)
    )
    assert status == 200
    events = [line[len("data: ") :] for line in body.decode().splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(event) for event in events[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": "OK"}
    assert chunks[1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize(
    ("body", "param"),
    [
        (_chat([{"role": "user", "content": "x"}], tools=[{"type": "function", "function": {"name": "f"}}]), "tools"),
        (_chat([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]), "messages[0]"),
        (_chat([{"role": "tool", "content": "x"}]), "messages[0].role"),
        (_chat([{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}]), "messages"),
        (_chat([{"role": "user", "content": "x"}, {"role": "system", "content": "late"}]), "messages[1]"),
        (_chat([]), "messages"),
        (_chat([{"role": "user", "content": "x"}], n=2), "n"),
        (
            _chat([{"role": "user", "content": "x"}], response_format={"type": "json_schema", "json_schema": {}}),
            "response_format",
        ),
    ],
)
def test_unsupported_requests_are_rejected_before_the_cli(served, body, param):
    port, calls, _ = served
    status, payload = _request(port, "POST", "/v1/chat/completions", body)
    assert status == 400
    assert json.loads(payload)["error"]["param"] == param
    assert calls == []


def test_tools_with_tool_choice_none_are_ignored(served):
    port, calls, _ = served
    body = _chat([{"role": "user", "content": "x"}], tools=[{"type": "function"}], tool_choice="none")
    assert _request(port, "POST", "/v1/chat/completions", body)[0] == 200
    assert len(calls) == 1


def test_invalid_json_and_oversized_body(served):
    port, calls, _ = served
    assert _request(port, "POST", "/v1/chat/completions", raw=b"{not json")[0] == 400
    # The bridge answers from the declared length without reading the body.
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(
            (
                f"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {TOKEN}\r\n"
                f"Content-Length: {bridge.MAX_REQUEST_BYTES + 1}\r\n\r\n"
            ).encode()
        )
        assert sock.recv(64).startswith(b"HTTP/1.1 413")
    assert _request(port, "POST", "/v1/other", _chat([{"role": "user", "content": "x"}]))[0] == 404
    assert calls == []


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (TimeoutError("slow"), 504, "timeout"),
        (EmptyLLMResponseError("empty"), 502, "server_error"),
        (SubscriptionCLIError("claude reported an error (HTTP 429)", status_code=429), 429, "rate_limit_exceeded"),
        (SubscriptionCLIError("claude reported an error (HTTP 529)", status_code=529), 529, "server_error"),
        (SubscriptionCLIError("codex exited with status 1"), 502, "server_error"),
    ],
)
def test_cli_failures_map_to_openai_errors(served, error, status, code):
    port, _, set_reply = served
    set_reply(error)
    got_status, payload = _request(port, "POST", "/v1/chat/completions", _chat([{"role": "user", "content": "x"}]))
    assert got_status == status
    assert json.loads(payload)["error"]["code"] == code


def test_refusal_maps_to_content_filter(served):
    port, _, set_reply = served
    set_reply(LLMClientRefusedError("declined"))
    status, payload = _request(port, "POST", "/v1/chat/completions", _chat([{"role": "user", "content": "x"}]))
    assert status == 200
    assert json.loads(payload)["choices"][0]["finish_reason"] == "content_filter"


def test_llm_client_uses_the_bridge_as_openai_compatible_provider(served, monkeypatch):
    port, calls, set_reply = served
    monkeypatch.setenv("SKILL_EVAL_LLM_PROVIDER", "openai-compatible")
    monkeypatch.setenv("SKILL_EVAL_LLM_BASE_URL", f"http://127.0.0.1:{port}/v1")
    monkeypatch.setenv("SKILL_EVAL_LLM_API_KEY", TOKEN)
    monkeypatch.setenv("SKILL_EVAL_LLM_MODEL", "sonnet")
    monkeypatch.delenv("SKILL_EVAL_LLM_EXTRA_HEADERS", raising=False)
    set_reply(('{"verdict": "DISTINCT"}', "claude-sonnet-5-5"))
    data = LLMClient(max_retries=0).extract_json_from_response(
        "sys", "user", response_schema={"type": "object", "properties": {"verdict": {"type": "string"}}}
    )
    assert data == {"verdict": "DISTINCT"}
    assert calls[0]["schema"] == {"type": "object", "properties": {"verdict": {"type": "string"}}}

    set_reply(LLMClientRefusedError("declined"))
    with pytest.raises(LLMClientRefusedError):
        LLMClient(max_retries=0).completions("sys", "user")
    set_reply(SubscriptionCLIError("codex exited with status 1"))
    with pytest.raises(Exception) as excinfo:
        LLMClient(max_retries=0).completions("sys", "user")
    assert getattr(excinfo.value, "status_code", None) == 502 or isinstance(excinfo.value, LLMClientError)


def test_concurrency_is_bounded(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    active = {"now": 0, "max": 0}
    lock = threading.Lock()

    def slow_complete(config, system_prompt, turns, *, response_schema=None, timeout=None):
        with lock:
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
        started.set()
        release.wait(5)
        with lock:
            active["now"] -= 1
        return "OK", "m"

    monkeypatch.setattr(bridge, "complete_with_cli", slow_complete)
    server = bridge.create_bridge_server(_provider(), token=TOKEN, max_concurrency=1, turn_timeout=5)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    results: list[int] = []
    workers = [
        threading.Thread(
            target=lambda: results.append(
                _request(port, "POST", "/v1/chat/completions", _chat([{"role": "user", "content": "x"}]))[0]
            )
        )
        for _ in range(3)
    ]
    try:
        for worker in workers:
            worker.start()
        assert started.wait(5)
        release.set()
        for worker in workers:
            worker.join(10)
    finally:
        server.shutdown()
        server.server_close()
    assert results == [200, 200, 200]
    assert active["max"] == 1


def test_create_bridge_rejects_api_providers():
    api = ProviderConfig(
        provider="openai", model="m", api_key="k", base_url="https://api.openai.com/v1", litellm_model="openai/m"
    )
    with pytest.raises(ValueError, match="not a subscription provider"):
        bridge.create_bridge_server(api, token=TOKEN)


def test_token_file_is_created_private_and_reused(tmp_path, monkeypatch):
    monkeypatch.delenv("SKILL_EVAL_BRIDGE_TOKEN", raising=False)
    path = tmp_path / "nested" / "token"
    token, created = load_or_create_token(path)
    assert created and len(token) >= 32
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert load_or_create_token(path) == (token, False)

    path.chmod(0o644)
    with pytest.raises(Exception, match="chmod 600"):
        load_or_create_token(path)

    monkeypatch.setenv("SKILL_EVAL_BRIDGE_TOKEN", "from-env")
    assert load_or_create_token(None) == ("from-env", False)


def test_command_reports_missing_cli(monkeypatch):
    from skillevaluator.cli import cli

    monkeypatch.setenv("PATH", os.devnull)
    monkeypatch.delenv("SKILL_EVAL_CLAUDE_CLI", raising=False)
    result = CliRunner().invoke(cli, ["subscription-bridge", "--provider", "claude-cli", "--port", "0"])
    assert result.exit_code == 1
    assert "claude auth login" in result.output
