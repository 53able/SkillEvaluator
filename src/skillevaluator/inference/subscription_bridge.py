# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenAI-compatible HTTP bridge over a signed-in agent CLI (subscription providers).

Code that can only call an HTTP API, such as the Tier 3 judge inside its
sandbox or SkillSpector's LLM analysis, can use a Claude or ChatGPT
subscription through this bridge: it serves ``POST /v1/chat/completions`` and
``GET /v1/models`` and answers each request with one turn of the signed-in
``claude`` or ``codex`` CLI (see :mod:`skillevaluator.inference.cli_backend`).

The bridge is for the operator's own evaluation runs. It listens on loopback by
default, every API request needs the bridge's bearer token, request bodies and
concurrent CLI turns are bounded, and error bodies never echo CLI output. Tool
calls, images and audio are not supported: the CLIs run each turn without tools.
"""

from __future__ import annotations

import hmac
import json
import secrets
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any

from skillevaluator.inference.cli_backend import SubscriptionCLIError, complete_with_cli
from skillevaluator.inference.types import EmptyLLMResponseError, LLMClientRefusedError

if TYPE_CHECKING:
    from skillevaluator.provider_config import ProviderConfig

CHAT_COMPLETIONS_PATH = "/v1/chat/completions"
MODELS_PATH = "/v1/models"
HEALTH_PATH = "/healthz"
# Judge prompts carry run evidence; Tier 3 caps one case's evidence at 300 KB.
MAX_REQUEST_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_CONCURRENCY = 4
DEFAULT_TURN_TIMEOUT_SEC = 600.0
_SYSTEM_ROLES = frozenset({"system", "developer"})
_TURN_ROLES = frozenset({"user", "assistant"})


class BridgeRequestError(ValueError):
    """A client request the bridge rejects with an OpenAI-style error body."""

    def __init__(self, status: int, message: str, *, code: str = "invalid_request_error", param: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.param = param


@dataclass(frozen=True)
class BridgeSettings:
    """What one bridge process serves."""

    provider: ProviderConfig
    token: str
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY
    turn_timeout: float = DEFAULT_TURN_TIMEOUT_SEC


def _text_content(content: object, index: int) -> str:
    """Return a message's text; content parts other than text are rejected."""
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, list):
        texts = []
        for part in content:
            if not isinstance(part, Mapping) or part.get("type") != "text" or not isinstance(part.get("text"), str):
                raise BridgeRequestError(400, "Only text content parts are supported.", param=f"messages[{index}]")
            texts.append(part["text"])
        return "".join(texts)
    raise BridgeRequestError(400, "Message content must be a string or text parts.", param=f"messages[{index}]")


def parse_chat_request(payload: object) -> tuple[str | None, list[dict[str, str]], dict[str, Any] | None, bool]:
    """Return ``(system_prompt, turns, response_schema, stream)`` from a Chat Completions body."""
    if not isinstance(payload, Mapping):
        raise BridgeRequestError(400, "Request body must be a JSON object.")
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BridgeRequestError(400, "messages must be a non-empty array.", param="messages")
    if payload.get("tools") and payload.get("tool_choice") != "none":
        raise BridgeRequestError(400, "Tool calls are not supported by the subscription bridge.", param="tools")
    n = payload.get("n", 1)
    if n not in (1, None):
        raise BridgeRequestError(400, "Only n=1 is supported.", param="n")

    system_parts: list[str] = []
    turns: list[dict[str, str]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise BridgeRequestError(400, "Each message must be an object.", param=f"messages[{index}]")
        role = message.get("role")
        text = _text_content(message.get("content"), index)
        if role in _SYSTEM_ROLES:
            if turns:
                raise BridgeRequestError(400, "System messages must come first.", param=f"messages[{index}]")
            system_parts.append(text)
        elif role in _TURN_ROLES:
            turns.append({"role": str(role), "content": text})
        else:
            raise BridgeRequestError(400, f"Unsupported message role: {role!r}.", param=f"messages[{index}].role")
    if not turns or turns[-1]["role"] != "user":
        raise BridgeRequestError(400, "The last message must be a user message.", param="messages")

    schema: dict[str, Any] | None = None
    response_format = payload.get("response_format")
    if isinstance(response_format, Mapping) and response_format.get("type") == "json_schema":
        spec = response_format.get("json_schema")
        candidate = spec.get("schema") if isinstance(spec, Mapping) else None
        if not isinstance(candidate, Mapping):
            raise BridgeRequestError(400, "json_schema.schema must be an object.", param="response_format")
        schema = dict(candidate)
    elif isinstance(response_format, Mapping) and response_format.get("type") not in (None, "text", "json_object"):
        raise BridgeRequestError(400, "Unsupported response_format type.", param="response_format")

    system_prompt = "\n\n".join(part for part in system_parts if part) or None
    return system_prompt, turns, schema, payload.get("stream") is True


def _completion_body(content: str, model: str, finish_reason: str) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{secrets.token_hex(12)}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}],
        # The CLIs do not report per-request token counts in a comparable form.
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


def _stream_chunks(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the completion as Chat Completions stream chunks (one content delta)."""
    choice = body["choices"][0]
    base = {"id": body["id"], "object": "chat.completion.chunk", "created": body["created"], "model": body["model"]}
    return [
        {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": choice["message"]["content"]}}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}]},
    ]


class SubscriptionBridgeServer(ThreadingHTTPServer):
    """HTTP server that holds the bridge settings and bounds concurrent CLI turns."""

    daemon_threads = True

    def __init__(self, address: tuple[str, int], settings: BridgeSettings) -> None:
        self.settings = settings
        self.turns = threading.BoundedSemaphore(settings.max_concurrency)
        super().__init__(address, SubscriptionBridgeHandler)


class SubscriptionBridgeHandler(BaseHTTPRequestHandler):
    """Serve the OpenAI-compatible subset the evaluator, judge and SkillSpector use."""

    server: SubscriptionBridgeServer
    protocol_version = "HTTP/1.1"
    # Seconds a client may stay idle on the socket (reading the request line,
    # headers or body), so a stalled connection does not hold a thread.
    timeout = 30
    server_version = "SkillEvaluatorSubscriptionBridge"
    sys_version = ""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - BaseHTTPRequestHandler signature
        # Request lines only; bodies and headers (the bearer token) are never logged.
        super().log_message(format, *args)

    def _send_json(self, status: int, body: Mapping[str, Any], headers: Mapping[str, str] | None = None) -> None:
        data = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def _send_error(self, error: BridgeRequestError) -> None:
        body = {"error": {"message": str(error), "type": error.code, "code": error.code, "param": error.param}}
        self._send_json(error.status, body)

    def _authorized(self) -> bool:
        header = self.headers.get("Authorization", "")
        scheme, _, token = header.partition(" ")
        expected = self.server.settings.token
        return scheme.lower() == "bearer" and hmac.compare_digest(token.strip().encode(), expected.encode())

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == HEALTH_PATH:
            self._send_json(200, {"status": "ok"})
            return
        if not self._authorized():
            self._send_error(BridgeRequestError(401, "Missing or invalid bridge token.", code="invalid_api_key"))
            return
        if path in (MODELS_PATH, MODELS_PATH + "/"):
            config = self.server.settings.provider
            model = {"id": config.model, "object": "model", "created": 0, "owned_by": config.provider}
            self._send_json(200, {"object": "list", "data": [model]})
            return
        self._send_error(BridgeRequestError(404, "Not found.", code="not_found"))

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if not self._authorized():
            self._discard_body()
            self._send_error(BridgeRequestError(401, "Missing or invalid bridge token.", code="invalid_api_key"))
            return
        if path not in (CHAT_COMPLETIONS_PATH, "/chat/completions"):
            self._discard_body()
            self._send_error(BridgeRequestError(404, "Not found.", code="not_found"))
            return
        try:
            payload = self._read_json()
            system_prompt, turns, schema, stream = parse_chat_request(payload)
            body = self._complete(system_prompt, turns, schema)
        except BridgeRequestError as exc:
            self._send_error(exc)
            return
        if stream:
            self._send_stream(body)
        else:
            self._send_json(200, body)

    def _discard_body(self) -> None:
        length = self._content_length()
        if length is not None and 0 < length <= MAX_REQUEST_BYTES:
            self.rfile.read(length)
        else:
            self.close_connection = True

    def _content_length(self) -> int | None:
        raw = self.headers.get("Content-Length")
        try:
            return int(raw) if raw is not None else None
        except ValueError:
            return None

    def _read_json(self) -> object:
        length = self._content_length()
        if length is None:
            self.close_connection = True
            raise BridgeRequestError(411, "Content-Length is required.")
        if length > MAX_REQUEST_BYTES:
            self.close_connection = True
            raise BridgeRequestError(413, f"Request body exceeds {MAX_REQUEST_BYTES} bytes.")
        try:
            return json.loads(self.rfile.read(length))
        except ValueError as exc:
            raise BridgeRequestError(400, "Request body is not valid JSON.") from exc

    def _complete(self, system_prompt: str | None, turns: list[dict[str, str]], schema: dict[str, Any] | None):
        settings = self.server.settings
        if not self.server.turns.acquire(timeout=settings.turn_timeout):
            raise BridgeRequestError(503, "The bridge is busy; retry later.", code="server_busy")
        try:
            text, model = complete_with_cli(
                settings.provider, system_prompt, turns, response_schema=schema, timeout=settings.turn_timeout
            )
        except LLMClientRefusedError:
            return _completion_body("", settings.provider.model, "content_filter")
        except TimeoutError as exc:
            raise BridgeRequestError(504, "The CLI did not answer in time.", code="timeout") from exc
        except EmptyLLMResponseError as exc:
            raise BridgeRequestError(502, "The CLI returned an empty reply.", code="server_error") from exc
        except SubscriptionCLIError as exc:
            status = getattr(exc, "status_code", None)
            code = "rate_limit_exceeded" if status == 429 else "server_error"
            # The CLI error message is bounded and never contains CLI output.
            raise BridgeRequestError(
                status if status in (429, 500, 502, 503, 529) else 502, str(exc), code=code
            ) from exc
        finally:
            self.server.turns.release()
        return _completion_body(text, model, "stop")

    def _send_stream(self, body: dict[str, Any]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        for chunk in _stream_chunks(body):
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def create_bridge_server(
    provider: ProviderConfig,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    token: str | None = None,
    model: str | None = None,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    turn_timeout: float = DEFAULT_TURN_TIMEOUT_SEC,
) -> SubscriptionBridgeServer:
    """Bind a bridge for ``provider`` (``claude-cli`` or ``codex-cli``); the caller runs ``serve_forever``."""
    if not provider.is_subscription:
        raise ValueError(f"{provider.provider} is not a subscription provider.")
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1.")
    if model:
        provider = replace(provider, model=model, litellm_model=f"{provider.provider}/{model}")
    settings = BridgeSettings(
        provider=provider,
        token=token or secrets.token_urlsafe(32),
        max_concurrency=max_concurrency,
        turn_timeout=turn_timeout,
    )
    return SubscriptionBridgeServer((host, port), settings)
