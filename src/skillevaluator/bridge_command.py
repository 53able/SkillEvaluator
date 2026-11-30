# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``skillevaluator subscription-bridge``: run the OpenAI-compatible subscription bridge."""

from __future__ import annotations

import ipaddress
import os
import secrets
import stat
from pathlib import Path

import click

from skillevaluator.provider_config import ProviderConfigurationError, resolve_llm_provider


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def load_or_create_token(token_file: Path | None) -> tuple[str, bool]:
    """Return ``(token, created)``.

    An existing token file must be private to its owner (no group or other
    permission bits) and non-empty. A missing file is created with mode 0600.
    Without a file, ``SKILL_EVAL_BRIDGE_TOKEN`` or a new random token is used.
    """
    if token_file is None:
        configured = os.environ.get("SKILL_EVAL_BRIDGE_TOKEN", "").strip()
        return (configured, False) if configured else (secrets.token_urlsafe(32), True)
    path = token_file.expanduser()
    if path.exists():
        mode = path.stat().st_mode
        if os.name == "posix" and mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise click.ClickException(f"{path} must not be readable by group or others (chmod 600).")
        token = path.read_text(encoding="utf-8").strip()
        if not token:
            raise click.ClickException(f"{path} is empty.")
        return token, False
    path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(token + "\n")
    return token, True


def run_subscription_bridge(
    *,
    provider_name: str,
    model: str | None,
    host: str,
    port: int,
    token_file: Path | None,
    max_concurrency: int,
    turn_timeout: float,
) -> int:
    """Start the bridge and serve until interrupted; return the exit code."""
    from skillevaluator.inference.subscription_bridge import create_bridge_server

    environment = {name: value for name, value in os.environ.items() if name != "SKILL_EVAL_LLM_MODEL"}
    environment["SKILL_EVAL_LLM_PROVIDER"] = provider_name
    try:
        provider = resolve_llm_provider(environment)
    except ProviderConfigurationError as exc:
        click.echo(f"Error: {exc}", err=True)
        return 1
    token, created = load_or_create_token(token_file)
    if not _is_loopback(host):
        click.echo(
            f"Warning: listening on {host}. Anyone who can reach this address and holds the token "
            "can use your subscription; prefer 127.0.0.1.",
            err=True,
        )
    try:
        server = create_bridge_server(
            provider,
            host=host,
            port=port,
            token=token,
            model=model,
            max_concurrency=max_concurrency,
            turn_timeout=turn_timeout,
        )
    except OSError as exc:
        click.echo(f"Error: could not listen on {host}:{port} ({exc.strerror or exc}).", err=True)
        return 1

    bound_host, bound_port = server.server_address[:2]
    served_model = server.settings.provider.model
    click.echo(f"Subscription bridge: {provider_name} (model {served_model}) on http://{bound_host}:{bound_port}/v1")
    click.echo("Use it from another shell:")
    click.echo("  export SKILL_EVAL_LLM_PROVIDER=openai-compatible")
    click.echo(f"  export SKILL_EVAL_LLM_BASE_URL=http://{bound_host}:{bound_port}/v1")
    click.echo(f"  export SKILL_EVAL_LLM_MODEL={served_model}")
    if token_file is not None:
        click.echo(f'  export SKILL_EVAL_LLM_API_KEY="$(cat {token_file})"')
    elif created:
        click.echo(f"  export SKILL_EVAL_LLM_API_KEY={token}")
    else:
        click.echo('  export SKILL_EVAL_LLM_API_KEY="$SKILL_EVAL_BRIDGE_TOKEN"')
    click.echo("Ctrl+C stops the bridge.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
