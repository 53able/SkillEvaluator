# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tier 3 on subscriptions: agent sign-ins next to an OpenAI-compatible bridge, and the in-sandbox judge URL."""

from __future__ import annotations

import pytest

from skillevaluator.provider_config import CHAT_DEFAULT_ANTHROPIC, CHAT_DEFAULT_OPENAI, ProviderConfig
from skillevaluator.tier3.harbor import runner
from skillevaluator.tier3.harbor.runtime_preflight import (
    CredentialProbeDisposition,
    credential_probe_disposition,
    probe_model,
)

pytest.importorskip("harbor")

BRIDGE = ProviderConfig(
    provider="openai-compatible",
    model="sonnet",
    api_key="bridge-token-value",
    base_url="http://127.0.0.1:8765/v1",
    litellm_model="openai/sonnet",
    credential_env="SKILL_EVAL_LLM_API_KEY",
    base_url_env="SKILL_EVAL_LLM_BASE_URL",
)


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_BASE_URL",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CLAUDE_FORCE_OAUTH",
        "CODEX_AUTH_JSON_PATH",
        "CODEX_FORCE_AUTH_JSON",
        "CLAUDE_CODE_USE_VERTEX",
        runner.CONTAINER_LLM_BASE_URL_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(runner.AGENT_AUTH_ENV, "subscription")


def test_sign_ins_need_the_explicit_opt_in(monkeypatch):
    monkeypatch.delenv(runner.AGENT_AUTH_ENV)
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat01-test-token")
    monkeypatch.setenv("CODEX_FORCE_AUTH_JSON", "1")
    # An exported token alone leaves an existing gateway setup unchanged.
    claude = runner._agent_credentials(provider=BRIDGE, agent="claude-code", env_mode="local")
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in claude
    assert runner._agent_credentials(provider=BRIDGE, agent="codex", env_mode="docker")["OPENAI_API_KEY"] == (
        "bridge-token-value"
    )
    assert runner._model_for_agent("codex", cli_model=None, config_agents={}, provider=BRIDGE)[1] != (
        "subscription agent default"
    )
    assert runner._provider_agent_import_path(BRIDGE, "codex", "docker") == runner._GATEWAY_CODEX_IMPORT_PATH


def test_subscription_sign_ins_are_selected_from_the_host(monkeypatch):
    assert runner._subscription_agent_credentials("claude-code") == {}
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat01-test-token")
    assert runner._subscription_agent_credentials("claude-code") == {
        "CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat01-test-token",
        "CLAUDE_FORCE_OAUTH": "1",
    }
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api")  # an explicit API key keeps the API route
    assert runner._subscription_agent_credentials("claude-code") == {}

    assert runner._subscription_agent_credentials("codex") == {}
    monkeypatch.setenv("CODEX_FORCE_AUTH_JSON", "true")
    assert runner._subscription_agent_credentials("codex") == {"CODEX_FORCE_AUTH_JSON": "1"}
    monkeypatch.setenv("CODEX_AUTH_JSON_PATH", "/secure/auth.json")
    assert runner._subscription_agent_credentials("codex") == {"CODEX_AUTH_JSON_PATH": "/secure/auth.json"}
    assert runner._subscription_agent_credentials("opencode") == {}


def test_bridge_agents_use_sign_ins_instead_of_the_gateway(monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat01-test-token")
    monkeypatch.setenv("CODEX_FORCE_AUTH_JSON", "1")

    claude = runner._agent_credentials(provider=BRIDGE, agent="claude-code", env_mode="docker")
    codex = runner._agent_credentials(provider=BRIDGE, agent="codex", env_mode="docker")

    assert claude == {"CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat01-test-token", "CLAUDE_FORCE_OAUTH": "1"}
    assert codex == {"CODEX_FORCE_AUTH_JSON": "1"}
    for credentials in (claude, codex):
        assert not {"OPENAI_API_KEY", "OPENAI_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL"} & set(credentials)
    # Without a sign-in the gateway route is unchanged.
    monkeypatch.delenv("CODEX_FORCE_AUTH_JSON")
    assert runner._agent_credentials(provider=BRIDGE, agent="codex", env_mode="docker")["OPENAI_API_KEY"] == (
        "bridge-token-value"
    )


def test_sign_ins_need_a_docker_engine_mode(monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat01-test-token")
    with pytest.raises(ValueError, match="--env-mode docker or kata"):
        runner._agent_credentials(provider=BRIDGE, agent="claude-code", env_mode="local")


def test_sign_ins_select_native_models_and_wrappers(monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat01-test-token")
    monkeypatch.setenv("CODEX_FORCE_AUTH_JSON", "1")

    assert runner._model_for_agent("claude-code", cli_model=None, config_agents={}, provider=BRIDGE) == (
        CHAT_DEFAULT_ANTHROPIC,
        "subscription agent default",
    )
    assert runner._model_for_agent("codex", cli_model=None, config_agents={}, provider=BRIDGE) == (
        CHAT_DEFAULT_OPENAI,
        "subscription agent default",
    )
    assert runner._model_for_agent("codex", cli_model="gpt-x", config_agents={}, provider=BRIDGE) == ("gpt-x", "CLI")
    assert runner._provider_agent_import_path(BRIDGE, "claude-code", "docker") is None
    assert runner._provider_agent_import_path(BRIDGE, "codex", "docker") == runner._SUBSCRIPTION_CODEX_IMPORT_PATH


def test_sign_in_routes_are_described_and_not_catalog_verified():
    claude = runner._agent_provider_config(
        evaluator_provider=BRIDGE,
        agent="claude-code",
        model="claude-opus-5-5",
        credentials={"CLAUDE_CODE_OAUTH_TOKEN": "sk-ant-oat01-test-token", "CLAUDE_FORCE_OAUTH": "1"},
        env_mode="docker",
    )
    codex = runner._agent_provider_config(
        evaluator_provider=BRIDGE,
        agent="codex",
        model="openai/gpt-6.1-sol",
        credentials={"CODEX_FORCE_AUTH_JSON": "1"},
        env_mode="docker",
    )
    assert (claude.provider, claude.api_key, claude.credential_env) == ("anthropic", None, "CLAUDE_CODE_OAUTH_TOKEN")
    assert (codex.provider, codex.model, codex.credential_env) == ("openai", "gpt-6.1-sol", "CODEX_AUTH_JSON")
    for provider in (claude, codex):
        probe = probe_model(provider)
        assert probe.ok and not probe.catalog_authoritative
        assert credential_probe_disposition(provider, probe) == CredentialProbeDisposition.DEGRADED


def test_runtime_plan_keeps_sign_ins_out_of_the_task_environment(monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-ant-oat01-test-token")
    plans = runner._resolve_agent_runtime_plan(
        provider=BRIDGE,
        agents=["claude-code"],
        models={"claude-code": CHAT_DEFAULT_ANTHROPIC},
        configured_runtime_env={},
        env_mode="docker",
    )
    plan = plans["claude-code"]
    assert plan.subprocess_env["CLAUDE_CODE_OAUTH_TOKEN"] == "sk-ant-oat01-test-token"
    assert plan.subprocess_env["CLAUDE_FORCE_OAUTH"] == "1"
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in plan.staged_env
    assert "CLAUDE_FORCE_OAUTH" not in plan.staged_env
    assert plan.provider.credential_env == "CLAUDE_CODE_OAUTH_TOKEN"


@pytest.mark.parametrize("name", ["CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_FORCE_OAUTH", "CODEX_AUTH_JSON_PATH"])
def test_skills_cannot_set_sign_in_variables(name):
    with pytest.raises(ValueError, match="operator-owned credential"):
        runner._resolve_agent_runtime_plan(
            provider=BRIDGE,
            agents=["codex"],
            models={"codex": "openai/gpt-6.1-sol"},
            configured_runtime_env={name: "x"},
            env_mode="docker",
        )


def test_container_judge_url_is_separate_from_the_host_url(monkeypatch):
    assert runner.CONTAINER_LLM_BASE_URL_ENV not in runner._provider_environment(BRIDGE)
    monkeypatch.setenv(runner.CONTAINER_LLM_BASE_URL_ENV, "http://host.docker.internal:8765/v1/")
    environment = runner._provider_environment(BRIDGE)
    assert environment["OPENAI_BASE_URL"] == "http://127.0.0.1:8765/v1"
    assert environment[runner.CONTAINER_LLM_BASE_URL_ENV] == "http://host.docker.internal:8765/v1"

    for invalid in ("host.docker.internal:8765", "ftp://x/v1", "http://user:pw@host/v1"):
        monkeypatch.setenv(runner.CONTAINER_LLM_BASE_URL_ENV, invalid)
        with pytest.raises(runner.ProviderConfigurationError):
            runner._provider_environment(BRIDGE)


def test_subscription_codex_hides_the_gateway_route(monkeypatch):
    from skillevaluator.tier3.harbor.local_agents import SkillEvaluatorSubscriptionCodex

    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8765/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "bridge-token-value")
    monkeypatch.setenv("CODEX_FORCE_AUTH_JSON", "1")
    agent = SkillEvaluatorSubscriptionCodex.__new__(SkillEvaluatorSubscriptionCodex)
    agent._extra_env = {"CODEX_API_KEY": "x", "KEEP": "y"}
    agent._resolved_env_vars = {"OPENAI_API_KEY": "projected"}
    sources = agent._env_sources()
    for source in sources:
        assert not {"OPENAI_BASE_URL", "OPENAI_API_KEY", "CODEX_API_KEY"} & set(source)
    assert any(source.get("KEEP") == "y" for source in sources)
    assert any(source.get("CODEX_FORCE_AUTH_JSON") == "1" for source in sources)


def test_subscription_codex_connection_ignores_the_gateway_route(monkeypatch, tmp_path):
    from skillevaluator.tier3.harbor.local_agents import SkillEvaluatorGatewayCodex, SkillEvaluatorSubscriptionCodex

    auth = tmp_path / "auth.json"
    auth.write_text('{"tokens": {}}', encoding="utf-8")
    environment = {
        "OPENAI_BASE_URL": "http://127.0.0.1:8765/v1",
        "OPENAI_API_KEY": "bridge-token-value",
        "CODEX_AUTH_JSON_PATH": str(auth),
    }

    def resolve_env(*names):
        for name in names:
            if name in environment:
                return name, environment[name]
        return None

    subscription = SkillEvaluatorSubscriptionCodex.resolve_model_connection_config("openai/gpt-6.1-sol", resolve_env)
    gateway = SkillEvaluatorGatewayCodex.resolve_model_connection_config("openai/gpt-6.1-sol", resolve_env)
    assert gateway.user_supplied_base_url == "http://127.0.0.1:8765/v1"  # what the wrapper prevents
    assert not subscription.user_supplied_base_url
    assert subscription.api_key is None
    assert "OPENAI_BASE_URL" not in subscription.env and "OPENAI_API_KEY" not in subscription.env


def test_task_verifier_env_resolves_the_judge_url_from_the_container_alias(monkeypatch):
    from skillevaluator.tier3.harbor.adapter import _verifier_env_block

    block = _verifier_env_block(
        {
            "OPENAI_BASE_URL": f"${{{runner.CONTAINER_LLM_BASE_URL_ENV}}}",
            "OPENAI_API_KEY": "${OPENAI_API_KEY}",
        }
    )
    assert f'OPENAI_BASE_URL = "${{{runner.CONTAINER_LLM_BASE_URL_ENV}}}"' in block.splitlines()
    assert 'OPENAI_API_KEY = "${OPENAI_API_KEY}"' in block.splitlines()
    # Only the allowed alias is honoured; other values keep the variable's own name.
    forged = _verifier_env_block({"OPENAI_BASE_URL": "${AWS_SECRET_ACCESS_KEY}", "OPENAI_API_KEY": "${NVIDIA_API_KEY}"})
    assert set(forged.splitlines()) == {
        'OPENAI_BASE_URL = "${OPENAI_BASE_URL}"',
        'OPENAI_API_KEY = "${OPENAI_API_KEY}"',
    }


def test_harbor_parent_environment_carries_the_container_judge_url(monkeypatch):
    monkeypatch.setenv(runner.CONTAINER_LLM_BASE_URL_ENV, "http://host.docker.internal:8765/v1")
    monkeypatch.setenv("CODEX_FORCE_AUTH_JSON", "1")
    plan = runner._resolve_agent_runtime_plan(
        provider=BRIDGE,
        agents=["codex"],
        models={"codex": CHAT_DEFAULT_OPENAI},
        configured_runtime_env={},
        env_mode="docker",
    )["codex"]
    assert plan.subprocess_env[runner.CONTAINER_LLM_BASE_URL_ENV] == "http://host.docker.internal:8765/v1"
    assert plan.subprocess_env["OPENAI_BASE_URL"] == "http://127.0.0.1:8765/v1"
