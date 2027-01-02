import errno
import functools
import inspect
import json
import os
import stat
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Final, NoReturn
from unittest.mock import patch

import click
import pytest
import requests
from click.testing import CliRunner

from litellm.proxy.client.cli.commands.agents import (
    AgentRunError,
    ModelSyncArgs,
    ModelSyncLaunch,
    ModelSyncSkipped,
    _hand_off,
    _replace_process,
    _spawn_and_wait,
    agent_commands,
    agent_launch_args,
    agent_model_sync_env,
    agent_profile,
    build_agent_env,
    codex_model_sync_args,
    copilot_model_sync_env,
    opencode_model_sync_env,
    run_agent,
    verify_proxy_key,
    verify_subscription_key,
    OpencodeLaunch,
    with_opencode_private_server,
)
from litellm.proxy.client.cli.commands.auth import save_token
from litellm.proxy.client.cli.commands.claude_settings import ClaudeSettingsError
from litellm.proxy.client.cli.commands.config import save_config
from litellm.proxy.client.cli.main import cli as lite
from litellm.proxy.common_utils.codex_model_catalog import CODEX_CATALOG_BYTE_LIMIT

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

AGENTS_MODULE = "litellm.proxy.client.cli.commands.agents"
CLAUDE_SETTINGS_MODULE = "litellm.proxy.client.cli.commands.claude_settings"


def _agent_command(name):
    return next(c for c in agent_commands() if c.name == name)


def _default_of(func, param):
    return inspect.signature(func).parameters[param].default


class _FakeResponse:
    def __init__(self, status_code, body=None):
        self.status_code = status_code
        self.content = json.dumps(body).encode() if body is not None else b""

    def json(self):
        return json.loads(self.content)


class _Recorder:
    def __init__(self, returns=None):
        self.returns = returns
        self.calls = []

    def __call__(self, *args):
        self.calls.append(args)
        return self.returns


_STOCK_REASONING_LEVELS = [
    {"effort": "low", "description": "Fast responses with lighter reasoning"},
    {"effort": "medium", "description": "Balances speed and reasoning depth for everyday tasks"},
    {"effort": "high", "description": "Greater reasoning depth for complex problems"},
]

_STOCK_FAST_TIER = {"id": "priority", "name": "Fast", "description": "1.5x speed, increased usage"}

_STOCK_MODELS = {
    "gpt-5.6-terra": {
        "slug": "gpt-5.6-terra",
        "display_name": "GPT-5.6 Terra",
        "description": "Balanced agentic coding model for everyday work.",
        "default_reasoning_level": "medium",
        "supported_reasoning_levels": _STOCK_REASONING_LEVELS,
        "shell_type": "unified_exec",
        "visibility": "list",
        "supported_in_api": True,
        "priority": 7,
        "service_tiers": [_STOCK_FAST_TIER],
        "availability_nux": None,
        "upgrade": None,
        "base_instructions": "You are Codex, a coding agent based on GPT-5.6.",
        "apply_patch_tool_type": "freeform",
        "supports_parallel_tool_calls": True,
        "supports_search_tool": True,
        "tool_mode": "code_mode_only",
        "context_window": 272000,
        "comp_hash": "terra-hash",
    },
    "gpt-5.5": {
        "slug": "gpt-5.5",
        "display_name": "GPT-5.5",
        "description": "Frontier model for complex coding, research, and real-world work.",
        "default_reasoning_level": "medium",
        "supported_reasoning_levels": _STOCK_REASONING_LEVELS,
        "shell_type": "unified_exec",
        "visibility": "list",
        "supported_in_api": True,
        "priority": 12,
        "service_tiers": [_STOCK_FAST_TIER],
        "availability_nux": None,
        "upgrade": None,
        "base_instructions": "You are Codex, a coding agent based on GPT-5.",
        "apply_patch_tool_type": "freeform",
        "supports_parallel_tool_calls": True,
        "context_window": 272000,
        "comp_hash": "gpt-5.5-hash",
    },
    "gpt-5.4": {
        "slug": "gpt-5.4",
        "display_name": "GPT-5.4",
        "description": "Strong model for everyday coding.",
        "default_reasoning_level": "medium",
        "supported_reasoning_levels": _STOCK_REASONING_LEVELS,
        "shell_type": "unified_exec",
        "visibility": "hide",
        "supported_in_api": True,
        "priority": 16,
        "availability_nux": None,
        "upgrade": {
            "model": "gpt-5.6-terra",
            "migration_markdown": "GPT-5.4 is no longer available. Switch to GPT-5.6 Terra to continue.",
            "retirement_at": "2026-08-31T19:00:00Z",
        },
        "base_instructions": "You are Codex, a coding agent based on GPT-5.",
        "apply_patch_tool_type": "freeform",
        "supports_parallel_tool_calls": True,
        "context_window": 272000,
        "comp_hash": "gpt-5.4-hash",
    },
    "codex-auto-review": {
        "slug": "codex-auto-review",
        "display_name": "Codex Auto Review",
        "description": None,
        "supported_reasoning_levels": [],
        "shell_type": "unified_exec",
        "visibility": "hide",
        "supported_in_api": False,
        "priority": 43,
        "availability_nux": None,
        "upgrade": None,
        "base_instructions": "You are Codex, reviewing a change.",
        "apply_patch_tool_type": None,
        "supports_parallel_tool_calls": True,
        "context_window": 272000,
        "comp_hash": "review-hash",
    },
}

_STOCK_CATALOG = json.dumps({"models": list(_STOCK_MODELS.values())})


def _generic_tier(identity: str) -> dict[str, str]:
    return {"id": identity, "name": identity.capitalize(), "description": f"Sends service_tier={identity} upstream"}


class _FakeRun:
    """A `codex` that prints `stock` from a bare `debug models`, `version` from `--version`, and answers a
    catalog override with `returncode`.

    `stock=None` is a Codex with no `debug models` at all: every call answers with `returncode` and `stderr`.
    `version=None` is a `--version` that fails, an exception one that cannot run.
    """

    def __init__(self, returncode=0, stderr="", stock=_STOCK_CATALOG, version="codex-cli 0.165.0"):
        self.returncode = returncode
        self.stderr = stderr
        self.stock = stock
        self.version = version
        self.calls = []

    def __call__(self, args, **kwargs):
        self.calls.append((args, kwargs))
        if self.stock is not None and "--version" in str(args):
            if isinstance(self.version, Exception):
                raise self.version
            if self.version is None:
                return subprocess.CompletedProcess(args, 2, "", "error: unexpected argument '--version'")
            return subprocess.CompletedProcess(args, 0, f"{self.version}\n", "")
        if self.stock is not None and "model_catalog_json=" not in str(args):
            return subprocess.CompletedProcess(args, 0, self.stock, "")
        return subprocess.CompletedProcess(args, self.returncode, "", self.stderr)


def _routed_get(captured, listing, groups, model_info=None, served=None):
    """A proxy answering /model_group/info with `groups` (or `groups` as the status it fails with),
    /v1/model/info with `model_info` and its Codex catalog at /v1/models?client_version=... with `served`
    (each raised when it is an exception, the catalog an older proxy's plain listing by default) and any
    other URL with `listing`."""

    def fake_get(url, headers, timeout):
        captured.setdefault("urls", []).append(url)
        captured["headers"] = headers
        if url.endswith("/v1/model/info"):
            if isinstance(model_info, Exception):
                raise model_info
            return model_info if model_info is not None else _FakeResponse(200, {"data": []})
        if "client_version=" in url and served is not None:
            if isinstance(served, Exception):
                raise served
            return served
        if not url.endswith("/model_group/info"):
            return _FakeResponse(200, listing)
        return _FakeResponse(groups) if isinstance(groups, int) else _FakeResponse(200, {"data": list(groups)})

    return fake_get


class _FakeJsonResponse:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


PROXY: Final = "http://localhost:4000"
OTHER_PROXY: Final = "https://other-proxy.example.com"
LITE_HELPER: Final = f"/usr/local/bin/lite --base-url {PROXY} auth print-token"


def _overlay_writer(tmp_path):
    def write(name, text, environ):
        target = tmp_path / "overlay.json"
        target.write_text(text)
        return target

    return write


def _overlay(args):
    return json.loads(Path(args[2]).read_text())


def _codex_config(args):
    assert set(args[0::2]) == {"-c"}
    return tomllib.loads("\n".join(args[1::2]))


def _set_codex_key(config: Mapping[str, object], keys: Sequence[str], value: object) -> Mapping[str, object]:
    head, *rest = keys
    if not rest:
        return {**config, head: value}
    nested: Final = config.get(head, {})
    assert isinstance(nested, Mapping)
    return {**config, head: _set_codex_key(nested, rest, value)}


def _with_codex_override(config: Mapping[str, object], override: str) -> Mapping[str, object]:
    path, value = override.split("=", 1)
    return _set_codex_key(config, path.split("."), tomllib.loads(f"value = {value}")["value"])


def _codex_config_over(user_config_toml: str, args: Sequence[str]) -> Mapping[str, object]:
    assert set(args[0::2]) == {"-c"}
    return functools.reduce(_with_codex_override, args[1::2], tomllib.loads(user_config_toml))


class TestAgentProfile:
    def test_claude_is_anthropic(self):
        name, profiles = agent_profile("claude")
        assert name == "Claude Code"
        assert profiles == frozenset({"anthropic"})

    def test_claude_full_path_uses_basename(self):
        name, profiles = agent_profile("/usr/local/bin/claude")
        assert name == "Claude Code"
        assert profiles == frozenset({"anthropic"})

    def test_codex_and_opencode_are_openai(self):
        assert agent_profile("codex") == ("Codex", frozenset({"openai"}))
        assert agent_profile("opencode") == ("OpenCode", frozenset({"openai"}))

    def test_pi_is_litellm(self):
        assert agent_profile("pi") == ("pi", frozenset({"litellm"}))

    def test_copilot_has_its_own_profile(self):
        assert agent_profile("/usr/local/bin/copilot") == ("Copilot CLI", frozenset({"copilot"}))

    def test_unknown_command_gets_both_profiles(self):
        name, profiles = agent_profile("mytool")
        assert name == "mytool"
        assert profiles == frozenset({"anthropic", "openai"})


class TestBuildAgentEnv:
    def test_anthropic_profile_uses_bare_root_and_bearer(self):
        env = build_agent_env({}, "http://localhost:4000/", "sk-key", frozenset({"anthropic"}))
        assert env["ANTHROPIC_BASE_URL"] == "http://localhost:4000"
        assert env["ANTHROPIC_AUTH_TOKEN"] == "sk-key"
        assert env["ENABLE_TOOL_SEARCH"] == "true"
        assert env["CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY"] == "1"
        assert "OPENAI_BASE_URL" not in env
        assert "OPENAI_API_KEY" not in env

    def test_anthropic_profile_preserves_existing_gateway_model_discovery(self):
        env = build_agent_env(
            {"CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY": "0"},
            "http://localhost:4000",
            "sk-key",
            frozenset({"anthropic"}),
        )
        assert env["CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY"] == "0"

    def test_anthropic_profile_preserves_existing_tool_search(self):
        env = build_agent_env(
            {"ENABLE_TOOL_SEARCH": "false"},
            "http://localhost:4000",
            "sk-key",
            frozenset({"anthropic"}),
        )
        assert env["ENABLE_TOOL_SEARCH"] == "false"

    def test_anthropic_profile_drops_existing_api_key(self):
        env = build_agent_env(
            {"ANTHROPIC_API_KEY": "real-key"},
            "http://localhost:4000",
            "sk-key",
            frozenset({"anthropic"}),
        )
        assert "ANTHROPIC_API_KEY" not in env

    def test_openai_profile_appends_v1(self):
        env = build_agent_env({}, "http://localhost:4000/", "sk-key", frozenset({"openai"}))
        assert env["OPENAI_BASE_URL"] == "http://localhost:4000/v1"
        assert env["OPENAI_API_KEY"] == "sk-key"
        assert "LITELLM_PROXY_API_KEY" not in env
        assert "ANTHROPIC_BASE_URL" not in env
        assert "ENABLE_TOOL_SEARCH" not in env
        assert "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY" not in env

    def test_both_profiles_set_everything(self):
        env = build_agent_env({}, "http://localhost:4000", "sk-key", frozenset({"anthropic", "openai"}))
        assert env["ANTHROPIC_BASE_URL"] == "http://localhost:4000"
        assert env["OPENAI_BASE_URL"] == "http://localhost:4000/v1"
        assert env["ANTHROPIC_AUTH_TOKEN"] == "sk-key"
        assert env["OPENAI_API_KEY"] == "sk-key"
        assert env["ENABLE_TOOL_SEARCH"] == "true"

    def test_litellm_profile_exports_only_the_proxy_key(self):
        env = build_agent_env({}, "http://localhost:4000/", "sk-key", frozenset({"litellm"}))
        assert env["LITELLM_PROXY_API_KEY"] == "sk-key"
        assert "ANTHROPIC_BASE_URL" not in env
        assert "OPENAI_BASE_URL" not in env
        assert "OPENAI_API_KEY" not in env

    def test_copilot_profile_points_its_provider_at_the_proxy_chat_completions_route(self):
        env = build_agent_env({}, "http://localhost:4000/", "<API_KEY>", frozenset({"copilot"}))
        assert env == {
            "COPILOT_PROVIDER_TYPE": "openai",
            "COPILOT_PROVIDER_BASE_URL": "http://localhost:4000/v1",
            "COPILOT_PROVIDER_API_KEY": "<API_KEY>",
            "COPILOT_PROVIDER_BEARER_TOKEN": "<API_KEY>",
        }

    def test_copilot_profile_keeps_a_requested_anthropic_wire_on_the_proxy_root(self):
        env = build_agent_env(
            {"COPILOT_PROVIDER_TYPE": "anthropic"}, "http://localhost:4000/", "<API_KEY>", frozenset({"copilot"})
        )
        assert env["COPILOT_PROVIDER_TYPE"] == "anthropic"
        assert env["COPILOT_PROVIDER_BASE_URL"] == "http://localhost:4000"

    @pytest.mark.parametrize("provider_type", ["azure", "google", ""])
    def test_copilot_profile_replaces_a_provider_type_the_proxy_does_not_serve(self, provider_type):
        env = build_agent_env(
            {"COPILOT_PROVIDER_TYPE": provider_type}, "http://localhost:4000", "<API_KEY>", frozenset({"copilot"})
        )
        assert env["COPILOT_PROVIDER_TYPE"] == "openai"
        assert env["COPILOT_PROVIDER_BASE_URL"] == "http://localhost:4000/v1"

    def test_copilot_profile_drops_inherited_settings_that_would_bypass_the_proxy_or_its_key(self):
        base = {
            "COPILOT_PROVIDER_BASE_URL": "https://elsewhere.example.com/v1",
            "COPILOT_PROVIDER_API_KEY": "other-key",
            "COPILOT_PROVIDER_BEARER_TOKEN": "other-token",
            "COPILOT_PROVIDER_API_KEY_COMMAND": "print-other-key",
            "COPILOT_PROVIDERS_CONFIG": "/home/me/providers.json",
            "COPILOT_PROVIDER_WIRE_API": "responses",
            "COPILOT_MODEL": "my-model",
        }
        env = build_agent_env(base, "http://localhost:4000", "<API_KEY>", frozenset({"copilot"}))
        assert env == {
            "COPILOT_PROVIDER_TYPE": "openai",
            "COPILOT_PROVIDER_BASE_URL": "http://localhost:4000/v1",
            "COPILOT_PROVIDER_API_KEY": "<API_KEY>",
            "COPILOT_PROVIDER_BEARER_TOKEN": "<API_KEY>",
            "COPILOT_PROVIDER_WIRE_API": "responses",
            "COPILOT_MODEL": "my-model",
        }

    def test_preserves_unrelated_env_and_does_not_mutate_input(self):
        base = {"PATH": "/usr/bin", "ANTHROPIC_API_KEY": "real-key"}
        env = build_agent_env(base, "http://localhost:4000", "sk-key", frozenset({"anthropic"}))
        assert env["PATH"] == "/usr/bin"
        assert base == {"PATH": "/usr/bin", "ANTHROPIC_API_KEY": "real-key"}

    def test_subscription_sends_the_key_in_a_header_and_sets_no_credential(self):
        env = build_agent_env({}, "http://localhost:4000/", "sk-key", frozenset({"anthropic"}), subscription=True)
        assert env["ANTHROPIC_BASE_URL"] == "http://localhost:4000"
        assert env["ANTHROPIC_CUSTOM_HEADERS"] == "x-litellm-api-key: Bearer sk-key"
        assert "ANTHROPIC_AUTH_TOKEN" not in env
        assert "ANTHROPIC_API_KEY" not in env

    def test_subscription_clears_inherited_credentials(self):
        base = {"ANTHROPIC_AUTH_TOKEN": "stale-token", "ANTHROPIC_API_KEY": "real-key"}
        env = build_agent_env(base, "http://localhost:4000", "sk-key", frozenset({"anthropic"}), subscription=True)
        assert "ANTHROPIC_AUTH_TOKEN" not in env
        assert "ANTHROPIC_API_KEY" not in env
        assert base == {"ANTHROPIC_AUTH_TOKEN": "stale-token", "ANTHROPIC_API_KEY": "real-key"}

    def test_subscription_keeps_the_users_other_custom_headers(self):
        env = build_agent_env(
            {"ANTHROPIC_CUSTOM_HEADERS": "x-team: blue\n\nx-trace: 1\n"},
            "http://localhost:4000",
            "sk-key",
            frozenset({"anthropic"}),
            subscription=True,
        )
        assert env["ANTHROPIC_CUSTOM_HEADERS"].splitlines() == [
            "x-team: blue",
            "x-trace: 1",
            "x-litellm-api-key: Bearer sk-key",
        ]

    def test_subscription_replaces_a_stale_litellm_key_header_whatever_its_case(self):
        env = build_agent_env(
            {"ANTHROPIC_CUSTOM_HEADERS": "X-LiteLLM-Api-Key: Bearer old\nx-team: blue"},
            "http://localhost:4000",
            "sk-new",
            frozenset({"anthropic"}),
            subscription=True,
        )
        assert env["ANTHROPIC_CUSTOM_HEADERS"].splitlines() == ["x-team: blue", "x-litellm-api-key: Bearer sk-new"]

    def test_subscription_routes_openai_agents_without_offering_the_key_as_an_openai_credential(self):
        env = build_agent_env({}, "http://localhost:4000/", "sk-key", frozenset({"openai"}), subscription=True)
        assert "OPENAI_BASE_URL" not in env
        assert env["LITELLM_PROXY_API_KEY"] == "sk-key"
        assert "OPENAI_API_KEY" not in env
        assert "ANTHROPIC_CUSTOM_HEADERS" not in env

    def test_subscription_leaves_the_users_own_openai_key_and_base_url_as_they_were(self):
        base = {"OPENAI_API_KEY": "sk-users-openai", "OPENAI_BASE_URL": "https://api.openai.com/v1"}
        env = build_agent_env(base, "http://localhost:4000", "sk-key", frozenset({"openai"}), subscription=True)
        assert env["OPENAI_API_KEY"] == "sk-users-openai"
        assert env["OPENAI_BASE_URL"] == "https://api.openai.com/v1"
        assert env["LITELLM_PROXY_API_KEY"] == "sk-key"
        assert base == {"OPENAI_API_KEY": "sk-users-openai", "OPENAI_BASE_URL": "https://api.openai.com/v1"}

    def test_default_mode_does_not_touch_custom_headers(self):
        env = build_agent_env(
            {"ANTHROPIC_CUSTOM_HEADERS": "x-team: blue"}, "http://localhost:4000", "sk-key", frozenset({"anthropic"})
        )
        assert env["ANTHROPIC_CUSTOM_HEADERS"] == "x-team: blue"


class TestAgentLaunchArgs:
    def test_claude_and_opencode_get_no_extra_args(self):
        assert agent_launch_args("claude", "http://localhost:4000") == []
        assert agent_launch_args("opencode", "http://localhost:4000") == []

    def test_unknown_agent_gets_no_extra_args(self):
        assert agent_launch_args("mytool", "http://localhost:4000") == []

    def test_codex_points_provider_at_proxy_over_http(self):
        args = agent_launch_args("codex", "http://localhost:4000/")
        joined = " ".join(args)
        assert 'model_provider="litellm"' in args
        assert 'model_providers.litellm.base_url="http://localhost:4000/v1"' in args
        assert 'model_providers.litellm.env_key="OPENAI_API_KEY"' in args
        assert 'model_providers.litellm.wire_api="responses"' in args
        assert "model_providers.litellm.supports_websockets=false" in args
        assert "model_providers.litellm.requires_openai_auth=false" in args
        assert "model_providers.litellm.http_headers={}" in args
        assert joined.count("-c") == 8

    def test_codex_uses_basename(self):
        assert agent_launch_args("/usr/local/bin/codex", "http://localhost:4000") == (
            agent_launch_args("codex", "http://localhost:4000")
        )

    def test_codex_default_provider_reads_the_key_from_openai_api_key(self):
        assert _codex_config(agent_launch_args("codex", "http://localhost:4000/")) == {
            "model_provider": "litellm",
            "model_providers": {
                "litellm": {
                    "name": "LiteLLM proxy",
                    "base_url": "http://localhost:4000/v1",
                    "wire_api": "responses",
                    "supports_websockets": False,
                    "requires_openai_auth": False,
                    "env_key": "OPENAI_API_KEY",
                    "http_headers": {},
                }
            },
        }

    def test_codex_subscription_provider_keeps_the_chatgpt_login_and_sends_the_key_in_the_litellm_header(self):
        assert _codex_config(
            agent_launch_args("/usr/local/bin/codex", "http://localhost:4000/", subscription=True)
        ) == {
            "model_provider": "lite_subscription",
            "model_providers": {
                "lite_subscription": {
                    "name": "LiteLLM proxy",
                    "base_url": "http://localhost:4000/v1",
                    "wire_api": "responses",
                    "supports_websockets": False,
                    "requires_openai_auth": True,
                    "env_http_headers": {"x-litellm-api-key": "LITELLM_PROXY_API_KEY"},
                    "http_headers": {},
                }
            },
        }

    def test_codex_subscription_leaves_the_cookbook_provider_table_out_of_the_launch(self):
        user_config = """
model_provider = "litellm_subscription"

[model_providers.litellm_subscription]
name = "LiteLLM subscription"
base_url = "https://litellm.example.com/v1"
wire_api = "responses"
requires_openai_auth = true
env_key = "OPENAI_API_KEY"
http_headers = { "x-team" = "qa" }
"""
        config = _codex_config_over(
            user_config, agent_launch_args("codex", "http://localhost:4000/", subscription=True)
        )
        launched = config["model_providers"][config["model_provider"]]
        assert "env_key" not in launched
        assert launched["requires_openai_auth"] is True
        assert launched["base_url"] == "http://localhost:4000/v1"
        assert (
            config["model_providers"]["litellm_subscription"]
            == tomllib.loads(user_config)["model_providers"]["litellm_subscription"]
        )

    @pytest.mark.parametrize("agent", ["claude", "opencode", "pi", "mytool"])
    def test_subscription_adds_no_args_for_agents_without_a_proxy_provider(self, agent):
        assert agent_launch_args(agent, "http://localhost:4000", subscription=True) == []

    def test_pi_gets_no_static_args(self):
        assert agent_launch_args("pi", "http://localhost:4000") == []


class TestVerifyProxyKey:
    def test_ok_status_passes_and_uses_models_endpoint(self):
        captured = {}

        def fake_get(url, headers, timeout):
            captured["url"] = url
            captured["headers"] = headers
            return _FakeResponse(200)

        verify_proxy_key("http://localhost:4000/", "sk-key", get=fake_get)

        assert captured["url"] == "http://localhost:4000/v1/models"
        assert captured["headers"] == {"Authorization": "Bearer sk-key"}

    @pytest.mark.parametrize("status", [401, 403])
    def test_rejected_key_raises(self, status):
        with pytest.raises(AgentRunError, match="rejected your key"):
            verify_proxy_key(
                "http://localhost:4000",
                "sk-key",
                get=lambda *a, **k: _FakeResponse(status),
            )

    def test_unreachable_proxy_raises(self):
        def boom(*a, **k):
            raise requests.ConnectionError("refused")

        with pytest.raises(AgentRunError, match="Could not reach"):
            verify_proxy_key("http://localhost:4000", "sk-key", get=boom)

    def test_other_non_2xx_is_tolerated(self):
        verify_proxy_key(
            "http://localhost:4000",
            "sk-key",
            get=lambda *a, **k: _FakeResponse(500),
        )

    def test_key_header_moves_the_bearer_off_authorization(self):
        captured = {}

        def fake_get(url, headers, timeout):
            captured["headers"] = headers
            return _FakeResponse(200)

        verify_proxy_key("http://localhost:4000", "sk-key", get=fake_get, key_header="x-litellm-api-key")

        assert captured["headers"] == {"x-litellm-api-key": "Bearer sk-key"}

    def test_subscription_probe_sends_the_key_only_in_the_litellm_header(self):
        captured = {}

        def fake_get(url, headers, timeout):
            captured["headers"] = headers
            return _FakeResponse(200)

        verify_subscription_key("http://localhost:4000", "sk-key", get=fake_get)

        assert captured["headers"] == {"x-litellm-api-key": "Bearer sk-key"}

    def test_subscription_probe_reports_a_rejected_key(self):
        with pytest.raises(AgentRunError, match="rejected your key"):
            verify_subscription_key("http://localhost:4000", "sk-key", get=lambda *a, **k: _FakeResponse(401))


class TestOpencodeModelSync:
    @staticmethod
    def _listing(*models):
        return {"object": "list", "data": list(models)}

    def _sync(
        self,
        listing,
        base_env=None,
        base_url="http://localhost:4000/",
        groups=(),
        resolved_config="{}",
        version="opencode v2.6.7\n",
        returncode=0,
    ):
        captured = {}

        def run(command, **kwargs):
            if tuple(command) == ("opencode", "--version"):
                return subprocess.CompletedProcess(command, 0, stdout=version, stderr="")
            captured["command"] = tuple(command)
            kwargs["stdout"].write(resolved_config if isinstance(resolved_config, bytes) else resolved_config.encode())
            return subprocess.CompletedProcess(command, returncode)

        env = opencode_model_sync_env(
            base_env if base_env is not None else {},
            base_url,
            "sk-key",
            get=_routed_get(captured, listing, groups),
            run=run,
        )
        return captured, env

    def test_the_unrestricted_access_label_is_not_offered_as_a_model(self):
        _, env = self._sync(self._listing({"id": "all-proxy-models"}, {"id": "gpt-5.5", "mode": "chat"}))
        config = json.loads(env["OPENCODE_CONFIG_CONTENT"])
        assert list(config["provider"]["litellm"]["models"]) == ["gpt-5.5"]

    def test_declares_proxy_as_litellm_provider_with_listed_models(self):
        listing = self._listing(
            {"id": "gpt-5.5", "object": "model", "created": 1, "owned_by": "openai", "mode": "chat"},
            {"id": "claude-opus-4-7", "object": "model", "created": 1, "owned_by": "openai"},
        )
        captured, env = self._sync(listing, groups=({"model_group": "gpt-5.5", "supported_reasoning_efforts": None},))

        assert captured["urls"] == ["http://localhost:4000/v1/models", "http://localhost:4000/model_group/info"]
        assert captured["headers"] == {"Authorization": "Bearer sk-key"}
        config = json.loads(env["OPENCODE_CONFIG_CONTENT"])
        provider = config["provider"]["litellm"]
        assert provider["npm"] == "@ai-sdk/openai-compatible"
        assert provider["name"] == "LiteLLM"
        assert provider["options"] == {
            "baseURL": "http://localhost:4000/v1",
            "apiKey": "{env:OPENAI_API_KEY}",
        }
        assert provider["models"] == {
            "gpt-5.5": {"name": "gpt-5.5"},
            "claude-opus-4-7": {"name": "claude-opus-4-7"},
        }
        assert "sk-key" not in env["OPENCODE_CONFIG_CONTENT"]

    def test_token_limits_become_opencode_limits(self):
        listing = self._listing(
            {
                "id": "gpt-5.5",
                "object": "model",
                "created": 1,
                "owned_by": "openai",
                "max_input_tokens": 400000,
                "max_output_tokens": 128000,
            },
            {"id": "half", "object": "model", "created": 1, "owned_by": "openai", "max_input_tokens": 8192},
        )
        _, env = self._sync(listing)
        models = json.loads(env["OPENCODE_CONFIG_CONTENT"])["provider"]["litellm"]["models"]
        assert models["gpt-5.5"]["limit"] == {"context": 400000, "output": 128000}
        assert "limit" not in models["half"]

    @pytest.mark.parametrize(
        ("efforts", "reasoning"),
        [
            (
                ["low", "high", "max"],
                {
                    "reasoning": True,
                    "reasoning_options": [{"type": "effort", "values": ["low", "high", "max"]}],
                    "variants": {
                        "low": {"reasoningEffort": "low"},
                        "high": {"reasoningEffort": "high"},
                        "max": {"reasoningEffort": "max"},
                    },
                },
            ),
            (
                ["none", "turbo"],
                {
                    "reasoning": True,
                    "reasoning_options": [{"type": "effort", "values": ["none", "turbo"]}],
                    "variants": {"none": {"reasoningEffort": "none"}, "turbo": {"reasoningEffort": "turbo"}},
                },
            ),
            ([], {"variants": {}}),
            (None, {}),
        ],
        ids=["declared", "unknown-names", "non-reasoning", "unknown"],
    )
    def test_model_group_reasoning_efforts_become_exactly_the_opencode_variants(self, efforts, reasoning):
        listing = self._listing(
            {
                "id": "m",
                "object": "model",
                "created": 1,
                "owned_by": "openai",
                "max_input_tokens": 9,
                "max_output_tokens": 3,
            }
        )
        _, env = self._sync(listing, groups=({"model_group": "m", "supported_reasoning_efforts": efforts},))
        models = json.loads(env["OPENCODE_CONFIG_CONTENT"])["provider"]["litellm"]["models"]
        assert models == {"m": {"name": "m", "limit": {"context": 9, "output": 3}, **reasoning}}

    def test_an_unavailable_model_group_info_keeps_the_listing_only_config(self):
        listing = self._listing({"id": "m", "object": "model", "created": 1, "owned_by": "openai"})
        _, failed = self._sync(listing, groups=500)
        _, unknown = self._sync(listing, groups=({"model_group": "m", "supported_reasoning_efforts": None},))
        assert failed == unknown
        assert json.loads(failed["OPENCODE_CONFIG_CONTENT"])["provider"]["litellm"]["models"] == {"m": {"name": "m"}}

    def test_non_chat_models_are_left_out(self):
        listing = self._listing(
            {"id": "chat", "object": "model", "created": 1, "owned_by": "openai", "mode": "chat"},
            {"id": "resp", "object": "model", "created": 1, "owned_by": "openai", "mode": "responses"},
            {"id": "embed", "object": "model", "created": 1, "owned_by": "openai", "mode": "embedding"},
            {"id": "img", "object": "model", "created": 1, "owned_by": "openai", "mode": "image_generation"},
        )
        _, env = self._sync(listing)
        models = json.loads(env["OPENCODE_CONFIG_CONTENT"])["provider"]["litellm"]["models"]
        assert set(models) == {"chat", "resp"}

    @pytest.mark.parametrize(
        "inherited",
        [
            {},
            {"skills": {"paths": ["/opt/skills"]}, "compaction": {"background": False}},
            {"provider": {"mine": {"name": "Mine", "models": {"a": {"name": "a"}}}}, "model": "mine/a"},
            {"providers": {"mine": {"name": "Mine", "models": {"a": {"name": "a"}}}}},
        ],
    )
    def test_existing_config_content_keeps_its_settings_and_gains_the_provider(self, inherited):
        listing = self._listing({"id": "m", "object": "model", "created": 1, "owned_by": "openai"})
        _, alone = self._sync(listing)
        _, merged = self._sync(listing, base_env={"OPENCODE_CONFIG_CONTENT": json.dumps(inherited)})

        generated = json.loads(alone["OPENCODE_CONFIG_CONTENT"])["provider"]["litellm"]
        assert json.loads(merged["OPENCODE_CONFIG_CONTENT"]) == {
            **inherited,
            "provider": {**inherited.get("provider", {}), "litellm": generated},
        }

    def test_non_ascii_file_reference_reaches_opencode_unescaped(self):
        reference = "{file:/home/zoë/clé.txt}"
        inherited = json.dumps({"model": reference}, ensure_ascii=False)
        listing = self._listing({"id": "m", "object": "model", "created": 1, "owned_by": "openai"})
        _, env = self._sync(listing, base_env={"OPENCODE_CONFIG_CONTENT": inherited})
        assert reference in env["OPENCODE_CONFIG_CONTENT"]

    @pytest.mark.parametrize(
        "content",
        [
            "",
            "  ",
            '{"enabled_providers": ["openai"]}',
            '{"disabled_providers": ["litellm"]}',
            '{"username": "\\u007benv:HOME}"}',
            '{"username": "{env\\u003aHOME}"}',
            '{"username": "{env:HOME\\u007d"}',
            '{"compaction": {"reserved": 1e400}}',
        ],
    )
    def test_inline_config_a_rewrite_would_change_or_that_turns_litellm_off_is_left_alone(self, content):
        listing = self._listing({"id": "m", "object": "model", "created": 1, "owned_by": "openai"})
        captured, result = self._sync(listing, base_env={"OPENCODE_CONFIG_CONTENT": content})
        assert isinstance(result, ModelSyncSkipped)
        assert captured == {}

    @pytest.mark.parametrize(
        "resolved_config",
        [
            '{"provider": {"litellm": {"options": {"baseURL": "http://mine/v1"}}}}',
            '[{"type": "document", "info": {}}, {"type": "document", "info": {"providers": {"litellm": {}}}}]',
        ],
    )
    @pytest.mark.parametrize("content", ["{}", '{"skills": {}}'])
    def test_inline_config_beside_the_users_own_litellm_provider_is_left_alone(self, resolved_config, content):
        listing = self._listing({"id": "m", "object": "model", "created": 1, "owned_by": "openai"})
        captured, result = self._sync(
            listing, base_env={"OPENCODE_CONFIG_CONTENT": content}, resolved_config=resolved_config
        )
        assert isinstance(result, ModelSyncSkipped)
        assert captured == {"command": ("opencode", "debug", "config", "--standalone")}

    @pytest.mark.parametrize(
        ("version", "command"),
        [
            ("1.19.6\n", ("opencode", "debug", "config")),
            ("opencode v2.6.7\n", ("opencode", "debug", "config", "--standalone")),
            ("3.0.0\n", ("opencode", "debug", "config", "--standalone")),
            ("", ("opencode", "debug", "config", "--standalone")),
        ],
    )
    def test_config_check_never_starts_the_background_service_the_launch_would_share(self, version, command):
        listing = self._listing({"id": "m", "object": "model", "created": 1, "owned_by": "openai"})
        captured, env = self._sync(listing, base_env={"OPENCODE_CONFIG_CONTENT": "{}"}, version=version)
        assert captured["command"] == command
        assert list(json.loads(env["OPENCODE_CONFIG_CONTENT"])["provider"]) == ["litellm"]

    def test_a_large_non_ascii_config_with_the_users_own_litellm_provider_is_left_alone(self):
        resolved = {
            "agent": {f"助手{i}": {"prompt": "你是一个乐于助人的助手。" * 150} for i in range(60)},
            "provider": {"litellm": {"options": {"baseURL": "http://mine/v1"}}},
        }
        listing = self._listing({"id": "m", "object": "model", "created": 1, "owned_by": "openai"})
        _, result = self._sync(
            listing,
            base_env={"OPENCODE_CONFIG_CONTENT": "{}"},
            resolved_config=json.dumps(resolved, ensure_ascii=False).encode(),
            version="1.19.6\n",
        )
        assert isinstance(result, ModelSyncSkipped)

    @pytest.mark.parametrize(
        ("resolved_config", "returncode"),
        [
            ('{"agent": {"助手": {}}}'.encode()[:-5], 0),
            ('{"provider": {"litellm": {}}}', 1),
        ],
    )
    def test_inline_config_still_gains_the_provider_when_the_config_check_output_is_cut_off_or_failed(
        self, resolved_config, returncode
    ):
        listing = self._listing({"id": "m", "object": "model", "created": 1, "owned_by": "openai"})
        _, env = self._sync(
            listing,
            base_env={"OPENCODE_CONFIG_CONTENT": "{}"},
            resolved_config=resolved_config,
            returncode=returncode,
        )
        assert list(json.loads(env["OPENCODE_CONFIG_CONTENT"])["provider"]) == ["litellm"]

    def test_inline_config_still_gains_the_provider_when_opencode_cannot_print_its_config(self):
        listing = self._listing({"id": "m", "object": "model", "created": 1, "owned_by": "openai"})
        _, env = self._sync(listing, base_env={"OPENCODE_CONFIG_CONTENT": '{"skills": {}}'}, resolved_config="oops")
        assert list(json.loads(env["OPENCODE_CONFIG_CONTENT"])["provider"]) == ["litellm"]

    def test_inline_config_still_gains_the_provider_when_the_config_check_has_no_temporary_storage(self, monkeypatch):
        def no_space(*args, **kwargs):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(tempfile, "TemporaryFile", no_space)
        listing = self._listing({"id": "m", "object": "model", "created": 1, "owned_by": "openai"})
        _, env = self._sync(listing, base_env={"OPENCODE_CONFIG_CONTENT": "{}"})
        assert list(json.loads(env["OPENCODE_CONFIG_CONTENT"])["provider"]) == ["litellm"]

    def test_config_stays_ascii_when_the_launch_environment_cannot_carry_other_text(self, monkeypatch):
        def ascii_only(text):
            return text.encode("ascii")

        monkeypatch.setattr(os, "fsencode", ascii_only)
        listing = self._listing({"id": "m", "object": "model", "created": 1, "owned_by": "openai"})
        _, env = self._sync(listing, base_env={"OPENCODE_CONFIG_CONTENT": '{"username": "caf\\u00e9"}'})
        assert env["OPENCODE_CONFIG_CONTENT"].isascii()
        assert json.loads(env["OPENCODE_CONFIG_CONTENT"])["username"] == "caf\u00e9"

    @pytest.mark.parametrize(
        "content",
        [
            '{"provider": {"litellm": {"name": "secret-value"}}}',
            '{"providers": {"litellm": {"name": "secret-value"}}}',
            '{"model": "secret-value",}',
            '["secret-value"]',
            '{"provider": "secret-value"}',
            '{"providers": ["secret-value"]}',
        ],
    )
    def test_config_content_that_cannot_take_the_provider_is_left_alone(self, content):
        captured, result = self._sync(self._listing(), base_env={"OPENCODE_CONFIG_CONTENT": content})
        assert isinstance(result, ModelSyncSkipped)
        assert "OPENCODE_CONFIG_CONTENT" in result.reason
        assert "secret-value" not in result.reason
        assert captured == {}

    def test_unreachable_proxy_is_reported_not_raised(self):
        def boom(*a, **k):
            raise requests.ConnectionError("refused")

        result = opencode_model_sync_env({}, "http://localhost:4000", "sk-key", get=boom)
        assert isinstance(result, ModelSyncSkipped)
        assert "refused" in result.reason

    def test_non_200_is_reported(self):
        result = opencode_model_sync_env({}, "http://localhost:4000", "sk-key", get=lambda *a, **k: _FakeResponse(500))
        assert isinstance(result, ModelSyncSkipped)
        assert "HTTP 500" in result.reason

    def test_unexpected_body_is_reported(self):
        result = opencode_model_sync_env(
            {}, "http://localhost:4000", "sk-key", get=lambda *a, **k: _FakeResponse(200, {"data": "nope"})
        )
        assert isinstance(result, ModelSyncSkipped)
        assert "unexpected body" in result.reason

    @pytest.mark.parametrize("command", ["claude", "pi", "/usr/bin/claude"])
    def test_only_opencode_and_codex_sync(self, command):
        def boom(*a, **k):
            raise AssertionError("no agent other than opencode or codex should call the proxy")

        assert agent_model_sync_env(command, {}, "http://localhost:4000", "sk-key", False, get=boom) == {}

    def test_skip_verify_keeps_the_launch_offline(self):
        def boom(*a, **k):
            raise AssertionError("--skip-verify must not touch the proxy")

        result = agent_model_sync_env("opencode", {}, "http://localhost:4000", "sk-key", True, get=boom)
        assert isinstance(result, ModelSyncSkipped)
        assert "--skip-verify" in result.reason

    def test_full_path_opencode_syncs(self):
        listing = self._listing({"id": "m", "object": "model", "created": 1, "owned_by": "x"})
        env = agent_model_sync_env(
            "/opt/bin/opencode",
            {},
            "http://localhost:4000",
            "sk-key",
            False,
            get=lambda *a, **k: _FakeResponse(200, listing),
        )
        assert "m" in json.loads(env["OPENCODE_CONFIG_CONTENT"])["provider"]["litellm"]["models"]

    def test_default_http_client_is_requests_get(self):
        assert _default_of(agent_model_sync_env, "get") is requests.get
        assert _default_of(opencode_model_sync_env, "get") is requests.get


_OPENCODE_COMMANDS: Final = frozenset(
    {
        ("run",),
        ("mini",),
        ("models",),
        ("debug", "config"),
        ("debug", "agents"),
        ("debug", "paths"),
        ("auth", "login"),
        ("session", "list"),
        ("machine", "list"),
        ("mcp", "list"),
        ("service", "status"),
        ("service", "stop"),
        ("serve",),
        ("pair",),
        ("acp",),
        ("upgrade",),
    }
)
_OPENCODE_2_4_STANDALONE: Final = _OPENCODE_COMMANDS - {
    ("debug", "paths"),
    ("service", "status"),
    ("service", "stop"),
    ("serve",),
    ("pair",),
    ("acp",),
    ("upgrade",),
}
_OPENCODE_2_1_STANDALONE: Final = _OPENCODE_2_4_STANDALONE - {("debug", "config"), ("debug", "agents"), ("machine", "list")}

_OPENCODE_1_HELP: Final = """opencode [project]

Options:
  --print-logs  print logs to stderr                                   [boolean]
  --port        port to listen on                                       [number]
"""


_OPENCODE_2_4_COLORED_RUN_HELP: Final = (
    "\x1b[1mUSAGE\x1b[0m\n  \x1b[36mopencode run [flags] [<message...>]\x1b[0m\n\n\x1b[1mFLAGS\x1b[0m\n"
    "  \x1b[32m--standalone\x1b[0m    Run with a private server instead of the background service\n"
)


def _opencode_2_help(command: tuple[str, ...], standalone: bool) -> str:
    usage: Final = " ".join(("opencode", *command)) if command else "opencode <subcommand>"
    flag: Final = "  --standalone      Run with a private server instead of the background service\n" if standalone else ""
    return (
        f"USAGE\n  {usage} [flags] [<directory>]\n\nFLAGS\n{flag}"
        "  --print-logs      Print logs to stderr (server logs require --standalone)\n"
    )


class _FakeOpencode:
    def __init__(
        self,
        takes_standalone: frozenset[tuple[str, ...]] = _OPENCODE_2_4_STANDALONE,
        stdout: str | None = None,
        returncode: int = 0,
        error: Exception | None = None,
        service_env: str = "{}",
        service_status: str = "http://127.0.0.1:4096\n",
    ) -> None:
        self.takes_standalone = takes_standalone | {()}
        self.stdout = stdout
        self.returncode = returncode
        self.error = error
        self.service_env = service_env
        self.service_status = service_status
        self.calls: list[tuple[Sequence[str], dict[str, object]]] = []

    def __call__(self, command: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        self.calls.append((command, kwargs))
        if self.error is not None:
            raise self.error
        if tuple(command[1:]) == ("service", "get", "env"):
            return subprocess.CompletedProcess(command, 0, self.service_env, "")
        if tuple(command[1:]) == ("service", "status"):
            return subprocess.CompletedProcess(command, 0, self.service_status, "")
        words: Final = tuple(command[1:-1])
        resolved: Final = next((words[:depth] for depth in (2, 1) if words[:depth] in _OPENCODE_COMMANDS), ())
        stdout: Final = self.stdout if self.stdout is not None else _opencode_2_help(resolved, resolved in self.takes_standalone)
        return subprocess.CompletedProcess(command, self.returncode, stdout, "")


def _private_launch(
    args: Sequence[str],
    run: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    warn: Callable[[str], None] | None = None,
) -> OpencodeLaunch:
    return with_opencode_private_server(
        "/usr/local/bin/opencode",
        args,
        {},
        run=run if run is not None else _FakeOpencode(),
        warn=warn if warn is not None else _unexpected_warning,
    )


def _private_server(
    args: Sequence[str],
    run: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    warn: Callable[[str], None] | None = None,
) -> tuple[str, ...]:
    return _private_launch(args, run=run, warn=warn).args


def _no_private_server(binary: str, args: Sequence[str], env: Mapping[str, str]) -> OpencodeLaunch:
    return OpencodeLaunch(tuple(args), {})


def _unexpected_warning(message: str) -> NoReturn:
    raise AssertionError(f"unexpected warning: {message}")


class TestOpencodePrivateServer:
    @pytest.mark.parametrize(
        ("args", "launched"),
        [
            ([], ["--standalone"]),
            (["-c"], ["--standalone", "-c"]),
            (["-s", "ses_123"], ["--standalone", "-s", "ses_123"]),
            (["--prompt", "service"], ["--standalone", "--prompt", "service"]),
            (["-p", "run"], ["--standalone", "-p", "run"]),
            (["--log-level", "debug"], ["--standalone", "--log-level", "debug"]),
            (["run", "fix the tests"], ["run", "--standalone", "fix the tests"]),
            (
                ["run", "-m", "litellm/claude-sonnet-5-5", "hi"],
                ["run", "--standalone", "-m", "litellm/claude-sonnet-5-5", "hi"],
            ),
            (["models"], ["models", "--standalone"]),
            (["mini"], ["mini", "--standalone"]),
            (["debug", "config"], ["debug", "config", "--standalone"]),
            (["debug", "agents", "--print-logs"], ["debug", "agents", "--standalone", "--print-logs"]),
            (["--log-level", "debug", "run", "hi"], ["--log-level", "debug", "run", "--standalone", "hi"]),
            (["--print-logs", "-s", "ses_123", "mini"], ["--print-logs", "-s", "ses_123", "mini", "--standalone"]),
            (["--log-level", "warn", "debug", "config"], ["--log-level", "warn", "debug", "config", "--standalone"]),
            (["./my-project"], ["--standalone", "./my-project"]),
            (["-c", "--session=ses_123", "./my-project"], ["--standalone", "-c", "--session=ses_123", "./my-project"]),
        ],
    )
    def test_launches_that_read_the_provider_config_get_a_private_server(self, args, launched):
        assert _private_server(args) == tuple(launched)

    @pytest.mark.parametrize(
        ("args", "probed"),
        [
            ([], ()),
            (["-s", "ses_123", "--log-level", "debug"], ()),
            (["run", "fix the tests", "-m", "x"], ("run", "fix the tests")),
            (["run", "-m", "x", "hi"], ("run",)),
            (["--log-level", "warn", "debug", "config"], ("debug", "config")),
        ],
    )
    def test_the_probe_asks_for_the_help_of_the_command_being_launched(self, args, probed):
        run: Final = _FakeOpencode()
        _private_server(args, run=run)
        assert run.calls[0][0] == ("/usr/local/bin/opencode", *probed, "--help")

    def test_a_command_whose_own_help_lacks_the_flag_launches_unchanged(self):
        older: Final = _FakeOpencode(takes_standalone=_OPENCODE_2_1_STANDALONE)
        assert _private_server(["debug", "config"], run=older) == ("debug", "config")
        assert _private_server(["run", "hi"], run=older) == ("run", "--standalone", "hi")

    @pytest.mark.parametrize("service_status", ["http://127.0.0.1:4096\n", "stopped\n"])
    @pytest.mark.parametrize(
        "args",
        [
            ["service", "status"],
            ["--log-level", "warn", "service", "stop"],
            ["serve", "--port", "4096"],
            ["-s", "ses_123", "pair"],
            ["acp"],
            ["upgrade"],
            ["debug", "paths"],
        ],
    )
    def test_commands_whose_help_lacks_the_flag_launch_unchanged(self, args, service_status):
        assert _private_server(args, run=_FakeOpencode(service_status=service_status)) == tuple(args)

    @pytest.mark.parametrize(
        "args",
        [
            ["auth", "login"],
            ["session", "list"],
            ["--log-level", "warn", "mcp", "list"],
        ],
    )
    def test_management_commands_use_a_running_service(self, args):
        assert _private_server(args, run=_FakeOpencode(service_status="http://127.0.0.1:4096\n")) == tuple(args)

    @pytest.mark.parametrize(
        ("args", "launched"),
        [
            (["auth", "login"], ["auth", "login", "--standalone"]),
            (["session", "list"], ["session", "list", "--standalone"]),
            (["--log-level", "warn", "mcp", "list"], ["--log-level", "warn", "mcp", "list", "--standalone"]),
        ],
    )
    def test_management_commands_start_no_shared_service(self, args, launched):
        assert _private_server(args, run=_FakeOpencode(service_status="stopped\n")) == tuple(launched)

    @pytest.mark.parametrize("service_status", ["http://127.0.0.1:4096\n", "stopped\n"])
    @pytest.mark.parametrize("args", [["machine", "list"], ["--log-level", "warn", "machine", "list"]])
    def test_machine_commands_stay_on_the_shared_service_opencode_requires(self, args, service_status):
        assert _private_server(args, run=_FakeOpencode(service_status=service_status)) == tuple(args)

    def test_a_session_launch_gets_a_private_server_while_a_service_runs(self):
        run: Final = _FakeOpencode(service_status="http://127.0.0.1:4096\n")
        assert _private_server(["run", "hi"], run=run) == ("run", "--standalone", "hi")

    def test_a_service_status_that_fails_warns_and_launches_unchanged(self) -> None:
        def status_fails(command: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            if tuple(command[1:]) == ("service", "status"):
                return subprocess.CompletedProcess(command, 1, "", "")
            return _FakeOpencode()(command, **kwargs)

        warnings: Final[list[str]] = []
        assert _private_server(["session", "list"], run=status_fails, warn=warnings.append) == ("session", "list")
        assert len(warnings) == 1
        assert "service is running" in warnings[0]
        assert "exit code 1" in warnings[0]

    @pytest.mark.parametrize(
        "args",
        [
            ["--server", "http://127.0.0.1:4096"],
            ["--server=http://127.0.0.1:4096"],
            ["-c", "--server", "http://127.0.0.1:4096"],
            ["--standalone"],
            ["run", "--standalone", "hi"],
            ["--no-standalone"],
            ["run", "--no-standalone", "hi"],
            ["--no-standalone=true", "models"],
        ],
    )
    def test_a_server_choice_the_user_typed_wins_without_a_probe(self, args):
        run: Final = _FakeOpencode()
        assert _private_server(args, run=run) == tuple(args)
        assert run.calls == []

    @pytest.mark.parametrize("printed", [_OPENCODE_1_HELP, ""])
    def test_opencode_1_launches_unchanged_without_a_warning(self, printed):
        assert _private_server(["run", "hi"], run=_FakeOpencode(stdout=printed)) == ("run", "hi")

    def test_a_help_colored_by_force_color_still_gets_the_flag(self) -> None:
        run: Final = _FakeOpencode(stdout=_OPENCODE_2_4_COLORED_RUN_HELP)
        assert _private_server(["run", "hi"], run=run) == ("run", "--standalone", "hi")

    def test_a_help_listing_the_flag_without_a_readable_usage_line_warns(self) -> None:
        warnings: Final[list[str]] = []
        run: Final = _FakeOpencode(stdout="FLAGS\n  --standalone    Run with a private server\n")
        assert _private_server(["run", "hi"], run=run, warn=warnings.append) == ("run", "hi")
        assert len(warnings) == 1
        assert "USAGE" in warnings[0]

    def test_a_private_server_gets_the_env_set_on_the_service(self) -> None:
        run: Final = _FakeOpencode(service_env='{"ANTHROPIC_API_KEY": "<SERVICE_ANTHROPIC_KEY>"}')
        launch: Final = _private_launch(["run", "hi"], run=run)
        assert launch.args == ("run", "--standalone", "hi")
        assert launch.service_env == {"ANTHROPIC_API_KEY": "<SERVICE_ANTHROPIC_KEY>"}

    def test_a_private_server_keeps_the_launch_state_folder_like_the_service_does(self) -> None:
        run: Final = _FakeOpencode(service_env='{"ANTHROPIC_API_KEY": "<SERVICE_ANTHROPIC_KEY>", "XDG_STATE_HOME": "/srv/state"}')
        assert _private_launch(["run", "hi"], run=run).service_env == {"ANTHROPIC_API_KEY": "<SERVICE_ANTHROPIC_KEY>"}

    @pytest.mark.parametrize(
        ("args", "printed"),
        [
            (["service", "status"], None),
            (["--no-standalone"], None),
            (["run", "hi"], _OPENCODE_1_HELP),
        ],
    )
    def test_a_launch_left_on_the_shared_service_adds_no_service_env(self, args, printed) -> None:
        run: Final = _FakeOpencode(stdout=printed, service_env='{"ANTHROPIC_API_KEY": "<SERVICE_ANTHROPIC_KEY>"}')
        assert _private_launch(args, run=run).service_env == {}

    @pytest.mark.parametrize("printed", ["not json <SERVICE_ANTHROPIC_KEY>", '{"ANTHROPIC_API_KEY": 1}', '["<SERVICE_ANTHROPIC_KEY>"]'])
    def test_an_unreadable_service_env_warns_without_echoing_it_and_still_launches_privately(self, printed) -> None:
        warnings: Final[list[str]] = []
        launch: Final = _private_launch(["models"], run=_FakeOpencode(service_env=printed), warn=warnings.append)
        assert launch == OpencodeLaunch(("models", "--standalone"), {})
        assert len(warnings) == 1
        assert "service set env" in warnings[0]
        assert "<SERVICE_ANTHROPIC_KEY>" not in warnings[0]

    @pytest.mark.parametrize(
        ("run", "reason"),
        [
            (_FakeOpencode(returncode=1), "exit code 1"),
            (_FakeOpencode(error=FileNotFoundError("opencode")), "opencode"),
            (_FakeOpencode(error=subprocess.TimeoutExpired("opencode --help", 10)), "timed out after 10 seconds"),
            (_FakeOpencode(error=UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")), "utf-8"),
        ],
    )
    def test_a_probe_that_fails_warns_and_launches_unchanged(self, run, reason):
        warnings: Final = []
        assert _private_server(["models"], run=run, warn=warnings.append) == ("models",)
        assert len(warnings) == 1
        assert "--standalone" in warnings[0]
        assert reason in warnings[0]

    def test_a_probe_timeout_keeps_the_typed_prompt_out_of_the_warning(self) -> None:
        def time_out(command: Sequence[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            raise subprocess.TimeoutExpired(command, 10)

        warnings: Final[list[str]] = []
        launched: Final = _private_server(["run", "ship the q3 numbers"], run=time_out, warn=warnings.append)
        assert launched == ("run", "ship the q3 numbers")
        assert len(warnings) == 1
        assert "ship the q3 numbers" not in warnings[0]

    def test_the_probe_runs_with_the_launch_env(self):
        run: Final = _FakeOpencode()
        with_opencode_private_server("/usr/local/bin/opencode", [], {"PATH": "/opt/node/bin"}, run=run)
        assert run.calls[0][1]["env"] == {"PATH": "/opt/node/bin"}
        assert run.calls[0][1]["stdin"] is subprocess.DEVNULL

    def test_other_agents_are_never_probed(self):
        run: Final = _FakeOpencode()
        launch: Final = with_opencode_private_server("/usr/local/bin/codex", ["exec", "hi"], {}, run=run)
        assert launch == OpencodeLaunch(("exec", "hi"), {})
        assert run.calls == []

    def test_a_windows_npm_shim_is_probed_through_cmd(self):
        calls: Final = []

        def run(command, **kwargs):
            calls.append(command)
            printed: Final = "{}" if command.endswith('"service" "get" "env""') else _opencode_2_help(("models",), True)
            return subprocess.CompletedProcess(command, 0, printed, "")

        launch: Final = with_opencode_private_server("C:/npm/opencode.cmd", ["models"], {}, run=run, warn=_unexpected_warning)
        assert launch.args == ("models", "--standalone")
        assert isinstance(calls[0], str)
        assert calls[0].startswith("cmd.exe /d /e:on /v:off /s /c ")
        assert "models" in calls[0]
        assert "--help" in calls[0]


def _copilot_at(version):
    def run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, stdout=f"GitHub Copilot CLI {version}.\n", stderr="")

    return run


_COPILOT_CURRENT = _copilot_at("1.0.129")


class TestCopilotModelSync:
    _CHAT_LISTING = {
        "object": "list",
        "data": [
            {"id": "embed", "object": "model", "mode": "embedding"},
            {"id": "first-chat", "object": "model", "mode": "chat", "max_input_tokens": 1000, "max_output_tokens": 100},
            {"id": "second-chat", "object": "model"},
        ],
    }

    @staticmethod
    def _listing(*models):
        return {"object": "list", "data": list(models)}

    @staticmethod
    def _sync(home, listing, env=None, args=(), os_name="posix", cwd=None):
        return copilot_model_sync_env(
            {"COPILOT_HOME": str(home), **(env or {})},
            "http://localhost:4000/",
            "<API_KEY>",
            args,
            get=lambda *a, **k: _FakeResponse(200, listing),
            cwd=lambda: cwd or home,
            os_name=os_name,
            run=_COPILOT_CURRENT,
        )

    @staticmethod
    def _providers_file(home):
        (path,) = home.glob("litellm-providers-*.json")
        return json.loads(path.read_text())

    def test_the_picker_file_lists_the_chat_models_and_the_launch_starts_on_the_first(self, tmp_path):
        captured = {}
        result = copilot_model_sync_env(
            {"COPILOT_HOME": str(tmp_path)},
            "http://localhost:4000/",
            "<API_KEY>",
            get=_routed_get(captured, self._CHAT_LISTING, ()),
            os_name="posix",
            run=_COPILOT_CURRENT,
        )

        (path,) = tmp_path.glob("litellm-providers-*.json")
        assert result == ModelSyncLaunch(
            {"COPILOT_PROVIDERS_CONFIG": str(path), "COPILOT_MODEL": "litellm/first-chat"}, ()
        )
        assert self._providers_file(tmp_path) == {
            "providers": [
                {
                    "name": "litellm",
                    "type": "openai",
                    "baseUrl": "http://localhost:4000/v1",
                    "apiKeyCommand": "printenv COPILOT_PROVIDER_API_KEY",
                }
            ],
            "models": [
                {
                    "id": "first-chat",
                    "provider": "litellm",
                    "maxPromptTokens": 1000,
                    "capabilities": {"limits": {"max_output_tokens": 100, "max_context_window_tokens": 1100}},
                },
                {"id": "second-chat", "provider": "litellm"},
            ],
        }
        assert captured["urls"] == ["http://localhost:4000/v1/models"]
        assert captured["headers"] == {"Authorization": "Bearer <API_KEY>"}

    @pytest.mark.parametrize(
        ("version_output", "exit_code"),
        (
            pytest.param("GitHub Copilot CLI 1.0.100.\n", 0, id="1.0.100"),
            pytest.param("GitHub Copilot CLI 1.0.112.\n", 0, id="1.0.112"),
            pytest.param("no version here\n", 0, id="unreadable"),
            pytest.param("GitHub Copilot CLI 1.0.129.\n", 1, id="version_command_failed"),
        ),
    )
    def test_a_copilot_cli_that_sends_no_key_for_a_picker_file_stays_on_the_environment_provider(
        self, tmp_path, version_output, exit_code
    ):
        result = copilot_model_sync_env(
            {"COPILOT_HOME": str(tmp_path)},
            "http://localhost:4000",
            "<API_KEY>",
            get=lambda *a, **k: _FakeResponse(200, self._CHAT_LISTING),
            os_name="posix",
            run=lambda command, **kwargs: subprocess.CompletedProcess(command, exit_code, stdout=version_output),
        )

        assert result == {"COPILOT_MODEL": "first-chat"}
        assert list(tmp_path.iterdir()) == []

    def test_a_copilot_binary_that_cannot_run_stays_on_the_environment_provider(self, tmp_path):
        def missing(command, **kwargs):
            raise OSError("no such file")

        result = copilot_model_sync_env(
            {"COPILOT_HOME": str(tmp_path)},
            "http://localhost:4000",
            "<API_KEY>",
            get=lambda *a, **k: _FakeResponse(200, self._CHAT_LISTING),
            os_name="posix",
            run=missing,
        )

        assert result == {"COPILOT_MODEL": "first-chat"}

    def test_the_first_copilot_cli_that_runs_the_key_command_gets_the_picker_file(self, tmp_path):
        commands = []

        def run(command, **kwargs):
            commands.append(tuple(command))
            return subprocess.CompletedProcess(command, 0, stdout="GitHub Copilot CLI 1.0.113.\n")

        result = copilot_model_sync_env(
            {"COPILOT_HOME": str(tmp_path)},
            "http://localhost:4000",
            "<API_KEY>",
            ("--no-auto-update", "-p", "hi"),
            binary="/usr/local/bin/copilot",
            get=lambda *a, **k: _FakeResponse(200, self._CHAT_LISTING),
            os_name="posix",
            run=run,
        )

        assert isinstance(result, ModelSyncLaunch)
        assert commands == [("/usr/local/bin/copilot", "--no-auto-update", "--version")]

    def test_the_picker_file_carries_no_output_cap_for_copilot_to_send_as_max_tokens(self, tmp_path):
        listing = self._listing(
            {"id": "mistral-large-4", "mode": "chat", "max_input_tokens": 1048576, "max_output_tokens": 1048576}
        )
        self._sync(tmp_path, listing)

        (model,) = self._providers_file(tmp_path)["models"]
        assert "maxOutputTokens" not in model

    def test_the_picker_file_tells_copilot_the_output_cap_so_it_summarizes_in_time(self, tmp_path):
        listing = self._listing(
            {"id": "capped", "mode": "chat", "max_input_tokens": 200000, "max_output_tokens": 64000},
            {"id": "uncapped", "mode": "chat", "max_input_tokens": 200000},
        )
        self._sync(tmp_path, listing)

        assert self._providers_file(tmp_path)["models"] == [
            {
                "id": "capped",
                "provider": "litellm",
                "maxPromptTokens": 200000,
                "capabilities": {"limits": {"max_output_tokens": 64000, "max_context_window_tokens": 264000}},
            },
            {"id": "uncapped", "provider": "litellm", "maxPromptTokens": 200000},
        ]

    def test_an_output_cap_as_large_as_the_prompt_limit_still_leaves_copilot_room_for_the_prompt(self, tmp_path):
        listing = self._listing(
            {"id": "grok-4.7", "mode": "chat", "max_input_tokens": 500000, "max_output_tokens": 500000}
        )
        self._sync(tmp_path, listing)

        (model,) = self._providers_file(tmp_path)["models"]
        limits = model["capabilities"]["limits"]
        assert limits["max_context_window_tokens"] - limits["max_output_tokens"] == model["maxPromptTokens"] == 500000

    def test_a_model_with_no_prompt_limit_gets_no_output_cap_to_fill_copilots_own_window(self, tmp_path):
        listing = self._listing({"id": "grok-4.7", "mode": "chat", "max_output_tokens": 500000})
        self._sync(tmp_path, listing)

        assert self._providers_file(tmp_path)["models"] == [{"id": "grok-4.7", "provider": "litellm"}]

    def test_the_picker_file_lists_fifty_models_plus_the_one_the_launch_names(self, tmp_path):
        listing = self._listing(
            *({"id": f"model-{n}", "mode": "chat", "max_input_tokens": 1000 + n} for n in range(230))
        )
        result = self._sync(tmp_path, listing, args=("--model", "model-200"))

        assert isinstance(result, ModelSyncLaunch)
        assert self._providers_file(tmp_path)["models"] == [
            {"id": f"model-{n}", "provider": "litellm", "maxPromptTokens": 1000 + n} for n in (*range(50), 200)
        ]
        assert result.args == ("--model", "litellm/model-200")
        assert result.notes == (
            "/model lists the first 50 of the proxy's 230 chat models; start on any other with --model <name>",
        )

    @classmethod
    def _added_past_the_picker(cls, home, cwd=None):
        cls._sync(home, cls._listing(*({"id": f"team/model-{n}", "mode": "chat"} for n in range(80))), cwd=cwd)
        return [m["id"] for m in cls._providers_file(home)["models"]][50:]

    @staticmethod
    def _write(path, *lines):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n")

    def test_the_picker_file_lists_the_model_each_saved_session_resumes_on(self, tmp_path):
        started = '{"type":"session.start","data":{"sessionId":"s","selectedModel":"litellm/team/model-60"}}'
        switched = '{"type":"session.model_change","data":{"previousModel":"x","newModel":"litellm/team/model-70"}}'
        self._write(tmp_path / "session-state" / "kept" / "events.jsonl", started)
        self._write(tmp_path / "session-state" / "switched" / "events.jsonl", started.replace("60", "65"), switched)
        self._write(
            tmp_path / "session-state" / "elsewhere" / "events.jsonl",
            started.replace("litellm/team/model-60", "gpt-5"),
            '{"type":"assistant.message","data":{"content":"{\\"newModel\\":\\"litellm/team/model-75\\"}"}}',
        )
        self._write(tmp_path / "session-state" / "removed" / "events.jsonl", started.replace("model-60", "gone"))

        assert self._added_past_the_picker(tmp_path) == ["team/model-60", "team/model-70"]

    @pytest.mark.parametrize(
        "file",
        (
            "home/agents/pinned.agent.md",
            "home/settings.json",
            "repo/.github/agents/pinned.agent.md",
            "repo/.claude/agents/pinned.md",
            "repo/sub/.github/agents/pinned.md",
        ),
    )
    @pytest.mark.parametrize(
        "pin",
        ("model: litellm/team/model-60", "model: [gpt-5, litellm/team/model-60]", '"model": "litellm/team/model-60"'),
    )
    def test_the_picker_file_lists_the_model_an_agent_or_setting_pins(self, tmp_path, file, pin):
        home, cwd = tmp_path / "home", tmp_path / "repo" / "sub"
        (tmp_path / "repo" / ".git").mkdir(parents=True)
        cwd.mkdir()
        self._write(tmp_path / file, "---", "name: pinned", pin, "---")

        assert self._added_past_the_picker(home, cwd) == ["team/model-60"]

    def test_an_agent_outside_the_repo_adds_no_model(self, tmp_path):
        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)
        self._write(tmp_path / ".github" / "agents" / "pinned.md", "model: litellm/team/model-60")

        assert self._added_past_the_picker(tmp_path / "home", repo) == []

    @pytest.mark.parametrize(
        ("env", "args", "launched_args"),
        (
            pytest.param({}, ("--model", "auto", "-p", "hi"), ("-p", "hi"), id="flag_then_value"),
            pytest.param({}, ("--model=auto", "-p", "hi"), ("-p", "hi"), id="flag_equals_value"),
            pytest.param({"COPILOT_MODEL": "auto"}, ("-p", "hi"), ("-p", "hi"), id="exported"),
        ),
    )
    def test_auto_starts_on_the_first_listed_model_when_the_proxy_has_no_model_of_that_name(
        self, tmp_path, env, args, launched_args
    ):
        result = self._sync(tmp_path, self._CHAT_LISTING, env=env, args=args)

        (path,) = tmp_path.glob("litellm-providers-*.json")
        assert isinstance(result, ModelSyncLaunch)
        assert result.env == {"COPILOT_PROVIDERS_CONFIG": str(path), "COPILOT_MODEL": "litellm/first-chat"}
        assert result.args == launched_args
        (note,) = result.notes
        assert "--model litellm/auto" in note
        assert [m["id"] for m in self._providers_file(tmp_path)["models"]] == ["first-chat", "second-chat"]

    def test_a_proxy_model_named_auto_is_still_launched_by_name(self, tmp_path):
        result = self._sync(tmp_path, self._listing({"id": "auto", "mode": "chat"}), args=("--model", "auto"))

        assert isinstance(result, ModelSyncLaunch)
        assert result.args == ("--model", "litellm/auto")
        assert result.notes == ()

    def test_a_model_named_auto_the_proxy_does_not_list_launches_under_its_copilot_name(self, tmp_path):
        result = self._sync(tmp_path, self._CHAT_LISTING, args=("--model", "litellm/auto"))

        assert isinstance(result, ModelSyncLaunch)
        assert result.args == ("--model", "litellm/auto")
        assert result.notes == ()
        assert "auto" in [m["id"] for m in self._providers_file(tmp_path)["models"]]

    @pytest.mark.parametrize(
        ("models", "expected"),
        ((("first-chat", "other"), {"COPILOT_MODEL": "first-chat"}), (("first-chat", "auto"), {})),
    )
    def test_an_exported_auto_starts_on_the_first_listed_model_on_the_environment_provider(
        self, tmp_path, models, expected
    ):
        listing = self._listing(*({"id": m, "mode": "chat"} for m in models))

        assert self._sync(tmp_path, listing, env={"COPILOT_MODEL": "auto"}, os_name="nt") == expected

    @pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
    def test_a_copilot_home_this_creates_is_private_to_the_user(self, tmp_path):
        home = tmp_path / "new" / ".copilot"
        self._sync(home, self._CHAT_LISTING)

        assert [stat.S_IMODE(p.stat().st_mode) for p in (home.parent, home)] == [0o700, 0o700]

    def test_picker_files_older_than_a_week_are_removed_and_newer_ones_kept(self, tmp_path):
        now = 1_800_000_000.0
        old, recent, unrelated, users_own = (
            tmp_path / "litellm-providers-0123456789abcdef.json",
            tmp_path / "litellm-providers-fedcba9876543210.json",
            tmp_path / "config.json",
            tmp_path / "litellm-providers-mine.json",
        )
        for path, age_days in ((old, 8), (recent, 6), (unrelated, 30), (users_own, 30)):
            path.write_text("{}")
            os.utime(path, (now - age_days * 86400, now - age_days * 86400))

        result = copilot_model_sync_env(
            {"COPILOT_HOME": str(tmp_path)},
            "http://localhost:4000",
            "<API_KEY>",
            get=lambda *a, **k: _FakeResponse(200, self._CHAT_LISTING),
            os_name="posix",
            run=_COPILOT_CURRENT,
            now=lambda: now,
        )

        assert isinstance(result, ModelSyncLaunch)
        assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
            (Path(result.env["COPILOT_PROVIDERS_CONFIG"]).name, recent.name, unrelated.name, users_own.name)
        )

    def test_the_key_stays_out_of_the_picker_file(self, tmp_path):
        key = "-".join(("only", "this", "launch", "knows", "me"))
        result = copilot_model_sync_env(
            {"COPILOT_HOME": str(tmp_path)},
            "http://localhost:4000",
            key,
            get=lambda *a, **k: _FakeResponse(200, self._CHAT_LISTING),
            os_name="posix",
            run=_COPILOT_CURRENT,
        )

        assert isinstance(result, ModelSyncLaunch)
        assert key not in Path(result.env["COPILOT_PROVIDERS_CONFIG"]).read_text()

    def test_a_launch_against_another_proxy_leaves_the_first_sessions_file_alone(self, tmp_path):
        first, second = (
            copilot_model_sync_env(
                {"COPILOT_HOME": str(tmp_path)},
                base_url,
                "<API_KEY>",
                get=lambda *a, **k: _FakeResponse(200, self._CHAT_LISTING),
                os_name="posix",
                run=_COPILOT_CURRENT,
            )
            for base_url in ("http://proxy-one:4000", "http://proxy-two:4000")
        )

        assert isinstance(first, ModelSyncLaunch) and isinstance(second, ModelSyncLaunch)
        read_by_session = [
            json.loads(Path(launch.env["COPILOT_PROVIDERS_CONFIG"]).read_text())["providers"][0]["baseUrl"]
            for launch in (first, second)
        ]
        assert read_by_session == ["http://proxy-one:4000/v1", "http://proxy-two:4000/v1"]

    def test_the_picker_file_defaults_to_the_copilot_folder_in_the_home_directory(self, tmp_path):
        result = copilot_model_sync_env(
            {},
            "http://localhost:4000",
            "<API_KEY>",
            get=lambda *a, **k: _FakeResponse(200, self._CHAT_LISTING),
            home=lambda: tmp_path,
            os_name="posix",
            run=_COPILOT_CURRENT,
        )

        assert isinstance(result, ModelSyncLaunch)
        path = Path(result.env["COPILOT_PROVIDERS_CONFIG"])
        assert path.parent == tmp_path / ".copilot"
        assert path.is_file()

    def test_the_unrestricted_access_label_is_never_the_starting_model(self, tmp_path):
        listing = self._listing(
            {"id": "all-proxy-models", "object": "model"},
            {"id": "first-chat", "object": "model", "mode": "chat"},
        )
        result = self._sync(tmp_path, listing)

        assert isinstance(result, ModelSyncLaunch)
        assert result.env["COPILOT_MODEL"] == "litellm/first-chat"
        assert [m["id"] for m in self._providers_file(tmp_path)["models"]] == ["first-chat"]

    def test_a_listing_of_only_the_unrestricted_access_label_is_reported(self, tmp_path):
        result = self._sync(tmp_path, self._listing({"id": "all-proxy-models", "object": "model"}))

        assert isinstance(result, ModelSyncSkipped)
        assert "lists no chat model" in result.reason

    @pytest.mark.parametrize(
        ("exported", "starting_model"),
        [
            ("second-chat", "litellm/second-chat"),
            ("litellm/second-chat", "litellm/second-chat"),
            ("behind-a-wildcard", "litellm/behind-a-wildcard"),
        ],
        ids=["proxy_name", "picker_name", "unlisted"],
    )
    def test_an_exported_model_starts_the_session_under_its_picker_name(self, tmp_path, exported, starting_model):
        result = self._sync(tmp_path, self._CHAT_LISTING, env={"COPILOT_MODEL": exported})

        assert isinstance(result, ModelSyncLaunch)
        assert result.env["COPILOT_MODEL"] == starting_model

    @pytest.mark.parametrize(
        ("args", "rewritten"),
        [
            (("--model", "second-chat", "-p", "hi"), ("--model", "litellm/second-chat", "-p", "hi")),
            (("--model=second-chat",), ("--model=litellm/second-chat",)),
            (("--model", "litellm/second-chat"), ("--model", "litellm/second-chat")),
            (("-p", "second-chat", "--resume"), ("-p", "second-chat", "--resume")),
        ],
        ids=["flag_then_value", "flag_equals_value", "already_a_picker_name", "not_a_model_flag"],
    )
    def test_only_the_model_flag_is_rewritten_to_the_picker_name(self, tmp_path, args, rewritten):
        result = self._sync(tmp_path, self._CHAT_LISTING, args=args)

        assert isinstance(result, ModelSyncLaunch)
        assert result.args == rewritten

    def test_a_proxy_model_whose_own_name_starts_with_the_provider_name_still_gets_the_prefix(self, tmp_path):
        listing = self._listing({"id": "litellm/tuned", "object": "model", "mode": "chat"})
        result = self._sync(tmp_path, listing, args=("--model", "litellm/tuned"))

        assert isinstance(result, ModelSyncLaunch)
        assert result.args == ("--model", "litellm/litellm/tuned")

    @pytest.mark.parametrize(
        ("env", "args"),
        [
            ({"COPILOT_MODEL": "behind-a-wildcard"}, ()),
            ({}, ("--model", "behind-a-wildcard")),
            ({}, ("--model=litellm/behind-a-wildcard",)),
        ],
        ids=["exported", "flag", "flag_with_picker_name"],
    )
    def test_a_named_model_the_listing_lacks_is_added_to_the_picker_file_once(self, tmp_path, env, args):
        result = self._sync(tmp_path, self._CHAT_LISTING, env=env, args=(*args, *args))

        assert isinstance(result, ModelSyncLaunch)
        assert [m["id"] for m in self._providers_file(tmp_path)["models"]] == [
            "first-chat",
            "second-chat",
            "behind-a-wildcard",
        ]

    @pytest.mark.parametrize(
        ("env", "os_name"),
        [({"COPILOT_PROVIDER_TYPE": "anthropic"}, "posix"), ({}, "nt")],
        ids=["exported_provider_setting", "windows"],
    )
    def test_a_launch_that_stays_on_the_environment_provider_gets_only_a_starting_model(self, tmp_path, env, os_name):
        result = self._sync(tmp_path, self._CHAT_LISTING, env=env, args=("--model", "second-chat"), os_name=os_name)

        assert result == {"COPILOT_MODEL": "first-chat"}
        assert list(tmp_path.iterdir()) == []

    def test_a_key_command_the_launch_discards_does_not_cost_the_picker(self, tmp_path):
        result = self._sync(tmp_path, self._CHAT_LISTING, env={"COPILOT_PROVIDER_API_KEY_COMMAND": "print-my-key"})

        assert isinstance(result, ModelSyncLaunch)
        assert result.env["COPILOT_MODEL"] == "litellm/first-chat"

    def test_an_exported_model_on_the_environment_provider_is_kept_without_asking_the_proxy(self):
        def boom(*a, **k):
            raise AssertionError("an exported COPILOT_MODEL needs no listing on the environment provider")

        env = {"COPILOT_MODEL": "mine", "COPILOT_PROVIDER_WIRE_API": "responses"}
        assert (
            copilot_model_sync_env(
                env, "http://localhost:4000", "<API_KEY>", get=boom, os_name="posix", run=_COPILOT_CURRENT
            )
            == {}
        )

    @pytest.mark.parametrize(
        ("env", "starting_model"),
        [({}, "first-chat"), ({"COPILOT_MODEL": "second-chat"}, "second-chat")],
        ids=["first_listed", "exported"],
    )
    def test_a_picker_file_that_cannot_be_written_still_starts_on_the_proxys_own_model_name(
        self, tmp_path, env, starting_model
    ):
        blocker = tmp_path / "not-a-folder"
        blocker.write_text("")
        result = self._sync(blocker, self._CHAT_LISTING, env=env)

        assert isinstance(result, ModelSyncSkipped)
        assert "could not write" in result.reason
        assert result.env == {"COPILOT_MODEL": starting_model}

    def test_a_key_with_no_chat_model_is_reported(self, tmp_path):
        result = self._sync(tmp_path, self._listing({"id": "embed", "object": "model", "mode": "embedding"}))

        assert isinstance(result, ModelSyncSkipped)
        assert "http://localhost:4000/v1/models lists no chat model" in result.reason

    def test_unreachable_proxy_is_reported_not_raised(self):
        def boom(*a, **k):
            raise requests.ConnectionError("refused")

        result = copilot_model_sync_env(
            {}, "http://localhost:4000", "<API_KEY>", get=boom, os_name="posix", run=_COPILOT_CURRENT
        )
        assert isinstance(result, ModelSyncSkipped)
        assert "refused" in result.reason

    def test_full_path_copilot_syncs_with_the_users_arguments(self, tmp_path):
        result = agent_model_sync_env(
            "/opt/bin/copilot",
            {"COPILOT_HOME": str(tmp_path), "COPILOT_PROVIDER_TYPE": "openai"},
            "http://localhost:4000",
            "<API_KEY>",
            False,
            ("--model", "m"),
            get=lambda *a, **k: _FakeResponse(200, self._listing({"id": "m", "object": "model"})),
        )
        assert result == {"COPILOT_MODEL": "m"}

    def test_skip_verify_keeps_the_launch_offline(self):
        def boom(*a, **k):
            raise AssertionError("--skip-verify must not touch the proxy")

        result = agent_model_sync_env("copilot", {}, "http://localhost:4000", "<API_KEY>", True, get=boom)
        assert isinstance(result, ModelSyncSkipped)
        assert "--skip-verify" in result.reason

    def test_default_http_client_is_requests_get(self):
        assert _default_of(copilot_model_sync_env, "get") is requests.get


class TestCodexModelSync:
    @staticmethod
    def _listing(*models):
        return {"object": "list", "data": list(models)}

    @staticmethod
    def _row(model_id, **extra):
        return {"id": model_id, "object": "model", "created": 1, "owned_by": "openai", **extra}

    def _sync(
        self, listing, codex_home, base_url="http://localhost:4000/", run=None, groups=(), model_info=None, served=None
    ):
        captured = {"warnings": []}
        result = codex_model_sync_args(
            {"CODEX_HOME": str(codex_home)},
            base_url,
            "sk-key",
            get=_routed_get(captured, listing, groups, model_info, served),
            run=_FakeRun() if run is None else run,
            warn=captured["warnings"].append,
        )
        return captured, result

    @staticmethod
    def _catalog_path(result):
        assert isinstance(result, ModelSyncArgs)
        flag, override = result.args
        assert flag == "-c"
        key, _, value = override.partition("=")
        assert key == "model_catalog_json"
        return json.loads(value)

    def test_writes_catalog_under_codex_home_and_points_codex_at_it(self, tmp_path):
        listing = self._listing(self._row("gpt-5.5", mode="chat"), self._row("claude-opus-4-7"))
        captured, result = self._sync(listing, tmp_path / "codex")

        assert captured["urls"] == [
            "http://localhost:4000/v1/models",
            "http://localhost:4000/v1/model/info",
            "http://localhost:4000/model_group/info",
            "http://localhost:4000/v1/models?client_version=0.165.0",
        ]
        assert captured["headers"] == {"Authorization": "Bearer sk-key"}
        path = self._catalog_path(result)
        assert path == str(tmp_path / "codex" / "litellm-models.json")
        text = (tmp_path / "codex" / "litellm-models.json").read_text()
        assert "sk-key" not in text
        catalog = json.loads(text)
        assert [m["slug"] for m in catalog["models"]] == ["gpt-5.5", "claude-opus-4-7"]
        assert [m["display_name"] for m in catalog["models"]] == ["GPT-5.5", "claude-opus-4-7"]
        assert [m["priority"] for m in catalog["models"]] == [0, 1]

    def _entries(self, codex_home):
        return {m["slug"]: m for m in json.loads((codex_home / "litellm-models.json").read_text())["models"]}

    def test_known_model_keeps_the_installed_codex_entry(self, tmp_path):
        self._sync(self._listing(self._row("gpt-5.5", mode="chat")), tmp_path)
        assert self._entries(tmp_path)["gpt-5.5"] == {**_STOCK_MODELS["gpt-5.5"], "priority": 0}

    def test_hidden_stock_model_is_listed_when_the_proxy_serves_it(self, tmp_path):
        self._sync(self._listing(self._row("gpt-5.4")), tmp_path)
        entry = self._entries(tmp_path)["gpt-5.4"]
        assert entry["visibility"] == "list"
        assert entry["upgrade"] is None
        assert entry["supported_reasoning_levels"] == _STOCK_REASONING_LEVELS

    def test_api_disabled_stock_model_is_selectable_when_the_proxy_serves_it(self, tmp_path):
        self._sync(self._listing(self._row("codex-auto-review")), tmp_path)
        entry = self._entries(tmp_path)["codex-auto-review"]
        assert entry["supported_in_api"] is True
        assert entry["visibility"] == "list"
        assert entry["base_instructions"] == _STOCK_MODELS["codex-auto-review"]["base_instructions"]

    def test_stock_upgrade_nudge_survives_when_its_target_is_listed(self, tmp_path):
        self._sync(self._listing(self._row("gpt-5.4"), self._row("gpt-5.6-terra")), tmp_path)
        entries = self._entries(tmp_path)
        assert entries["gpt-5.4"]["upgrade"] == _STOCK_MODELS["gpt-5.4"]["upgrade"]
        assert [entries["gpt-5.4"]["priority"], entries["gpt-5.6-terra"]["priority"]] == [0, 1]

    @pytest.mark.parametrize(
        "deployment",
        [
            {"model_name": "api-terra", "litellm_params": {"model": "openai/gpt-5.6-terra"}},
            {"model_name": "api-terra", "litellm_params": {"model": "gpt-5.6-terra"}, "model_info": None},
            {
                "model_name": "api-terra",
                "litellm_params": {"model": "openai/gpt-5.6-terra"},
                "model_info": {"id": "d1", "team_public_model_name": ""},
            },
            {
                "model_name": "model_name_team-1_d1",
                "litellm_params": {"model": "openai/gpt-5.6-terra", "api_base": "https://api.openai.com/v1"},
                "model_info": {"id": "d1", "team_public_model_name": "api-terra"},
            },
        ],
        ids=["provider_prefixed", "bare_without_model_info", "empty_team_public_name", "team_public_model_name"],
    )
    def test_alias_of_a_codex_model_gets_that_models_entry_under_its_own_name(self, tmp_path, deployment):
        listing = self._listing(self._row("api-terra"), self._row("m"))
        _, result = self._sync(listing, tmp_path, model_info=_FakeResponse(200, {"data": [deployment]}))

        assert isinstance(result, ModelSyncArgs)
        entries = self._entries(tmp_path)
        assert entries["api-terra"] == {
            **_STOCK_MODELS["gpt-5.6-terra"],
            "slug": "api-terra",
            "display_name": "api-terra",
            "priority": 0,
            "service_tiers": [],
            "default_service_tier": None,
            "default_verbosity": None,
            "availability_nux": None,
            "default_reasoning_level": None,
        }
        assert entries["m"]["supports_search_tool"] is False

    def test_alias_gets_no_upgrade_nudge_away_from_its_own_name(self, tmp_path):
        listing = self._listing(self._row("gpt-5.6-terra"), self._row("api-54"))
        deployment = {"model_name": "api-54", "litellm_params": {"model": "openai/gpt-5.4"}}
        self._sync(listing, tmp_path, model_info=_FakeResponse(200, {"data": [deployment]}))

        entry = self._entries(tmp_path)["api-54"]
        assert (entry["comp_hash"], entry["upgrade"]) == (_STOCK_MODELS["gpt-5.4"]["comp_hash"], None)

    @pytest.mark.parametrize(
        ("pins", "expected"),
        [
            (("high",), "high"),
            (("high", "high"), "high"),
            (("high", None), None),
            (("high", "low"), None),
            (({"effort": "high"},), None),
        ],
        ids=["one_deployment", "every_deployment_agrees", "one_unpinned", "pins_differ", "non_string_pin"],
    )
    def test_alias_starts_at_the_reasoning_effort_every_deployment_pins(self, tmp_path, pins, expected):
        deployments = [
            {
                "model_name": "api-terra",
                "litellm_params": {"model": "openai/gpt-5.6-terra", **({"reasoning_effort": p} if p else {})},
            }
            for p in pins
        ]
        self._sync(
            self._listing(self._row("api-terra")), tmp_path, model_info=_FakeResponse(200, {"data": deployments})
        )

        entry = self._entries(tmp_path)["api-terra"]
        assert (entry["comp_hash"], entry["default_reasoning_level"]) == ("terra-hash", expected)

    @pytest.mark.parametrize(
        "deployments",
        [
            [
                {"model_name": "api-terra", "litellm_params": {"model": "openai/gpt-5.6-terra"}},
                {"model_name": "api-terra", "litellm_params": {"model": "gpt-5.6-terra"}},
            ],
            [
                {
                    "model_name": "api-terra",
                    "litellm_params": {"model": "gpt-5.6-terra", "custom_llm_provider": "openai"},
                }
            ],
            [
                {
                    "model_name": "api-terra",
                    "litellm_params": {"model": "openai/gpt-5.5"},
                    "model_info": {"id": "paused", "blocked": True},
                },
                {"model_name": "api-terra", "litellm_params": {"model": "openai/gpt-5.6-terra"}},
            ],
            [
                {
                    "model_name": "api-terra",
                    "litellm_params": {"model": "openai/gpt-5.6-terra", "api_base": "https://eu.api.openai.com/v1"},
                }
            ],
            [
                {
                    "model_name": "api-terra",
                    "litellm_params": {
                        "model": "openai/gpt-5.6-terra",
                        "api_base": "https://api.openai.com/v1",
                        "litellm_credential_name": "openai-key",
                    },
                }
            ],
        ],
        ids=[
            "same_model_with_and_without_prefix",
            "openai_custom_llm_provider",
            "paused_deployment_ignored",
            "openai_regional_host",
            "credential_under_an_openai_host",
        ],
    )
    def test_alias_whose_deployments_all_route_to_one_openai_model_gets_its_entry(self, tmp_path, deployments):
        self._sync(
            self._listing(self._row("api-terra")), tmp_path, model_info=_FakeResponse(200, {"data": deployments})
        )

        assert self._entries(tmp_path)["api-terra"]["comp_hash"] == _STOCK_MODELS["gpt-5.6-terra"]["comp_hash"]

    @pytest.mark.parametrize(
        "deployments",
        [
            [
                {"model_name": "api-terra", "litellm_params": {"model": "openai/gpt-5.5"}},
                {
                    "model_name": "model_name_team-1_d1",
                    "litellm_params": {"model": "openai/gpt-5.6-terra"},
                    "model_info": {"id": "d1", "team_public_model_name": "api-terra"},
                },
            ],
            [
                {"model_name": "api-terra", "litellm_params": {"model": "openai/gpt-5.6-terra"}},
                {"model_name": "api-terra", "litellm_params": {"model": "anthropic/claude-opus-4-7"}},
            ],
            [{"model_name": "api-terra", "litellm_params": {"model": "azure/gpt-5.6-terra"}}],
            [{"model_name": "api-terra", "litellm_params": {"model": "gpt-5.6-terra", "custom_llm_provider": "azure"}}],
            [
                {
                    "model_name": "api-terra",
                    "litellm_params": {"model": "openai/gpt-5.6-terra", "api_base": "http://vllm.example.invalid/v1"},
                }
            ],
            [
                {
                    "model_name": "api-terra",
                    "litellm_params": {"model": "gpt-5.6-terra", "api_base": "https://api.openai.com.example.invalid"},
                }
            ],
            [
                {
                    "model_name": "api-terra",
                    "litellm_params": {"model": "openai/gpt-5.6-terra", "litellm_credential_name": "gateway"},
                }
            ],
        ],
        ids=[
            "team_row_and_global_row_differ",
            "load_balanced_across_providers",
            "azure_prefix",
            "azure_provider",
            "openai_prefix_on_another_host",
            "openai_lookalike_host",
            "host_only_a_credential_knows",
        ],
    )
    def test_alias_without_one_shared_openai_upstream_keeps_the_fallback_entry(self, tmp_path, deployments):
        listing = self._listing(self._row("api-terra"))
        self._sync(listing, tmp_path / "with", model_info=_FakeResponse(200, {"data": deployments}))
        self._sync(listing, tmp_path / "without")

        assert self._entries(tmp_path / "with")["api-terra"] == self._entries(tmp_path / "without")["api-terra"]

    @pytest.mark.parametrize(
        "model_info",
        [
            requests.ConnectionError("refused"),
            _FakeResponse(500, {"data": [{"model_name": "api-terra", "litellm_params": {"model": "gpt-5.6-terra"}}]}),
            _FakeResponse(200, {"data": "nope"}),
            _FakeResponse(200, {"data": [{"model_name": "api-terra"}]}),
        ],
        ids=["unreachable", "http_500", "unexpected_body", "deployment_without_litellm_params"],
    )
    def test_unavailable_model_info_keeps_the_alias_on_the_fallback_entry(self, tmp_path, model_info):
        _, result = self._sync(self._listing(self._row("api-terra")), tmp_path, model_info=model_info)

        catalog = tmp_path / "litellm-models.json"
        assert result == ModelSyncArgs(("-c", f"model_catalog_json={json.dumps(str(catalog))}"))
        entry = self._entries(tmp_path)["api-terra"]
        assert entry["slug"] == "api-terra"
        assert entry["supports_search_tool"] is False

    @staticmethod
    def _served(*entries: tuple[str, str, Sequence[Mapping[str, str]]]) -> _FakeResponse:
        return _FakeResponse(
            200,
            {
                "models": [
                    {"slug": slug, "display_name": name, "priority": 0, "visibility": "list", "service_tiers": tiers}
                    for slug, name, tiers in entries
                ]
            },
        )

    @staticmethod
    def _deployments(*deployments: Mapping[str, object]) -> _FakeResponse:
        return _FakeResponse(200, {"data": list(deployments)})

    @staticmethod
    def _deployment(model_name: str, model: str = "openai/gpt-4o-mini", **model_info: object) -> dict[str, object]:
        return {"model_name": model_name, "litellm_params": {"model": model}, "model_info": model_info}

    @pytest.mark.parametrize(
        ("listed", "deployment", "expected_hash"),
        [
            ("gpt-5.5", {"model_name": "gpt-5.5", "model": "openai/gpt-5.5"}, "gpt-5.5-hash"),
            ("team-fast-terra", {"model_name": "team-fast-terra", "model": "openai/gpt-5.6-terra"}, "terra-hash"),
            ("mystery", {"model_name": "mystery", "model": "anthropic/claude-opus-4-7"}, None),
            (
                "api-terra",
                {
                    "model_name": "model_name_team-1_d1",
                    "model": "openai/gpt-5.6-terra",
                    "team_public_model_name": "api-terra",
                    "team_id": "team-1",
                },
                "terra-hash",
            ),
        ],
        ids=["stock_slug", "alias_of_a_stock_model", "model_codex_does_not_know", "team_public_model_name"],
    )
    def test_a_name_the_operator_configured_takes_the_name_and_tiers_the_proxy_serves_this_key(
        self, tmp_path, listed, deployment, expected_hash
    ):
        served_tiers = [_STOCK_FAST_TIER, {"id": "flex", "name": "Cheap", "description": "Half price"}]
        self._sync(
            self._listing(self._row(listed), self._row("plain")),
            tmp_path,
            model_info=self._deployments(
                self._deployment(**deployment, service_tiers=["flex"], display_name="Configured"),
                self._deployment("plain"),
            ),
            served=self._served((listed, "Served", served_tiers), ("plain", "Served Plain", [_generic_tier("flex")])),
        )

        entries = self._entries(tmp_path)
        entry = entries[listed]
        assert (entry.get("comp_hash"), entry["display_name"], entry["service_tiers"]) == (
            expected_hash,
            "Served",
            served_tiers,
        )
        assert (entries["plain"]["display_name"], entries["plain"]["service_tiers"]) == ("plain", [])

    @pytest.mark.parametrize(
        ("model_info", "expected"),
        [
            ({"display_name": "Configured"}, ("Served", [_STOCK_FAST_TIER])),
            ({"service_tiers": ["flex"]}, ("GPT-5.5", [_generic_tier("flex")])),
        ],
        ids=["only_the_display_name_is_configured", "only_the_tiers_are_configured"],
    )
    def test_a_field_no_deployment_configures_keeps_the_installed_codex_value(self, tmp_path, model_info, expected):
        self._sync(
            self._listing(self._row("gpt-5.5")),
            tmp_path,
            model_info=self._deployments(self._deployment("gpt-5.5", **model_info), self._deployment("gpt-5.5")),
            served=self._served(("gpt-5.5", "Served", [_generic_tier("flex")])),
        )

        entry = self._entries(tmp_path)["gpt-5.5"]
        assert (entry["display_name"], entry["service_tiers"]) == expected

    @staticmethod
    def _served_in_order(*slugs: str) -> _FakeResponse:
        return _FakeResponse(
            200,
            {
                "models": [
                    {"slug": slug, "display_name": slug, "priority": priority, "visibility": "list"}
                    for priority, slug in enumerate(slugs)
                ]
            },
        )

    def _written_order(self, codex_home: Path) -> tuple[tuple[str, int], ...]:
        written: Final = json.loads((codex_home / "litellm-models.json").read_text())["models"]
        return tuple((model["slug"], model["priority"]) for model in written)

    def test_a_configured_codex_priority_takes_the_order_the_proxy_serves_this_key(self, tmp_path: Path) -> None:
        names: Final = ("first", "second", "prioritized-last")
        self._sync(
            self._listing(*(self._row(name) for name in names)),
            tmp_path,
            model_info=self._deployments(
                self._deployment("first"),
                self._deployment("second"),
                self._deployment("prioritized-last", codex_priority=0),
            ),
            served=self._served_in_order("prioritized-last", "first", "second"),
        )

        assert self._written_order(tmp_path) == (("prioritized-last", 0), ("first", 1), ("second", 2))

    def test_a_key_alias_keeps_the_place_the_proxy_gives_it_once_a_priority_is_set(self, tmp_path: Path) -> None:
        self._sync(
            self._listing(*(self._row(name) for name in ("gpt-6.1-sol", "review-bot", "in-house-coder", "my-fast"))),
            tmp_path,
            model_info=self._deployments(
                self._deployment("gpt-6.1-sol"),
                self._deployment("review-bot", codex_priority=1),
                self._deployment("in-house-coder", codex_priority=0),
            ),
            served=self._served_in_order("in-house-coder", "my-fast", "review-bot", "gpt-6.1-sol"),
        )

        assert self._written_order(tmp_path) == (
            ("in-house-coder", 0),
            ("my-fast", 1),
            ("review-bot", 2),
            ("gpt-6.1-sol", 3),
        )

    def test_an_alias_whose_prioritized_target_the_key_cannot_see_keeps_the_place_the_proxy_gives_it(
        self, tmp_path: Path
    ) -> None:
        self._sync(
            self._listing(self._row("plain"), self._row("team-fast")),
            tmp_path,
            model_info=self._deployments(self._deployment("plain")),
            served=self._served_in_order("team-fast", "plain"),
        )

        assert self._written_order(tmp_path) == (("team-fast", 0), ("plain", 1))

    def test_a_priority_only_a_paused_deployment_sets_keeps_listing_order_for_models_the_proxy_left_out(
        self, tmp_path: Path
    ) -> None:
        self._sync(
            self._listing(self._row("plain"), self._row("cut"), self._row("paused-pri")),
            tmp_path,
            model_info=self._deployments(
                self._deployment("plain"),
                self._deployment("cut"),
                self._deployment("paused-pri", codex_priority=0, blocked=True),
            ),
            served=self._served_in_order("plain", "paused-pri"),
        )

        assert self._written_order(tmp_path) == (("plain", 0), ("cut", 1), ("paused-pri", 2))

    def test_a_served_name_the_listing_lacks_does_not_reorder_the_catalog_when_no_priority_is_set(
        self, tmp_path: Path
    ) -> None:
        self._sync(
            self._listing(self._row("plain"), self._row("cut"), self._row("named")),
            tmp_path,
            model_info=self._deployments(
                self._deployment("plain"), self._deployment("cut"), self._deployment("named", display_name="Named")
            ),
            served=self._served_in_order("all-proxy-models", "plain", "named"),
        )

        assert self._written_order(tmp_path) == (("plain", 0), ("cut", 1), ("named", 2))

    def test_a_teams_copy_with_a_priority_orders_the_catalog_the_proxy_serves_that_team(self, tmp_path: Path) -> None:
        self._sync(
            self._listing(self._row("plain"), self._row("coder")),
            tmp_path,
            model_info=self._deployments(
                self._deployment("plain"),
                self._deployment("coder"),
                self._deployment(
                    "model_name_team-1_d1", team_id="team-1", team_public_model_name="coder", codex_priority=-10
                ),
            ),
            served=self._served_in_order("coder", "plain"),
        )

        assert self._written_order(tmp_path) == (("coder", 0), ("plain", 1))

    def test_a_name_with_a_priority_and_a_description_takes_both_from_the_catalog_the_proxy_serves(
        self, tmp_path: Path
    ) -> None:
        served: Final = (("prioritized-last", "Served first"), ("plain", "Served plain"), ("described", "Served text"))
        self._sync(
            self._listing(self._row("plain"), self._row("described"), self._row("prioritized-last")),
            tmp_path,
            model_info=self._deployments(
                self._deployment("plain"),
                self._deployment("described", description="Configured"),
                self._deployment("prioritized-last", codex_priority=0, description="Configured"),
            ),
            served=_FakeResponse(
                200,
                {
                    "models": [
                        {"slug": slug, "display_name": slug, "description": text, "priority": priority}
                        | {"visibility": "list"}
                        for priority, (slug, text) in enumerate(served)
                    ]
                },
            ),
        )

        written: Final = json.loads((tmp_path / "litellm-models.json").read_text())["models"]
        assert [(model["slug"], model["priority"], model["description"]) for model in written] == [
            ("prioritized-last", 0, "Served first"),
            ("plain", 1, None),
            ("described", 2, "Served text"),
        ]

    @pytest.mark.parametrize(
        "configured",
        [{"display_name": "Configured"}, {}],
        ids=["another_name_is_configured", "no_name_the_key_sees_is_configured"],
    )
    def test_a_name_with_no_deployment_row_takes_what_the_proxy_serves(self, tmp_path, configured):
        self._sync(
            self._listing(self._row("gpt-5.5"), self._row("gpt-5.6-terra"), self._row("my-fast")),
            tmp_path,
            model_info=self._deployments(
                self._deployment("gpt-5.5", "openai/gpt-5.5"),
                self._deployment("gpt-5.6-terra", "openai/gpt-5.6-terra", **configured),
            ),
            served=self._served(
                ("gpt-5.5", "Served", [_generic_tier("flex")]),
                ("gpt-5.6-terra", "Configured", []),
                ("my-fast", "My Fast", [_STOCK_FAST_TIER]),
            ),
        )

        entries = self._entries(tmp_path)
        assert (entries["my-fast"]["display_name"], entries["my-fast"]["service_tiers"]) == (
            "My Fast",
            [_STOCK_FAST_TIER],
        )
        assert (entries["gpt-5.5"]["display_name"], entries["gpt-5.5"]["service_tiers"]) == (
            "GPT-5.5",
            [_STOCK_FAST_TIER],
        )

    def test_a_configured_description_takes_the_one_the_proxy_serves_this_key(self, tmp_path):
        names = ("mystery", "gpt-5.5", "plain", "empty", "paused")
        self._sync(
            self._listing(*(self._row(name) for name in names)),
            tmp_path,
            model_info=self._deployments(
                self._deployment("mystery", "anthropic/claude-opus-4-7", description="Configured"),
                self._deployment("gpt-5.5", "openai/gpt-5.5", description="Configured"),
                self._deployment("plain"),
                self._deployment("empty", description=""),
                self._deployment("paused", description="Configured", blocked=True),
                self._deployment("paused"),
            ),
            served=_FakeResponse(
                200,
                {
                    "models": [
                        {"slug": name, "display_name": name, "description": f"Served {name}", "priority": 0}
                        | {"visibility": "list"}
                        for name in names
                    ]
                },
            ),
        )

        entries = self._entries(tmp_path)
        assert {name: entries[name]["description"] for name in names} == {
            "mystery": "Served mystery",
            "gpt-5.5": "Served gpt-5.5",
            "plain": None,
            "empty": None,
            "paused": None,
        }

    def test_the_written_catalog_keeps_configured_descriptions_past_what_codex_discovery_reads(
        self, tmp_path: Path
    ) -> None:
        names: Final = tuple(f"model-{index}" for index in range(20))
        description: Final = "d" * (CODEX_CATALOG_BYTE_LIMIT // len(names))
        self._sync(
            self._listing(*(self._row(name) for name in names)),
            tmp_path,
            run=_FakeRun(version="codex-cli 0.180.0"),
            model_info=self._deployments(*(self._deployment(name, description="Configured") for name in names)),
            served=_FakeResponse(
                200,
                {
                    "models": [
                        {"slug": name, "display_name": name, "description": description, "priority": 0}
                        | {"visibility": "list"}
                        for name in names
                    ]
                },
            ),
        )

        entries: Final = self._entries(tmp_path)
        assert (tmp_path / "litellm-models.json").stat().st_size > CODEX_CATALOG_BYTE_LIMIT
        assert [entries[name]["description"] for name in names] == [description] * len(names)

    def test_a_description_only_a_teams_copy_sets_takes_the_one_the_proxy_serves_that_teams_key(
        self, tmp_path: Path
    ) -> None:
        self._sync(
            self._listing(self._row("shared-coder")),
            tmp_path,
            model_info=self._deployments(
                self._deployment("shared-coder", "anthropic/claude-opus-4-7"),
                self._deployment(
                    "model_name_team-1_d1",
                    "anthropic/claude-opus-4-7",
                    team_id="team-1",
                    team_public_model_name="shared-coder",
                    description="Team copy only text",
                ),
            ),
            served=_FakeResponse(
                200,
                {
                    "models": [
                        {
                            "slug": "shared-coder",
                            "display_name": "shared-coder",
                            "description": "Team copy only text",
                            "priority": 0,
                            "visibility": "list",
                        }
                    ]
                },
            ),
        )

        assert self._entries(tmp_path)["shared-coder"]["description"] == "Team copy only text"

    def test_a_team_copy_of_a_shared_name_leaves_the_shared_name_on_the_installed_codex_values(self, tmp_path):
        self._sync(
            self._listing(self._row("gpt-5.5")),
            tmp_path,
            model_info=self._deployments(
                self._deployment("gpt-5.5", "openai/gpt-5.5"),
                self._deployment(
                    "model_name_team-1_d1",
                    "openai/gpt-5.5",
                    team_id="team-1",
                    team_public_model_name="gpt-5.5",
                    display_name="Team",
                    service_tiers=["flex"],
                ),
            ),
            served=self._served(("gpt-5.5", "Older GPT-5.5", [])),
        )

        entry = self._entries(tmp_path)["gpt-5.5"]
        assert (entry["display_name"], entry["service_tiers"]) == ("GPT-5.5", [_STOCK_FAST_TIER])

    @pytest.mark.parametrize(
        ("configured", "served_tiers", "expected"),
        [
            (
                ["priority", "flex"],
                [_generic_tier("priority"), _generic_tier("flex")],
                [_STOCK_FAST_TIER, _generic_tier("flex")],
            ),
            ([], [], []),
        ],
        ids=["a_tier_the_proxy_names_generically_takes_the_installed_codex_name", "an_empty_list_offers_no_tier"],
    )
    def test_configured_tiers_are_named_the_way_the_installed_codex_names_them(
        self, tmp_path, configured, served_tiers, expected
    ):
        self._sync(
            self._listing(self._row("gpt-5.5")),
            tmp_path,
            model_info=self._deployments(self._deployment("gpt-5.5", "openai/gpt-5.5", service_tiers=configured)),
            served=self._served(("gpt-5.5", "GPT-5.5", served_tiers)),
        )

        assert self._entries(tmp_path)["gpt-5.5"]["service_tiers"] == expected

    def test_the_served_catalog_is_asked_for_with_the_installed_codex_version_and_the_key(self, tmp_path):
        captured, _ = self._sync(
            self._listing(self._row("gpt-5.5")),
            tmp_path,
            model_info=self._deployments(self._deployment("gpt-5.5", display_name="Configured")),
            served=self._served(("gpt-5.5", "Served", [])),
        )

        assert "http://localhost:4000/v1/models?client_version=0.165.0" in captured["urls"]
        assert captured["headers"] == {"Authorization": "Bearer sk-key"}

    @pytest.mark.parametrize(
        ("model_info", "served", "run"),
        [
            (_FakeResponse(500), None, None),
            (requests.ConnectionError("refused"), None, None),
            (None, _FakeResponse(500), None),
            (None, requests.ConnectionError("refused"), None),
            (None, None, None),
            (None, _FakeResponse(200, {"models": [{"slug": "gpt-5.5"}]}), None),
            (None, None, _FakeRun(version=None)),
        ],
        ids=[
            "model_info_fails",
            "model_info_unreachable",
            "served_catalog_fails",
            "served_catalog_unreachable",
            "proxy_serves_no_codex_catalog",
            "served_catalog_malformed",
            "codex_version_unreadable",
        ],
    )
    def test_without_a_served_catalog_every_model_keeps_the_installed_codex_name_and_tiers(
        self, tmp_path, model_info, served, run
    ):
        self._sync(
            self._listing(self._row("gpt-5.5")),
            tmp_path,
            model_info=model_info
            if model_info is not None
            else self._deployments(self._deployment("gpt-5.5", service_tiers=["flex"], display_name="Configured")),
            served=served,
            run=run,
        )

        entry = self._entries(tmp_path)["gpt-5.5"]
        assert (entry["display_name"], entry["service_tiers"]) == ("GPT-5.5", [_STOCK_FAST_TIER])

    @pytest.mark.parametrize(
        ("model_info", "served", "run", "expected"),
        [
            ({}, None, None, []),
            (
                {"display_name": "Configured"},
                _FakeResponse(500),
                None,
                [
                    "litellm: Codex keeps its own display names, descriptions, service tiers and model order: "
                    "http://localhost:4000/v1/models?client_version=0.165.0 served no Codex catalog"
                ],
            ),
            (
                {"display_name": "Configured"},
                None,
                _FakeRun(version=None),
                [
                    "litellm: Codex keeps its own display names, descriptions, service tiers and model order: "
                    "`codex --version` printed no version"
                ],
            ),
        ],
        ids=["nothing_configured", "served_catalog_fails", "codex_version_unreadable"],
    )
    def test_a_configured_name_left_on_the_installed_codex_values_is_reported(
        self, tmp_path, model_info, served, run, expected
    ):
        captured, _ = self._sync(
            self._listing(self._row("gpt-5.5")),
            tmp_path,
            model_info=self._deployments(self._deployment("gpt-5.5", **model_info)),
            served=served,
            run=run,
        )

        assert captured["warnings"] == expected

    @pytest.mark.parametrize("run", [None, _FakeRun(version=None)], ids=["older_proxy", "codex_version_unreadable"])
    def test_an_alias_left_on_the_installed_codex_values_with_nothing_configured_is_not_reported(self, tmp_path, run):
        captured, result = self._sync(
            self._listing(self._row("gpt-5.5"), self._row("sol-alias")),
            tmp_path,
            model_info=self._deployments(self._deployment("gpt-5.5")),
            run=run,
        )

        assert isinstance(result, ModelSyncArgs)
        assert captured["warnings"] == []

    @pytest.mark.parametrize(
        ("listed", "model_info", "run"),
        [
            (("gpt-5.5",), {}, None),
            (("gpt-5.5",), {"display_name": "Configured"}, _FakeRun(version=None)),
            (("all-proxy-models", "gpt-5.5"), {}, None),
        ],
        ids=["nothing_configured", "codex_version_unreadable", "team_without_a_model_limit"],
    )
    def test_the_proxy_is_not_asked_for_its_catalog(self, tmp_path, listed, model_info, run):
        captured, _ = self._sync(
            self._listing(*(self._row(model_id) for model_id in listed)),
            tmp_path,
            model_info=self._deployments(self._deployment("gpt-5.5", **model_info)),
            run=run,
        )

        assert not any("client_version=" in url for url in captured["urls"]), captured["urls"]

    def test_stock_catalog_is_decoded_as_utf8_regardless_of_locale(self, tmp_path):
        description = "Modelo equilibrado para el trabajo diario, con acentos y ñ."
        catalog = {"models": [{**_STOCK_MODELS["gpt-5.5"], "description": description}]}
        stock = json.dumps(catalog, ensure_ascii=False).encode("utf-8")

        def locale_bound_run(args, **kwargs):
            if "model_catalog_json=" in str(args):
                return subprocess.CompletedProcess(args, 0, "", "")
            return subprocess.CompletedProcess(args, 0, stock.decode(kwargs.get("encoding") or "ascii"), "")

        _, result = self._sync(self._listing(self._row("gpt-5.5")), tmp_path, run=locale_bound_run)

        assert isinstance(result, ModelSyncArgs)
        written = json.loads((tmp_path / "litellm-models.json").read_text(encoding="utf-8"))["models"]
        assert [m["description"] for m in written] == [description]

    def test_unparseable_stock_catalog_is_reported(self, tmp_path):
        _, result = self._sync(self._listing(self._row("m")), tmp_path, run=_FakeRun(stock="not json"))
        assert isinstance(result, ModelSyncSkipped)
        assert result.reason.startswith("`codex debug models` printed no model catalog: ")
        assert not (tmp_path / "litellm-models.json").exists()

    def test_unknown_model_gets_the_fields_codex_requires(self, tmp_path):
        _, result = self._sync(self._listing(self._row("m")), tmp_path)
        entry = json.loads((tmp_path / "litellm-models.json").read_text())["models"][0]

        assert entry["visibility"] == "list"
        assert entry["supported_in_api"] is True
        assert entry["shell_type"] == "unified_exec"
        assert entry["supported_reasoning_levels"] == []
        assert entry["truncation_policy"] == {"mode": "tokens", "limit": 10000}
        assert entry["experimental_supported_tools"] == []
        assert entry["support_verbosity"] is False
        assert entry["supports_reasoning_summaries"] is False
        assert "supports_reasoning_summary_parameter" not in entry
        assert entry["supports_parallel_tool_calls"] is False
        for nullable in ("description", "availability_nux", "upgrade", "default_verbosity", "apply_patch_tool_type"):
            assert nullable in entry and entry[nullable] is None
        assert entry["base_instructions"].startswith("You are a coding agent running in the Codex CLI")

    @pytest.mark.parametrize(
        ("version", "levels"),
        [
            ("codex-cli 0.165.0", ["low", "high", "max"]),
            ("codex-cli 0.138.0", ["low", "high", "max"]),
            ("codex-cli 0.137.0", ["low", "high"]),
            ("codex-cli 0.138.0-alpha.3", ["low", "high"]),
            ("codex-cli", ["low", "high"]),
            (None, ["low", "high"]),
            (OSError("codex vanished"), ["low", "high"]),
            (UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"), ["low", "high"]),
        ],
        ids=[
            "current",
            "first-custom",
            "pre-custom",
            "pre-release",
            "no-number",
            "failed",
            "unrunnable",
            "undecodable",
        ],
    )
    def test_unknown_model_offers_the_group_efforts_the_installed_codex_parses(self, tmp_path, version, levels):
        _, result = self._sync(
            self._listing(self._row("m")),
            tmp_path,
            run=_FakeRun(version=version),
            groups=({"model_group": "m", "supported_reasoning_efforts": ["low", "high", "max"]},),
        )

        assert isinstance(result, ModelSyncArgs)
        entry = self._entries(tmp_path)["m"]
        assert [level["effort"] for level in entry["supported_reasoning_levels"]] == levels
        assert entry["supported_reasoning_levels"][0] == {
            "effort": "low",
            "description": "Sends reasoning_effort=low upstream",
        }
        assert entry["default_reasoning_level"] == "low"

    def test_known_models_and_unknown_or_empty_groups_keep_their_entries(self, tmp_path):
        listing = self._listing(self._row("gpt-5.5"), self._row("unknown"), self._row("empty"))
        groups = (
            {"model_group": "gpt-5.5", "supported_reasoning_efforts": ["max"]},
            {"model_group": "unknown", "supported_reasoning_efforts": None},
            {"model_group": "empty", "supported_reasoning_efforts": []},
        )
        self._sync(listing, tmp_path, groups=groups)
        with_groups = self._entries(tmp_path)
        self._sync(listing, tmp_path, groups=500)

        assert with_groups == self._entries(tmp_path)
        assert with_groups["gpt-5.5"] == {**_STOCK_MODELS["gpt-5.5"], "priority": 0}
        assert [with_groups[slug]["supported_reasoning_levels"] for slug in ("unknown", "empty")] == [[], []]
        assert all("default_reasoning_level" not in with_groups[slug] for slug in ("unknown", "empty"))

    def test_context_window_comes_from_max_input_tokens_for_unknown_models_only(self, tmp_path):
        listing = self._listing(
            self._row("big", max_input_tokens=400000),
            self._row("unknown"),
            self._row("gpt-5.5", max_input_tokens=400000),
        )
        self._sync(listing, tmp_path)
        models = self._entries(tmp_path)
        assert models["big"]["context_window"] == 400000
        assert models["unknown"]["context_window"] is None
        assert models["gpt-5.5"]["context_window"] == 272000

    def test_non_chat_models_are_left_out(self, tmp_path):
        listing = self._listing(
            self._row("chat", mode="chat"),
            self._row("resp", mode="responses"),
            self._row("embed", mode="embedding"),
            self._row("img", mode="image_generation"),
        )
        self._sync(listing, tmp_path)
        slugs = {m["slug"] for m in json.loads((tmp_path / "litellm-models.json").read_text())["models"]}
        assert slugs == {"chat", "resp"}

    def test_listing_without_chat_models_is_skipped_and_writes_nothing(self, tmp_path):
        _, result = self._sync(self._listing(self._row("embed", mode="embedding")), tmp_path)
        assert isinstance(result, ModelSyncSkipped)
        assert "no chat models" in result.reason
        assert not (tmp_path / "litellm-models.json").exists()

    def test_catalog_is_rewritten_on_every_launch(self, tmp_path):
        self._sync(self._listing(self._row("old")), tmp_path)
        self._sync(self._listing(self._row("new")), tmp_path)
        slugs = [m["slug"] for m in json.loads((tmp_path / "litellm-models.json").read_text())["models"]]
        assert slugs == ["new"]

    def test_catalog_is_replaced_whole_and_leaves_no_temp_files(self, tmp_path):
        self._sync(self._listing(*(self._row(f"m{i}") for i in range(50))), tmp_path)
        self._sync(self._listing(self._row("new")), tmp_path)
        assert [p.name for p in tmp_path.iterdir()] == ["litellm-models.json"]
        assert json.loads((tmp_path / "litellm-models.json").read_text())["models"][0]["slug"] == "new"

    def test_defaults_to_dot_codex_in_home(self, tmp_path):
        result = codex_model_sync_args(
            {},
            "http://localhost:4000",
            "sk-key",
            get=lambda *a, **k: _FakeResponse(200, self._listing(self._row("m"))),
            run=_FakeRun(),
            home=lambda: tmp_path,
        )
        assert self._catalog_path(result) == str(tmp_path / ".codex" / "litellm-models.json")

    def test_default_home_is_the_users(self):
        assert _default_of(codex_model_sync_args, "home") == Path.home

    def test_missing_base_instructions_is_reported_not_raised(self, tmp_path):
        result = codex_model_sync_args(
            {"CODEX_HOME": str(tmp_path)},
            "http://localhost:4000",
            "sk-key",
            get=lambda *a, **k: _FakeResponse(200, self._listing(self._row("m"))),
            instructions_path=tmp_path / "missing.md",
        )
        assert isinstance(result, ModelSyncSkipped)
        assert "could not read" in result.reason
        assert not (tmp_path / "litellm-models.json").exists()

    def test_unwritable_catalog_path_is_reported_not_raised(self, tmp_path):
        blocker = tmp_path / "file"
        blocker.write_text("")
        _, result = self._sync(self._listing(self._row("m")), blocker / "codex")
        assert isinstance(result, ModelSyncSkipped)
        assert "could not write" in result.reason

    def test_failed_replace_is_reported_and_leaves_no_temp_file(self, tmp_path):
        (tmp_path / "litellm-models.json").mkdir()
        _, result = self._sync(self._listing(self._row("m")), tmp_path)
        assert isinstance(result, ModelSyncSkipped)
        assert "could not write" in result.reason
        assert [p.name for p in tmp_path.iterdir()] == ["litellm-models.json"]

    def test_unreachable_proxy_is_reported_not_raised(self, tmp_path):
        def boom(*a, **k):
            raise requests.ConnectionError("refused")

        result = codex_model_sync_args({"CODEX_HOME": str(tmp_path)}, "http://localhost:4000", "sk-key", get=boom)
        assert isinstance(result, ModelSyncSkipped)
        assert "refused" in result.reason
        assert not (tmp_path / "litellm-models.json").exists()

    @pytest.mark.parametrize(
        ("response", "reason"),
        [(_FakeResponse(500), "HTTP 500"), (_FakeResponse(200, {"data": "nope"}), "unexpected body")],
    )
    def test_bad_response_is_reported(self, tmp_path, response, reason):
        result = codex_model_sync_args(
            {"CODEX_HOME": str(tmp_path)}, "http://localhost:4000", "sk-key", get=lambda *a, **k: response
        )
        assert isinstance(result, ModelSyncSkipped)
        assert reason in result.reason

    @pytest.mark.parametrize("binary", ["codex", "/opt/bin/codex", "codex.cmd", "/c/npm/codex.CMD"])
    def test_codex_syncs_through_the_agent_dispatch_with_the_binary_it_will_run(self, tmp_path, binary):
        run = _FakeRun()
        result = agent_model_sync_env(
            binary,
            {"CODEX_HOME": str(tmp_path)},
            "http://localhost:4000",
            "sk-key",
            False,
            get=lambda *a, **k: _FakeResponse(200, self._listing(self._row("m"))),
            run=run,
        )
        assert self._catalog_path(result) == str(tmp_path / "litellm-models.json")
        assert len(run.calls) == 3
        assert all(binary in command for command, _ in run.calls)

    def test_opencode_dispatch_never_runs_codex(self):
        def boom(*a, **k):
            raise AssertionError("only the Codex sync reads its catalog back")

        result = agent_model_sync_env(
            "opencode",
            {},
            "http://localhost:4000",
            "sk-key",
            False,
            get=lambda *a, **k: _FakeResponse(200, self._listing(self._row("m"))),
            run=boom,
        )
        assert "OPENCODE_CONFIG_CONTENT" in result

    def test_codex_lists_its_own_models_then_reads_the_catalog_back_before_launch(self, tmp_path):
        run = _FakeRun()
        _, result = self._sync(self._listing(self._row("m")), tmp_path, run=run)
        path = self._catalog_path(result)

        assert [command for command, _ in run.calls] == [
            ("codex", "debug", "models"),
            ("codex", "--version"),
            ("codex", "-c", f"model_catalog_json={json.dumps(path)}", "debug", "models"),
        ]
        for _, options in run.calls:
            assert options["env"] == {"CODEX_HOME": str(tmp_path)}
            assert options["stdin"] is subprocess.DEVNULL
            assert options["capture_output"] is True
            assert options["encoding"] == "utf-8"
            assert options["timeout"] == 10

    def test_codex_rejecting_the_catalog_skips_the_sync_and_keeps_the_file(self, tmp_path):
        stderr = (
            "Error: failed to parse model_catalog_json path `/home/me/.codex/litellm-models.json` as JSON: "
            "missing field `supports_parallel_tool_calls` at line 1 column 21648\n"
        )
        _, result = self._sync(self._listing(self._row("m")), tmp_path, run=_FakeRun(1, stderr))
        assert isinstance(result, ModelSyncSkipped)
        assert result.reason == (
            "`codex debug models` exited 1: Error: failed to parse model_catalog_json path "
            "`/home/me/.codex/litellm-models.json` as JSON: missing field `supports_parallel_tool_calls` "
            "at line 1 column 21648"
        )
        assert (tmp_path / "litellm-models.json").exists()

    def test_codex_without_debug_models_skips_the_sync(self, tmp_path):
        stderr = "error: unrecognized subcommand 'models'\n\nUsage: codex debug [OPTIONS] <COMMAND>\n"
        run = _FakeRun(2, stderr, stock=None)
        _, result = self._sync(self._listing(self._row("m")), tmp_path, run=run)
        assert isinstance(result, ModelSyncSkipped)
        assert result.reason == "`codex debug models` exited 2: error: unrecognized subcommand 'models'"
        assert len(run.calls) == 1
        assert not (tmp_path / "litellm-models.json").exists()

    def test_codex_failing_silently_is_reported(self, tmp_path):
        _, result = self._sync(self._listing(self._row("m")), tmp_path, run=_FakeRun(1))
        assert isinstance(result, ModelSyncSkipped)
        assert result.reason == "`codex debug models` exited 1: no output"

    @pytest.mark.parametrize(
        "error",
        [
            OSError("codex vanished"),
            subprocess.TimeoutExpired("codex", 10),
            UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
        ],
        ids=["oserror", "timeout", "undecodable"],
    )
    def test_unrunnable_preflight_is_reported_not_raised(self, tmp_path, error):
        def failing_run(*a, **k):
            raise error

        _, result = self._sync(self._listing(self._row("m")), tmp_path, run=failing_run)
        assert isinstance(result, ModelSyncSkipped)
        assert result.reason.startswith("`codex debug models` failed: ")
        assert str(error) in result.reason

    def test_windows_shim_preflight_goes_through_cmd_exe(self, tmp_path):
        shim = _WINDOWS_CLAUDE_CMD.replace("claude", "codex")
        run = _FakeRun()
        result = codex_model_sync_args(
            {"CODEX_HOME": str(tmp_path)},
            "http://localhost:4000",
            "sk-key",
            binary=shim,
            get=lambda *a, **k: _FakeResponse(200, self._listing(self._row("m"))),
            run=run,
        )
        override = f"model_catalog_json={json.dumps(self._catalog_path(result))}"
        doubled = override.replace('"', '""')
        assert [command for command, _ in run.calls] == [
            f'{_CMD_PREFIX}""{shim}" "debug" "models""',
            f'{_CMD_PREFIX}""{shim}" "--version""',
            f'{_CMD_PREFIX}""{shim}" "-c" "{doubled}" "debug" "models""',
        ]

    def test_default_binary_is_codex_on_path(self):
        assert _default_of(codex_model_sync_args, "binary") == "codex"

    def test_default_runner_is_subprocess_run(self):
        assert _default_of(codex_model_sync_args, "run") is subprocess.run
        assert _default_of(agent_model_sync_env, "run") is subprocess.run

    def test_skip_verify_keeps_the_launch_offline(self):
        def boom(*a, **k):
            raise AssertionError("--skip-verify must not touch the proxy")

        result = agent_model_sync_env("codex", {}, "http://localhost:4000", "sk-key", True, get=boom)
        assert isinstance(result, ModelSyncSkipped)
        assert "--skip-verify" in result.reason

    def test_default_http_client_is_requests_get(self):
        assert _default_of(codex_model_sync_args, "get") is requests.get


class TestRunAgent:
    def test_synced_args_precede_user_args_and_follow_provider_overrides(self):
        calls = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["codex", "exec", "hi"],
            base_env={},
            sync_models=lambda *a: ModelSyncArgs(("-c", 'model_catalog_json="/tmp/c.json"')),
            which=lambda name: "/usr/local/bin/codex",
            verify=lambda *a: None,
            launcher=lambda p, a, e: calls.update(args=tuple(a), env=dict(e)),
        )
        args = calls["args"]
        assert args[-2:] == ("exec", "hi")
        assert args[args.index('model_catalog_json="/tmp/c.json"') - 1] == "-c"
        assert (
            args.index('model_provider="litellm"') < args.index('model_catalog_json="/tmp/c.json"') < args.index("exec")
        )
        assert calls["env"]["OPENAI_API_KEY"] == "sk-key"
        assert "model_catalog_json" not in json.dumps(calls["env"])

    def test_opencode_2_launches_a_session_on_a_private_server(self):
        calls: Final = {}
        run: Final = _FakeOpencode()
        run_agent(
            "http://localhost:4000",
            "<API_KEY>",
            ["opencode", "run", "fix the tests"],
            base_env={"PATH": "/opt/node/bin"},
            sync_models=lambda *a: {"OPENCODE_CONFIG_CONTENT": '{"provider":{}}'},
            private_server=functools.partial(with_opencode_private_server, run=run),
            which=lambda name: "/opt/node/bin/opencode",
            verify=lambda *a: None,
            launcher=lambda p, a, e: calls.update(path=p, args=tuple(a), env=dict(e)),
        )
        assert calls["args"] == ("opencode", "run", "--standalone", "fix the tests")
        assert run.calls[0][0] == ("/opt/node/bin/opencode", "run", "fix the tests", "--help")
        assert run.calls[0][1]["env"] == {"PATH": "/opt/node/bin"}
        assert calls["env"]["OPENCODE_CONFIG_CONTENT"] == '{"provider":{}}'
        assert calls["env"]["OPENAI_API_KEY"] == "<API_KEY>"

    def test_the_service_env_fills_in_under_the_shell_and_lite_env(self) -> None:
        calls: Final[dict[str, object]] = {}
        service_env: Final = {"ANTHROPIC_API_KEY": "<SERVICE_ANTHROPIC_KEY>", "OPENAI_API_KEY": "<SERVICE_OPENAI_KEY>", "HOME": "/srv"}
        run: Final = _FakeOpencode(service_env=json.dumps(service_env))
        run_agent(
            "http://localhost:4000",
            "<API_KEY>",
            ["opencode"],
            base_env={"PATH": "/opt/node/bin", "HOME": "/home/me"},
            sync_models=lambda *a: {"OPENCODE_CONFIG_CONTENT": '{"provider":{}}'},
            private_server=functools.partial(with_opencode_private_server, run=run, warn=_unexpected_warning),
            which=lambda name: "/opt/node/bin/opencode",
            verify=lambda *a: None,
            launcher=lambda p, a, e: calls.update(args=tuple(a), env=dict(e)),
        )
        assert calls["args"] == ("opencode", "--standalone")
        assert calls["env"] == {
            "PATH": "/opt/node/bin",
            "HOME": "/home/me",
            "ANTHROPIC_API_KEY": "<SERVICE_ANTHROPIC_KEY>",
            "OPENAI_API_KEY": "<API_KEY>",
            "OPENAI_BASE_URL": "http://localhost:4000/v1",
            "OPENCODE_CONFIG_CONTENT": '{"provider":{}}',
        }

    def test_a_model_list_too_large_to_pass_on_launches_with_the_config_it_started_with(self):
        launches = []

        def launcher(path, args, env):
            launches.append(env.get("OPENCODE_CONFIG_CONTENT"))
            if len(launches) == 1:
                raise OSError(errno.E2BIG, "Argument list too long")

        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["opencode"],
            base_env={"OPENCODE_CONFIG_CONTENT": '{"skills":{}}'},
            sync_models=lambda *a: {"OPENCODE_CONFIG_CONTENT": '{"skills":{},"provider":{}}'},
            private_server=_no_private_server,
            which=lambda name: "/usr/local/bin/opencode",
            verify=lambda *a: None,
            launcher=launcher,
        )
        assert launches == ['{"skills":{},"provider":{}}', '{"skills":{}}']

    def test_a_model_list_too_large_to_pass_on_relaunches_on_the_same_private_server(self) -> None:
        launches: Final[list[tuple[tuple[str, ...], dict[str, str]]]] = []
        warnings: Final[list[str]] = []

        def launcher(path: str, args: Sequence[str], env: Mapping[str, str]) -> None:
            launches.append((tuple(args), dict(env)))
            if len(launches) == 1:
                raise OSError(errno.E2BIG, "Argument list too long")

        run_agent(
            "http://localhost:4000",
            "<API_KEY>",
            ["opencode", "run", "hi"],
            base_env={"PATH": "/opt/node/bin"},
            sync_models=lambda *a: {"OPENCODE_CONFIG_CONTENT": '{"provider":{}}'},
            private_server=functools.partial(
                with_opencode_private_server,
                run=_FakeOpencode(service_env=json.dumps({"ANTHROPIC_API_KEY": "<SERVICE_ANTHROPIC_KEY>"})),
                warn=_unexpected_warning,
            ),
            which=lambda name: "/opt/node/bin/opencode",
            verify=lambda *a: None,
            launcher=launcher,
            warn=warnings.append,
        )
        assert [args for args, _ in launches] == [("opencode", "run", "--standalone", "hi")] * 2
        assert "OPENCODE_CONFIG_CONTENT" not in launches[1][1]
        assert launches[1][1]["ANTHROPIC_API_KEY"] == "<SERVICE_ANTHROPIC_KEY>"
        assert launches[1][1]["OPENAI_API_KEY"] == "<API_KEY>"
        assert len(warnings) == 1

    def test_synced_model_config_reaches_the_agent_alongside_profile_env(self):
        calls = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["opencode"],
            base_env={"HOME": "/home/me"},
            sync_models=lambda *a: {"OPENCODE_CONFIG_CONTENT": '{"provider":{}}'},
            which=lambda name: "/usr/local/bin/opencode",
            private_server=_no_private_server,
            verify=lambda *a: None,
            launcher=lambda p, a, e: calls.update(env=dict(e)),
        )
        assert calls["env"]["OPENCODE_CONFIG_CONTENT"] == '{"provider":{}}'
        assert calls["env"]["OPENAI_BASE_URL"] == "http://localhost:4000/v1"
        assert calls["env"]["OPENAI_API_KEY"] == "sk-key"
        assert calls["env"]["HOME"] == "/home/me"

    def test_copilot_launches_on_the_synced_picker_file_with_the_model_flag_renamed(self, tmp_path):
        calls = {}
        listing = {"object": "list", "data": [{"id": "proxy-model", "object": "model", "mode": "chat"}]}
        run_agent(
            "http://localhost:4000",
            "<API_KEY>",
            ["copilot", "--model", "proxy-model", "-p", "hi"],
            base_env={"COPILOT_HOME": str(tmp_path), "COPILOT_PROVIDERS_CONFIG": "/home/me/providers.json"},
            sync_models=lambda binary, env, base_url, api_key, skip_verify, args: agent_model_sync_env(
                binary,
                env,
                base_url,
                api_key,
                skip_verify,
                args,
                get=lambda *a, **k: _FakeResponse(200, listing),
                run=_COPILOT_CURRENT,
            ),
            which=lambda name: "/usr/local/bin/copilot",
            verify=lambda *a: None,
            launcher=lambda p, a, e: calls.update(binary=p, args=tuple(a), env=dict(e)),
        )
        assert calls == {
            "binary": "/usr/local/bin/copilot",
            "args": ("copilot", "--model", "litellm/proxy-model", "-p", "hi"),
            "env": {
                "COPILOT_HOME": str(tmp_path),
                "COPILOT_PROVIDER_TYPE": "openai",
                "COPILOT_PROVIDER_BASE_URL": "http://localhost:4000/v1",
                "COPILOT_PROVIDER_API_KEY": "<API_KEY>",
                "COPILOT_PROVIDER_BEARER_TOKEN": "<API_KEY>",
                "COPILOT_PROVIDERS_CONFIG": str(next(tmp_path.glob("litellm-providers-*.json"))),
                "COPILOT_MODEL": "litellm/proxy-model",
            },
        }

    def test_sync_gets_the_launch_inputs_and_runs_after_verify(self):
        order = []
        calls = {}

        def fake_sync(command, base_env, base_url, api_key, skip_verify, args):
            order.append("sync")
            calls["args"] = (command, dict(base_env), base_url, api_key, skip_verify, args)
            return {"OPENCODE_CONFIG_CONTENT": '{"provider":{"litellm":{}}}'}

        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["opencode", "run", "hi"],
            base_env={"HOME": "/home/me"},
            sync_models=fake_sync,
            which=lambda name: "/usr/local/bin/opencode",
            private_server=_no_private_server,
            verify=lambda *a: order.append("verify"),
            launcher=lambda p, a, e: order.append("launch"),
        )
        assert order == ["verify", "sync", "launch"]
        assert calls["args"] == (
            "/usr/local/bin/opencode",
            {"HOME": "/home/me"},
            "http://localhost:4000",
            "sk-key",
            False,
            ("run", "hi"),
        )

    def test_unreachable_proxy_is_not_asked_for_models(self):
        def failing_verify(*a):
            raise AgentRunError("Could not reach the LiteLLM proxy")

        def boom(*a):
            raise AssertionError("a failed key check must not be followed by a model fetch")

        with pytest.raises(AgentRunError):
            run_agent(
                "http://localhost:4000",
                "sk-key",
                ["opencode"],
                base_env={},
                sync_models=boom,
                which=lambda name: "/usr/local/bin/opencode",
                private_server=_no_private_server,
                verify=failing_verify,
                launcher=lambda *a: None,
            )

    def test_skip_verify_reaches_the_sync_which_reports_the_skip(self):
        warnings = []
        calls = {}

        def fake_sync(command, base_env, base_url, api_key, skip_verify, args):
            calls["skip_verify"] = skip_verify
            return ModelSyncSkipped("offline")

        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["opencode"],
            skip_verify=True,
            base_env={},
            sync_models=fake_sync,
            warn=warnings.append,
            which=lambda name: "/usr/local/bin/opencode",
            private_server=_no_private_server,
            verify=lambda *a: pytest.fail("--skip-verify must not verify"),
            launcher=lambda p, a, e: calls.update(env=dict(e)),
        )
        assert calls["skip_verify"] is True
        assert "OPENCODE_CONFIG_CONTENT" not in calls["env"]
        assert warnings == ["litellm: not syncing OpenCode models from the proxy: offline"]

    def test_skipped_sync_still_launches_with_plain_openai_env(self):
        calls = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["opencode"],
            base_env={},
            sync_models=lambda *a: ModelSyncSkipped("proxy said no"),
            warn=lambda message: calls.setdefault("warned", message),
            which=lambda name: "/usr/local/bin/opencode",
            private_server=_no_private_server,
            verify=lambda *a: None,
            launcher=lambda p, a, e: calls.update(env=dict(e)),
        )
        assert calls["env"]["OPENAI_BASE_URL"] == "http://localhost:4000/v1"
        assert "OPENCODE_CONFIG_CONTENT" not in calls["env"]
        assert "proxy said no" in calls["warned"]

    def test_a_skipped_sync_still_hands_over_the_starting_model_it_found(self):
        calls = {}
        run_agent(
            "http://localhost:4000",
            "<API_KEY>",
            ["copilot"],
            base_env={},
            sync_models=lambda *a: ModelSyncSkipped("could not write", {"COPILOT_MODEL": "first-chat"}),
            warn=lambda message: calls.setdefault("warned", message),
            which=lambda name: "/usr/local/bin/copilot",
            verify=lambda *a: None,
            launcher=lambda p, a, e: calls.update(env=dict(e)),
        )
        assert calls["env"]["COPILOT_MODEL"] == "first-chat"
        assert "could not write" in calls["warned"]

    def test_non_opencode_agent_is_not_warned_about_model_sync(self):
        warnings = []
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["claude"],
            base_env={},
            warn=warnings.append,
            which=lambda name: "/usr/local/bin/claude",
            verify=lambda *a: None,
            launcher=lambda *a: None,
            sync_models=agent_model_sync_env,
        )
        assert warnings == []

    def test_default_sync_is_the_agent_model_sync(self):
        assert _default_of(run_agent, "sync_models") is agent_model_sync_env

    def test_wires_env_and_launches_resolved_binary(self):
        calls = {}

        def fake_launcher(path, args, env):
            calls["path"] = path
            calls["args"] = tuple(args)
            calls["env"] = dict(env)

        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["claude", "--resume"],
            base_env={"PATH": "/usr/bin", "ANTHROPIC_API_KEY": "leaked"},
            which=lambda name: "/usr/local/bin/claude",
            verify=lambda *a: None,
            launcher=fake_launcher,
        )

        assert calls["path"] == "/usr/local/bin/claude"
        assert calls["args"] == ("claude", "--resume")
        env = calls["env"]
        assert env["ANTHROPIC_BASE_URL"] == "http://localhost:4000"
        assert env["ANTHROPIC_AUTH_TOKEN"] == "sk-key"
        assert env["ENABLE_TOOL_SEARCH"] == "true"
        assert "ANTHROPIC_API_KEY" not in env
        assert "OPENAI_BASE_URL" not in env

    def test_codex_gets_openai_env(self):
        calls = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["codex"],
            base_env={},
            which=lambda name: "/usr/local/bin/codex",
            verify=lambda *a: None,
            launcher=lambda p, a, e: calls.update(env=dict(e)),
        )
        assert calls["env"]["OPENAI_BASE_URL"] == "http://localhost:4000/v1"
        assert calls["env"]["OPENAI_API_KEY"] == "sk-key"
        assert "ANTHROPIC_BASE_URL" not in calls["env"]
        assert "ENABLE_TOOL_SEARCH" not in calls["env"]

    def test_codex_injects_proxy_provider_args_before_user_args(self):
        calls = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["codex", "exec", "do a thing"],
            base_env={},
            which=lambda name: "/usr/local/bin/codex",
            verify=lambda *a: None,
            launcher=lambda p, a, e: calls.update(args=tuple(a)),
        )
        args = calls["args"]
        assert args[0] == "codex"
        assert args[-2:] == ("exec", "do a thing")
        assert 'model_provider="litellm"' in args
        assert 'model_providers.litellm.base_url="http://localhost:4000/v1"' in args
        # overrides must precede the codex subcommand so codex parses them
        assert args.index('model_provider="litellm"') < args.index("exec")

    def test_pi_preparer_runs_after_verify_and_before_launch(self):
        order = []
        captured = {}

        def fake_prepare(base_url, api_key, base_env):
            order.append("prepare")
            captured["args"] = (base_url, api_key, dict(base_env))
            return []

        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["pi"],
            base_env={"HOME": "/home/u"},
            which=lambda name: "/usr/local/bin/pi",
            verify=lambda *a: order.append("verify"),
            launcher=lambda *a: order.append("launch"),
            preparers={"pi": fake_prepare},
        )
        assert order == ["verify", "prepare", "launch"]
        assert captured["args"] == (
            "http://localhost:4000",
            "sk-key",
            {"HOME": "/home/u"},
        )

    def test_pi_prepared_args_precede_user_args_and_env_has_proxy_key(self):
        calls = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["pi", "-p", "hello"],
            base_env={},
            which=lambda name: "/usr/local/bin/pi",
            verify=lambda *a: None,
            launcher=lambda p, a, e: calls.update(args=tuple(a), env=dict(e)),
            preparers={"pi": lambda *a: ["--model", "litellm/m-1"]},
        )
        assert calls["args"] == ("pi", "--model", "litellm/m-1", "-p", "hello")
        assert calls["env"]["LITELLM_PROXY_API_KEY"] == "sk-key"
        assert "OPENAI_API_KEY" not in calls["env"]
        assert "ANTHROPIC_BASE_URL" not in calls["env"]

    def test_failed_preparer_aborts_before_launch(self):
        launched = []

        def boom(*a):
            raise AgentRunError("sync failed")

        with pytest.raises(AgentRunError, match="sync failed"):
            run_agent(
                "http://localhost:4000",
                "sk-key",
                ["pi"],
                base_env={},
                which=lambda name: "/usr/local/bin/pi",
                verify=lambda *a: None,
                launcher=lambda *a: launched.append(a),
                preparers={"pi": boom},
            )
        assert launched == []

    def test_prepare_pi_syncs_models_json_and_pins_first_model(self, tmp_path):
        from litellm.proxy.client.cli.commands.agents import prepare_pi

        def fake_get(url, headers, timeout):
            if url.endswith("/model_group/info"):
                return _FakeJsonResponse(
                    200,
                    {"data": [{"model_group": "m-first", "max_input_tokens": 131072, "max_output_tokens": 8192}]},
                )
            return _FakeJsonResponse(200, {"data": [{"id": "m-first"}, {"id": "m-second"}]})

        pin = prepare_pi(
            "http://localhost:4000",
            "sk-key",
            {"PI_CODING_AGENT_DIR": str(tmp_path)},
            get=fake_get,
        )

        assert pin == ("--model", "litellm/m-first")
        import json

        written = json.loads((tmp_path / "models.json").read_text())
        assert written["providers"]["litellm"]["apiKey"] == "$LITELLM_PROXY_API_KEY"
        assert written["providers"]["litellm"]["models"] == [
            {"id": "m-first", "contextWindow": 131072, "maxTokens": 8192},
            {"id": "m-second"},
        ]

    def test_prepare_pi_surfaces_fetch_failure_as_agent_error(self, tmp_path):
        from litellm.proxy.client.cli.commands.agents import prepare_pi

        with pytest.raises(AgentRunError, match="HTTP 500"):
            prepare_pi(
                "http://localhost:4000",
                "sk-key",
                {"PI_CODING_AGENT_DIR": str(tmp_path)},
                get=lambda *a, **k: _FakeJsonResponse(500),
            )

    def test_claude_has_no_preparer(self):
        prepared = []

        def fake_prepare(*a):
            prepared.append(a)
            return []

        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["claude"],
            base_env={},
            which=lambda name: "/usr/local/bin/claude",
            verify=lambda *a: None,
            launcher=lambda *a: None,
            preparers={"pi": fake_prepare},
        )
        assert prepared == []

    def test_claude_launches_without_injected_args(self):
        calls = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["claude", "--resume"],
            base_env={},
            which=lambda name: "/usr/local/bin/claude",
            verify=lambda *a: None,
            launcher=lambda p, a, e: calls.update(args=tuple(a)),
        )
        assert calls["args"] == ("claude", "--resume")

    @pytest.mark.parametrize(
        ("args", "project_local", "user", "key_from_stored_login", "exports_the_key"),
        [
            ((), {}, {"apiKeyHelper": LITE_HELPER}, True, False),
            ((), {}, {"apiKeyHelper": LITE_HELPER}, False, True),
            ((), {}, {"apiKeyHelper": LITE_HELPER.replace("localhost:4000", "other-proxy:4000")}, True, True),
            ((), {}, {"apiKeyHelper": "/opt/mine/helper"}, True, True),
            ((), {"apiKeyHelper": "/opt/mine/helper"}, {"apiKeyHelper": LITE_HELPER}, True, True),
            ((), {}, {}, True, True),
            (("--settings", '{"apiKeyHelper":""}'), {}, {"apiKeyHelper": LITE_HELPER}, True, True),
            (("--settings={}",), {}, {"apiKeyHelper": LITE_HELPER}, True, False),
        ],
        ids=[
            "lites-helper-for-this-proxy",
            "key-passed-with-api-key",
            "another-proxy",
            "users-own-helper",
            "project-helper-wins",
            "no-helper",
            "settings-flag-disables-the-helper",
            "settings-flag-without-a-helper",
        ],
    )
    def test_claude_takes_the_key_from_lites_renewing_helper_only_when_it_is_the_one_claude_code_runs(
        self, tmp_path, monkeypatch, args, project_local, user, key_from_stored_login, exports_the_key
    ):
        files = {
            tmp_path / "repo" / ".claude" / "settings.local.json": project_local,
            tmp_path / "cfg" / "settings.json": user,
        }
        monkeypatch.chdir(tmp_path)
        launched = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["claude", *args],
            base_env={"CLAUDE_CONFIG_DIR": str(tmp_path / "cfg"), "ANTHROPIC_AUTH_TOKEN": "sk-stale"},
            which=lambda name: f"/usr/local/bin/{name}",
            verify=lambda *a: None,
            launcher=lambda p, a, e: launched.update(env=dict(e)),
            read_settings=lambda path: files.get(path, {}),
            project_dir=tmp_path / "repo",
            key_from_stored_login=key_from_stored_login,
        )
        assert launched["env"]["ANTHROPIC_BASE_URL"] == "http://localhost:4000"
        assert launched["env"].get("ANTHROPIC_AUTH_TOKEN") == ("sk-key" if exports_the_key else None)

    @pytest.mark.parametrize(
        ("args", "user", "key_from_stored_login", "expected_overlay"),
        [
            (
                (),
                {"apiKeyHelper": LITE_HELPER},
                False,
                {"apiKeyHelper": "", "env": {"ANTHROPIC_AUTH_TOKEN": "sk-key", "ANTHROPIC_BASE_URL": PROXY}},
            ),
            ((), {"apiKeyHelper": LITE_HELPER.replace("/usr/local/bin/lite", "/opt/other-venv/bin/lite")}, True, None),
            (
                (),
                {
                    "apiKeyHelper": LITE_HELPER.replace("http://localhost:4000", OTHER_PROXY),
                    "env": {"ANTHROPIC_BASE_URL": OTHER_PROXY, "ANTHROPIC_AUTH_TOKEN": ""},
                },
                True,
                {"apiKeyHelper": "", "env": {"ANTHROPIC_AUTH_TOKEN": "sk-key", "ANTHROPIC_BASE_URL": PROXY}},
            ),
            ((), {"apiKeyHelper": LITE_HELPER}, True, None),
            ((), {"apiKeyHelper": "/opt/mine/helper"}, False, None),
            (
                ("--settings", '{"model":"opus"}'),
                {"apiKeyHelper": LITE_HELPER},
                False,
                {
                    "apiKeyHelper": "",
                    "model": "opus",
                    "env": {"ANTHROPIC_AUTH_TOKEN": "sk-key", "ANTHROPIC_BASE_URL": PROXY},
                },
            ),
            (
                ("--settings", '{"apiKeyHelper":"","env":{"FOO":"1"}}'),
                {"apiKeyHelper": LITE_HELPER},
                True,
                {
                    "apiKeyHelper": "",
                    "env": {"ANTHROPIC_AUTH_TOKEN": "sk-key", "ANTHROPIC_BASE_URL": PROXY, "FOO": "1"},
                },
            ),
            (
                ("--settings", '{"apiKeyHelper":"/opt/mine/helper","env":{"ANTHROPIC_AUTH_TOKEN":"sk-mine"}}'),
                {"apiKeyHelper": LITE_HELPER},
                False,
                {
                    "apiKeyHelper": "/opt/mine/helper",
                    "env": {"ANTHROPIC_AUTH_TOKEN": "sk-mine", "ANTHROPIC_BASE_URL": PROXY},
                },
            ),
        ],
        ids=[
            "key-passed-with-api-key",
            "helper-from-another-lite-install-renews-the-same-login",
            "helper-for-another-proxy",
            "lites-helper-renews-the-stored-key",
            "users-own-helper",
            "users-settings-flag-is-merged",
            "users-settings-flag-turns-the-helper-off",
            "users-settings-flag-keeps-its-own-credentials",
        ],
    )
    def test_claude_sends_the_key_the_launch_resolved_when_lites_helper_would_not_renew_it(
        self, tmp_path, args, user, key_from_stored_login, expected_overlay
    ):
        """`lite login --pkce --config-claude` blanks ANTHROPIC_AUTH_TOKEN beside its helper, so an exported key
        would be dropped and only a `--settings` overlay can carry it."""
        launched = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["claude", *args],
            base_env={"CLAUDE_CONFIG_DIR": str(tmp_path / "cfg")},
            which=lambda name: f"/usr/local/bin/{name}",
            verify=lambda *a: None,
            launcher=lambda p, a, e: launched.update(args=tuple(a)),
            read_settings=lambda path: user if path == tmp_path / "cfg" / "settings.json" else {},
            write_overlay=_overlay_writer(tmp_path),
            project_dir=tmp_path / "repo",
            key_from_stored_login=key_from_stored_login,
        )
        if expected_overlay is None:
            assert launched["args"] == ("claude", *args)
        else:
            assert launched["args"][:2] == ("claude", "--settings") and len(launched["args"]) == 3
            assert _overlay(launched["args"]) == expected_overlay

    @pytest.mark.parametrize("project_helper", ["", "/opt/project/helper"], ids=["disabled", "its-own"])
    @pytest.mark.parametrize("key_from_stored_login", [True, False], ids=["stored-login", "api-key"])
    def test_claude_sends_the_launch_key_when_a_project_helper_sits_over_a_pkce_login(
        self, tmp_path, project_helper, key_from_stored_login
    ):
        files = {
            tmp_path / "repo" / ".claude" / "settings.json": {"apiKeyHelper": project_helper},
            tmp_path / "cfg" / "settings.json": {"apiKeyHelper": LITE_HELPER, "env": {"ANTHROPIC_AUTH_TOKEN": ""}},
        }
        launched = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["claude"],
            base_env={"CLAUDE_CONFIG_DIR": str(tmp_path / "cfg")},
            which=lambda name: f"/usr/local/bin/{name}",
            verify=lambda *a: None,
            launcher=lambda p, a, e: launched.update(args=tuple(a)),
            read_settings=lambda path: files.get(path, {}),
            write_overlay=_overlay_writer(tmp_path),
            project_dir=tmp_path / "repo",
            key_from_stored_login=key_from_stored_login,
        )
        assert _overlay(launched["args"]) == {
            "apiKeyHelper": "",
            "env": {"ANTHROPIC_AUTH_TOKEN": "sk-key", "ANTHROPIC_BASE_URL": PROXY},
        }

    def test_concurrent_key_launches_each_read_their_own_settings_file(self, tmp_path):
        config_dir = tmp_path / "cfg"

        def launch(base_url, api_key, *, subscription=False):
            launched = {}
            run_agent(
                base_url,
                api_key,
                ["claude"],
                subscription=subscription,
                base_env={"CLAUDE_CONFIG_DIR": str(config_dir)},
                which=lambda name: f"/usr/local/bin/{name}",
                verify=lambda *a: None,
                verify_subscription=lambda *a: None,
                launcher=lambda p, a, e: launched.update(args=tuple(a)),
                read_settings=lambda path: {"apiKeyHelper": LITE_HELPER, "env": {"ANTHROPIC_AUTH_TOKEN": ""}},
                project_dir=tmp_path / "repo",
            )
            return Path(launched["args"][launched["args"].index("--settings") + 1])

        first = launch(PROXY, "sk-a")
        second = launch(OTHER_PROXY, "sk-b")
        subscription = launch(PROXY, "sk-a", subscription=True)
        assert len({first, second, subscription}) == 3
        assert json.loads(first.read_text())["env"] == {"ANTHROPIC_AUTH_TOKEN": "sk-a", "ANTHROPIC_BASE_URL": PROXY}
        assert json.loads(second.read_text())["env"] == {
            "ANTHROPIC_AUTH_TOKEN": "sk-b",
            "ANTHROPIC_BASE_URL": OTHER_PROXY,
        }
        assert launch(PROXY, "sk-a") == first
        assert sorted(path.name for path in config_dir.iterdir()) == sorted(
            path.name for path in (first, second, subscription)
        )
        if os.name == "posix":
            assert {stat.S_IMODE(path.stat().st_mode) for path in (first, second, subscription)} == {0o600}

    def test_an_unreadable_settings_flag_beside_lites_helper_fails_before_launch(self, tmp_path):
        launched = {}
        with pytest.raises(AgentRunError, match="file not found"):
            run_agent(
                "http://localhost:4000",
                "sk-key",
                ["claude", "--settings", "missing.json"],
                base_env={"CLAUDE_CONFIG_DIR": str(tmp_path / "cfg")},
                which=lambda name: f"/usr/local/bin/{name}",
                verify=lambda *a: None,
                launcher=lambda p, a, e: launched.update(args=tuple(a)),
                read_settings=lambda path: {"apiKeyHelper": LITE_HELPER},
                write_overlay=_overlay_writer(tmp_path),
                project_dir=tmp_path / "repo",
            )
        assert launched == {}

    def test_a_malformed_settings_file_still_launches_claude_with_the_key(self, tmp_path):
        def unreadable(path):
            raise ClaudeSettingsError(f"{path} contains invalid JSON")

        launched = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["claude"],
            base_env={"CLAUDE_CONFIG_DIR": str(tmp_path / "cfg")},
            which=lambda name: f"/usr/local/bin/{name}",
            verify=lambda *a: None,
            launcher=lambda p, a, e: launched.update(env=dict(e)),
            read_settings=unreadable,
            project_dir=tmp_path / "repo",
        )
        assert launched["env"]["ANTHROPIC_AUTH_TOKEN"] == "sk-key"

    def test_missing_binary_raises_with_install_hint(self):
        with pytest.raises(AgentRunError, match=r"claude.*Install it first"):
            run_agent(
                "http://localhost:4000",
                "sk-key",
                ["claude"],
                base_env={},
                which=lambda name: None,
                verify=lambda *a: None,
                launcher=lambda *a: None,
            )

    def test_skip_verify_does_not_call_verify(self):
        verified = []
        launched = []
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["claude"],
            skip_verify=True,
            base_env={},
            which=lambda name: "/usr/local/bin/claude",
            verify=lambda *a: verified.append(a),
            launcher=lambda *a: launched.append(a),
        )
        assert verified == []
        assert len(launched) == 1

    def test_verify_failure_aborts_before_launch(self):
        launched = []

        def boom(*a):
            raise AgentRunError("rejected")

        with pytest.raises(AgentRunError):
            run_agent(
                "http://localhost:4000",
                "sk-key",
                ["claude"],
                base_env={},
                which=lambda name: "/usr/local/bin/claude",
                verify=boom,
                launcher=lambda *a: launched.append(a),
            )
        assert launched == []

    def test_empty_command_raises(self):
        with pytest.raises(AgentRunError):
            run_agent("http://localhost:4000", "sk-key", [])

    @pytest.mark.parametrize("subscription", [True, False])
    def test_codex_stop_hook_is_added_only_when_codex_sends_the_key_as_its_openai_key(self, subscription):
        launched = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["codex"],
            subscription=subscription,
            base_env={"OPENAI_API_KEY": "sk-users-own-openai-key"},
            which=lambda name: "/usr/local/bin/codex",
            verify=lambda *a: None,
            verify_subscription=lambda *a: None,
            sync_models=lambda *a: ModelSyncSkipped("not needed"),
            warn=lambda message: None,
            launcher=lambda p, a, e: launched.update(args=tuple(a)),
            preparers={"codex": lambda *a: ("-c", "hooks.Stop=lite")},
        )
        assert ("hooks.Stop=lite" in launched["args"]) is not subscription

    def test_subscription_launch_probes_with_the_header_and_exports_it(self):
        probed = []
        launched = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["claude"],
            subscription=True,
            base_env={"ANTHROPIC_AUTH_TOKEN": "stale"},
            which=lambda name: "/usr/local/bin/claude",
            verify=lambda *a: probed.append(("bearer", a)),
            verify_subscription=lambda *a: probed.append(("header", a)),
            launcher=lambda p, a, e: launched.update(env=dict(e)),
            read_settings=lambda path: {},
        )
        assert probed == [("header", ("http://localhost:4000", "sk-key"))]
        assert launched["env"]["ANTHROPIC_CUSTOM_HEADERS"] == "x-litellm-api-key: Bearer sk-key"
        assert "ANTHROPIC_AUTH_TOKEN" not in launched["env"]

    def test_subscription_launch_blanks_the_credentials_and_helper_claude_code_would_load_from_settings(self, tmp_path):
        launched = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["claude", "--resume"],
            subscription=True,
            base_env={},
            which=lambda name: "/usr/local/bin/claude",
            verify_subscription=lambda *a: None,
            launcher=lambda p, a, e: launched.update(args=tuple(a)),
            read_settings=lambda path: {},
            write_overlay=_overlay_writer(tmp_path),
        )
        assert launched["args"][:2] == ("claude", "--settings")
        assert _overlay(launched["args"]) == {
            "apiKeyHelper": "",
            "env": {
                "ANTHROPIC_AUTH_TOKEN": "",
                "ANTHROPIC_API_KEY": "",
                "ANTHROPIC_CUSTOM_HEADERS": "x-litellm-api-key: Bearer sk-key",
            },
        }
        assert launched["args"][3:] == ("--resume",)

    def test_subscription_launch_keeps_the_key_out_of_argv_and_in_one_private_file_next_to_settings_json(
        self, tmp_path
    ):
        config_dir = tmp_path / "cfg"
        config_dir.mkdir()
        stale = config_dir / "litellm-subscription-overlay.json"
        stale.write_text('{"env": {"ANTHROPIC_CUSTOM_HEADERS": "x-litellm-api-key: Bearer old-key"}}')
        stale.chmod(0o644)
        launched = {}
        for _ in range(2):
            run_agent(
                "http://localhost:4000",
                "sk-key",
                ["claude"],
                subscription=True,
                base_env={"CLAUDE_CONFIG_DIR": str(config_dir)},
                which=lambda name: "/usr/local/bin/claude",
                verify_subscription=lambda *a: None,
                launcher=lambda p, a, e: launched.update(args=list(a)),
                read_settings=lambda path: {},
            )
        assert "sk-key" not in " ".join(launched["args"])
        assert Path(launched["args"][2]) == stale
        assert sorted(path.name for path in config_dir.iterdir()) == ["litellm-subscription-overlay.json"]
        assert json.loads(stale.read_text())["env"]["ANTHROPIC_CUSTOM_HEADERS"] == "x-litellm-api-key: Bearer sk-key"
        if os.name == "posix":
            assert stat.S_IMODE(stale.stat().st_mode) == 0o600

    def test_subscription_launch_accepts_inline_settings_json_longer_than_a_file_name(self, tmp_path):
        long_value = "a" * 400
        launched = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["claude", "--settings", json.dumps({"env": {"FOO": long_value}})],
            subscription=True,
            base_env={},
            which=lambda name: "/usr/local/bin/claude",
            verify_subscription=lambda *a: None,
            launcher=lambda p, a, e: launched.update(args=list(a)),
            read_settings=lambda path: {},
            write_overlay=_overlay_writer(tmp_path),
        )
        assert _overlay(launched["args"])["env"]["FOO"] == long_value

    def test_subscription_launch_reports_a_missing_settings_file_as_a_clean_cli_error(self, tmp_path):
        with pytest.raises(AgentRunError, match="file not found"):
            run_agent(
                "http://localhost:4000",
                "sk-key",
                ["claude", "--settings", str(tmp_path / "nope.json")],
                subscription=True,
                base_env={},
                which=lambda name: "/usr/local/bin/claude",
                verify_subscription=lambda *a: None,
                launcher=lambda *a: None,
                read_settings=lambda path: {},
                write_overlay=_overlay_writer(tmp_path),
            )

    def test_subscription_launch_reads_the_settings_files_claude_code_merges_below_the_flag(self, tmp_path):
        seen = []
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["claude"],
            subscription=True,
            base_env={"CLAUDE_CONFIG_DIR": str(tmp_path / "cfg")},
            which=lambda name: "/usr/local/bin/claude",
            verify_subscription=lambda *a: None,
            launcher=lambda *a: None,
            read_settings=lambda path: seen.append(path) or {},
            write_overlay=_overlay_writer(tmp_path),
            project_dir=tmp_path / "repo",
        )
        assert seen == [
            tmp_path / "repo" / ".claude" / "settings.local.json",
            tmp_path / "repo" / ".claude" / "settings.json",
            tmp_path / "cfg" / "settings.json",
        ]

    @pytest.mark.parametrize("separate_flag", [True, False])
    def test_subscription_launch_merges_the_blanks_into_the_users_settings_flag(self, tmp_path, separate_flag):
        settings_file = tmp_path / "mine.json"
        settings_file.write_text('{"model": "opus", "env": {"ANTHROPIC_AUTH_TOKEN": "mine", "FOO": "bar"}}')
        user_flag = ["--settings", str(settings_file)] if separate_flag else [f"--settings={settings_file}"]
        launched = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["claude", "--resume", *user_flag, "-p", "hi"],
            subscription=True,
            base_env={},
            which=lambda name: "/usr/local/bin/claude",
            verify_subscription=lambda *a: None,
            launcher=lambda p, a, e: launched.update(args=list(a)),
            read_settings=lambda path: {},
            write_overlay=_overlay_writer(tmp_path),
        )
        assert launched["args"][:2] == ["claude", "--settings"]
        assert _overlay(launched["args"]) == {
            "model": "opus",
            "apiKeyHelper": "",
            "env": {
                "ANTHROPIC_AUTH_TOKEN": "",
                "FOO": "bar",
                "ANTHROPIC_API_KEY": "",
                "ANTHROPIC_CUSTOM_HEADERS": "x-litellm-api-key: Bearer sk-key",
            },
        }
        assert launched["args"][3:] == ["--resume", "-p", "hi"]

    def test_subscription_launch_merges_the_blanks_into_inline_settings_json(self, tmp_path):
        launched = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["claude", "--settings", '{"env": {"ANTHROPIC_API_KEY": "mine"}, "theme": "dark"}'],
            subscription=True,
            base_env={},
            which=lambda name: "/usr/local/bin/claude",
            verify_subscription=lambda *a: None,
            launcher=lambda p, a, e: launched.update(args=list(a)),
            read_settings=lambda path: {},
            write_overlay=_overlay_writer(tmp_path),
        )
        assert launched["args"][:2] == ["claude", "--settings"]
        assert _overlay(launched["args"]) == {
            "theme": "dark",
            "apiKeyHelper": "",
            "env": {
                "ANTHROPIC_API_KEY": "",
                "ANTHROPIC_AUTH_TOKEN": "",
                "ANTHROPIC_CUSTOM_HEADERS": "x-litellm-api-key: Bearer sk-key",
            },
        }
        assert launched["args"][3:] == []

    @pytest.mark.parametrize(
        ("flag_headers", "local_headers", "project_headers", "user_headers", "expected"),
        [
            ("X-Flag: f", "X-Local: l", "X-Proj: p", "X-User: u", "X-Flag: f\nx-litellm-api-key: Bearer sk-key"),
            (None, "X-Local: l", "X-Proj: p", "X-User: u", "X-Local: l\nx-litellm-api-key: Bearer sk-key"),
            (
                None,
                None,
                "X-Proj: p\nx-litellm-api-key: Bearer stale",
                "X-User: u",
                "X-Proj: p\nx-litellm-api-key: Bearer sk-key",
            ),
            (None, None, None, "X-User: u", "X-User: u\nx-litellm-api-key: Bearer sk-key"),
            (None, None, None, None, "X-Proc: h\nx-litellm-api-key: Bearer sk-key"),
        ],
    )
    def test_subscription_overlay_keeps_the_custom_headers_claude_code_would_apply_and_adds_the_key(
        self, tmp_path, flag_headers, local_headers, project_headers, user_headers, expected
    ):
        """Claude Code applies settings `env` over the process env, in precedence order, so the overlay must too."""
        user_flag = (
            ["--settings", json.dumps({"env": {"ANTHROPIC_CUSTOM_HEADERS": flag_headers}})] if flag_headers else []
        )
        files = {
            tmp_path / "repo" / ".claude" / "settings.local.json": local_headers,
            tmp_path / "repo" / ".claude" / "settings.json": project_headers,
            tmp_path / "cfg" / "settings.json": user_headers,
        }
        launched = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["claude", *user_flag],
            subscription=True,
            base_env={"ANTHROPIC_CUSTOM_HEADERS": "X-Proc: h", "CLAUDE_CONFIG_DIR": str(tmp_path / "cfg")},
            which=lambda name: "/usr/local/bin/claude",
            verify_subscription=lambda *a: None,
            launcher=lambda p, a, e: launched.update(args=list(a), env=dict(e)),
            read_settings=lambda path: {"env": {"ANTHROPIC_CUSTOM_HEADERS": files[path]}} if files[path] else {},
            write_overlay=_overlay_writer(tmp_path),
            project_dir=tmp_path / "repo",
        )
        assert _overlay(launched["args"])["env"]["ANTHROPIC_CUSTOM_HEADERS"] == expected
        assert launched["env"]["ANTHROPIC_CUSTOM_HEADERS"] == "X-Proc: h\nx-litellm-api-key: Bearer sk-key"

    def test_subscription_launch_strips_every_settings_flag_and_merges_the_last_one_claude_code_would_keep(
        self, tmp_path
    ):
        launched = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            [
                "claude",
                "--settings",
                '{"env": {"ANTHROPIC_AUTH_TOKEN": "first"}, "theme": "light"}',
                "--resume",
                '--settings={"theme": "dark"}',
            ],
            subscription=True,
            base_env={},
            which=lambda name: "/usr/local/bin/claude",
            verify_subscription=lambda *a: None,
            launcher=lambda p, a, e: launched.update(args=list(a)),
            read_settings=lambda path: {},
            write_overlay=_overlay_writer(tmp_path),
        )
        assert launched["args"][:2] == ["claude", "--settings"]
        assert _overlay(launched["args"]) == {
            "theme": "dark",
            "apiKeyHelper": "",
            "env": {
                "ANTHROPIC_AUTH_TOKEN": "",
                "ANTHROPIC_API_KEY": "",
                "ANTHROPIC_CUSTOM_HEADERS": "x-litellm-api-key: Bearer sk-key",
            },
        }
        assert launched["args"][3:] == ["--resume"]

    def test_subscription_launch_reports_a_malformed_settings_file_as_a_clean_cli_error(self):
        def broken(path):
            raise ClaudeSettingsError(f"{path} contains invalid JSON")

        with pytest.raises(AgentRunError, match="contains invalid JSON"):
            run_agent(
                "http://localhost:4000",
                "sk-key",
                ["claude"],
                subscription=True,
                base_env={},
                which=lambda name: "/usr/local/bin/claude",
                verify_subscription=lambda *a: None,
                launcher=lambda *a: None,
                read_settings=broken,
            )

    def test_subscription_launch_rejects_a_settings_flag_that_is_not_a_json_object(self):
        with pytest.raises(AgentRunError, match="is not a JSON object"):
            run_agent(
                "http://localhost:4000",
                "sk-key",
                ["claude", "--settings", '{"env": 1, '],
                subscription=True,
                base_env={},
                which=lambda name: "/usr/local/bin/claude",
                verify_subscription=lambda *a: None,
                launcher=lambda *a: None,
                read_settings=lambda path: {},
            )

    def test_codex_subscription_launch_keeps_the_chatgpt_login_and_needs_no_settings_overlay(self):
        probed = []
        overlays = []
        launched = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["codex", "exec", "--settings", "kept"],
            subscription=True,
            base_env={"PATH": "/usr/bin"},
            which=lambda name: "/usr/local/bin/codex",
            verify=lambda *a: probed.append(("bearer", a)),
            verify_subscription=lambda *a: probed.append(("header", a)),
            sync_models=lambda *a: {},
            preparers={},
            write_overlay=lambda name, text, environ: overlays.append(text),
            launcher=lambda p, a, e: launched.update(path=p, args=tuple(a), env=dict(e)),
        )
        assert probed == [("header", ("http://localhost:4000", "sk-key"))]
        assert overlays == []
        assert launched["path"] == "/usr/local/bin/codex"
        assert launched["args"][0] == "codex"
        assert launched["args"][-3:] == ("exec", "--settings", "kept")
        assert _codex_config(launched["args"][1:-3])["model_provider"] == "lite_subscription"
        assert "OPENAI_BASE_URL" not in launched["env"]
        assert launched["env"]["LITELLM_PROXY_API_KEY"] == "sk-key"
        assert "OPENAI_API_KEY" not in launched["env"]

    @pytest.mark.parametrize(
        "sync_result",
        [ModelSyncArgs(("-c", 'model_catalog_json="/tmp/c.json"')), ModelSyncSkipped("lists no chat models")],
    )
    def test_codex_subscription_launch_leaves_the_model_list_to_codex(self, sync_result):
        warnings = []
        launched = {}
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["codex"],
            subscription=True,
            base_env={},
            which=lambda name: "/usr/local/bin/codex",
            verify_subscription=lambda *a: None,
            sync_models=lambda *a: sync_result,
            warn=warnings.append,
            launcher=lambda p, a, e: launched.update(args=tuple(a)),
        )
        assert warnings == []
        assert "model_catalog_json" not in json.dumps(launched["args"])

    def test_default_launch_still_probes_with_the_bearer(self):
        probed = []
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["claude"],
            base_env={},
            which=lambda name: "/usr/local/bin/claude",
            verify=lambda *a: probed.append(("bearer", a)),
            verify_subscription=lambda *a: probed.append(("header", a)),
            launcher=lambda *a: None,
        )
        assert probed == [("bearer", ("http://localhost:4000", "sk-key"))]

    def test_subscription_rejection_aborts_before_launch(self):
        launched = []

        def boom(*a):
            raise AgentRunError("rejected")

        with pytest.raises(AgentRunError):
            run_agent(
                "http://localhost:4000",
                "sk-key",
                ["claude"],
                subscription=True,
                base_env={},
                which=lambda name: "/usr/local/bin/claude",
                verify_subscription=boom,
                launcher=lambda *a: launched.append(a),
            )
        assert launched == []

    def test_reattach_terminal_runs_just_before_launch(self):
        order = []
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["claude"],
            skip_verify=True,
            base_env={},
            which=lambda name: "/usr/local/bin/claude",
            launcher=lambda *a: order.append("launch"),
            reattach_terminal=lambda: order.append("reattach"),
        )
        assert order == ["reattach", "launch"]

    def test_no_reattach_terminal_by_default(self):
        order = []
        run_agent(
            "http://localhost:4000",
            "sk-key",
            ["claude"],
            skip_verify=True,
            base_env={},
            which=lambda name: "/usr/local/bin/claude",
            launcher=lambda *a: order.append("launch"),
        )
        assert order == ["launch"]


_WINDOWS_CLAUDE_EXE = "C:\\Program Files\\Claude\\claude.exe"
_WINDOWS_CLAUDE_CMD = "C:\\Users\\dev\\AppData\\Roaming\\npm\\claude.cmd"
_AGENT_ENV = {"ANTHROPIC_BASE_URL": "http://localhost:4000"}
_CMD_PREFIX = "cmd.exe /d /e:on /v:off /s /c "


def _shim_command_line(*args):
    spawn = _Recorder(returns=0)
    with pytest.raises(SystemExit):
        _hand_off(
            _WINDOWS_CLAUDE_CMD,
            ["claude", *args],
            _AGENT_ENV,
            platform="win32",
            replace=_Recorder(),
            spawn=spawn,
        )
    return spawn.calls[0][0]


class TestHandOff:
    def test_windows_spawns_child_instead_of_exec(self):
        replace = _Recorder()
        spawn = _Recorder(returns=0)

        with pytest.raises(SystemExit) as excinfo:
            _hand_off(
                _WINDOWS_CLAUDE_EXE,
                ["claude", "--resume"],
                _AGENT_ENV,
                platform="win32",
                replace=replace,
                spawn=spawn,
            )

        assert excinfo.value.code == 0
        assert replace.calls == []
        assert spawn.calls == [
            ((_WINDOWS_CLAUDE_EXE, "--resume"), _AGENT_ENV),
        ]

    @pytest.mark.parametrize("code", [1, 42, 130])
    def test_windows_propagates_child_exit_code(self, code):
        with pytest.raises(SystemExit) as excinfo:
            _hand_off(
                _WINDOWS_CLAUDE_EXE,
                ["claude"],
                _AGENT_ENV,
                platform="win32",
                replace=_Recorder(),
                spawn=_Recorder(returns=code),
            )
        assert excinfo.value.code == code

    @pytest.mark.parametrize(
        "path",
        [
            _WINDOWS_CLAUDE_CMD,
            "C:\\shims\\claude.CMD",
            "C:\\shims\\claude.bat",
        ],
    )
    def test_windows_batch_shim_goes_through_cmd_exe(self, path):
        spawn = _Recorder(returns=0)

        with pytest.raises(SystemExit):
            _hand_off(
                path,
                ["claude", "--resume"],
                _AGENT_ENV,
                platform="win32",
                replace=_Recorder(),
                spawn=spawn,
            )

        assert spawn.calls[0][0] == f'{_CMD_PREFIX}""{path}" "--resume""'

    def test_windows_shim_quotes_a_path_containing_spaces(self):
        spawn = _Recorder(returns=0)
        path = "C:\\Program Files\\npm\\claude.cmd"

        with pytest.raises(SystemExit):
            _hand_off(
                path,
                ["claude", "-p", "hello world"],
                _AGENT_ENV,
                platform="win32",
                replace=_Recorder(),
                spawn=spawn,
            )

        expected = f'{_CMD_PREFIX}""C:\\Program Files\\npm\\claude.cmd" "-p" "hello world""'
        assert spawn.calls[0][0] == expected

    @pytest.mark.parametrize("payload", ["a&calc", "a|calc", "a>out", "a^b", "a&&calc"])
    def test_windows_shim_never_leaves_a_metacharacter_unquoted(self, payload):
        expected = f'{_CMD_PREFIX}""{_WINDOWS_CLAUDE_CMD}" "-p" "{payload}""'
        assert _shim_command_line("-p", payload) == expected

    def test_windows_shim_doubles_an_embedded_quote(self):
        assert _shim_command_line("-p", 'say "hi"').endswith('"-p" "say ""hi""""')

    @pytest.mark.parametrize(
        "payload, quoted",
        [
            ("%PATH%", "%%cd:~,%PATH%%cd:~,%"),
            ("100%", "100%%cd:~,%"),
            ("%OS%%CD%", "%%cd:~,%OS%%cd:~,%%%cd:~,%CD%%cd:~,%"),
        ],
    )
    def test_windows_shim_stops_cmd_expanding_a_percent_variable(self, payload, quoted):
        assert _shim_command_line("-p", payload).endswith(f'"-p" "{quoted}""')

    def test_windows_shim_guards_a_percent_in_the_shim_path(self):
        spawn = _Recorder(returns=0)
        path = "C:\\dev%HOME%\\claude.cmd"

        with pytest.raises(SystemExit):
            _hand_off(
                path,
                ["claude"],
                _AGENT_ENV,
                platform="win32",
                replace=_Recorder(),
                spawn=spawn,
            )

        assert spawn.calls[0][0] == f'{_CMD_PREFIX}""C:\\dev%%cd:~,%HOME%%cd:~,%\\claude.cmd""'

    @pytest.mark.parametrize(
        "payload, quoted",
        [
            ("C:\\dir\\", "C:\\dir\\\\"),
            ('say \\"hi', 'say \\\\""hi'),
            ('a\\\\"b', 'a\\\\\\\\""b'),
        ],
    )
    def test_windows_shim_doubles_backslashes_that_precede_a_quote(self, payload, quoted):
        assert _shim_command_line("-p", payload).endswith(f'"-p" "{quoted}""')

    @pytest.mark.parametrize("payload", ["one\ntwo", "one\r\ntwo", "trailing\r"])
    def test_windows_shim_refuses_an_argument_holding_a_line_break(self, payload):
        with pytest.raises(AgentRunError, match="line break"):
            _hand_off(
                _WINDOWS_CLAUDE_CMD,
                ["claude", "-p", payload],
                _AGENT_ENV,
                platform="win32",
                replace=_Recorder(),
                spawn=_Recorder(returns=0),
            )

    def test_windows_shim_keeps_the_switches_the_quoting_depends_on(self):
        command = _shim_command_line("-p", "hi")
        assert command.startswith("cmd.exe ")
        switches = command.split(" /c ")[0].split()[1:]
        assert switches == ["/d", "/e:on", "/v:off", "/s"]

    def test_windows_exe_is_not_wrapped_in_cmd_exe(self):
        spawn = _Recorder(returns=0)
        with pytest.raises(SystemExit):
            _hand_off(
                _WINDOWS_CLAUDE_EXE,
                ["claude"],
                _AGENT_ENV,
                platform="win32",
                replace=_Recorder(),
                spawn=spawn,
            )
        assert spawn.calls[0][0] == (_WINDOWS_CLAUDE_EXE,)

    @pytest.mark.parametrize("platform", ["darwin", "linux", "freebsd8"])
    def test_posix_still_replaces_the_process(self, platform):
        replace = _Recorder()
        spawn = _Recorder(returns=0)

        _hand_off(
            "/usr/local/bin/claude",
            ["claude", "--resume"],
            _AGENT_ENV,
            platform=platform,
            replace=replace,
            spawn=spawn,
        )

        assert spawn.calls == []
        assert replace.calls == [
            ("/usr/local/bin/claude", ["claude", "--resume"], _AGENT_ENV),
        ]
        path, args, env = replace.calls[0]
        assert isinstance(args, list)
        assert isinstance(env, dict)

    def test_replace_process_calls_execvpe_with_argv_and_env(self):
        execvpe = _Recorder()

        _replace_process(
            "/usr/local/bin/claude",
            ("claude", "--resume"),
            _AGENT_ENV,
            execvpe=execvpe,
        )

        assert execvpe.calls == [
            ("/usr/local/bin/claude", ["claude", "--resume"], _AGENT_ENV),
        ]
        _path, argv, env = execvpe.calls[0]
        assert isinstance(argv, list)
        assert isinstance(env, dict)

    def test_posix_default_replacement_is_execvpe(self):
        assert _default_of(run_agent, "launcher") is _hand_off
        assert _default_of(_hand_off, "replace") is _replace_process
        assert _default_of(_replace_process, "execvpe") is os.execvpe
        assert _default_of(_hand_off, "spawn") is _spawn_and_wait
        assert _default_of(_hand_off, "platform") == sys.platform

    def test_spawn_and_wait_blocks_until_the_child_is_done(self, tmp_path):
        marker = tmp_path / "child-finished"
        script = (
            "import os, pathlib, time; time.sleep(0.5); "
            "pathlib.Path(os.environ['MARKER']).write_text('done'); "
            "raise SystemExit(int(os.environ['RC']))"
        )

        code = _spawn_and_wait(
            [sys.executable, "-c", script],
            {"RC": "7", "MARKER": str(marker), "PATH": os.environ.get("PATH", "")},
        )

        assert marker.read_text() == "done"
        assert code == 7

    def test_windows_run_agent_spawns_resolved_binary_with_proxy_args(self):
        spawn = _Recorder(returns=3)
        replace = _Recorder()

        def launcher(path, args, env):
            _hand_off(path, args, env, platform="win32", replace=replace, spawn=spawn)

        with pytest.raises(SystemExit) as excinfo:
            run_agent(
                "http://localhost:4000",
                "sk-key",
                ["codex", "exec", "do a thing"],
                skip_verify=True,
                base_env={},
                which=lambda name: _WINDOWS_CLAUDE_CMD.replace("claude", "codex"),
                launcher=launcher,
            )

        assert excinfo.value.code == 3
        assert replace.calls == []
        command, env = spawn.calls[0]
        shim = _WINDOWS_CLAUDE_CMD.replace("claude", "codex")
        assert command.startswith(f'{_CMD_PREFIX}""{shim}" ')
        assert command.endswith('"exec" "do a thing""')
        assert '"model_provider=""litellm"""' in command
        assert env["OPENAI_API_KEY"] == "sk-key"


class TestAgentCommands:
    def setup_method(self):
        self.runner = CliRunner()

    def test_one_command_per_known_agent(self):
        assert {c.name for c in agent_commands()} == {"claude", "codex", "opencode", "copilot", "pi"}

    @pytest.mark.parametrize("agent", [c.name for c in agent_commands()])
    def test_lite_runs_every_known_agent_command(self, agent):
        result = self.runner.invoke(lite, [agent, "--help"], prog_name="lite")

        assert result.exit_code == 0, result.output
        assert result.output.splitlines()[0].startswith(f"Usage: lite {agent} ")

    def test_pi_is_hidden_from_help_but_still_registered(self):
        hidden_by_name = {c.name: c.hidden for c in agent_commands()}
        assert hidden_by_name == {"claude": False, "codex": False, "opencode": False, "copilot": False, "pi": True}

    def test_claude_launches_with_stored_key_and_forwards_args(self):
        captured = {}

        def fake_run_agent(base_url, api_key, command, **kwargs):
            captured["base_url"] = base_url
            captured["api_key"] = api_key
            captured["command"] = list(command)
            captured["skip_verify"] = kwargs.get("skip_verify")

        with patch(f"{AGENTS_MODULE}.run_agent", side_effect=fake_run_agent):
            result = self.runner.invoke(
                _agent_command("claude"),
                ["--resume", "-p", "hi"],
                obj={"base_url": "http://localhost:4000", "api_key": "sk-key"},
            )

        assert result.exit_code == 0, result.output
        assert captured["api_key"] == "sk-key"
        assert captured["command"] == ["claude", "--resume", "-p", "hi"]
        assert captured["skip_verify"] is False
        assert "routing Claude Code through proxy at http://localhost:4000" in result.output

    @pytest.mark.parametrize(
        ("obj", "key_from_stored_login"),
        [
            ({"api_key": "sk-stored", "api_key_from_token_file": True}, True),
            ({"api_key": "sk-explicit", "api_key_from_token_file": False}, False),
        ],
        ids=["stored-login", "api-key-flag-or-env"],
    )
    def test_only_a_stored_login_key_lets_lites_helper_stand_in_for_it(self, obj, key_from_stored_login):
        captured = {}
        with patch(
            f"{AGENTS_MODULE}.run_agent",
            side_effect=lambda b, k, c, **kw: captured.update(api_key=k, stored=kw.get("key_from_stored_login")),
        ):
            result = self.runner.invoke(_agent_command("claude"), [], obj={"base_url": "http://localhost:4000", **obj})

        assert result.exit_code == 0, result.output
        assert captured == {"api_key": obj["api_key"], "stored": key_from_stored_login}

    def test_codex_shows_friendly_name(self):
        captured = {}
        with patch(
            f"{AGENTS_MODULE}.run_agent",
            side_effect=lambda b, k, c, **kw: captured.update(command=list(c)),
        ):
            result = self.runner.invoke(
                _agent_command("codex"),
                ["exec", "do a thing"],
                obj={"base_url": "http://localhost:4000", "api_key": "sk-key"},
            )
        assert result.exit_code == 0, result.output
        assert captured["command"] == ["codex", "exec", "do a thing"]
        assert "routing Codex through proxy" in result.output

    def test_opencode_launches_through_the_proxy(self):
        captured = {}
        with patch(f"{AGENTS_MODULE}.run_agent", side_effect=lambda b, k, c, **kw: captured.update(command=list(c))):
            result = self.runner.invoke(
                _agent_command("opencode"),
                [],
                obj={"base_url": "http://localhost:4000", "api_key": "sk-key"},
            )

        assert result.exit_code == 0, result.output
        assert captured["command"] == ["opencode"]
        assert "routing OpenCode through proxy at http://localhost:4000" in result.output

    @pytest.mark.parametrize(
        ("agent", "user_args", "login"),
        [("claude", ["--resume"], "claude.ai"), ("codex", ["exec", "hi"], "ChatGPT")],
    )
    def test_subscription_flag_reaches_run_agent_and_is_not_forwarded(self, agent, user_args, login):
        captured = {}

        def fake_run_agent(base_url, api_key, command, **kwargs):
            captured["command"] = list(command)
            captured["subscription"] = kwargs.get("subscription")

        with patch(f"{AGENTS_MODULE}.run_agent", side_effect=fake_run_agent):
            result = self.runner.invoke(
                _agent_command(agent),
                ["--subscription", *user_args],
                obj={"base_url": "http://localhost:4000", "api_key": "sk-key"},
            )

        assert result.exit_code == 0, result.output
        assert captured["subscription"] is True
        assert captured["command"] == [agent, *user_args]
        assert f"keeping your {login} login" in result.output

    @pytest.mark.parametrize(("agent", "login"), [("claude", "claude.ai"), ("codex", "ChatGPT")])
    @pytest.mark.parametrize(
        ("saved", "args", "expected"),
        [
            (None, [], False),
            ("false", [], False),
            ("true", [], True),
            ("true", ["--no-subscription"], False),
            ("false", ["--subscription"], True),
        ],
    )
    def test_subscription_comes_from_the_flag_else_the_saved_setting(self, agent, login, saved, args, expected):
        if saved is not None:
            save_config({f"{agent}_subscription": saved})
        captured = {}
        with patch(
            f"{AGENTS_MODULE}.run_agent",
            side_effect=lambda b, k, c, **kw: captured.update(sub=kw.get("subscription"), command=list(c)),
        ):
            result = self.runner.invoke(
                _agent_command(agent), args, obj={"base_url": "http://localhost:4000", "api_key": "sk-key"}
            )
        assert result.exit_code == 0, result.output
        assert captured["sub"] is expected
        assert captured["command"] == [agent]
        assert (f"keeping your {login} login" in result.output) is expected

    @pytest.mark.parametrize(
        ("saved_key", "agent"),
        [
            ("claude_subscription", "codex"),
            ("claude_subscription", "opencode"),
            ("codex_subscription", "claude"),
            ("codex_subscription", "opencode"),
        ],
    )
    def test_a_saved_subscription_setting_only_changes_its_own_agent(self, saved_key, agent):
        save_config({saved_key: "true"})
        captured = {}
        with patch(
            f"{AGENTS_MODULE}.run_agent",
            side_effect=lambda b, k, c, **kw: captured.update(sub=kw.get("subscription")),
        ):
            result = self.runner.invoke(
                _agent_command(agent), [], obj={"base_url": "http://localhost:4000", "api_key": "sk-key"}
            )
        assert result.exit_code == 0, result.output
        assert captured["sub"] is False
        assert "keeping your" not in result.output

    def test_only_claude_and_codex_offer_the_subscription_flag(self):
        offering = {
            command.name
            for command in agent_commands()
            if "--subscription" in {opt for param in command.params for opt in param.opts}
        }
        assert offering == {"claude", "codex"}

    @pytest.mark.parametrize(
        ("agent", "login", "own_credential"),
        [("claude", "claude.ai", "Claude Code's"), ("codex", "ChatGPT", "Codex's")],
    )
    def test_subscription_help_names_the_agents_own_login_and_its_setting(self, agent, login, own_credential):
        result = self.runner.invoke(lite, [agent, "--help"], prog_name="lite")
        assert result.exit_code == 0, result.output
        text = " ".join(result.output.split())
        assert f"Keep using your {login} login" in text
        assert f"instead of replacing {own_credential} own credential" in text
        assert f"lite config set {agent}_subscription true" in text

    def test_skip_verify_is_consumed_not_forwarded(self):
        captured = {}

        def fake_run_agent(base_url, api_key, command, **kwargs):
            captured["command"] = list(command)
            captured["skip_verify"] = kwargs.get("skip_verify")

        with patch(f"{AGENTS_MODULE}.run_agent", side_effect=fake_run_agent):
            result = self.runner.invoke(
                _agent_command("claude"),
                ["--skip-verify", "--resume"],
                obj={"base_url": "http://localhost:4000", "api_key": "sk-key"},
            )

        assert result.exit_code == 0, result.output
        assert captured["skip_verify"] is True
        assert captured["command"] == ["claude", "--resume"]

    def test_non_interactive_without_key_errors_clearly(self):
        with (
            patch(f"{AGENTS_MODULE}._is_interactive", return_value=False),
            patch(f"{AGENTS_MODULE}.run_agent") as mock_run,
        ):
            result = self.runner.invoke(
                _agent_command("claude"),
                [],
                obj={"base_url": "http://localhost:4000", "api_key": None},
            )
        assert result.exit_code != 0
        assert "LITELLM_PROXY_API_KEY" in result.output
        mock_run.assert_not_called()

    def test_interactive_without_key_logs_in_then_launches(self, secret_vault_factory):
        captured = {}
        vault = secret_vault_factory()

        @click.command()
        @click.option("--pkce", is_flag=True, default=None)
        def fake_login(pkce, team=None):
            pass

        with (
            patch(f"{AGENTS_MODULE}._is_interactive", return_value=True),
            patch(f"{AGENTS_MODULE}.login", fake_login),
            patch(f"{AGENTS_MODULE}.get_stored_api_key", return_value="sk-after-login") as mock_get,
            patch(
                f"{AGENTS_MODULE}.run_agent",
                side_effect=lambda base_url, api_key, command, **k: captured.update(api_key=api_key),
            ),
        ):
            result = self.runner.invoke(
                _agent_command("claude"),
                [],
                obj={"base_url": "http://localhost:4000", "api_key": None, "secret_vault": vault},
            )

        assert result.exit_code == 0, result.output
        assert captured["api_key"] == "sk-after-login"
        mock_get.assert_called_once_with(expected_base_url="http://localhost:4000", vault=vault)

    @pytest.mark.parametrize(
        ("stored", "expected_pkce"),
        [
            ({"refresh_token": "llm_srefresh_old"}, True),
            ({}, False),
            ({"refresh_token": "llm_srefresh_old", "base_url": "http://other-proxy:4000"}, False),
        ],
        ids=["renewing-login-stored", "plain-login-stored", "renewing-login-for-another-proxy"],
    )
    def test_the_login_lite_claude_starts_again_renews_like_the_stored_one(
        self, tmp_path, monkeypatch, secret_vault_factory, stored, expected_pkce
    ):
        monkeypatch.setenv("HOME", str(tmp_path))
        vault = secret_vault_factory()
        save_token(
            {"base_url": "http://localhost:4000", "key": "sk-lapsed", "user_id": "u1", "timestamp": 1.0, **stored},
            vault=vault,
        )
        logins = []

        @click.command()
        @click.option("--pkce", is_flag=True, default=None)
        def fake_login(pkce, team=None):
            logins.append(pkce)

        with (
            patch(f"{AGENTS_MODULE}._is_interactive", return_value=True),
            patch(f"{AGENTS_MODULE}.login", fake_login),
            patch(f"{AGENTS_MODULE}.get_stored_api_key", return_value="sk-after-login"),
            patch(f"{AGENTS_MODULE}.run_agent"),
        ):
            result = self.runner.invoke(
                _agent_command("claude"),
                [],
                obj={"base_url": "http://localhost:4000", "api_key": None, "secret_vault": vault},
            )

        assert result.exit_code == 0, result.output
        assert logins == [expected_pkce]

    @pytest.mark.parametrize(
        ("env", "saved_pkce", "flow", "team"),
        [
            ({"LITELLM_PROXY_LOGIN_PKCE": "true", "LITELLM_PROXY_TEAM": "Team A"}, "false", "pkce", "Team A"),
            ({"LITELLM_PROXY_TEAM": "Team B"}, "false", "classic", "team-b"),
            ({"LITELLM_PROXY_LOGIN_PKCE": "false"}, "true", "classic", "team-a"),
            ({}, "true", "pkce", None),
        ],
        ids=[
            "pkce-and-team-from-env",
            "team-from-env",
            "env-pkce-off-beats-saved-setting",
            "no-env-keeps-saved-setting",
        ],
    )
    def test_the_login_lite_claude_starts_honors_the_login_env_vars(
        self, secret_vault_factory, login_edges, env, saved_pkce, flow, team
    ):
        save_config({"pkce": saved_pkce})
        with patch(f"{AGENTS_MODULE}._is_interactive", return_value=True):
            result = self.runner.invoke(
                _agent_command("claude"),
                [],
                obj={"base_url": "http://localhost:4000", "api_key": None, "secret_vault": secret_vault_factory()},
                env=env,
                input="1\n",
            )

        assert login_edges.login_reached == [(flow, team)], result.output
        prompted = "Select a team by entering the index number" in result.output
        assert prompted is (flow == "classic" and "LITELLM_PROXY_TEAM" not in env)

    def test_an_invalid_pkce_env_var_is_named_in_the_error_lite_claude_shows(self, secret_vault_factory):
        result = self.runner.invoke(
            _agent_command("claude"),
            [],
            obj={"base_url": "http://localhost:4000", "api_key": None, "secret_vault": secret_vault_factory()},
            env={"LITELLM_PROXY_LOGIN_PKCE": "maybe"},
        )

        assert result.exit_code != 0
        assert "LITELLM_PROXY_LOGIN_PKCE" in result.output
        assert "'maybe' is not a valid boolean" in result.output

    def test_child_exit_code_reaches_the_shell(self):
        with patch(f"{AGENTS_MODULE}.run_agent", side_effect=SystemExit(42)):
            result = self.runner.invoke(
                _agent_command("claude"),
                [],
                obj={"base_url": "http://localhost:4000", "api_key": "sk-key"},
            )
        assert result.exit_code == 42

    def test_agent_run_error_becomes_click_error(self):
        with patch(
            f"{AGENTS_MODULE}.run_agent",
            side_effect=AgentRunError("could not reach proxy"),
        ):
            result = self.runner.invoke(
                _agent_command("claude"),
                [],
                obj={"base_url": "http://localhost:4000", "api_key": "sk-key"},
            )
        assert result.exit_code != 0
        assert "could not reach proxy" in result.output

    def test_interactive_session_reattaches_terminal_before_handoff(self):
        from litellm.proxy.client.cli.commands.agents import (
            _restore_controlling_terminal,
        )

        captured = {}
        with (
            patch(f"{AGENTS_MODULE}._is_interactive", return_value=True),
            patch(
                f"{AGENTS_MODULE}.run_agent",
                side_effect=lambda b, k, c, **kw: captured.update(kw),
            ),
        ):
            result = self.runner.invoke(
                _agent_command("claude"),
                [],
                obj={"base_url": "http://localhost:4000", "api_key": "sk-key"},
            )
        assert result.exit_code == 0, result.output
        assert captured["reattach_terminal"] is _restore_controlling_terminal

    def test_non_interactive_agent_mode_leaves_stdin_alone(self):
        captured = {}
        with (
            patch(f"{AGENTS_MODULE}._is_interactive", return_value=False),
            patch(
                f"{AGENTS_MODULE}.run_agent",
                side_effect=lambda b, k, c, **kw: captured.update(kw),
            ),
        ):
            result = self.runner.invoke(
                _agent_command("claude"),
                [],
                obj={"base_url": "http://localhost:4000", "api_key": "sk-key"},
            )
        assert result.exit_code == 0, result.output
        assert captured["reattach_terminal"] is None


class TestPrepareCodex:
    def test_registers_the_installed_script_as_a_session_scoped_stop_hook(self):
        from litellm.proxy.client.cli.commands.agents import prepare_codex

        args = prepare_codex(
            "http://localhost:4000", "sk-key", {}, install=lambda: "/py /home/me/.litellm/statusline.py"
        )
        assert args == (
            "-c",
            'hooks.Stop=[{hooks=[{type="command",command="/py /home/me/.litellm/statusline.py"}]}]',
        )

    def test_a_failed_install_is_an_agent_error_not_a_crash(self):
        from litellm.proxy.client.cli.commands.agents import AgentRunError, prepare_codex
        from litellm.proxy.client.cli.commands.claude_settings import ClaudeSettingsError

        def boom():
            raise ClaudeSettingsError("disk full")

        with pytest.raises(AgentRunError, match="disk full"):
            prepare_codex("http://localhost:4000", "sk-key", {}, install=boom)

    def test_a_config_that_already_declares_hooks_keeps_them_and_skips_ours(self, tmp_path):
        from litellm.proxy.client.cli.commands.agents import prepare_codex

        warnings = []
        env = {"CODEX_HOME": str(tmp_path)}
        for body in (
            '[[hooks.Stop]]\nhooks = [{ type = "command", command = "mine" }]\n',
            "hooks.Stop = []\n",
            "[hooks]\n",
        ):
            (tmp_path / "config.toml").write_text(body)
            assert (
                prepare_codex("http://localhost:4000", "sk", env, install=lambda: "/py /s.py", warn=warnings.append)
                == ()
            )
        (tmp_path / "config.toml").write_text('model = "gpt-5.6-sol"\n[projects."/x"]\ntrust_level = "trusted"\n')
        assert (
            prepare_codex("http://localhost:4000", "sk", env, install=lambda: "/py /s.py", warn=warnings.append) != ()
        )
        assert len(warnings) == 3 and "already declares hooks" in warnings[0]

    def test_a_config_that_cannot_be_read_or_decoded_still_lets_codex_launch(self, tmp_path):
        # A UTF-16 config.toml (a Windows Notepad save) is Codex's problem to report at launch, not a reason
        # for the hook pre-check to abort `lite codex` with a traceback before Codex ever starts.
        from litellm.proxy.client.cli.commands.agents import codex_declares_stop_hooks, prepare_codex

        config = tmp_path / "config.toml"
        config.write_bytes('[[hooks.Stop]]\nhooks = [{ type = "command", command = "mine" }]\n'.encode("utf-16"))
        assert codex_declares_stop_hooks(config) is False
        assert codex_declares_stop_hooks(tmp_path / "absent.toml") is False
        args = prepare_codex("http://localhost:4000", "sk", {"CODEX_HOME": str(tmp_path)}, install=lambda: "/py /s.py")
        assert args[0] == "-c" and "hooks.Stop=" in args[1]

    def test_codex_is_wired_through_the_preparer_registry(self):
        from litellm.proxy.client.cli.commands.agents import _PREPARERS, prepare_codex

        assert _PREPARERS["codex"] is prepare_codex
