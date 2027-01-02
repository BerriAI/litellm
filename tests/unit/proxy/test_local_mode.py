"""Unit tests for zero-config local coding-agent proxy mode."""

import json
import os
import ssl
from pathlib import Path
from unittest.mock import patch

import httpx2 as httpx
import pytest
import yaml

from litellm.proxy.local_mode import (
    DEFAULT_OLLAMA_API_BASE,
    LOCAL_MODE_ENV_VAR,
    LOCAL_MODE_IGNORED_DB_ENV_VARS,
    LocalDiscoveryResult,
    LocalModeError,
    build_local_config,
    discover_env_providers,
    discover_ollama_models,
    format_local_banner,
    format_local_model_not_found_hint,
    is_local_mode_enabled,
    is_loopback_host,
    validate_local_host,
    write_ephemeral_local_config,
)
from litellm.proxy.route_llm_request import ProxyModelNotFoundError


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", True),
        ("127.0.1.1", True),
        ("::1", True),
        ("[::1]", True),
        ("localhost", True),
        ("LOCALHOST", True),
        ("0.0.0.0", False),
        ("::", False),
        ("192.168.1.50", False),
        ("example.com", False),
    ],
)
def test_is_loopback_host_classifies_addresses(host: str, expected: bool) -> None:
    assert is_loopback_host(host) is expected


def test_validate_local_host_blocks_non_loopback_without_master_key() -> None:
    with pytest.raises(LocalModeError, match="LITELLM_MASTER_KEY"):
        validate_local_host("0.0.0.0", None)


def test_validate_local_host_allows_loopback_without_master_key() -> None:
    assert validate_local_host("127.0.0.1", None) is None
    assert validate_local_host("localhost", "") is None
    assert validate_local_host("::1", None) is None


def test_validate_local_host_allows_non_loopback_with_master_key() -> None:
    assert validate_local_host("0.0.0.0", "configured-master-key") is None


def test_discover_env_providers_finds_configured_keys_and_ignores_blank_values() -> None:
    env = {
        "ANTHROPIC_API_KEY": "configured-anthropic-token",
        "OPENAI_API_KEY": "   ",
        "GOOGLE_API_KEY": "configured-google-token",
        "DEEPSEEK_API_KEY": "configured-deepseek-token",
    }
    discovered = discover_env_providers(env)
    assert [(item.spec.provider_id, item.env_var) for item in discovered] == [
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("gemini", "GOOGLE_API_KEY"),
        ("deepseek", "DEEPSEEK_API_KEY"),
    ]


def test_discover_ollama_models_parses_tags_response_and_uses_ssl_config() -> None:
    payload = json.dumps({"models": [{"name": "qwen2.5-coder:7b"}, {"name": "llama3.2:latest"}, {"name": ""}]}).encode(
        "utf-8"
    )
    ssl_ctx = ssl.create_default_context()
    captured: dict[str, object] = {}

    class _FakeClient:
        def __init__(self, *, timeout: float, verify: object, trust_env: bool) -> None:
            captured["timeout"] = timeout
            captured["verify"] = verify
            captured["trust_env"] = trust_env

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def get(self, url: str) -> httpx.Response:
            captured["url"] = url
            return httpx.Response(200, content=payload, request=httpx.Request("GET", url))

    with (
        patch("litellm.llms.custom_httpx.http_handler.get_ssl_configuration", return_value=ssl_ctx),
        patch("litellm.proxy.local_mode.httpx.Client", _FakeClient),
    ):
        models = discover_ollama_models("https://ollama.example.test:11434", timeout_s=0.1)

    assert models == ("llama3.2:latest", "qwen2.5-coder:7b")
    assert captured["url"] == "https://ollama.example.test:11434/api/tags"
    assert captured["verify"] is ssl_ctx
    assert captured["trust_env"] is True


def test_discover_ollama_models_disables_trust_env_for_loopback() -> None:
    payload = json.dumps({"models": [{"name": "llama3.2:latest"}]}).encode("utf-8")
    captured: dict[str, object] = {}

    class _FakeClient:
        def __init__(self, *, timeout: float, verify: object, trust_env: bool) -> None:
            captured["trust_env"] = trust_env

        def __enter__(self) -> "_FakeClient":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def get(self, url: str) -> httpx.Response:
            return httpx.Response(200, content=payload, request=httpx.Request("GET", url))

    with patch("litellm.proxy.local_mode.httpx.Client", _FakeClient):
        models = discover_ollama_models("http://127.0.0.1:11434", timeout_s=0.1)

    assert models == ("llama3.2:latest",)
    assert captured["trust_env"] is False


def test_discover_ollama_models_returns_empty_when_unreachable() -> None:
    class _FailingClient:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def __enter__(self) -> "_FailingClient":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def get(self, _url: str) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

    with patch("litellm.proxy.local_mode.httpx.Client", _FailingClient):
        assert discover_ollama_models("http://127.0.0.1:11434", timeout_s=0.1) == ()


def test_build_local_config_raises_when_nothing_discovered() -> None:
    empty = LocalDiscoveryResult(providers=(), ollama_models=(), ollama_api_base=DEFAULT_OLLAMA_API_BASE)
    with pytest.raises(LocalModeError, match="No provider API keys or local Ollama models"):
        build_local_config(empty)


@pytest.mark.parametrize(
    ("env", "cli_api_base", "expected_params"),
    [
        pytest.param({}, None, {"model": "hosted_vllm/my-model"}, id="no-provider-discovered"),
        pytest.param(
            {"MISTRAL_API_KEY": "placeholder"},
            "http://127.0.0.1:8000/v1",
            {"model": "hosted_vllm/my-model", "api_base": "http://127.0.0.1:8000/v1"},
            id="other-provider-discovered",
        ),
    ],
)
def test_build_local_config_serves_the_model_flag_when_discovery_does_not(
    env: dict[str, str], cli_api_base: str | None, expected_params: dict[str, str]
) -> None:
    discovery = LocalDiscoveryResult(
        providers=discover_env_providers(env), ollama_models=(), ollama_api_base=DEFAULT_OLLAMA_API_BASE
    )
    discovered_config = build_local_config(discovery) if env else {"model_list": []}

    config = build_local_config(discovery, cli_model="hosted_vllm/my-model", cli_api_base=cli_api_base)

    assert config["model_list"] == [
        *discovered_config["model_list"],
        {"model_name": "hosted_vllm/my-model", "litellm_params": expected_params},
    ]


@pytest.mark.parametrize(
    ("cli_model", "env", "ollama_models"),
    [
        pytest.param("openai/gpt-4o", {"OPENAI_API_KEY": "placeholder"}, (), id="provider-wildcard"),
        pytest.param("ollama/llama3.2:latest", {}, ("llama3.2:latest",), id="pulled-ollama-model"),
    ],
)
def test_build_local_config_keeps_the_discovered_route_for_the_model_flag(
    cli_model: str, env: dict[str, str], ollama_models: tuple[str, ...]
) -> None:
    discovery = LocalDiscoveryResult(
        providers=discover_env_providers(env), ollama_models=ollama_models, ollama_api_base=DEFAULT_OLLAMA_API_BASE
    )

    assert build_local_config(discovery, cli_model=cli_model, cli_api_base="http://127.0.0.1:8000/v1") == (
        build_local_config(discovery)
    )


def test_build_local_config_uses_env_var_references_and_no_priors() -> None:
    providers = discover_env_providers(
        {
            "ANTHROPIC_API_KEY": "secret-not-written-to-disk",
            "OPENROUTER_API_KEY": "other-secret-not-written",
        }
    )
    discovery = LocalDiscoveryResult(
        providers=providers,
        ollama_models=("llama3.2:latest",),
        ollama_api_base="http://127.0.0.1:11434",
    )
    config = build_local_config(discovery)
    assert config == {
        "model_list": [
            {
                "model_name": "anthropic/*",
                "litellm_params": {
                    "model": "anthropic/*",
                    "api_key": "os.environ/ANTHROPIC_API_KEY",
                },
            },
            {
                "model_name": "openrouter/*",
                "litellm_params": {
                    "model": "openrouter/*",
                    "api_key": "os.environ/OPENROUTER_API_KEY",
                },
            },
            {
                "model_name": "ollama/llama3.2:latest",
                "litellm_params": {
                    "model": "ollama_chat/llama3.2:latest",
                    "api_base": "http://127.0.0.1:11434",
                },
            },
        ],
        "litellm_settings": {"drop_params": True},
    }


def test_write_ephemeral_local_config_writes_private_yaml_without_raw_secrets() -> None:
    sentinel = "unique-env-sentinel-value-9941"
    providers = discover_env_providers({"OPENAI_API_KEY": sentinel})
    discovery = LocalDiscoveryResult(providers=providers, ollama_models=(), ollama_api_base=DEFAULT_OLLAMA_API_BASE)

    path: Path = write_ephemeral_local_config(discovery)
    try:
        assert path.exists()
        assert (path.stat().st_mode & 0o777) == 0o600
        raw = path.read_text(encoding="utf-8")
        assert sentinel not in raw
        parsed = yaml.safe_load(raw)
        assert parsed["model_list"][0]["model_name"] == "openai/*"
        assert parsed["model_list"][0]["litellm_params"]["api_key"] == "os.environ/OPENAI_API_KEY"
    finally:
        path.unlink(missing_ok=True)


def test_format_local_banner_lists_providers_ollama_and_launch_commands() -> None:
    providers = discover_env_providers({"OPENAI_API_KEY": "configured"})
    discovery = LocalDiscoveryResult(
        providers=providers,
        ollama_models=("qwen2.5-coder:7b",),
        ollama_api_base=DEFAULT_OLLAMA_API_BASE,
    )
    banner = format_local_banner(discovery, host="127.0.0.1", port=4123)
    assert "http://127.0.0.1:4123" in banner
    assert "OpenAI (openai/*)" in banner
    assert "ollama/qwen2.5-coder:7b" in banner
    assert "lite claude --local --local-port 4123" in banner
    assert "ANTHROPIC_BASE_URL=http://127.0.0.1:4123" in banner


def test_proxy_model_not_found_error_uses_local_hint_when_local_mode_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(LOCAL_MODE_ENV_VAR, "true")
    assert is_local_mode_enabled(os.environ) is True

    err = ProxyModelNotFoundError(
        route="/v1/messages",
        model_name="claude-sonnet-4-6",
        available_models=["openai/*", "ollama/llama3.2:latest"],
    )
    assert err.status_code == 400
    expected = format_local_model_not_found_hint(
        "/v1/messages",
        "claude-sonnet-4-6",
        ["openai/*", "ollama/llama3.2:latest"],
    )
    assert err.detail == {"error": expected}
    assert "openai/*" in expected
    assert "ollama/llama3.2:latest" in expected
    assert "lite claude --local" in expected


def test_ignored_db_env_vars_prevent_database_url_reconstruction(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.utils import construct_database_url_from_env_vars

    monkeypatch.setenv("DATABASE_HOST", "db.example.test:5432")
    monkeypatch.setenv("DATABASE_USERNAME", "postgres")
    monkeypatch.setenv("DATABASE_PASSWORD", "placeholder-password")
    monkeypatch.setenv("DATABASE_NAME", "litellm")
    monkeypatch.setenv("DATABASE_SCHEMA", "public")
    assert construct_database_url_from_env_vars() is not None

    for env_var in LOCAL_MODE_IGNORED_DB_ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)

    assert construct_database_url_from_env_vars() is None


def test_ephemeral_token_and_rendezvous_roundtrip(tmp_path: Path) -> None:
    from litellm.proxy.client.cli.commands.local_proxy import read_local_proxy_rendezvous
    from litellm.proxy.local_mode import (
        LOCAL_STATE_DIR_ENV_VAR,
        generate_ephemeral_local_token,
        write_local_proxy_rendezvous,
    )

    token_a = generate_ephemeral_local_token()
    token_b = generate_ephemeral_local_token()
    assert token_a != token_b
    assert len(token_a) >= 48

    env = {LOCAL_STATE_DIR_ENV_VAR: str(tmp_path)}
    path = write_local_proxy_rendezvous(host="127.0.0.1", port=4312, token=token_a, environ=env)
    assert (path.stat().st_mode & 0o777) == 0o600
    assert read_local_proxy_rendezvous(4312, environ=env) == token_a

    # World-readable rendezvous files must be rejected on POSIX
    if hasattr(os, "getuid"):
        os.chmod(path, 0o644)
        assert read_local_proxy_rendezvous(4312, environ=env) is None


def test_local_mode_ignored_db_env_vars_clears_database_user_and_read_replicas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.local_mode import LOCAL_MODE_IGNORED_DB_ENV_VARS
    from litellm.proxy.utils import construct_database_url_from_env_vars

    monkeypatch.setenv("DATABASE_HOST", "localhost")
    monkeypatch.setenv("DATABASE_USER", "postgres")
    monkeypatch.setenv("DATABASE_USERNAME", "postgres")
    monkeypatch.setenv("DATABASE_PASSWORD", "test-pass")
    monkeypatch.setenv("DATABASE_NAME", "litellm")
    monkeypatch.setenv("DATABASE_HOST_READ_REPLICA", "replica.internal")
    monkeypatch.setenv("DATABASE_USER_READ_REPLICA", "replica-user")
    assert construct_database_url_from_env_vars() is not None

    for env_var in LOCAL_MODE_IGNORED_DB_ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)

    assert construct_database_url_from_env_vars() is None
    assert "DATABASE_USER" in LOCAL_MODE_IGNORED_DB_ENV_VARS
    assert "DATABASE_HOST_READ_REPLICA" in LOCAL_MODE_IGNORED_DB_ENV_VARS


def test_unmatched_local_mode_model_matches_prefix_patterns_like_router(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.route_llm_request import _unmatched_local_mode_model

    monkeypatch.setenv("LITELLM_LOCAL_MODE", "true")
    patterns = {r"openai/": "openai/*"}

    assert (
        _unmatched_local_mode_model(
            requested_model="openai/gpt-4o-mini",
            default_deployment=None,
            patterns=patterns,
        )
        is None
    )
    assert (
        _unmatched_local_mode_model(
            requested_model="anthropic/claude-sonnet-4-6",
            default_deployment=None,
            patterns=patterns,
        )
        == "anthropic/claude-sonnet-4-6"
    )


@pytest.mark.parametrize(
    ("requested_model", "expected"),
    [
        ("claude-opus-5", None),
        ("claude-haiku-4-5", None),
        ("gpt-4o-mini", None),
        ("mistral-small-latest", "mistral-small-latest"),
        ("not-a-real-model-xyz", "not-a-real-model-xyz"),
    ],
)
def test_unmatched_local_mode_model_tries_provider_prefixed_name_like_router(
    monkeypatch: pytest.MonkeyPatch,
    requested_model: str,
    expected: str | None,
) -> None:
    from litellm.proxy.route_llm_request import _unmatched_local_mode_model
    from litellm.litellm_core_utils.pattern_match_deployments import PatternMatchRouter

    monkeypatch.setenv("LITELLM_LOCAL_MODE", "true")
    pattern_router = PatternMatchRouter()
    for wildcard in ("anthropic/*", "openai/*"):
        pattern_router.add_pattern(wildcard, {"model_name": wildcard, "litellm_params": {"model": wildcard}})

    assert (
        _unmatched_local_mode_model(
            requested_model=requested_model,
            default_deployment=None,
            patterns=pattern_router.patterns,
        )
        == expected
    )
