from typing import Final

import pytest
from pydantic import ValidationError

from litellm.router_strategy.emissary_router.config import (
    EmissaryConnection,
    EmissaryConnectionError,
    EmissaryRouterConfig,
    resolve_emissary_connection,
    validate_emissary_config_write,
)

VALID: Final = {
    "router_model": "emissary-model-router-shared-v4",
    "default": "claude-opus-5.5",
    "models": [
        {"label": "claude-opus-5.5", "model_group": "claude-opus", "effort_routing": True},
        {"label": "claude-haiku-5.5", "model_group": "claude-haiku"},
    ],
}


def test_defaults_and_lookups():
    config = EmissaryRouterConfig.model_validate(VALID)
    assert (config.confidence, config.is_zdr, config.timeout_ms) == (None, True, 3000)
    assert (config.circuit_breaker_enabled, config.circuit_breaker_cooldown_seconds) == (True, 30.0)
    assert config.models[1].effort_routing is False
    assert config.default_group == "claude-opus"
    assert config.group_by_label == {"claude-opus-5.5": "claude-opus", "claude-haiku-5.5": "claude-haiku"}
    assert config.label_by_group == {"claude-opus": "claude-opus-5.5", "claude-haiku": "claude-haiku-5.5"}


@pytest.mark.parametrize(
    "change",
    [
        {"router_model": ""},
        {"models": []},
        {"default": "gpt-6"},  # not a mapped label
        {"models": [VALID["models"][0], {**VALID["models"][1], "label": "claude-opus-5.5"}]},  # duplicate label
        {"models": [VALID["models"][0], {**VALID["models"][1], "model_group": "claude-opus"}]},  # duplicate group
        {"models": [VALID["models"][0], {**VALID["models"][1], "model_group": "auto_router/x"}]},
        {"confidence": 1.5},
        {"timeout_ms": 0},
        {"circuit_breaker_cooldown_seconds": 0},
        {"api_key": "k"},  # extra field: the key lives top-level
    ],
)
def test_rejects_invalid_config(change):
    with pytest.raises(ValidationError):
        EmissaryRouterConfig.model_validate({**VALID, **change})


def test_validate_write():
    assert validate_emissary_config_write(None) is None
    assert validate_emissary_config_write(VALID) is None
    assert validate_emissary_config_write({**VALID, "default": "x"}).startswith("Invalid emissary_router_config")


def test_connection_resolution():
    env = {"EMISSARY_API_KEY": "k", "MY_KEY": "k2", "EMISSARY_API_BASE": "https://staging.example/"}.get
    assert resolve_emissary_connection("k", None, env={}.get) == EmissaryConnection("k", "https://api.withemissary.com")
    assert resolve_emissary_connection(None, None, env=env) == EmissaryConnection("k", "https://staging.example")
    assert resolve_emissary_connection("os.environ/MY_KEY", "https://b/", env=env) == EmissaryConnection(
        "k2", "https://b"
    )
    assert resolve_emissary_connection(None, None, env={}.get) == EmissaryConnectionError("missing_api_key")


def test_env_key_is_sent_only_to_the_env_or_default_base():
    env = {"EMISSARY_API_KEY": "k", "EMISSARY_API_BASE": "https://staging.example/"}.get
    missing = EmissaryConnectionError("missing_api_key")
    assert resolve_emissary_connection(None, "https://b/", env=env) == missing
    assert resolve_emissary_connection("os.environ/UNSET", "https://b/", env=env) == missing
    assert resolve_emissary_connection(None, None, env=env) == EmissaryConnection("k", "https://staging.example")
    assert resolve_emissary_connection(None, " ", env={"EMISSARY_API_KEY": "k"}.get) == EmissaryConnection(
        "k", "https://api.withemissary.com"
    )


def test_connection_repr_hides_the_key():
    shown = repr(EmissaryConnection("k", "https://e.test"))
    assert "https://e.test" in shown
    assert "'k'" not in shown
