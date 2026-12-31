import copy
import json
import uuid
from collections.abc import Callable, Mapping
from functools import reduce
from typing import Final

import pytest

from litellm.proxy.common_utils.openai_endpoint_utils import (
    MODEL_INFO_EXCLUDED_KEYS,
    SENSITIVE_DATA_MASKER,
    litellm_params_with_stored_secrets,
    masked_litellm_params,
    remove_sensitive_info_from_deployment,
)


@pytest.mark.parametrize(
    "model_config, expected_config",
    [
        # Test case 1: Empty litellm_params
        (
            {"model_name": "test-model", "litellm_params": {}},
            {"model_name": "test-model", "litellm_params": {}},
        ),
        # Test case 2: Full sensitive data removal, mixed secrets of azure, aws, gcp, and typical api_key
        (
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "openai/gpt-4",
                    "api_key": "sk-sensitive-key-123",
                    "client_secret": "~v8Q4W:Zp9gJ-3sTqX5aB@LkR2mNfYdC",
                    "vertex_credentials": {"type": "service_account"},
                    "aws_access_key_id": "AKIA123456789",
                    "aws_secret_access_key": "secret-access-key",
                    "api_base": "https://api.openai.com/v1",
                    "temperature": 0.7,
                },
                "model_info": {"id": "test-id"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "openai/gpt-4",
                    "api_base": "https://api.openai.com/v1",
                    "temperature": 0.7,
                },
                "model_info": {"id": "test-id"},
            },
        ),
        # Test case 3: Partial sensitive data, api_key
        (
            {
                "model_name": "claude-3",
                "litellm_params": {
                    "model": "anthropic/claude-3",
                    "api_key": "sk-anthropic-key",
                    "temperature": 0.5,
                },
            },
            {
                "model_name": "claude-3",
                "litellm_params": {"model": "anthropic/claude-3", "temperature": 0.5},
            },
        ),
        # Test case 4: No sensitive data
        (
            {
                "model_name": "local-model",
                "litellm_params": {
                    "model": "local/model",
                    "temperature": 0.8,
                    "max_tokens": 100,
                },
            },
            {
                "model_name": "local-model",
                "litellm_params": {
                    "model": "local/model",
                    "temperature": 0.8,
                    "max_tokens": 100,
                },
            },
        ),
    ],
)
def test_remove_sensitive_info_from_deployment(model_config: dict, expected_config: dict):
    sanitized_config = remove_sensitive_info_from_deployment(model_config)
    assert sanitized_config == expected_config


def test_remove_sensitive_info_from_deployment_with_excluded_keys():
    """
    Test that excluded_keys prevents masking of specific keys (exact match).
    """
    base_config = {
        "model_name": "test-model",
        "litellm_params": {
            "model": "openai/gpt-4",
            "api_key": "sk-sensitive-key-123",
            "litellm_credentials_name": "my-credential-name",
            "access_token": "token-12345",
            "temperature": 0.7,
        },
    }

    # Without excluded_keys, access_token should be masked (contains "token")
    sanitized_config = remove_sensitive_info_from_deployment(base_config)
    assert sanitized_config["litellm_params"]["access_token"] != "token-12345"
    assert "*" in sanitized_config["litellm_params"]["access_token"]

    # ``remove_sensitive_info_from_deployment`` returns a masked copy, so the same input can be sanitized again.
    assert base_config["litellm_params"]["access_token"] == "token-12345"
    sanitized_config = remove_sensitive_info_from_deployment(base_config, excluded_keys={"litellm_credentials_name"})
    assert sanitized_config["litellm_params"]["litellm_credentials_name"] == "my-credential-name"

    # access_token should still be masked (not in excluded_keys)
    assert sanitized_config["litellm_params"]["access_token"] != "token-12345"
    assert "*" in sanitized_config["litellm_params"]["access_token"]

    # api_key should still be removed regardless of excluded_keys
    assert "api_key" not in sanitized_config["litellm_params"]


def test_remove_sensitive_info_from_deployment_keeps_nested_nulls():
    router_config = {
        "models": {"capable": "strong", "efficient": "fast", "judge": None},
        "options": {"confidence_threshold": None, "tool_semantics": None},
        "fallbacks": [None, "fast"],
    }
    deployment = {
        "model_name": "route",
        "litellm_params": {
            "model": "auto_router/switchyard",
            "api_key": "sk-sensitive-key-123",
            "switchyard_router_config": copy.deepcopy(router_config),
        },
    }

    sanitized = remove_sensitive_info_from_deployment(deployment)

    assert "api_key" not in sanitized["litellm_params"]
    assert sanitized["litellm_params"]["switchyard_router_config"] == router_config


def _probe() -> str:
    return f"probe{uuid.uuid4().hex}"


def test_model_info_masks_the_watsonx_secrets_and_keeps_url_and_project_id_readable():
    apikey, token = _probe(), _probe()
    stored: Final = {
        "apikey": apikey,
        "token": token,
        "url": "https://us-south.ml.cloud.ibm.com",
        "project_id": "granite-project",
    }

    sanitized: Final = remove_sensitive_info_from_deployment(
        {
            "model_name": "granite",
            "litellm_params": {"model": "watsonx/ibm/granite-4-h-small", "watsonx_credentials": dict(stored)},
        }
    )

    assert all(secret not in json.dumps(sanitized) for secret in (apikey, token))
    assert sanitized["litellm_params"]["watsonx_credentials"] == {
        **stored,
        "apikey": SENSITIVE_DATA_MASKER.mask_value(apikey),
        "token": SENSITIVE_DATA_MASKER.mask_value(token),
    }


def test_model_info_keeps_numeric_router_thresholds_under_a_sensitive_looking_key_unchanged():
    complexity_router_config: Final = {
        "tiers": {"SIMPLE": "gpt-5.6-mini", "COMPLEX": "gpt-5.6"},
        "token_thresholds": {"simple": 20, "complex": 500},
    }

    sanitized: Final = remove_sensitive_info_from_deployment(
        {
            "model_name": "smart-router",
            "litellm_params": {
                "model": "auto_router/complexity_router",
                "complexity_router_config": copy.deepcopy(complexity_router_config),
            },
        }
    )

    assert sanitized["litellm_params"]["complexity_router_config"] == complexity_router_config


def test_model_info_masks_an_apikey_header_and_keeps_plain_headers_readable():
    apikey, x_api_key, authorization = _probe(), _probe(), _probe()

    sanitized: Final = remove_sensitive_info_from_deployment(
        {
            "model_name": "gpt",
            "litellm_params": {
                "model": "openai/gpt-5.6",
                "extra_headers": {
                    "apikey": apikey,
                    "X-Api-Key": x_api_key,
                    "Authorization": authorization,
                    "X-Request-Source": "dashboard",
                },
            },
        }
    )

    headers: Final = sanitized["litellm_params"]["extra_headers"]
    assert all(secret not in json.dumps(sanitized) for secret in (apikey, x_api_key, authorization))
    assert headers["apikey"] == SENSITIVE_DATA_MASKER.mask_value(apikey)
    assert headers["X-Request-Source"] == "dashboard"


@pytest.mark.parametrize("field", ["extra_headers", "headers"])
@pytest.mark.parametrize(
    "name",
    [
        "X-AuthToken",
        "X-AccessToken",
        "X-ApiToken",
        "X-AccessKey",
        "X-SecretKey",
        "accessToken",
        "accesstoken",
        "authtoken",
        "secretkey",
        "clientsecret",
        "passwd",
        "XAPIKEY",
        "x-authtoken",
        "X-Signature",
        "x-pass",
        "X-Api-Key",
        "Authorization",
    ],
)
def test_model_info_masks_a_header_whose_name_joins_credential_words(field: str, name: str):
    secret: Final = _probe()

    sanitized: Final = remove_sensitive_info_from_deployment(
        {
            "model_name": "gpt",
            "litellm_params": {"model": "openai/gpt-5.6", field: {name: secret, "X-Request-Source": "dashboard"}},
        }
    )

    assert secret not in json.dumps(sanitized)
    assert sanitized["litellm_params"][field]["X-Request-Source"] == "dashboard"


@pytest.mark.parametrize(
    "name",
    ["X-Request-Source", "X-Keyspace", "X-Accessibility-Mode", "X-Author", "x-max-tokens", "x-bypass-cache"],
)
def test_model_info_keeps_a_header_name_without_a_credential_word_readable(name: str):
    sanitized: Final = remove_sensitive_info_from_deployment(
        {"model_name": "gpt", "litellm_params": {"model": "openai/gpt-5.6", "extra_headers": {name: "dashboard"}}}
    )

    assert sanitized["litellm_params"]["extra_headers"] == {name: "dashboard"}


def _in_tool_headers(headers: object) -> Mapping[str, object]:
    return {"tools": [{"type": "mcp", "server_label": "wiki", "headers": headers}]}


def _in_provider_specific_headers(headers: object) -> Mapping[str, object]:
    return {"provider_specific_header": {"custom_llm_provider": "openai", "extra_headers": headers}}


@pytest.mark.parametrize("nested", [_in_tool_headers, _in_provider_specific_headers])
def test_model_info_masks_credential_headers_under_a_nested_header_param(
    nested: Callable[[object], Mapping[str, object]],
):
    secret: Final = _probe()

    sanitized: Final = remove_sensitive_info_from_deployment(
        {
            "model_name": "gpt",
            "litellm_params": {
                "model": "openai/gpt-5.6",
                **nested({"X-AuthToken": secret, "X-Request-Source": "dashboard"}),
            },
        }
    )

    assert secret not in json.dumps(sanitized)
    assert sanitized["litellm_params"] == {
        "model": "openai/gpt-5.6",
        **nested({"X-AuthToken": SENSITIVE_DATA_MASKER.mask_value(secret), "X-Request-Source": "dashboard"}),
    }


def test_model_info_masks_nested_header_text_whole():
    text: Final = json.dumps({"X-AuthToken": _probe()})

    sanitized: Final = remove_sensitive_info_from_deployment(
        {"model_name": "gpt", "litellm_params": {"model": "openai/gpt-5.6", **_in_provider_specific_headers(text)}}
    )

    assert sanitized["litellm_params"]["provider_specific_header"] == {
        "custom_llm_provider": "openai",
        "extra_headers": SENSITIVE_DATA_MASKER.mask_value(text),
    }


def test_model_info_keeps_camel_case_keys_beside_nested_headers_as_configured():
    tools: Final = [
        {"type": "mcp", "authMode": "oauth", "tokenBudget": 100, "headers": {"X-Request-Source": "dashboard"}}
    ]

    sanitized: Final = remove_sensitive_info_from_deployment(
        {"model_name": "gpt", "litellm_params": {"model": "openai/gpt-5.6", "tools": copy.deepcopy(tools)}}
    )

    assert sanitized["litellm_params"] == {"model": "openai/gpt-5.6", "tools": tools}


@pytest.mark.parametrize("field", ["extra_headers", "headers"])
def test_model_info_keeps_a_header_param_that_holds_no_headers_as_configured(field: str):
    sanitized: Final = remove_sensitive_info_from_deployment(
        {"model_name": "gpt", "litellm_params": {"model": "openai/gpt-5.6", field: None}}
    )

    assert sanitized["litellm_params"] == {"model": "openai/gpt-5.6", field: None}


def test_model_info_keeps_a_camel_case_param_outside_headers_as_configured():
    sanitized: Final = remove_sensitive_info_from_deployment(
        {
            "model_name": "gpt",
            "litellm_params": {"model": "openai/gpt-5.6", "tokenLimit": 4096, "routing": {"keyFormat": "plain"}},
        }
    )

    assert sanitized["litellm_params"] == {
        "model": "openai/gpt-5.6",
        "tokenLimit": 4096,
        "routing": {"keyFormat": "plain"},
    }


@pytest.mark.parametrize("field", ["extra_headers", "headers"])
def test_model_info_masks_headers_stored_as_json_text_whole(field: str):
    secret: Final = _probe()
    text: Final = json.dumps({"X-Api-Key": secret, "X-Request-Source": "dashboard"})

    sanitized: Final = remove_sensitive_info_from_deployment(
        {"model_name": "gpt", "litellm_params": {"model": "openai/gpt-5.6", field: text}}
    )

    assert secret not in json.dumps(sanitized)
    assert sanitized["litellm_params"][field] == SENSITIVE_DATA_MASKER.mask_value(text)


def _nested(levels: int, leaf: Mapping[str, object]) -> Mapping[str, object]:
    return reduce(lambda inner, _: {"layer": inner}, range(levels), leaf)


def test_restoring_reaches_the_deepest_masked_value_and_writes_deeper_values_as_sent():
    secret: Final = _probe()
    stored: Final = {
        "routing": _nested(8, {"token": secret, "note": "stored"}),
        "deep": _nested(12, {"note": "stored"}),
    }
    shown: Final = masked_litellm_params(stored, MODEL_INFO_EXCLUDED_KEYS)
    shown_leaf: Final = reduce(lambda node, _: node["layer"], range(8), shown["routing"])
    sent: Final = {
        "routing": _nested(8, {**shown_leaf, "note": "edited"}),
        "deep": _nested(12, {"note": "edited"}),
    }

    restored: Final = litellm_params_with_stored_secrets(sent, stored, stored)

    assert shown_leaf["token"] != secret
    assert restored == {"routing": _nested(8, {"token": secret, "note": "edited"}), "deep": sent["deep"]}


def test_a_shortened_list_nested_past_the_masking_depth_is_saved_as_sent():
    stored: Final = {"routing": _nested(8, {"tools": [{"headers": {"Authorization": _probe()}}, {"note": "removed"}]})}
    sent: Final = {"routing": _nested(8, {"tools": [{"headers": {"Authorization": "edited"}}]})}

    assert litellm_params_with_stored_secrets(sent, stored, stored) == sent


def test_a_classifier_config_cleared_to_null_is_saved_as_sent():
    stored: Final = {
        "complexity_router_config": {
            "classifier_type": "oss_classifier",
            "tiers": {"SIMPLE": "gpt-5.6-mini"},
            "opensource_classifier_config": {"api_key": _probe(), "api_base": "https://classifier.example"},
        }
    }
    sent: Final = {
        "complexity_router_config": {
            "classifier_type": "heuristic",
            "tiers": {"SIMPLE": "gpt-5.6-mini"},
            "opensource_classifier_config": None,
        }
    }

    assert litellm_params_with_stored_secrets(sent, stored, stored) == sent


@pytest.mark.parametrize("model", ["*", "openai/*"])
def test_a_wildcard_model_is_saved_as_sent_rather_than_taken_for_a_mask(model: str):
    stored: Final = {"model": "openai/gpt-5.6"}

    assert litellm_params_with_stored_secrets({"model": model}, stored, stored) == {"model": model}
