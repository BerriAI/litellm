from collections.abc import Mapping, Sequence
from typing import Final

import pytest

from litellm.caching.caching import Cache
from litellm.litellm_core_utils.model_param_helper import ModelParamHelper


def test_get_all_llm_api_params_is_correct():
    """The cached result must equal a fresh, uncached computation."""
    cached = ModelParamHelper.get_all_llm_api_params()
    uncached = ModelParamHelper.get_all_llm_api_params.__wrapped__()
    assert cached == uncached
    assert {"model", "temperature", "stream"} <= cached
    assert "metadata" not in cached  # excluded via _get_exclude_kwargs


def test_get_all_llm_api_params_is_memoized():
    """Regression: the param set is static and is rebuilt on every request via
    the cache-key and spend-logging paths, so it must be memoized. Without the
    cache each call returns a freshly built set (a different object)."""
    first = ModelParamHelper.get_all_llm_api_params()
    second = ModelParamHelper.get_all_llm_api_params()
    assert first is second


def test_langfuse_model_parameters_no_secret_leakage():
    optional_params_with_secrets = {
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 100,
        "stream": True,
        "api_key": "sk-secret-key-12345",
        "api_base": "https://my-private-endpoint.com",
        "secret_fields": {"raw_headers": {"Authorization": "Bearer sk-super-secret"}},
        "authorization": "Bearer sk-another-secret",
        "headers": {"X-Api-Key": "secret-header-value"},
    }

    sanitized = ModelParamHelper.get_standard_logging_model_parameters(optional_params_with_secrets)

    assert sanitized["temperature"] == 0.7
    assert sanitized["top_p"] == 0.9
    assert sanitized["max_tokens"] == 100
    assert sanitized["stream"] is True

    assert "api_key" not in sanitized
    assert "api_base" not in sanitized
    assert "secret_fields" not in sanitized
    assert "authorization" not in sanitized
    assert "headers" not in sanitized


def test_standard_logging_model_parameters_redact_mcp_credentials():
    server_url: Final = "https://mcp.example.com/mcp"
    sanitized: Final = ModelParamHelper.get_standard_logging_model_parameters(
        {
            "tools": [
                {
                    "type": "mcp",
                    "server_label": "deepwiki",
                    "server_url": server_url,
                    "authorization": "oauth-secret",
                    "headers": {"X-Api-Key": "header-secret"},
                },
                {"type": "function", "name": "lookup"},
            ],
            "mcp_servers": [
                {"type": "url", "url": server_url, "name": "deepwiki", "authorization_token": "oauth-secret"}
            ],
        }
    )

    assert sanitized == {
        "tools": [
            {
                "type": "mcp",
                "server_label": "deepwiki",
                "server_url": server_url,
                "authorization": "REDACTED",
                "headers": "REDACTED",
            },
            {"type": "function", "name": "lookup"},
        ],
        "mcp_servers": [{"type": "url", "url": server_url, "name": "deepwiki", "authorization_token": "REDACTED"}],
    }


@pytest.mark.parametrize(
    "hint,first_value,second_value",
    [("languages", ("en",), ("fr",)), ("keywords", ("LiteLLM",), ("Kubernetes",))],
)
def test_transcription_cache_key_separates_recognition_hints(
    hint: str, first_value: Sequence[str], second_value: Sequence[str]
) -> None:
    cache: Final = Cache()
    request: Final = {"model": "gpt-4o-transcribe", "file": "meeting.wav", "response_format": "json"}

    assert cache.get_cache_key(**request, **{hint: first_value}) != cache.get_cache_key(
        **request, **{hint: second_value}
    )


@pytest.mark.parametrize(
    "request_params,setting,first_value,second_value",
    [
        (
            {"model": "gemini-image", "messages": [{"role": "user", "content": "a lighthouse"}]},
            image_setting,
            first_value,
            second_value,
        )
        for image_setting, first_value, second_value in (
            ("imageConfig", {"imageSize": "1K"}, {"imageSize": "2K"}),
            ("image_config", {"image_size": "1K"}, {"image_size": "2K"}),
            ("imageSize", "1K", "2K"),
            ("image_size", "1K", "2K"),
            ("aspectRatio", "1:1", "16:9"),
            ("aspect_ratio", "1:1", "16:9"),
        )
    ]
    + [
        ({"model": "gpt-image-1", "prompt": "a lighthouse"}, image_setting, first_value, second_value)
        for image_setting, first_value, second_value in (
            ("size", "1024x1024", "1536x1024"),
            ("quality", "low", "high"),
            ("style", "vivid", "natural"),
            ("moderation", "auto", "low"),
            ("output_compression", 50, 100),
            ("input_fidelity", "low", "high"),
            ("partial_images", 1, 2),
        )
    ]
    + [
        ({"model": "gemini-image", "prompt": "a lighthouse"}, form_field, "1K", "2K")
        for form_field in ("imageConfig[imageSize]", "image_config[image_size]")
    ],
)
def test_image_settings_reach_cache_key_and_logged_model_parameters(
    request_params: Mapping[str, object], setting: str, first_value: object, second_value: object
) -> None:
    cache: Final = Cache()

    assert cache.get_cache_key(**request_params, **{setting: first_value}) != cache.get_cache_key(
        **request_params, **{setting: second_value}
    )
    assert ModelParamHelper.get_standard_logging_model_parameters({setting: first_value}) == {setting: first_value}


@pytest.mark.parametrize("upload", ["image", "mask", "markup"])
def test_image_edit_uploads_stay_out_of_logged_model_parameters(upload: str) -> None:
    assert ModelParamHelper.get_standard_logging_model_parameters({upload: b"png bytes", "size": "1024x1024"}) == {
        "size": "1024x1024"
    }
