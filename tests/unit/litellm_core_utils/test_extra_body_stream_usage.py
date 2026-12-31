from typing import Final

import pytest

from litellm.litellm_core_utils.extra_body_stream_usage import extra_body_for_deployment_stream_usage

_SUPPORTS: Final = {"model": "gpt-4o", "custom_llm_provider": "openai"}
_LACKS: Final = {"model": "openai/gpt-oss-120b", "custom_llm_provider": "deepinfra"}


@pytest.mark.parametrize(
    ("sent", "provider_receives"),
    [
        pytest.param({"include_usage": False}, {"include_usage": True}, id="usage-off"),
        pytest.param(
            {"include_usage": False, "include_obfuscation": False},
            {"include_obfuscation": False, "include_usage": True},
            id="usage-off-beside-other-keys",
        ),
        pytest.param(None, {"include_usage": True}, id="null"),
        pytest.param(
            {"continuous_usage_stats": True}, {"continuous_usage_stats": True, "include_usage": True}, id="other-keys"
        ),
        pytest.param("off", {"include_usage": True}, id="non-object"),
    ],
)
def test_a_deployment_that_supports_stream_options_is_asked_for_usage(sent: object, provider_receives: object):
    params: Final = {"extra_body": {"stream_options": sent, "top_k": 5}, "temperature": 0}

    updated: Final = extra_body_for_deployment_stream_usage(params, bills_stream_usage=True, **_SUPPORTS)

    assert updated == {"extra_body": {"stream_options": provider_receives, "top_k": 5}, "temperature": 0}


@pytest.mark.parametrize(
    ("sent", "extra_body"),
    [
        pytest.param({"include_usage": False}, {"top_k": 5}, id="usage-off"),
        pytest.param(
            {"include_usage": False, "continuous_usage_stats": True},
            {"stream_options": {"continuous_usage_stats": True}, "top_k": 5},
            id="usage-off-beside-other-keys",
        ),
        pytest.param({"include_usage": 0}, {"top_k": 5}, id="non-boolean"),
        pytest.param(None, {"top_k": 5}, id="null"),
        pytest.param(
            {"include_usage": True, "continuous_usage_stats": True},
            {"stream_options": {"include_usage": True, "continuous_usage_stats": True}, "top_k": 5},
            id="usage-request-kept",
        ),
    ],
)
def test_a_deployment_without_stream_options_support_drops_only_the_usage_opt_out(sent: object, extra_body: object):
    params: Final = {"extra_body": {"stream_options": sent, "top_k": 5}}

    updated: Final = extra_body_for_deployment_stream_usage(params, bills_stream_usage=True, **_LACKS)

    assert updated == {"extra_body": extra_body}


@pytest.mark.parametrize(
    "params",
    [
        pytest.param({"extra_body": {"stream_options": {"include_usage": False}}}, id="not-billing-stream-usage"),
    ],
)
def test_a_call_the_proxy_does_not_bill_from_stream_usage_keeps_its_extra_body(params: dict[str, object]):
    assert extra_body_for_deployment_stream_usage(params, bills_stream_usage=False, **_SUPPORTS) is params


@pytest.mark.parametrize(
    "params",
    [
        pytest.param({"extra_body": {"top_k": 5}}, id="no-stream-options"),
        pytest.param({"temperature": 0}, id="no-extra-body"),
        pytest.param({"extra_body": "raw"}, id="non-object-extra-body"),
    ],
)
def test_a_call_without_extra_body_stream_options_is_unchanged(params: dict[str, object]):
    assert extra_body_for_deployment_stream_usage(params, bills_stream_usage=True, **_LACKS) is params
