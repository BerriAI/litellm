import asyncio, importlib, json, litellm, pytest, re
import respx
from httpx import Response
from pathlib import Path
from typing import Final
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter


from litellm.llms.bedrock.common_utils import (
    bedrock_converse_resolves_tool_schema_defs,
    AmazonBedrockGlobalConfig,
    BedrockModelInfo,
    NativeOutputFallback,
    _bedrock_native_output_flag,
    _warn_deprecated_bedrock_native_output_model_info,
    bedrock_capability_model,
    bedrock_refuses_logit_bias,
    bedrock_strict_tools_fallback,
    bedrock_batch_record_takes_native_output,
    bedrock_chat_uses_native_structured_output,
    bedrock_model_name_without_provider,
    deployment_model_info,
    extract_model_name_from_bedrock_arn,
    for_bedrock_json_tool_retry,
    get_bedrock_base_model,
    get_bedrock_cross_region_inference_regions,
    invoke_takes_openai_chat_body,
    is_bedrock_native_output_rejection,
    normalize_json_schema_custom_types_to_object,
    strip_bedrock_routing_prefix,
    strip_bedrock_throughput_suffix,
)
from collections.abc import Callable, Iterator, Mapping
from litellm import completion
from litellm.llms.bedrock.count_tokens.bedrock_token_counter import BedrockTokenCounter
from litellm.utils import bedrock_native_output_default
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome
from tests.unit.conftest import BEDROCK_TTL_PROBE, ONE_HOUR_CACHE_WRITE_PRICE
from unittest.mock import patch

# --------------------------------------------------------------------------- #
# get_bedrock_response_stream_shape lazy-load tests                           #
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def _reset_bedrock_response_stream_shape_cache():
    """Prevent lru_cache leakage between tests in this module."""
    import litellm.llms.bedrock.common_utils as mod

    mod.get_bedrock_response_stream_shape.cache_clear()
    mod._get_local_model_cost_map.cache_clear()
    yield
    mod.get_bedrock_response_stream_shape.cache_clear()
    mod._get_local_model_cost_map.cache_clear()


def test_bedrock_response_stream_shape_lazy_loads_once():
    """
    get_bedrock_response_stream_shape() loads from botocore at most once per process.
    """
    from unittest.mock import MagicMock, patch

    import litellm.llms.bedrock.common_utils as mod

    sentinel = MagicMock()
    with patch.object(mod, "_load_bedrock_response_stream_shape", return_value=sentinel) as mock_load:
        assert mod.get_bedrock_response_stream_shape() is sentinel
        assert mod.get_bedrock_response_stream_shape() is sentinel
        mock_load.assert_called_once()


def test_bedrock_response_stream_shape_loaded_on_first_access():
    """
    get_bedrock_response_stream_shape() loads once on first use.
    In a standard environment with botocore installed it must be non-None.
    """
    pytest.importorskip("botocore")
    from litellm.llms.bedrock.common_utils import get_bedrock_response_stream_shape

    assert get_bedrock_response_stream_shape() is not None


def test_bedrock_response_stream_shape_load_failure_returns_none():
    """
    If botocore's Loader raises (e.g. missing data files), _load_bedrock_response_stream_shape
    should return None rather than propagating the exception, so the module
    still imports cleanly.
    """
    from unittest.mock import patch

    import litellm.llms.bedrock.common_utils as mod

    pytest.importorskip("botocore")
    with patch(
        "botocore.loaders.Loader.load_service_model",
        side_effect=Exception("no data"),
    ):
        shape = mod._load_bedrock_response_stream_shape()
        assert shape is None


def test_bedrock_response_stream_shape_is_structure_shape():
    """
    The loaded shape should be the botocore StructureShape for ResponseStream,
    not a plain dict or any other type.
    """
    pytest.importorskip("botocore")
    from botocore.model import StructureShape

    from litellm.llms.bedrock.common_utils import get_bedrock_response_stream_shape

    loaded_shape = get_bedrock_response_stream_shape()
    assert loaded_shape is not None, "get_bedrock_response_stream_shape() is None — botocore may not be installed"
    shape: StructureShape = loaded_shape
    assert isinstance(shape, StructureShape)
    assert shape.name == "ResponseStream"


def test_bedrock_response_stream_shape_same_object_across_calls():
    """
    Repeated calls must return the identical cached object.
    """
    from litellm.llms.bedrock.common_utils import get_bedrock_response_stream_shape

    first = get_bedrock_response_stream_shape()
    second = get_bedrock_response_stream_shape()
    assert first is second


def test_bedrock_event_stream_decoder_base_uses_module_shape():
    """
    BedrockEventStreamDecoderBase instances no longer carry their own
    per-instance cache — _parse_message_from_event uses the module constant
    directly, so there is no instance-level _response_stream_shape_cache attr.
    """
    from litellm.llms.bedrock.common_utils import BedrockEventStreamDecoderBase

    decoder_a = BedrockEventStreamDecoderBase()
    decoder_b = BedrockEventStreamDecoderBase()

    assert "_response_stream_shape_cache" not in decoder_a.__dict__
    assert "_response_stream_shape_cache" not in decoder_b.__dict__


def test_bedrock_parse_message_from_event_raises_on_none_shape():
    """
    When get_bedrock_response_stream_shape() returns None (botocore unavailable),
    _parse_message_from_event must raise BedrockError before touching the
    botocore parser — not an opaque AttributeError from inside botocore.
    """
    from unittest.mock import MagicMock, patch

    import litellm.llms.bedrock.common_utils as mod
    from litellm.llms.bedrock.common_utils import (
        BedrockError,
        BedrockEventStreamDecoderBase,
    )

    decoder = BedrockEventStreamDecoderBase.__new__(BedrockEventStreamDecoderBase)
    decoder.parser = MagicMock()
    mock_event = MagicMock()

    with patch.object(mod, "get_bedrock_response_stream_shape", return_value=None):
        with pytest.raises(BedrockError) as exc_info:
            decoder._parse_message_from_event(mock_event)

    assert exc_info.value.status_code == 500
    assert "botocore" in str(exc_info.value.message).lower()
    # The botocore parser must never have been called
    mock_event.to_response_dict.assert_not_called()


def test_deepseek_cris():
    """
    Test that DeepSeek models with cross-region inference prefix use converse route
    """
    bedrock_model_info = BedrockModelInfo
    bedrock_route = bedrock_model_info.get_bedrock_route(model="bedrock/us.deepseek.r1-v1:0")
    assert bedrock_route == "converse"


def test_application_inference_profile_arn_routes_to_converse():
    """
    Regression for #18258: a bare application-inference-profile ARN passed as
    `bedrock/arn:...` must route to converse. The ARN ends in an opaque id with
    no provider substring, so the invoke path cannot build a provider-native
    body and raises "Unknown provider=None". Converse needs no provider, so it
    is the correct route.
    """
    route = BedrockModelInfo.get_bedrock_route(
        model="bedrock/arn:aws:bedrock:us-west-2:123412341234:application-inference-profile/a1b2c3"
    )
    assert route == "converse"


def test_explicit_invoke_prefix_wins_over_application_inference_profile_arn():
    """
    An explicit invoke/ prefix is respected even for an application-inference-profile
    ARN; only the bare `bedrock/arn:...` form is auto-routed to converse. The
    explicit invoke path remains a dead end for these ARNs (no provider can be
    derived, so completion raises "Unknown provider=None") by design: a caller
    that explicitly asks for invoke gets invoke. The auto-route only rescues the
    documented bare form.
    """
    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

    model = "bedrock/invoke/arn:aws:bedrock:us-west-2:123412341234:application-inference-profile/a1b2c3"
    assert BedrockModelInfo.get_bedrock_route(model) == "invoke"
    assert BaseAWSLLM.get_bedrock_invoke_provider(model) is None


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (
            "invoke/amazon/arn:aws:bedrock:us-east-1:000000000000:inference-profile/us.amazon.nova-pro-v1:0",
            "nova",
        ),
        (
            "invoke/amazon/arn:aws:bedrock:us-east-1:000000000000:custom-model/amazon.titan-text-express-v1/abc",
            "amazon",
        ),
        (
            "invoke/anthropic/arn:aws:bedrock:us-east-1:000000000000:application-inference-profile/nova1meta2ab",
            "anthropic",
        ),
    ],
    ids=["amazon-spec-before-a-nova-arn", "amazon-spec-before-a-titan-arn", "other-spec-before-a-nova-looking-id"],
)
def test_the_provider_written_before_an_arn_picks_the_invoke_provider(model, expected):
    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

    assert BaseAWSLLM.get_bedrock_invoke_provider(model) == expected


def test_only_an_unknown_operation_body_carries_the_model_string_hint():
    import httpx

    from litellm.llms.bedrock.common_utils import bedrock_service_error

    unknown_operation: Final = bedrock_service_error(
        "com.amazon.coral.service#UnknownOperationException", httpx.Headers()
    )
    other: Final = bedrock_service_error("com.amazon.coral.service#AccessDeniedException", httpx.Headers())

    assert "model string" in unknown_operation.message
    assert "com.amazon.coral.service#AccessDeniedException" in other.message
    assert "model string" not in other.message


def test_system_defined_inference_profile_arn_still_routes_to_converse():
    """
    A system-defined cross-region inference-profile ARN embeds a known model, so
    get_base_model resolves it and it already routes to converse. Guards that the
    application-inference-profile fix does not change this working case.
    """
    route = BedrockModelInfo.get_bedrock_route(
        model="bedrock/arn:aws:bedrock:us-east-1:123:inference-profile/us.anthropic.claude-3-5-sonnet-20240620-v1:0"
    )
    assert route == "converse"


@pytest.mark.parametrize(
    "arn_segment",
    ["provisioned-model/abcdefgh1234", "imported-model/abcdefgh1234", "custom-model-deployment/abcdefgh1234"],
)
def test_bare_opaque_arn_with_no_invoke_provider_routes_to_converse(arn_segment: str):
    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

    model: Final = f"bedrock/arn:aws:bedrock:us-east-1:123412341234:{arn_segment}"
    assert BaseAWSLLM.get_bedrock_invoke_provider(model) is None
    assert BedrockModelInfo.get_bedrock_route(model) == "converse"
    assert (
        BedrockModelInfo.get_bedrock_route(f"bedrock/llama/arn:aws:bedrock:us-east-1:123412341234:{arn_segment}")
        == "invoke"
    )


def test_govcloud_cross_region_inference_prefix():
    """
    Test that GovCloud models with cross-region inference prefix (us-gov.) are parsed correctly
    """
    bedrock_model_info = BedrockModelInfo

    # Test us-gov prefix is stripped correctly for Claude models
    base_model = bedrock_model_info.get_base_model(model="bedrock/us-gov.anthropic.claude-haiku-4-5-20251001-v1:0")
    assert base_model == "anthropic.claude-haiku-4-5-20251001-v1:0"

    # Test us-gov prefix is stripped correctly for different Claude versions
    base_model = bedrock_model_info.get_base_model(model="bedrock/us-gov.anthropic.claude-sonnet-4-5-20250929-v1:0")
    assert base_model == "anthropic.claude-sonnet-4-5-20250929-v1:0"

    # Test us-gov prefix is stripped correctly for Haiku models
    base_model = bedrock_model_info.get_base_model(model="bedrock/us-gov.anthropic.claude-3-haiku-20240307-v1:0")
    assert base_model == "anthropic.claude-3-haiku-20240307-v1:0"

    # Test us-gov prefix is stripped correctly for Meta models
    base_model = bedrock_model_info.get_base_model(model="bedrock/us-gov.meta.llama3-8b-instruct-v1:0")
    assert base_model == "meta.llama3-8b-instruct-v1:0"


def test_context_window_suffix_stripped_for_cost_lookup():
    """
    Test that [1m], [200k] etc. context window suffixes are stripped from
    Bedrock model names before cost lookup.

    Models configured like `bedrock/us.anthropic.claude-opus-4-6-v1[1m]`
    should resolve to the base model name so pricing can be found.
    """
    from litellm.llms.bedrock.common_utils import get_bedrock_base_model

    assert get_bedrock_base_model("us.anthropic.claude-opus-4-6-v1[1m]") == "anthropic.claude-opus-4-6-v1"
    assert get_bedrock_base_model("us.anthropic.claude-sonnet-4-6[1m]") == "anthropic.claude-sonnet-4-6"
    assert (
        get_bedrock_base_model("global.anthropic.claude-opus-4-5-20251101-v1:0[1m]")
        == "anthropic.claude-opus-4-5-20251101-v1:0"
    )
    # Ensure models without suffix are unaffected
    assert get_bedrock_base_model("us.anthropic.claude-opus-4-6-v1") == "anthropic.claude-opus-4-6-v1"
    # Ensure :51k throughput suffix still works
    assert (
        get_bedrock_base_model("anthropic.claude-3-5-sonnet-20241022-v2:0:51k")
        == "anthropic.claude-3-5-sonnet-20241022-v2:0"
    )


def test_legacy_mantle_route_prefix_stripped_for_cost_lookup():
    """The mantle/ route token is a routing prefix like openai/, so a bedrock/mantle/<model>
    deployment must resolve the bare Bedrock model for cost lookup while still routing to Mantle."""
    from litellm.llms.bedrock.common_utils import get_bedrock_base_model, strip_bedrock_routing_prefix

    assert strip_bedrock_routing_prefix("mantle/anthropic.claude-sonnet-5") == "anthropic.claude-sonnet-5"
    assert get_bedrock_base_model("bedrock/mantle/anthropic.claude-sonnet-5") == "anthropic.claude-sonnet-5"
    assert BedrockModelInfo.get_bedrock_route("bedrock/mantle/anthropic.claude-sonnet-5") == "mantle"


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("bedrock/us.openai.gpt-6.1-sol", "gpt-6.1-sol"),
        ("global.openai.gpt-6.1-sol", "gpt-6.1-sol"),
        ("bedrock/converse/eu.anthropic.claude-sonnet-5-5", "claude-sonnet-5-5"),
        ("us-east-1/openai.gpt-6.1-sol", "gpt-6.1-sol"),
        ("openai.gpt-5.5", "gpt-5.5"),
        ("arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.meta.llama4-scout-17b", "llama4-scout-17b"),
        ("us.deepseek.r1-v1:0", "r1-v1:0"),
        ("moonshotai.kimi-k2-thinking", "kimi-k2-thinking"),
        ("bedrock/qwen.qwen3-32b-v1:0", "qwen3-32b-v1:0"),
        ("gpt-5.5", "gpt-5.5"),
        ("arn:aws:bedrock:us-east-1:123456789012:imported-model/abc123", "abc123"),
    ],
)
def test_bedrock_model_name_without_provider_strips_routing_region_and_provider_prefixes_only(model, expected):
    assert bedrock_model_name_without_provider(model) == expected


def test_output_config_effort_normalization_uses_model_info_ceiling(monkeypatch):
    import litellm.llms.bedrock.common_utils as mod

    calls = []

    def fake_get_model_info(model, custom_llm_provider=None):
        calls.append((model, custom_llm_provider))
        return {"bedrock_output_config_effort_ceiling": "max"}

    monkeypatch.setattr(mod, "_get_model_info", fake_get_model_info)
    output_config = {"effort": "xhigh"}

    mod.normalize_bedrock_opus_output_config_effort(
        model="custom-bedrock-alias-without-opus-pattern",
        output_config=output_config,
    )

    assert output_config == {"effort": "max"}
    assert calls == [("custom-bedrock-alias-without-opus-pattern", "bedrock")]


@pytest.mark.parametrize(
    "model,expected_ceiling",
    [
        ("anthropic.claude-opus-4-5-20251101-v1:0", "high"),
        ("anthropic.claude-opus-4-6-v1", "max"),
        ("anthropic.claude-opus-4-7", "xhigh"),
        ("us.anthropic.claude-opus-4-5-20251101-v1:0", "high"),
        ("us.anthropic.claude-opus-4-6-v1", "max"),
        ("us.anthropic.claude-opus-4-7", "xhigh"),
    ],
)
def test_bundled_bedrock_opus_model_info_declares_output_config_effort_ceiling(model, expected_ceiling):
    from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap

    model_info = GetModelCostMap.load_local_model_cost_map()[model]

    assert model_info["bedrock_output_config_effort_ceiling"] == expected_ceiling


def test_route_prefix_matched_as_path_segment_not_substring():
    """Route tokens like ``mantle/`` must match only at a path-segment boundary.

    The ``bedrock_mantle/`` provider prefix contains the substring ``mantle/``;
    a substring match misroutes ``bedrock_mantle/openai.gpt-5.5`` to the Claude
    Mythos mantle config, whose request transform strips ``mantle/`` and mangles
    the body model into ``bedrock_openai.gpt-5.5``. These assertions fail under
    the old substring matching and pass once matching is anchored to ``startswith``
    or a ``/`` boundary.
    """
    # The bedrock_mantle/ provider prefix must NOT be read as the mantle/ route.
    assert BedrockModelInfo.get_bedrock_route("bedrock_mantle/openai.gpt-5.5") != "mantle"
    assert BedrockModelInfo.get_bedrock_route("bedrock_mantle/openai.gpt-5.4") == "converse"
    assert BedrockModelInfo._explicit_mantle_route("bedrock_mantle/openai.gpt-5.5") is False

    # A genuine mantle route still resolves, via the startswith branch...
    assert BedrockModelInfo.get_bedrock_route("mantle/anthropic.claude-mythos-preview") == "mantle"
    # ...and via the mid-path "/mantle/" branch (after the bedrock/ provider prefix).
    assert BedrockModelInfo.get_bedrock_route("bedrock/mantle/anthropic.claude-mythos-preview") == "mantle"


def test_model_has_route_prefix_exercises_both_branches():
    """``_model_has_route_prefix`` matches on ``startswith`` or a ``/`` boundary only."""
    # startswith branch
    assert BedrockModelInfo._model_has_route_prefix("mantle/anthropic.claude-mythos-preview", "mantle/") is True
    # f"/{prefix}" boundary branch
    assert BedrockModelInfo._model_has_route_prefix("bedrock/mantle/anthropic.claude-mythos-preview", "mantle/") is True
    # neither branch: the token only appears glued to another segment
    assert BedrockModelInfo._model_has_route_prefix("bedrock_mantle/openai.gpt-5.5", "mantle/") is False






def test_capability_lookups_fall_back_to_base_model_when_regional_entry_lacks_field(monkeypatch):
    """
    Regression test: a regional model_cost entry without the capability field
    must not shadow a base entry that has it (`get(model) or get(base)` used to
    short-circuit on the truthy regional dict and drop the capability).
    """
    import litellm
    from litellm.llms.bedrock.common_utils import (
        bedrock_converse_supports_parallel_tool_use_config,
        supports_bedrock_prompt_cache_ttl,
    )

    base = "anthropic.claude-fallback-test"
    regional = f"eu.{base}"
    monkeypatch.setitem(litellm.model_cost, regional, {"input_cost_per_token": 1e-06})
    monkeypatch.setitem(
        litellm.model_cost,
        base,
        {
            "cache_creation_input_token_cost_above_1hr": 1e-05,
            "supports_parallel_tool_use_config": True,
        },
    )

    assert supports_bedrock_prompt_cache_ttl(regional) is True
    assert bedrock_converse_supports_parallel_tool_use_config(regional) is True


@pytest.mark.parametrize(
    ("model", "entry_key", "flag", "expected"),
    [
        ("us.amazon.nova-defs-test", "us.amazon.nova-defs-test", True, True),
        ("us.anthropic.claude-defs-test", "us.anthropic.claude-defs-test", False, False),
        ("eu.amazon.nova-defs-test", "amazon.nova-defs-test", True, True),
    ],
)
def test_bedrock_converse_resolves_tool_schema_defs_reads_the_cost_map_flag_before_the_name(
    monkeypatch: pytest.MonkeyPatch, model: str, entry_key: str, flag: bool, expected: bool
) -> None:
    monkeypatch.setitem(
        litellm.model_cost, entry_key, {"litellm_provider": "bedrock_converse", "supports_tool_schema_defs": flag}
    )

    assert bedrock_converse_resolves_tool_schema_defs(model) is expected


@pytest.mark.parametrize(
    ("model", "expected"), [("ca.anthropic.claude-unlisted-test", True), ("ca.amazon.nova-unlisted-test", False)]
)
def test_bedrock_converse_resolves_tool_schema_defs_falls_back_to_the_name_for_an_unlisted_model(
    model: str, expected: bool
) -> None:
    assert bedrock_converse_resolves_tool_schema_defs(model) is expected


_CONFIGURED_TTL_MODEL: Final = "anthropic.claude-ttl-configured-9"


@pytest.mark.parametrize(
    ("rows", "model_info", "deployment_model", "expected"),
    [
        pytest.param({}, None, None, False, id="no-verdict-anywhere"),
        pytest.param({}, {"bedrock_supports_prompt_cache_ttl": True}, None, True, id="deployment-declares-support"),
        pytest.param({}, dict(ONE_HOUR_CACHE_WRITE_PRICE), None, False, id="deployment-hour-price-is-silent"),
        pytest.param(
            {BEDROCK_TTL_PROBE: ONE_HOUR_CACHE_WRITE_PRICE},
            {"bedrock_supports_prompt_cache_ttl": False},
            None,
            False,
            id="deployment-declares-none-over-the-map-price",
        ),
        pytest.param(
            {BEDROCK_TTL_PROBE: ONE_HOUR_CACHE_WRITE_PRICE},
            {"bedrock_supports_prompt_cache_ttl": "false"},
            None,
            True,
            id="non-bool-deployment-flag-is-silent",
        ),
        pytest.param(
            {
                f"us.{BEDROCK_TTL_PROBE}": {"bedrock_supports_prompt_cache_ttl": False},
                BEDROCK_TTL_PROBE: ONE_HOUR_CACHE_WRITE_PRICE,
            },
            None,
            None,
            False,
            id="model-row-declares-none-over-the-base-price",
        ),
        pytest.param(
            {BEDROCK_TTL_PROBE: {"bedrock_supports_prompt_cache_ttl": True}},
            None,
            None,
            True,
            id="base-row-flag-without-price",
        ),
        pytest.param(
            {BEDROCK_TTL_PROBE: {"bedrock_supports_prompt_cache_ttl": False, **ONE_HOUR_CACHE_WRITE_PRICE}},
            None,
            None,
            False,
            id="row-flag-off-over-its-own-price",
        ),
        pytest.param(
            {BEDROCK_TTL_PROBE: {"bedrock_supports_prompt_cache_ttl": False}},
            dict(ONE_HOUR_CACHE_WRITE_PRICE),
            None,
            False,
            id="deployment-hour-price-leaves-it-to-the-map",
        ),
        pytest.param(
            {_CONFIGURED_TTL_MODEL: ONE_HOUR_CACHE_WRITE_PRICE},
            None,
            _CONFIGURED_TTL_MODEL,
            True,
            id="configured-model-row-decides-when-the-model-rows-are-silent",
        ),
        pytest.param(
            {
                BEDROCK_TTL_PROBE: {"bedrock_supports_prompt_cache_ttl": False},
                _CONFIGURED_TTL_MODEL: ONE_HOUR_CACHE_WRITE_PRICE,
            },
            None,
            _CONFIGURED_TTL_MODEL,
            False,
            id="model-rows-decide-before-the-configured-model",
        ),
    ],
)
def test_bedrock_cache_point_ttl_support_takes_the_deployment_verdict_then_the_first_map_row_with_one(
    map_bedrock_rows: Callable[[Mapping[str, Mapping[str, object]]], None],
    rows: Mapping[str, Mapping[str, object]],
    model_info: Mapping[str, object] | None,
    deployment_model: str | None,
    expected: bool,
) -> None:
    from litellm.llms.bedrock.common_utils import bedrock_cache_point_ttl_supported

    map_bedrock_rows(rows)

    assert bedrock_cache_point_ttl_supported(f"us.{BEDROCK_TTL_PROBE}", deployment_model, model_info) is expected


def test_with_bedrock_cache_controls_rewrites_copies_and_keeps_the_callers_request_and_its_non_block_entries() -> None:
    from litellm.llms.bedrock.common_utils import with_bedrock_cache_controls

    hour: Final = {"type": "ephemeral", "ttl": "1h"}
    request: Final = {
        "tools": [{"name": "lookup", "cache_control": dict(hour)}, {"name": "plain"}],
        "system": ["You are terse.", {"type": "text", "text": "Be brief.", "cache_control": dict(hour)}],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [{"type": "text", "text": "Sunny", "cache_control": dict(hour)}],
                    }
                ],
            }
        ],
        "max_tokens": 8,
    }
    as_sent: Final = json.loads(json.dumps(request))

    rewritten: Final = with_bedrock_cache_controls(
        request, lambda cache_control: {key: value for key, value in cache_control.items() if key != "ttl"}
    )

    assert rewritten == {
        "tools": [{"name": "lookup", "cache_control": {"type": "ephemeral"}}, {"name": "plain"}],
        "system": ["You are terse.", {"type": "text", "text": "Be brief.", "cache_control": {"type": "ephemeral"}}],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [{"type": "text", "text": "Sunny", "cache_control": {"type": "ephemeral"}}],
                    }
                ],
            }
        ],
        "max_tokens": 8,
    }
    assert request == as_sent


def test_deprecated_is_claude_4_5_on_bedrock_warns_and_matches_new_name(monkeypatch):
    import litellm
    from litellm.llms.bedrock.common_utils import (
        is_claude_4_5_on_bedrock,
        supports_bedrock_prompt_cache_ttl,
    )

    with_ttl = "anthropic.claude-ttl-supported"
    without_ttl = "anthropic.claude-ttl-unsupported"
    monkeypatch.setitem(litellm.model_cost, with_ttl, {"cache_creation_input_token_cost_above_1hr": 1e-05})
    monkeypatch.setitem(litellm.model_cost, without_ttl, {"input_cost_per_token": 1e-06})

    with pytest.warns(UserWarning, match="supports_bedrock_prompt_cache_ttl"):
        assert is_claude_4_5_on_bedrock(with_ttl) is True
    with pytest.warns(UserWarning, match="supports_bedrock_prompt_cache_ttl"):
        assert is_claude_4_5_on_bedrock(without_ttl) is False
    assert supports_bedrock_prompt_cache_ttl(with_ttl) is True
    assert supports_bedrock_prompt_cache_ttl(without_ttl) is False


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        pytest.param(
            {"supports_prompt_caching": True, "supports_bedrock_converse_cache_point": False},
            False,
            id="priced-cached-tokens-but-rejects-the-explicit-marker",
        ),
        pytest.param(
            {"supports_prompt_caching": False, "supports_bedrock_converse_cache_point": True},
            True,
            id="explicit-marker-flag-wins-over-the-caching-flag",
        ),
        pytest.param({"supports_prompt_caching": True}, True, id="caching-flag-alone-keeps-emitting"),
        pytest.param({"supports_prompt_caching": False}, False, id="no-caching-and-no-marker-flag"),
        pytest.param(
            {"supports_prompt_caching": True, "supports_bedrock_converse_cache_point": None},
            True,
            id="null-marker-flag-falls-back-to-the-caching-flag",
        ),
        pytest.param(
            {"supports_prompt_caching": True, "supports_prompt_cache_breakpoint": False},
            True,
            id="openai-breakpoint-opt-out-keeps-cache-points",
        ),
        pytest.param(
            {"supports_prompt_caching": False, "supports_prompt_cache_breakpoint": True},
            False,
            id="openai-breakpoint-opt-in-does-not-add-cache-points",
        ),
        pytest.param(
            {
                "supports_prompt_caching": True,
                "supports_bedrock_converse_cache_point": False,
                "supports_prompt_cache_breakpoint": True,
            },
            False,
            id="marker-opt-out-beats-openai-breakpoint-opt-in",
        ),
        pytest.param(
            {
                "supports_prompt_caching": False,
                "supports_bedrock_converse_cache_point": True,
                "supports_prompt_cache_breakpoint": False,
            },
            True,
            id="marker-opt-in-beats-openai-breakpoint-opt-out",
        ),
    ],
)
def test_bedrock_model_accepts_cache_points_prefers_the_explicit_breakpoint_flag(monkeypatch, entry, expected):
    import litellm
    from litellm.llms.bedrock.common_utils import bedrock_model_accepts_cache_points

    base = "vendor.breakpoint-flag-test"
    monkeypatch.setitem(litellm.model_cost, f"us.{base}", {"input_cost_per_token": 1e-06})
    monkeypatch.setitem(litellm.model_cost, base, entry)

    assert bedrock_model_accepts_cache_points(f"us.{base}") is expected


@pytest.mark.parametrize(
    "model",
    [
        "moonshotai.kimi-k3",
        "us.moonshotai.kimi-k3",
        "global.moonshotai.kimi-k3",
        "in.moonshotai.kimi-k3",
        "bedrock/us-gov-west-1/moonshotai.kimi-k3",
        "bedrock/us-gov-east-1/moonshotai.kimi-k3",
        "moonshotai.kimi-k3.1",
        "us.moonshotai.kimi-k3.1",
        "global.moonshotai.kimi-k3.1",
        "in.moonshotai.kimi-k3.1",
    ],
)
def test_kimi_k3_keeps_cached_token_pricing_while_refusing_converse_cache_points(model, local_model_cost_map):
    import litellm
    from litellm.llms.bedrock.common_utils import bedrock_model_accepts_cache_points

    assert bedrock_model_accepts_cache_points(model) is False
    assert litellm.utils.supports_prompt_caching(model=model, custom_llm_provider="bedrock") is True
    assert litellm.model_cost[model]["cache_read_input_token_cost"] > 0


def test_a_catalog_cache_point_opt_out_keeps_the_old_flag_for_older_clients_reading_the_remote_catalog(
    local_model_cost_map: None,
) -> None:
    opted_out: Final = tuple(
        (key, entry["litellm_provider"])
        for key, entry in litellm.model_cost.items()
        if entry.get("supports_bedrock_converse_cache_point") is False and entry.get("supports_prompt_caching") is True
    )

    assert opted_out
    assert {
        key: litellm.get_model_info(model=key, custom_llm_provider=provider)["supports_prompt_cache_breakpoint"]
        for key, provider in opted_out
    } == dict.fromkeys((key for key, _ in opted_out), False)


def test_deployment_model_info_breakpoint_flag_covers_an_unmapped_arn(local_model_cost_map):
    from litellm import Router
    from litellm.llms.bedrock.common_utils import bedrock_model_accepts_cache_points

    flagged_arn = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/flagged"
    unflagged_arn = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/unflagged"
    converse_arn = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/converse"
    openai_flagged_arn: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/openai-flagged"
    Router(
        model_list=[
            {
                "model_name": "kimi-k3-profile-converse",
                "litellm_params": {"model": f"bedrock/converse/{converse_arn}", "aws_region_name": "us-east-1"},
                "model_info": {"supports_bedrock_converse_cache_point": False},
            },
            {
                "model_name": "kimi-k3-profile",
                "litellm_params": {"model": f"bedrock/{flagged_arn}", "aws_region_name": "us-east-1"},
                "model_info": {"supports_bedrock_converse_cache_point": False},
            },
            {
                "model_name": "kimi-k3-profile-unflagged",
                "litellm_params": {"model": f"bedrock/{unflagged_arn}", "aws_region_name": "us-east-1"},
            },
            {
                "model_name": "claude-profile-openai-flagged",
                "litellm_params": {"model": f"bedrock/{openai_flagged_arn}", "aws_region_name": "us-east-1"},
                "model_info": {"supports_prompt_cache_breakpoint": False, "supports_prompt_caching": False},
            },
        ]
    )

    assert bedrock_model_accepts_cache_points(flagged_arn) is False
    assert bedrock_model_accepts_cache_points(converse_arn) is False
    assert bedrock_model_accepts_cache_points(unflagged_arn) is True
    assert bedrock_model_accepts_cache_points(openai_flagged_arn) is True


_CONVERSE_REPLY: Final = {
    "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
    "stopReason": "end_turn",
    "usage": {"inputTokens": 5, "outputTokens": 1, "totalTokens": 6},
}
_CACHE_MARK: Final = {"type": "ephemeral"}
_MARKED_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}},
    "cache_control": _CACHE_MARK,
}
_COMPUTER_TOOL: Final = {
    "type": "computer_20250124",
    "name": "computer",
    "display_width_px": 1024,
    "display_height_px": 768,
}
_MARKED_TOOL_CONVERSATION: Final = (
    {"role": "system", "content": "stable"},
    {"role": "user", "content": [{"type": "text", "text": "Weather in Paris and Rome?", "cache_control": _CACHE_MARK}]},
    {
        "role": "assistant",
        "content": [{"type": "text", "text": "Checking both.", "cache_control": _CACHE_MARK}],
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Paris"}{"city": "Rome"}'},
                "cache_control": _CACHE_MARK,
            }
        ],
    },
    {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": [{"type": "text", "text": "Sunny", "cache_control": _CACHE_MARK}],
    },
    {"role": "tool", "tool_call_id": "call_1_1", "content": "Cloudy"},
    {"role": "assistant", "content": "Paris is sunny, Rome is cloudy.", "cache_control": _CACHE_MARK},
    {"role": "user", "content": "Thanks"},
)


@pytest.mark.parametrize(
    ("model", "flagged", "declared", "tools"),
    [
        pytest.param("moonshotai.kimi-k3", "opted-in", True, (_MARKED_WEATHER_TOOL,), id="kimi-opted-in"),
        pytest.param(
            "us.anthropic.claude-sonnet-5-5",
            "opted-out",
            False,
            (_COMPUTER_TOOL, _MARKED_WEATHER_TOOL),
            id="claude-opted-out-next-to-computer-use",
        ),
    ],
)
@pytest.mark.parametrize("entrypoint", ["completion", "acompletion"])
@pytest.mark.parametrize("flagless_registers_first", [False, True])
async def test_a_bedrock_deployment_sends_cache_points_by_its_own_flag_not_a_siblings_on_the_same_model(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    local_model_cost_map: None,
    model: str,
    flagged: str,
    declared: bool,
    tools: tuple[dict[str, object], ...],
    entrypoint: str,
    flagless_registers_first: bool,
) -> None:
    from litellm import Router

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    converse: Final = respx_mock.post(f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{model}/converse").mock(
        return_value=Response(200, json=_CONVERSE_REPLY)
    )
    flags: Final = {flagged: {"supports_bedrock_converse_cache_point": declared}}
    registration_order: Final = ("flagless", flagged) if flagless_registers_first else (flagged, "flagless")
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": f"bedrock/{model}",
                    "aws_access_key_id": "bedrock-test-key",
                    "aws_secret_access_key": "bedrock-test-secret",
                    "aws_region_name": "us-east-1",
                    "cache_control_injection_points": [{"location": "message", "role": "system"}],
                },
                "model_info": {"id": f"{name}-id", **flags.get(name, {})},
            }
            for name in registration_order
        ],
        num_retries=0,
    )
    messages: Final = [dict(message) for message in _MARKED_TOOL_CONVERSATION]

    async def sends_a_cache_point(name: str) -> bool:
        match entrypoint:
            case "completion":
                router.completion(model=name, messages=messages, tools=list(tools))
            case "acompletion":
                await router.acompletion(model=name, messages=messages, tools=list(tools))
        return b"cachePoint" in converse.calls.last.request.content

    assert {name: await sends_a_cache_point(name) for name in registration_order} == {
        flagged: declared,
        "flagless": not declared,
    }


async def test_a_routed_bedrock_deployment_sends_cache_points_when_register_model_opted_its_model_in(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, local_model_cost_map: None
) -> None:
    from litellm import Router

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    converse: Final = respx_mock.post(
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/moonshotai.kimi-k3/converse"
    ).mock(return_value=Response(200, json=_CONVERSE_REPLY))
    litellm.register_model({"bedrock/moonshotai.kimi-k3": {"supports_bedrock_converse_cache_point": True}})
    router: Final = Router(
        model_list=[
            {
                "model_name": "flagless",
                "litellm_params": {
                    "model": "bedrock/moonshotai.kimi-k3",
                    "aws_access_key_id": "bedrock-test-key",
                    "aws_secret_access_key": "bedrock-test-secret",
                    "aws_region_name": "us-east-1",
                    "cache_control_injection_points": [{"location": "message", "role": "system"}],
                },
                "model_info": {"id": "flagless-id"},
            }
        ],
        num_retries=0,
    )

    await router.acompletion(
        model="flagless", messages=[{"role": "system", "content": "stable"}, {"role": "user", "content": "hi"}]
    )

    assert b"cachePoint" in converse.calls.last.request.content


def test_a_reasoning_signer_register_model_adds_after_a_request_applies_to_the_next_request(
    local_model_cost_map: None,
) -> None:
    from litellm.llms.bedrock.common_utils import bedrock_converse_reasoning_target
    from litellm.types.llms.bedrock import BedrockConverseReasoningSigner

    model: Final = "us.openai.gpt-qa-registered-signer"
    row: Final = {"litellm_provider": "bedrock_converse", "mode": "chat"}
    before: Final = bedrock_converse_reasoning_target(model, None)
    litellm.register_model({model: row})
    unsigned: Final = bedrock_converse_reasoning_target(model, None)
    litellm.register_model({model: {**row, "bedrock_converse_reasoning_signer": "oai"}})

    assert (before, unsigned, bedrock_converse_reasoning_target(model, None)) == (
        "other",
        "other",
        BedrockConverseReasoningSigner(name="oai"),
    )


class _ConverseSections(BaseModel):
    model_config = ConfigDict(frozen=True)

    system: JsonValue
    messages: JsonValue
    toolConfig: JsonValue


@pytest.mark.parametrize(
    ("model_info", "sends_cache_points"),
    [
        pytest.param({}, True, id="unset"),
        pytest.param({"supports_prompt_cache_breakpoint": False}, True, id="openai-breakpoint-opt-out"),
        pytest.param({"supports_bedrock_converse_cache_point": None}, True, id="null-cache-point-flag"),
        pytest.param({"supports_bedrock_converse_cache_point": False}, False, id="cache-point-opt-out"),
        pytest.param(
            {"supports_bedrock_converse_cache_point": False, "supports_prompt_cache_breakpoint": True},
            False,
            id="cache-point-opt-out-beats-openai-breakpoint-opt-in",
        ),
    ],
)
async def test_a_bedrock_claude_deployment_places_cache_points_by_the_cache_point_flag_alone(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    local_model_cost_map: None,
    model_info: dict[str, object],
    sends_cache_points: bool,
) -> None:
    from litellm import Router

    model: Final = "us.anthropic.claude-sonnet-5-5"
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    converse: Final = respx_mock.post(f"https://bedrock-runtime.us-east-1.amazonaws.com/model/{model}/converse").mock(
        return_value=Response(200, json=_CONVERSE_REPLY)
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "claude",
                "litellm_params": {
                    "model": f"bedrock/{model}",
                    "aws_access_key_id": "bedrock-test-key",
                    "aws_secret_access_key": "bedrock-test-secret",
                    "aws_region_name": "us-east-1",
                },
                "model_info": {"id": "claude-id", **model_info},
            }
        ],
        num_retries=0,
    )

    await router.acompletion(
        model="claude",
        messages=[
            {"role": "system", "content": [{"type": "text", "text": "stable", "cache_control": _CACHE_MARK}]},
            {"role": "user", "content": [{"type": "text", "text": "Weather in Paris?", "cache_control": _CACHE_MARK}]},
        ],
        tools=[_MARKED_WEATHER_TOOL],
    )

    sent: Final = _ConverseSections.model_validate_json(converse.calls.last.request.content)
    sections: Final = {"system": sent.system, "messages": sent.messages, "tools": sent.toolConfig}
    assert {name: "cachePoint" in json.dumps(section) for name, section in sections.items()} == dict.fromkeys(
        sections, sends_cache_points
    )


@pytest.mark.parametrize(
    ("model", "model_info", "expected"),
    [
        pytest.param(
            "moonshotai.kimi-k3", {"supports_prompt_cache_breakpoint": True}, False, id="kimi-openai-breakpoint-opt-in"
        ),
        pytest.param(
            "us.moonshotai.kimi-k3.1",
            {"supports_bedrock_converse_cache_point": True},
            True,
            id="kimi-cache-point-opt-in",
        ),
        pytest.param(
            "openai.gpt-oss-120b-1:0",
            {"supports_bedrock_converse_cache_point": True, "supports_prompt_caching": True},
            False,
            id="openai-family-never-takes-cache-points",
        ),
    ],
)
def test_a_deployments_cache_point_flag_decides_within_the_catalog_and_openai_family_limits(
    model: str, model_info: dict[str, object], expected: bool, local_model_cost_map: None
) -> None:
    from litellm.llms.bedrock.common_utils import bedrock_model_accepts_cache_points

    assert bedrock_model_accepts_cache_points(model, model_info={"id": "qa-deployment", **model_info}) is expected


@pytest.fixture
def fresh_migration_warnings() -> Iterator[None]:
    from litellm.llms.bedrock.common_utils import _warn_legacy_cache_point_flag

    _warn_legacy_cache_point_flag.cache_clear()
    yield
    _warn_legacy_cache_point_flag.cache_clear()


_MIGRATING_ARN: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/migrating"


@pytest.mark.parametrize(
    ("model", "model_info", "accepts", "warnings"),
    [
        pytest.param(
            _MIGRATING_ARN, {"supports_prompt_cache_breakpoint": False}, True, 1, id="openai-breakpoint-flag-alone"
        ),
        pytest.param(
            _MIGRATING_ARN,
            {"supports_prompt_cache_breakpoint": False, "supports_bedrock_converse_cache_point": True},
            True,
            0,
            id="cache-point-flag-settles-it",
        ),
        pytest.param(_MIGRATING_ARN, {}, True, 0, id="no-flags"),
        pytest.param(
            "moonshotai.kimi-k3",
            {"supports_prompt_cache_breakpoint": True},
            False,
            1,
            id="old-opt-in-under-a-catalog-opt-out",
        ),
        pytest.param("moonshotai.kimi-k3", {}, False, 0, id="catalog-opt-out-alone"),
    ],
)
def test_a_bedrock_deployment_still_on_the_openai_breakpoint_flag_is_warned_once_to_migrate(
    model: str,
    model_info: dict[str, object],
    accepts: bool,
    warnings: int,
    caplog: pytest.LogCaptureFixture,
    local_model_cost_map: None,
    fresh_migration_warnings: None,
) -> None:
    import logging

    from litellm._logging import verbose_logger
    from litellm.llms.bedrock.common_utils import bedrock_model_accepts_cache_points

    caplog.set_level(logging.WARNING, logger=verbose_logger.name)
    deployment: Final = {"id": "qa-deployment", **model_info}

    assert [bedrock_model_accepts_cache_points(model, model_info=deployment) for _ in range(2)] == [accepts, accepts]
    migration_warnings: Final = [
        record.getMessage()
        for record in caplog.records
        if "supports_bedrock_converse_cache_point" in record.getMessage()
    ]
    assert len(migration_warnings) == warnings
    assert all(model in message for message in migration_warnings)


@pytest.mark.parametrize(
    ("catalog_caching", "deployment_caching", "expected"),
    [(None, True, True), (True, False, False), (True, None, True), (None, None, False)],
)
def test_a_routed_deployments_own_prompt_caching_flag_decides_cache_points_for_a_catalogued_model(
    catalog_caching: bool | None, deployment_caching: bool | None, expected: bool, local_model_cost_map: None
) -> None:
    from litellm.llms.bedrock.common_utils import bedrock_model_accepts_cache_points

    model: Final = f"qa-catalogued-model-{catalog_caching}-{deployment_caching}"
    catalog_flag: Final = {} if catalog_caching is None else {"supports_prompt_caching": catalog_caching}
    deployment_flag: Final = {} if deployment_caching is None else {"supports_prompt_caching": deployment_caching}
    litellm.register_model({model: {"litellm_provider": "bedrock", "mode": "chat", **catalog_flag}})

    assert bedrock_model_accepts_cache_points(model, model_info={"id": "qa-deployment", **deployment_flag}) is expected


@pytest.mark.parametrize(
    ("declared", "catalog_caching", "expected"),
    [
        ("true", False, True),
        (1, False, True),
        (" TRUE ", False, True),
        ("false", True, False),
        (0, True, False),
        ("maybe", True, True),
        ("maybe", False, False),
    ],
)
def test_a_deployments_prompt_caching_flag_written_as_a_string_or_number_decides_cache_points_as_the_bool_it_spells(
    declared: object, catalog_caching: bool, expected: bool, local_model_cost_map: None
) -> None:
    from litellm.llms.bedrock.common_utils import bedrock_model_accepts_cache_points

    model: Final = f"qa-catalogued-model-lax-{catalog_caching}"
    litellm.register_model(
        {model: {"litellm_provider": "bedrock", "mode": "chat", "supports_prompt_caching": catalog_caching}}
    )

    assert (
        bedrock_model_accepts_cache_points(
            model, model_info={"id": "qa-deployment", "supports_prompt_caching": declared}
        )
        is expected
    )


def test_merge_bedrock_aws_request_params_strips_caller_identity_when_deployment_has_static_credentials():
    from litellm.llms.bedrock.common_utils import merge_bedrock_aws_request_params

    merged = merge_bedrock_aws_request_params(
        litellm_params={
            "aws_access_key_id": "deployment-key",
            "aws_secret_access_key": "deployment-secret",
            "aws_region_name": "us-west-2",
            "s3_bucket_name": "deployment-bucket",
        },
        optional_params={
            "aws_access_key_id": "caller-key",
            "aws_profile_name": "caller-profile",
            "aws_role_name": "arn:aws:iam::123456789012:role/caller",
            "aws_session_token": "caller-token",
            "aws_web_identity_token": "caller-web-identity",
            "aws_session_tags": [{"Key": "team", "Value": "caller-chosen"}],
            "timeout": 600,
        },
    )

    assert merged["aws_access_key_id"] == "deployment-key"
    assert merged["aws_secret_access_key"] == "deployment-secret"
    assert merged["aws_region_name"] == "us-west-2"
    assert merged["s3_bucket_name"] == "deployment-bucket"
    assert merged["timeout"] == 600
    for stripped in (
        "aws_profile_name",
        "aws_role_name",
        "aws_session_token",
        "aws_web_identity_token",
        "aws_session_tags",
    ):
        assert stripped not in merged


def test_merge_bedrock_aws_request_params_keeps_caller_credentials_without_static_deployment_credentials():
    from litellm.llms.bedrock.common_utils import merge_bedrock_aws_request_params

    merged = merge_bedrock_aws_request_params(
        litellm_params={"aws_region_name": "us-west-2"},
        optional_params={
            "aws_access_key_id": "caller-key",
            "aws_secret_access_key": "caller-secret",
            "aws_session_token": "caller-token",
        },
    )

    assert merged["aws_access_key_id"] == "caller-key"
    assert merged["aws_secret_access_key"] == "caller-secret"
    assert merged["aws_session_token"] == "caller-token"
    assert merged["aws_region_name"] == "us-west-2"


def test_strip_unsupported_output_config_keeps_format_drops_effort(local_model_cost_map):
    """On a model with neither effort flag, only the ``format`` key survives."""
    from litellm.llms.bedrock.common_utils import (
        strip_unsupported_bedrock_invoke_output_config_keys,
    )

    schema_format = {"type": "json_schema", "schema": {"type": "object"}}
    body = {"output_config": {"effort": "high", "format": schema_format}}

    strip_unsupported_bedrock_invoke_output_config_keys(
        model="anthropic.claude-3-haiku-20240307-v1:0",
        request_body=body,
    )

    assert body["output_config"] == {"format": schema_format}


def test_apply_structured_output_prefers_legacy_output_format(local_model_cost_map):
    """The legacy ``output_format`` wins over ``output_config.format`` when a
    request carries both, matching the pre-existing precedence."""
    from litellm.llms.bedrock.common_utils import (
        apply_bedrock_invoke_structured_output,
    )

    legacy = {
        "type": "json_schema",
        "schema": {"type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": False},
    }
    newer = {
        "type": "json_schema",
        "schema": {"type": "object", "properties": {"b": {"type": "string"}}, "additionalProperties": False},
    }
    body = {
        "messages": [{"role": "user", "content": "hi"}],
        "output_format": legacy,
        "output_config": {"format": newer},
    }

    apply_bedrock_invoke_structured_output(
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        request_body=body,
    )

    assert body["output_config"] == {"format": legacy}
    assert "output_format" not in body


def test_sign_aws_request_assumes_role_with_external_id(monkeypatch):
    """A trust policy requiring sts:ExternalId must be satisfied when signing batch API requests."""
    import datetime
    from unittest.mock import patch

    import boto3
    from botocore.exceptions import ClientError

    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
    from litellm.llms.bedrock.common_utils import CommonBatchFilesUtils

    monkeypatch.delenv("AWS_EXTERNAL_ID", raising=False)

    class FakeSTSClient:
        def get_caller_identity(self):
            return {"Arn": "arn:aws:iam::111111111111:user/litellm-proxy-pod"}

        def assume_role(self, **params):
            if params.get("ExternalId") != "external-id-batch-sign":
                raise ClientError(
                    {"Error": {"Code": "AccessDenied", "Message": "is not authorized to perform: sts:AssumeRole"}},
                    "AssumeRole",
                )
            return {
                "Credentials": {
                    "AccessKeyId": "ASIABATCHSIGNROLE",
                    "SecretAccessKey": "assumed-secret",
                    "SessionToken": "assumed-session-token",
                    "Expiration": datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=30),
                }
            }

    optional_params = {
        "aws_region_name": "us-east-1",
        "aws_access_key_id": "AKIABATCHSIGNCALLER",
        "aws_secret_access_key": "pod-caller-secret",
        "aws_role_name": "arn:aws:iam::999999999999:role/litellm-batch-sign-role",
        "aws_session_name": "litellm-batch-sign-session",
        "aws_external_id": "external-id-batch-sign",
    }

    with patch.object(boto3, "client", return_value=FakeSTSClient()):
        signed_headers, signed_data = CommonBatchFilesUtils(BaseAWSLLM()).sign_aws_request(
            service_name="bedrock",
            data={"jobName": "litellm-batch-job"},
            endpoint_url="https://bedrock.us-east-1.amazonaws.com/model-invocation-job",
            optional_params=optional_params,
        )

    authorization = {key.lower(): value for key, value in signed_headers.items()}["authorization"]
    assert "ASIABATCHSIGNROLE" in authorization
    assert signed_data == b'{"jobName": "litellm-batch-job"}'


def test_sign_aws_request_assumes_role_with_session_tags(monkeypatch):
    """Batch and file signing must carry the deployment's session tags into the AssumeRole call too."""
    import datetime
    from unittest.mock import patch

    import boto3
    from botocore.exceptions import ClientError

    from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
    from litellm.llms.bedrock.common_utils import CommonBatchFilesUtils

    monkeypatch.delenv("AWS_WEB_IDENTITY_TOKEN_FILE", raising=False)
    monkeypatch.delenv("AWS_ROLE_ARN", raising=False)
    tags = [{"Key": "team", "Value": "genai"}]

    class FakeSTSClient:
        def get_caller_identity(self):
            return {"Arn": "arn:aws:iam::111111111111:user/litellm-proxy-pod"}

        def assume_role(self, **params):
            if list(params.get("Tags", ())) != tags:
                raise ClientError(
                    {"Error": {"Code": "AccessDenied", "Message": "is not authorized to perform: sts:TagSession"}},
                    "AssumeRole",
                )
            return {
                "Credentials": {
                    "AccessKeyId": "ASIABATCHSIGNTAGGED",
                    "SecretAccessKey": "assumed-secret",
                    "SessionToken": "assumed-session-token",
                    "Expiration": datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=30),
                }
            }

    optional_params = {
        "aws_region_name": "us-east-1",
        "aws_access_key_id": "AKIABATCHSIGNCALLER",
        "aws_secret_access_key": "pod-caller-secret",
        "aws_role_name": "arn:aws:iam::999999999999:role/litellm-batch-sign-role",
        "aws_session_name": "litellm-batch-sign-session",
        "aws_session_tags": tags,
    }

    with patch.object(boto3, "client", return_value=FakeSTSClient()):
        signed_headers, _signed_data = CommonBatchFilesUtils(BaseAWSLLM()).sign_aws_request(
            service_name="bedrock",
            data={"jobName": "litellm-batch-job"},
            endpoint_url="https://bedrock.us-east-1.amazonaws.com/model-invocation-job",
            optional_params=optional_params,
        )

    authorization = {key.lower(): value for key, value in signed_headers.items()}["authorization"]
    assert "Credential=ASIABATCHSIGNTAGGED/" in authorization


# --------------------------------------------------------------------------- #
# Provider error headers (LIT-5428)                                            #
# --------------------------------------------------------------------------- #


def _bedrock_chat_error_configs():
    from litellm.llms.bedrock.chat.agentcore.transformation import AmazonAgentCoreConfig
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
    from litellm.llms.bedrock.chat.invoke_agent.transformation import AmazonInvokeAgentConfig
    from litellm.llms.bedrock.chat.invoke_transformations.amazon_moonshot_transformation import (
        AmazonMoonshotConfig,
    )
    from litellm.llms.bedrock.chat.invoke_transformations.amazon_openai_transformation import (
        AmazonBedrockOpenAIConfig,
    )
    from litellm.llms.bedrock.chat.invoke_transformations.base_invoke_transformation import (
        AmazonInvokeConfig,
    )

    return [
        AmazonInvokeConfig,
        AmazonConverseConfig,
        AmazonMoonshotConfig,
        AmazonBedrockOpenAIConfig,
        AmazonAgentCoreConfig,
        AmazonInvokeAgentConfig,
    ]


@pytest.mark.parametrize("config", _bedrock_chat_error_configs())
def test_bedrock_chat_get_error_class_keeps_provider_headers(config):
    """Every Bedrock chat route must carry x-amzn-RequestId out to the caller (LIT-5428).

    A config that drops the headers it is handed shadows the fix for its own models.
    """
    error = config().get_error_class(
        error_message="Amazon Bedrock is unable to process your request.",
        status_code=500,
        headers={"x-amzn-RequestId": "req-chat-500"},
    )

    assert error.response.headers["x-amzn-requestid"] == "req-chat-500"


def test_error_response_text_reads_a_read_response():
    import httpx

    from litellm.llms.bedrock.common_utils import error_response_text

    response = httpx.Response(status_code=500, text="Amazon Bedrock is unable to process your request.")

    assert error_response_text(response) == "Amazon Bedrock is unable to process your request."


def test_error_response_text_falls_back_when_a_streamed_response_was_never_read():
    """A retried streamed request raises HTTPStatusError over an unread body; reading it
    throws ResponseNotRead and would lose the status and headers this fix preserves."""
    import httpx

    from litellm.llms.bedrock.common_utils import error_response_text

    request = httpx.Request(method="POST", url="https://bedrock-runtime.amazonaws.com")
    response = httpx.Response(
        status_code=500,
        headers={"x-amzn-RequestId": "req-unread-500"},
        stream=httpx.ByteStream(b"never read"),
        request=request,
    )

    with pytest.raises(httpx.ResponseNotRead):
        _ = response.text

    assert error_response_text(response) == "Internal Server Error"


def test_bedrock_error_skips_header_values_httpx_cannot_carry():
    """The shared HTTP handler copies an arbitrary exception's header values in verbatim,
    so a non-str value must not take down the whole error (LIT-5428)."""
    import httpx

    from litellm.llms.bedrock.common_utils import BedrockError

    error = BedrockError(
        status_code=500,
        message="boom",
        headers={"x-amzn-RequestId": "req-mixed-500", "x-retry-count": 3, "x-nothing": None},
    )

    assert error.response.headers["x-amzn-requestid"] == "req-mixed-500"
    assert "x-retry-count" not in error.response.headers
    assert isinstance(error.response, httpx.Response)


def test_bedrock_error_keeps_duplicate_httpx_header_values():
    import httpx

    from litellm.llms.bedrock.common_utils import BedrockError

    error = BedrockError(
        status_code=500,
        message="boom",
        headers=httpx.Headers([("x-amzn-RequestId", "req-dup-500"), ("set-cookie", "a=1"), ("set-cookie", "b=2")]),
    )

    assert error.response.headers.get_list("set-cookie") == ["a=1", "b=2"]


_AWS_SESSION_TOKEN: Final = "".join(("Fwo", "GZXIvYXdzEXAMPLE/session+token=="))
_PAYLOAD_HASH: Final = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_CANONICAL_REQUEST: Final = (
    f"POST\n/model/m/converse\n\nhost:bedrock-runtime.us-west-2.amazonaws.com\n"
    f"x-amz-security-token:{_AWS_SESSION_TOKEN}\n\nhost;x-amz-security-token\n{_PAYLOAD_HASH}"
)
_SIGNATURE_MISMATCH: Final = json.dumps(
    {
        "message": "The request signature we calculated does not match the signature you provided.\n\n"
        f"The Canonical String for this request should have been\n'{_CANONICAL_REQUEST}'\n"
    }
)


def test_bedrock_error_keeps_the_signing_credential_out_of_its_message_and_response() -> None:
    import httpx

    from litellm.llms.bedrock.common_utils import BedrockError

    request: Final = httpx.Request("POST", "https://bedrock-runtime.us-west-2.amazonaws.com/model/m/converse")
    error: Final = BedrockError(
        status_code=403,
        message=_SIGNATURE_MISMATCH,
        response=httpx.Response(
            403,
            content=_SIGNATURE_MISMATCH.encode(),
            headers=[
                ("x-amzn-errortype", "InvalidSignatureException"),
                ("set-cookie", "a=1"),
                ("set-cookie", "b=2"),
            ],
            request=request,
        ),
    )

    for shown in (error.message, error.response.text):
        assert json.loads(shown)["message"].startswith("The request signature we calculated does not match")
        assert not [detail for detail in (_AWS_SESSION_TOKEN, "/model/m/converse\n", _PAYLOAD_HASH) if detail in shown]
    assert error.response.status_code == 403
    assert error.response.headers["x-amzn-errortype"] == "InvalidSignatureException"
    assert error.response.headers.get_list("set-cookie") == ["a=1", "b=2"]
    assert error.response.headers.get_list("content-length") == [str(len(error.response.content))]


def _bedrock_httpx_status_error_sites():
    """Every `except httpx.HTTPStatusError as err` that raises a BedrockError, across bedrock."""
    import ast
    import pathlib

    sites = []
    for path in sorted(pathlib.Path("litellm/llms/bedrock").rglob("*.py")):
        tree = ast.parse(path.read_text())
        for handler in (n for n in ast.walk(tree) if isinstance(n, ast.ExceptHandler)):
            caught = ast.unparse(handler.type) if handler.type is not None else ""
            if "HTTPStatusError" not in caught or handler.name is None:
                continue
            for call in (
                n
                for n in ast.walk(handler)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "BedrockError"
            ):
                sites.append((str(path), call.lineno, handler.name, {k.arg for k in call.keywords}))
    return sites


def test_every_bedrock_httpx_status_error_site_keeps_provider_headers():
    """A raise site holding the provider's failed response must hand its headers on (LIT-5428).

    These sites are the only place x-amzn-RequestId still exists; a site that drops it
    silently shadows the fix for that whole surface.
    """
    sites = _bedrock_httpx_status_error_sites()

    assert len(sites) >= 12
    dropped = [f"{path}:{lineno}" for path, lineno, _, kwargs in sites if "headers" not in kwargs]
    assert dropped == []


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_bedrock_embedding_call_keeps_provider_headers(is_async):
    """The embeddings surface raises from the same shape as chat and lost the same header."""
    import httpx

    from litellm.llms.bedrock.common_utils import BedrockError
    from litellm.llms.bedrock.embed.embedding import BedrockEmbedding
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler

    failure = httpx.Response(
        status_code=500,
        headers={"x-amzn-RequestId": "req-embed-500"},
        text='{"message":"Amazon Bedrock is unable to process your request."}',
        request=httpx.Request("POST", "https://bedrock-runtime.us-east-1.amazonaws.com/"),
    )

    class _SyncUpstream(HTTPHandler):
        def post(self, *args, **kwargs):
            return failure

    class _AsyncUpstream(AsyncHTTPHandler):
        async def post(self, *args, **kwargs):
            return failure

    async def _drive():
        embedding = BedrockEmbedding()
        kwargs = dict(
            timeout=None,
            api_base="https://bedrock-runtime.us-east-1.amazonaws.com/",
            headers={},
            data={},
        )
        if is_async:
            return await embedding._make_async_call(client=_AsyncUpstream(), **kwargs)
        return embedding._make_sync_call(client=_SyncUpstream(), **kwargs)

    with pytest.raises(BedrockError) as exc_info:
        await _drive()

    assert exc_info.value.response.headers["x-amzn-requestid"] == "req-embed-500"


def _bedrock_mantle_error_configs():
    from litellm.llms.bedrock_mantle.chat.transformation import BedrockMantleChatConfig
    from litellm.llms.bedrock_mantle.responses.transformation import BedrockMantleResponsesAPIConfig

    return [BedrockMantleChatConfig, BedrockMantleResponsesAPIConfig]


@pytest.mark.parametrize("config", _bedrock_mantle_error_configs())
def test_bedrock_mantle_get_error_class_keeps_provider_headers(config):
    """bedrock_mantle rides the OpenAI-compatible surfaces, whose errors drop the headers.

    A chat request for a responses-API model is bridged onto the responses config, so
    fixing only the chat one leaves the model the customer actually calls uncovered.
    """
    error = config().get_error_class(
        error_message="prompt tokens exceed model maximum",
        status_code=400,
        headers={"x-amzn-RequestId": "req-mantle-400"},
    )

    assert error.response.headers["x-amzn-requestid"] == "req-mantle-400"


def _bedrock_configs_with_get_error_class():
    import importlib
    import inspect
    import pathlib

    import litellm

    llms_root = pathlib.Path(inspect.getfile(litellm)).parent / "llms"
    configs = []
    for package in ("bedrock", "bedrock_mantle"):
        for path in sorted((llms_root / package).rglob("*.py")):
            module_name = "litellm.llms." + ".".join(path.relative_to(llms_root).with_suffix("").parts)
            module = importlib.import_module(module_name)
            for name, obj in vars(module).items():
                if not inspect.isclass(obj) or obj.__module__ != module_name:
                    continue
                if getattr(obj, "get_error_class", None) is None:
                    continue
                configs.append(pytest.param(obj, id=f"{module_name}.{name}"))
    return configs


@pytest.mark.parametrize("config", _bedrock_configs_with_get_error_class())
def test_every_bedrock_config_get_error_class_keeps_provider_headers(config):
    """Every bedrock surface must classify errors through BedrockError, not a header-dropping base.

    A config that inherits get_error_class from a provider-agnostic base builds a blank
    response, so the request id is gone before the proxy ever reads it.
    """
    try:
        instance = config()
    except Exception:
        instance = config.__new__(config)

    try:
        error = instance.get_error_class(
            error_message="boom",
            status_code=500,
            headers={"x-amzn-RequestId": "req-audit-500"},
        )
    except Exception as raised:  # some bases raise the exception instead of returning it
        error = raised

    assert error.response.headers["x-amzn-requestid"] == "req-audit-500"


def test_bedrock_get_error_class_audit_covers_every_surface():
    assert len(_bedrock_configs_with_get_error_class()) >= 30


def test_s3_static_key_pair_returns_the_pair_when_both_keys_are_set():
    from litellm.llms.bedrock.common_utils import s3_static_key_pair

    assert s3_static_key_pair(
        {
            "aws_access_key_id": "bedrock-key",
            "aws_secret_access_key": "bedrock-secret",
            "s3_access_key_id": "s3-key",
            "s3_secret_access_key": "s3-secret",
        }
    ) == ("s3-key", "s3-secret")


@pytest.mark.parametrize(
    "partial_s3_pair",
    [
        {},
        {"s3_access_key_id": "s3-key"},
        {"s3_secret_access_key": "s3-secret"},
        {"s3_access_key_id": "", "s3_secret_access_key": ""},
    ],
)
def test_s3_static_key_pair_is_none_without_a_full_pair(partial_s3_pair):
    from litellm.llms.bedrock.common_utils import s3_static_key_pair

    assert s3_static_key_pair({"aws_access_key_id": "bedrock-key", **partial_s3_pair}) is None


def test_unmapped_openai_family_model_routes_to_converse():
    """A Bedrock-native OpenAI model that is not in the cost map yet must not fall to the invoke route.

    The invoke ``openai`` provider is the imported-model path and sends ``max_tokens``, which Bedrock
    rejects for these models; Converse maps it to ``inferenceConfig.maxTokens``.
    """
    from typing import Final

    import litellm

    unmapped: Final = "bedrock/global.openai.gpt-99-unmapped"
    assert unmapped.removeprefix("bedrock/") not in litellm.bedrock_converse_models
    assert BedrockModelInfo.get_bedrock_route(unmapped) == "converse"
    imported: Final = "bedrock/openai/arn:aws:bedrock:us-east-1:123456789012:imported-model/abc123"
    assert BedrockModelInfo.get_bedrock_route(imported) == "openai"


@pytest.mark.parametrize(
    "unmapped",
    [
        "bedrock/minimax.minimax-m99-unmapped",
        "bedrock/us.nvidia.nemotron-99b-unmapped",
        "bedrock/writer.palmyra-x99-unmapped",
        "bedrock/zai.glm-99-unmapped",
        "bedrock/google.gemma-99-unmapped",
        "bedrock/global.xai.grok-99-unmapped",
    ],
)
def test_unmapped_converse_only_family_model_routes_to_converse(unmapped: str):
    import litellm

    assert BedrockModelInfo.get_base_model(unmapped) not in litellm.bedrock_converse_models
    assert BedrockModelInfo.get_bedrock_route(unmapped) == "converse"


def test_unmapped_model_of_family_with_invoke_handler_still_routes_to_invoke():
    from typing import Final

    import litellm

    unmapped: Final = "bedrock/meta.llama99-unmapped-v1:0"
    assert BedrockModelInfo.get_base_model(unmapped) not in litellm.bedrock_converse_models
    assert BedrockModelInfo.get_bedrock_route(unmapped) == "invoke"


@pytest.mark.parametrize(
    ("model", "model_path", "response_json"),
    [
        (
            "bedrock/us.newvendor.model-1",
            b"/model/us.newvendor.model-1/converse",
            {
                "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            },
        ),
        (
            "bedrock/mistral.mistral-99-unmapped-v1:0",
            b"/model/mistral.mistral-99-unmapped-v1:0/invoke",
            {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "mistral.mistral-99-unmapped-v1:0",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        ),
    ],
)
def test_completion_on_unmapped_model_posts_converse_unless_its_id_names_an_invoke_provider(
    model: str, model_path: bytes, response_json: dict[str, object]
):
    import httpx

    from litellm.llms.custom_httpx.http_handler import HTTPHandler

    assert BedrockModelInfo.get_base_model(model) not in litellm.bedrock_converse_models
    sent: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(
            200,
            json=response_json,
            headers={"x-amzn-bedrock-input-token-count": "1", "x-amzn-bedrock-output-token-count": "1"},
        )

    response: Final = litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hello"}],
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond))),
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
        aws_region_name="us-west-2",
    )

    assert response.choices[0].message.content == "ok"
    assert [request.url.raw_path for request in sent] == [model_path]


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("converse/us.anthropic.claude-haiku-4-5-20251001-v1:0", "us.anthropic.claude-haiku-4-5-20251001-v1:0"),
        ("chat_completions/us.xai.grok-4.6", "us.xai.grok-4.6"),
        ("global.openai.gpt-5.6-sol", "global.openai.gpt-5.6-sol"),
    ],
)
def test_without_bedrock_route_prefix_hands_converse_the_bare_model_id(model, expected):
    from litellm.llms.bedrock.common_utils import without_bedrock_route_prefix

    assert without_bedrock_route_prefix(model) == expected


def test_bedrock_stream_event_statuses_cover_every_modeled_member_of_both_stream_shapes():
    pytest.importorskip("botocore")
    from botocore.loaders import Loader
    from botocore.model import ServiceModel

    import litellm.llms.bedrock.common_utils as mod

    mod.get_bedrock_stream_event_statuses.cache_clear()
    statuses = mod.get_bedrock_stream_event_statuses()
    assert statuses is not None

    service_model = ServiceModel(Loader().load_service_model("bedrock-runtime", "service-2"))
    for shape_name in ("ConverseStreamOutput", "ResponseStream"):
        for name, member in service_model.shape_for(shape_name).members.items():
            modeled = (member.metadata or {}).get("error", {}).get("httpStatusCode")
            assert statuses[name] == (None if modeled is None else int(modeled))
            assert mod.bedrock_stream_event_error_status(name) == statuses[name]

    assert any(status is not None for status in statuses.values())
    assert any(status is None for status in statuses.values())
    assert mod.bedrock_stream_event_error_status("notAModeledEvent") is None
    assert mod.bedrock_stream_event_error_status(None) is None


def test_bedrock_stream_event_statuses_load_failure_returns_none():
    from unittest.mock import patch

    import litellm.llms.bedrock.common_utils as mod

    pytest.importorskip("botocore")
    mod.get_bedrock_stream_event_statuses.cache_clear()
    with patch("botocore.loaders.Loader.load_service_model", side_effect=Exception("no data")):
        assert mod._load_bedrock_stream_event_statuses() is None
        assert mod.get_bedrock_stream_event_statuses() is None
        assert mod.bedrock_stream_event_error_status("validationException") is None
    mod.get_bedrock_stream_event_statuses.cache_clear()


@pytest.mark.parametrize(
    ("headers", "expected_status", "expected_message"),
    [
        ({":message-type": "error"}, 400, '{"message":"upstream failed"}'),
        (
            {":message-type": "exception", ":exception-type": "somethingNotModeled"},
            400,
            'somethingNotModeled {"message":"upstream failed"}',
        ),
        (
            {":message-type": "exception", ":exception-type": "throttlingException"},
            429,
            'throttlingException {"message":"upstream failed"}',
        ),
    ],
)
def test_build_bedrock_stream_error_resolves_status_from_the_exception_type(
    headers: dict[str, str], expected_status: int, expected_message: str
):
    pytest.importorskip("botocore")
    from litellm.llms.bedrock.common_utils import build_bedrock_stream_error, get_bedrock_response_stream_shape

    error = build_bedrock_stream_error(
        {"status_code": 400, "headers": headers, "body": b'{"message":"upstream failed"}'},
        get_bedrock_response_stream_shape(),
    )

    assert error.status_code == expected_status
    assert error.message == expected_message


@pytest.mark.parametrize(
    ("header_value", "expected"),
    [
        (
            '["interleaved-thinking-2025-05-14", "claude-code-20250219"]',
            ["interleaved-thinking-2025-05-14", "claude-code-20250219"],
        ),
        (' [" context-1m-2025-08-07 "] ', ["context-1m-2025-08-07"]),
        ("[]", []),
        ("[not-json]", ["[not-json]"]),
    ],
)
def test_get_anthropic_beta_from_headers_reads_a_json_array_header(header_value: str, expected: list[str]):
    from litellm.llms.bedrock.common_utils import get_anthropic_beta_from_headers

    assert get_anthropic_beta_from_headers({"anthropic-beta": header_value}) == expected


def test_get_anthropic_beta_from_headers_never_splits_a_json_array_of_numbers_as_text():
    from litellm.llms.bedrock.common_utils import get_anthropic_beta_from_headers

    betas: Final = get_anthropic_beta_from_headers({"anthropic-beta": "[1, 2]"})

    assert all(isinstance(beta, str) for beta in betas)
    assert not any("[" in beta or "]" in beta for beta in betas)


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="session")
def event_loop():
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="function")
def setup_and_teardown(event_loop):
    import litellm

    original_state = {}
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in _SCALAR_DEFAULTS:
        if hasattr(litellm, attr):
            original_state[attr] = getattr(litellm, attr)
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    importlib.reload(litellm)
    asyncio.set_event_loop(event_loop)
    yield
    for attr, original_value in original_state.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, original_value)
    pending = asyncio.all_tasks(event_loop)
    for task in pending:
        task.cancel()
    if pending:
        event_loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))


_SCALAR_DEFAULTS = {
    "num_retries": getattr(litellm, "num_retries", None),
    "set_verbose": getattr(litellm, "set_verbose", False),
    "cache": getattr(litellm, "cache", None),
    "allowed_fails": getattr(litellm, "allowed_fails", 3),
    "disable_aiohttp_transport": getattr(litellm, "disable_aiohttp_transport", False),
    "force_ipv4": getattr(litellm, "force_ipv4", False),
    "drop_params": getattr(litellm, "drop_params", None),
    "modify_params": getattr(litellm, "modify_params", False),
    "api_base": getattr(litellm, "api_base", None),
    "api_key": getattr(litellm, "api_key", None),
    "cohere_key": getattr(litellm, "cohere_key", None),
}


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestStripBedrockRoutingPrefix:
    """Tests for strip_bedrock_routing_prefix function."""

    def test_strips_bedrock_prefix(self):
        assert strip_bedrock_routing_prefix("bedrock/claude-3-sonnet") == "claude-3-sonnet"

    def test_strips_converse_prefix(self):
        assert strip_bedrock_routing_prefix("converse/claude-3-sonnet") == "claude-3-sonnet"

    def test_strips_invoke_prefix(self):
        assert strip_bedrock_routing_prefix("invoke/claude-3-sonnet") == "claude-3-sonnet"

    def test_strips_openai_prefix(self):
        assert strip_bedrock_routing_prefix("openai/gpt-4") == "gpt-4"

    def test_strips_all_known_prefixes(self):
        # Function strips all known prefixes iteratively
        # bedrock/converse/model -> converse/model -> model
        assert strip_bedrock_routing_prefix("bedrock/converse/claude-3") == "claude-3"

    def test_no_prefix_unchanged(self):
        assert strip_bedrock_routing_prefix("claude-3-sonnet") == "claude-3-sonnet"

    def test_model_with_dots_unchanged(self):
        assert (
            strip_bedrock_routing_prefix("anthropic.claude-3-sonnet-20240229-v1:0")
            == "anthropic.claude-3-sonnet-20240229-v1:0"
        )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestStripBedrockThroughputSuffix:
    """Tests for strip_bedrock_throughput_suffix function."""

    @pytest.mark.parametrize(
        "input_model,expected",
        [
            (
                "anthropic.claude-haiku-4-5-20251001-v1:0:51k",
                "anthropic.claude-haiku-4-5-20251001-v1:0",
            ),
            (
                "anthropic.claude-haiku-4-5-20251001-v1:0:18k",
                "anthropic.claude-haiku-4-5-20251001-v1:0",
            ),
            ("model:1:51k", "model:1"),
            ("model:123:18k", "model:123"),
            (
                "anthropic.claude-haiku-4-5-20251001-v1:0",
                "anthropic.claude-haiku-4-5-20251001-v1:0",
            ),
            ("anthropic.claude-3-sonnet", "anthropic.claude-3-sonnet"),
        ],
    )
    def test_strip_throughput_suffix(self, input_model, expected):
        assert strip_bedrock_throughput_suffix(input_model) == expected


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestExtractModelNameFromBedrockArn:
    """Tests for extract_model_name_from_bedrock_arn function."""

    def test_extracts_from_provisioned_model_arn(self):
        arn = "arn:aws:bedrock:us-east-1:123456789012:provisioned-model/my-model-id"
        assert extract_model_name_from_bedrock_arn(arn) == "my-model-id"

    def test_extracts_from_foundation_model_arn(self):
        arn = "arn:aws:bedrock:us-west-2:123456789012:foundation-model/anthropic.claude-v2"
        assert extract_model_name_from_bedrock_arn(arn) == "anthropic.claude-v2"

    def test_non_arn_unchanged(self):
        model = "anthropic.claude-3-sonnet-20240229-v1:0"
        assert extract_model_name_from_bedrock_arn(model) == model

    def test_case_insensitive_arn_detection(self):
        arn = "ARN:aws:bedrock:us-east-1:123456789012:model/my-model"
        assert extract_model_name_from_bedrock_arn(arn) == "my-model"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestGetBedrockCrossRegionInferenceRegions:
    """Tests for get_bedrock_cross_region_inference_regions function."""

    def test_returns_expected_regions(self):
        regions = get_bedrock_cross_region_inference_regions()
        assert "us" in regions
        assert "eu" in regions
        assert "global" in regions
        assert "apac" in regions

    def test_returns_list(self):
        regions = get_bedrock_cross_region_inference_regions()
        assert isinstance(regions, list)


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestGetBedrockBaseModel:
    """Tests for get_bedrock_base_model function."""

    def test_strips_bedrock_prefix(self):
        assert get_bedrock_base_model("bedrock/claude-3-sonnet") == "claude-3-sonnet"

    def test_strips_converse_prefix(self):
        assert get_bedrock_base_model("bedrock/converse/claude-3-sonnet") == "claude-3-sonnet"

    def test_strips_us_region_prefix(self):
        # us.anthropic.model -> anthropic.model
        assert (
            get_bedrock_base_model("us.anthropic.claude-3-sonnet-20240229-v1:0")
            == "anthropic.claude-3-sonnet-20240229-v1:0"
        )

    def test_strips_eu_region_prefix(self):
        assert (
            get_bedrock_base_model("eu.anthropic.claude-3-sonnet-20240229-v1:0")
            == "anthropic.claude-3-sonnet-20240229-v1:0"
        )

    def test_extracts_from_arn(self):
        arn = "arn:aws:bedrock:us-east-1:123456789012:provisioned-model/my-model"
        assert get_bedrock_base_model(arn) == "my-model"

    def test_model_without_prefix_unchanged(self):
        model = "anthropic.claude-3-sonnet-20240229-v1:0"
        assert get_bedrock_base_model(model) == model

    def test_combined_bedrock_and_region_prefix(self):
        # bedrock/us.anthropic.model -> anthropic.model
        assert (
            get_bedrock_base_model("bedrock/us.anthropic.claude-3-sonnet-20240229-v1:0")
            == "anthropic.claude-3-sonnet-20240229-v1:0"
        )

    @pytest.mark.parametrize(
        "input_model,expected",
        [
            (
                "anthropic.claude-haiku-4-5-20251001-v1:0:51k",
                "anthropic.claude-haiku-4-5-20251001-v1:0",
            ),
            (
                "anthropic.claude-haiku-4-5-20251001-v1:0:18k",
                "anthropic.claude-haiku-4-5-20251001-v1:0",
            ),
            (
                "bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0:51k",
                "anthropic.claude-haiku-4-5-20251001-v1:0",
            ),
            (
                "us.anthropic.claude-haiku-4-5-20251001-v1:0:51k",
                "anthropic.claude-haiku-4-5-20251001-v1:0",
            ),
        ],
    )
    def test_strips_throughput_suffix(self, input_model, expected):
        """Test that throughput tier suffixes like :51k are stripped. Issue #19113."""
        assert get_bedrock_base_model(input_model) == expected


def test_region_only_deployment_takes_no_traffic_from_a_valid_model_group() -> None:
    valid_model: Final = "bedrock/us.anthropic.claude-opus-4-6-v1"
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "group", "litellm_params": {"model": "bedrock/us", "aws_region_name": "us-east-1"}},
            {"model_name": "group", "litellm_params": {"model": valid_model, "aws_region_name": "us-east-1"}},
        ],
        ignore_invalid_deployments=True,
    )

    assert [deployment["litellm_params"]["model"] for deployment in router.get_model_list(model_name="group")] == [
        valid_model
    ]


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestBedrockModelInfoWrappers:
    """Tests that BedrockModelInfo methods correctly wrap standalone functions."""

    def test_get_base_model_matches_standalone(self):
        test_cases = [
            "bedrock/claude-3-sonnet",
            "us.anthropic.claude-3-sonnet-20240229-v1:0",
            "arn:aws:bedrock:us-east-1:123:model/my-model",
        ]
        for model in test_cases:
            assert BedrockModelInfo.get_base_model(model) == get_bedrock_base_model(model)


    def test_get_non_litellm_routing_model_name_matches_standalone(self):
        model = "bedrock/converse/claude-3"
        assert BedrockModelInfo.get_non_litellm_routing_model_name(model) == strip_bedrock_routing_prefix(model)


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestBedrockTokenCounter:
    """Tests for BedrockTokenCounter class."""

    def test_should_use_token_counting_api_for_bedrock(self):
        counter = BedrockTokenCounter()
        assert counter.should_use_token_counting_api("bedrock") is True

    def test_should_not_use_token_counting_api_for_other_providers(self):
        counter = BedrockTokenCounter()
        assert counter.should_use_token_counting_api("openai") is False
        assert counter.should_use_token_counting_api("anthropic") is False
        assert counter.should_use_token_counting_api(None) is False

    def test_get_token_counter_returns_bedrock_token_counter(self):
        model_info = BedrockModelInfo()
        token_counter = model_info.get_token_counter()
        assert isinstance(token_counter, BedrockTokenCounter)

    @pytest.mark.asyncio
    async def test_count_tokens_returns_none_for_empty_messages(self):
        counter = BedrockTokenCounter()
        result = await counter.count_tokens(
            model_to_use="anthropic.claude-3-sonnet",
            messages=None,
            contents=None,
        )
        assert result is None

        result = await counter.count_tokens(
            model_to_use="anthropic.claude-3-sonnet",
            messages=[],
            contents=None,
        )
        assert result is None


@pytest.fixture
def _pr4_bedrock_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "pr4-test-aws-access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "pr4-test-aws-secret-key")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")


@pytest.fixture(scope="module")
def _use_local_model_cost_map() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        importlib.reload(litellm)
        yield


@pytest.mark.usefixtures(
    "_pr4_bedrock_env",
    "_use_local_model_cost_map",
    "_vcr_outcome_gate",
    "setup_and_teardown",
)
class TestBedrockGovCloudSupport:
    """Test suite for GovCloud model support in Bedrock"""

    def test_govcloud_regions_in_config(self):
        """Test that GovCloud regions are included in the configuration"""
        config = AmazonBedrockGlobalConfig()
        us_regions = config.get_us_regions()

        assert "us-gov-east-1" in us_regions
        assert "us-gov-west-1" in us_regions

        all_regions = config.get_all_regions()
        assert "us-gov-east-1" in all_regions
        assert "us-gov-west-1" in all_regions

    def test_govcloud_model_routing(self):
        """Test that GovCloud models are routed correctly"""
        # Test Claude model routing
        route = BedrockModelInfo.get_bedrock_route("bedrock/us-gov-east-1/anthropic.claude-haiku-4-5-20251001-v1:0")
        assert route == "converse"

        route = BedrockModelInfo.get_bedrock_route("bedrock/us-gov-west-1/anthropic.claude-3-haiku-20240307-v1:0")
        assert route == "converse"

        # Test Llama model routing
        route = BedrockModelInfo.get_bedrock_route("bedrock/us-gov-east-1/meta.llama3-8b-instruct-v1:0")
        assert route == "converse"

        route = BedrockModelInfo.get_bedrock_route("bedrock/us-gov-west-1/meta.llama3-70b-instruct-v1:0")
        assert route == "converse"

        # Test Titan model routing (should use invoke)
        route = BedrockModelInfo.get_bedrock_route("bedrock/us-gov-east-1/amazon.titan-text-lite-v1")
        assert route == "invoke"

    def test_base_model_extraction(self):
        """Test that base model names are correctly extracted from GovCloud models"""
        # Test GovCloud model extraction
        base_model = BedrockModelInfo.get_base_model("bedrock/us-gov-east-1/anthropic.claude-haiku-4-5-20251001-v1:0")
        assert base_model == "anthropic.claude-haiku-4-5-20251001-v1:0"

        base_model = BedrockModelInfo.get_base_model("bedrock/us-gov-west-1/meta.llama3-8b-instruct-v1:0")
        assert base_model == "meta.llama3-8b-instruct-v1:0"

    def test_govcloud_model_in_bedrock_models_list(self):
        """Test that GovCloud models are NOT included in bedrock_models list (they are pricing-only)"""
        # Regional models including GovCloud should be excluded from bedrock_models list
        # They are only in model_cost for pricing purposes
        assert not any("us-gov-east-1" in model for model in litellm.bedrock_models)
        assert not any("us-gov-west-1" in model for model in litellm.bedrock_models)

    @patch("litellm.completion")
    def test_govcloud_completion_cost_calculation(self, mock_completion):
        """Test that completion requests use correct pricing for GovCloud models"""
        from litellm import Choices, Message, ModelResponse, completion_cost
        from litellm.utils import Usage

        # Mock completion response for base model
        # Use us.* inference profile ID to match us.* pricing ($1.10/$5.50 per MTok)
        base_model_response = ModelResponse(
            id="test-base",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="Hello", role="assistant"),
                )
            ],
            created=1234567890,
            model="us.anthropic.claude-haiku-4-5-20251001-v1:0",
            object="chat.completion",
            system_fingerprint=None,
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        base_model_response._hidden_params = {
            "custom_llm_provider": "bedrock",
            "region_name": "us-east-1",
        }

        # Mock completion response for gov model
        # GovCloud responses use base anthropic.* model ID; pricing is looked up
        # via bedrock/us-gov-east-1/anthropic.* entries in model_cost
        gov_model_response = ModelResponse(
            id="test-gov",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="Hello", role="assistant"),
                )
            ],
            created=1234567890,
            model="anthropic.claude-haiku-4-5-20251001-v1:0",
            object="chat.completion",
            system_fingerprint=None,
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        gov_model_response._hidden_params = {
            "custom_llm_provider": "bedrock",
            "region_name": "us-gov-east-1",
        }

        # Mock completion response for gov-west model
        gov_west_model_response = ModelResponse(
            id="test-gov-west",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="Hello", role="assistant"),
                )
            ],
            created=1234567890,
            model="anthropic.claude-haiku-4-5-20251001-v1:0",
            object="chat.completion",
            system_fingerprint=None,
            usage=Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        gov_west_model_response._hidden_params = {
            "custom_llm_provider": "bedrock",
            "region_name": "us-gov-west-1",
        }

        # Test messages
        messages = [{"role": "user", "content": "Hello, how are you?"}]

        # Calculate costs using the standard Bedrock format with region parameter
        # Base model uses us.* inference profile — no region_name needed since
        # the response model already contains the us.* prefix for pricing lookup.
        base_cost = completion_cost(
            model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
            completion_response=base_model_response,
            messages=messages,
        )

        # GovCloud models use region_name to look up bedrock/us-gov-*/anthropic.* pricing
        gov_east_cost = completion_cost(
            model="bedrock/anthropic.claude-haiku-4-5-20251001-v1:0",
            completion_response=gov_model_response,
            messages=messages,
            region_name="us-gov-east-1",
        )

        gov_west_cost = completion_cost(
            model="bedrock/anthropic.claude-haiku-4-5-20251001-v1:0",
            completion_response=gov_west_model_response,
            messages=messages,
            region_name="us-gov-west-1",
        )

        # Expected costs based on pricing:
        # Base model (us.*): 10 * 1.1e-06 + 5 * 5.5e-06 = 1.1e-05 + 2.75e-05 = 3.85e-05
        # Gov models: 10 * 1.2e-06 + 5 * 6e-06 = 1.2e-05 + 3e-05 = 4.2e-05
        expected_base_cost = 10 * 1.1e-06 + 5 * 5.5e-06
        expected_gov_cost = 10 * 1.2e-06 + 5 * 6e-06

        # Verify costs are calculated correctly
        assert abs(base_cost - expected_base_cost) < 1e-10, (
            f"Base cost mismatch: got {base_cost}, expected {expected_base_cost}"
        )
        assert abs(gov_east_cost - expected_gov_cost) < 1e-10, (
            f"Gov East cost mismatch: got {gov_east_cost}, expected {expected_gov_cost}"
        )
        assert abs(gov_west_cost - expected_gov_cost) < 1e-10, (
            f"Gov West cost mismatch: got {gov_west_cost}, expected {expected_gov_cost}"
        )

        # Verify GovCloud costs are approximately 20% higher than base cost
        assert abs(gov_east_cost / base_cost - 1.2) < 0.15, (
            f"Gov East cost should be ~20% higher than base: got {gov_east_cost}, base {base_cost}"
        )
        assert abs(gov_west_cost / base_cost - 1.2) < 0.15, (
            f"Gov West cost should be ~20% higher than base: got {gov_west_cost}, base {base_cost}"
        )

        # Test with different token counts
        large_response = ModelResponse(
            id="test-large",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="A longer response", role="assistant"),
                )
            ],
            created=1234567890,
            model="us.anthropic.claude-haiku-4-5-20251001-v1:0",
            object="chat.completion",
            system_fingerprint=None,
            usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )
        large_response._hidden_params = {
            "custom_llm_provider": "bedrock",
            "region_name": "us-east-1",
        }

        large_base_cost = completion_cost(
            model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
            completion_response=large_response,
            messages=messages,
        )

        # Create large response for gov model
        large_gov_response = ModelResponse(
            id="test-large-gov",
            choices=[
                Choices(
                    finish_reason="stop",
                    index=0,
                    message=Message(content="A longer response", role="assistant"),
                )
            ],
            created=1234567890,
            model="anthropic.claude-haiku-4-5-20251001-v1:0",
            object="chat.completion",
            system_fingerprint=None,
            usage=Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )
        large_gov_response._hidden_params = {
            "custom_llm_provider": "bedrock",
            "region_name": "us-gov-east-1",
        }

        large_gov_cost = completion_cost(
            model="bedrock/anthropic.claude-haiku-4-5-20251001-v1:0",
            completion_response=large_gov_response,
            messages=messages,
            region_name="us-gov-east-1",
        )

        # Expected costs for larger response:
        # Base model (us.*): 100 * 1.1e-06 + 50 * 5.5e-06 = 1.1e-04 + 2.75e-04 = 3.85e-04
        # Gov model: 100 * 1.2e-06 + 50 * 6e-06 = 1.2e-04 + 3e-04 = 4.2e-04
        expected_large_base_cost = 100 * 1.1e-06 + 50 * 5.5e-06
        expected_large_gov_cost = 100 * 1.2e-06 + 50 * 6e-06

        assert abs(large_base_cost - expected_large_base_cost) < 1e-10, (
            f"Large base cost mismatch: got {large_base_cost}, expected {expected_large_base_cost}"
        )
        assert abs(large_gov_cost - expected_large_gov_cost) < 1e-10, (
            f"Large gov cost mismatch: got {large_gov_cost}, expected {expected_large_gov_cost}"
        )
        assert abs(large_gov_cost / large_base_cost - 1.2) < 0.15, (
            f"Large gov cost should be ~20% higher than base: got {large_gov_cost}, base {large_base_cost}"
        )

    @patch("litellm.llms.custom_httpx.http_handler.HTTPHandler.post")
    def test_govcloud_completion_with_cost_tracking(self, mock_post):
        """Test that completion requests with cost tracking use correct pricing for GovCloud models"""
        import json
        from unittest.mock import Mock

        # Mock the HTTP client's post method to return responses
        def mock_post_side_effect(url, headers=None, data=None, **kwargs):
            # Extract region from the URL to determine which response to return
            region = "us-east-1"  # default
            if "us-gov-east-1" in url:
                region = "us-gov-east-1"
            elif "us-gov-west-1" in url:
                region = "us-gov-west-1"

            # Create mock response based on region
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.headers = {}

            # Create a realistic Bedrock converse response structure
            bedrock_response = {
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": f"Hello from {region}"}],
                    }
                },
                "usage": {"inputTokens": 15, "outputTokens": 8, "totalTokens": 23},
                "stopReason": "end_turn",
            }

            mock_response.json.return_value = bedrock_response
            mock_response.text = json.dumps(bedrock_response)
            mock_response.raise_for_status = Mock()  # Don't raise exceptions

            return mock_response

        mock_post.side_effect = mock_post_side_effect

        # Test base model completion
        base_result = completion(
            model="bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": "Hello"}],
            aws_region_name="us-east-1",
        )

        # Test gov-east model completion
        # GovCloud users specify the base anthropic.* model ID with the gov region
        gov_east_result = completion(
            model="bedrock/anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": "Hello"}],
            aws_region_name="us-gov-east-1",
        )

        # Test gov-west model completion
        gov_west_result = completion(
            model="bedrock/anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": "Hello"}],
            aws_region_name="us-gov-west-1",
        )

        # Verify the mock was called correctly
        assert mock_post.call_count == 3

        # Verify usage information is present
        from litellm.types.utils import ModelResponse

        assert isinstance(base_result, ModelResponse)
        assert isinstance(gov_east_result, ModelResponse)
        assert isinstance(gov_west_result, ModelResponse)

        base_result_typed: ModelResponse = base_result
        gov_east_result_typed: ModelResponse = gov_east_result
        gov_west_result_typed: ModelResponse = gov_west_result

        # Verify usage information is present
        assert hasattr(base_result_typed, "usage") and base_result_typed.usage.prompt_tokens == 15
        assert hasattr(base_result_typed, "usage") and base_result_typed.usage.completion_tokens == 8
        assert hasattr(gov_east_result_typed, "usage") and gov_east_result_typed.usage.prompt_tokens == 15
        assert hasattr(gov_east_result_typed, "usage") and gov_east_result_typed.usage.completion_tokens == 8
        assert hasattr(gov_west_result_typed, "usage") and gov_west_result_typed.usage.prompt_tokens == 15
        assert hasattr(gov_west_result_typed, "usage") and gov_west_result_typed.usage.completion_tokens == 8

        # Verify cost calculation uses correct pricing for each region
        # Get costs directly from the completion response _hidden_params
        base_cost = base_result_typed._hidden_params.get("response_cost", 0.0)
        gov_east_cost = gov_east_result_typed._hidden_params.get("response_cost", 0.0)
        gov_west_cost = gov_west_result_typed._hidden_params.get("response_cost", 0.0)

        print(f"Base cost: {base_cost}")
        print(f"Gov East cost: {gov_east_cost}")
        print(f"Gov West cost: {gov_west_cost}")

        # Expected costs based on pricing:
        # Base model (us.*): 15 * 1.1e-06 + 8 * 5.5e-06 = 1.65e-05 + 4.4e-05 = 6.05e-05
        # Gov models: 15 * 1.2e-06 + 8 * 6e-06 = 1.8e-05 + 4.8e-05 = 6.6e-05
        expected_base_cost = 15 * 1.1e-06 + 8 * 5.5e-06
        expected_gov_cost = 15 * 1.2e-06 + 8 * 6e-06

        # Verify costs are calculated correctly
        assert abs(base_cost - expected_base_cost) < 1e-10, (
            f"Base cost mismatch: got {base_cost}, expected {expected_base_cost}"
        )
        assert abs(gov_east_cost - expected_gov_cost) < 1e-10, (
            f"Gov East cost mismatch: got {gov_east_cost}, expected {expected_gov_cost}"
        )
        assert abs(gov_west_cost - expected_gov_cost) < 1e-10, (
            f"Gov West cost mismatch: got {gov_west_cost}, expected {expected_gov_cost}"
        )

        # Verify GovCloud costs are approximately 20% higher than base cost
        assert abs(gov_east_cost / base_cost - 1.2) < 0.15, (
            f"Gov East cost should be ~20% higher than base: got {gov_east_cost}, base {base_cost}"
        )
        assert abs(gov_west_cost / base_cost - 1.2) < 0.15, (
            f"Gov West cost should be ~20% higher than base: got {gov_west_cost}, base {base_cost}"
        )

        # Print cost information for verification
        print(f"Base model cost: ${base_cost:.6f}")
        print(f"GovCloud East cost: ${gov_east_cost:.6f}")
        print(f"GovCloud West cost: ${gov_west_cost:.6f}")
        print(f"GovCloud cost increase: {((gov_east_cost / base_cost) - 1) * 100:.1f}%")

    def test_govcloud_cost_per_token_with_region(self):
        """Test that cost_per_token function correctly uses region-based pricing for GovCloud models"""
        from litellm import cost_per_token
        from litellm.utils import Usage

        # Test usage object
        usage = Usage(prompt_tokens=20, completion_tokens=10, total_tokens=30)

        # Commercial list pricing uses the us.* inference profile id; GovCloud keys use anthropic.* + region
        haiku_us_id = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
        haiku_anthropic_id = "anthropic.claude-haiku-4-5-20251001-v1:0"
        # Test base model with standard region
        base_prompt_cost, base_completion_cost = cost_per_token(
            model=haiku_us_id,
            prompt_tokens=20,
            completion_tokens=10,
            custom_llm_provider="bedrock",
            region_name="us-east-1",
        )

        # Test gov models with gov regions
        gov_east_prompt_cost, gov_east_completion_cost = cost_per_token(
            model=haiku_anthropic_id,
            prompt_tokens=20,
            completion_tokens=10,
            custom_llm_provider="bedrock",
            region_name="us-gov-east-1",
        )

        gov_west_prompt_cost, gov_west_completion_cost = cost_per_token(
            model=haiku_anthropic_id,
            prompt_tokens=20,
            completion_tokens=10,
            custom_llm_provider="bedrock",
            region_name="us-gov-west-1",
        )

        # Expected costs:
        # Base model (us.*): 20 * 1.1e-06 + 10 * 5.5e-06 = 2.2e-05 + 5.5e-05 = 7.7e-05
        # Gov models: 20 * 1.2e-06 + 10 * 6e-06 = 2.4e-05 + 6e-05 = 8.4e-05
        expected_base_prompt_cost = 20 * 1.1e-06
        expected_base_completion_cost = 10 * 5.5e-06
        expected_gov_prompt_cost = 20 * 1.2e-06
        expected_gov_completion_cost = 10 * 6e-06

        # Verify costs are calculated correctly
        assert abs(base_prompt_cost - expected_base_prompt_cost) < 1e-10, (
            f"Base prompt cost mismatch: got {base_prompt_cost}, expected {expected_base_prompt_cost}"
        )
        assert abs(base_completion_cost - expected_base_completion_cost) < 1e-10, (
            f"Base completion cost mismatch: got {base_completion_cost}, expected {expected_base_completion_cost}"
        )

        assert abs(gov_east_prompt_cost - expected_gov_prompt_cost) < 1e-10, (
            f"Gov East prompt cost mismatch: got {gov_east_prompt_cost}, expected {expected_gov_prompt_cost}"
        )
        assert abs(gov_east_completion_cost - expected_gov_completion_cost) < 1e-10, (
            f"Gov East completion cost mismatch: got {gov_east_completion_cost}, expected {expected_gov_completion_cost}"
        )

        assert abs(gov_west_prompt_cost - expected_gov_prompt_cost) < 1e-10, (
            f"Gov West prompt cost mismatch: got {gov_west_prompt_cost}, expected {expected_gov_prompt_cost}"
        )
        assert abs(gov_west_completion_cost - expected_gov_completion_cost) < 1e-10, (
            f"Gov West completion cost mismatch: got {gov_west_completion_cost}, expected {expected_gov_completion_cost}"
        )

        # Verify GovCloud costs are approximately 20% higher than base costs
        # (uses 1e-8 tolerance because GovCloud prices are independently rounded, not exact * 1.2)
        assert abs(gov_east_prompt_cost / base_prompt_cost - 1.2) < 0.15, (
            f"Gov East prompt cost should be ~20% higher than base: got {gov_east_prompt_cost}, base {base_prompt_cost}"
        )
        assert abs(gov_east_completion_cost / base_completion_cost - 1.2) < 0.15, (
            f"Gov East completion cost should be ~20% higher than base: got {gov_east_completion_cost}, base {base_completion_cost}"
        )
        assert abs(gov_west_prompt_cost / base_prompt_cost - 1.2) < 0.15, (
            f"Gov West prompt cost should be ~20% higher than base: got {gov_west_prompt_cost}, base {base_prompt_cost}"
        )
        assert abs(gov_west_completion_cost / base_completion_cost - 1.2) < 0.15, (
            f"Gov West completion cost should be ~20% higher than base: got {gov_west_completion_cost}, base {base_completion_cost}"
        )

        # Test total costs
        base_total_cost = base_prompt_cost + base_completion_cost
        gov_east_total_cost = gov_east_prompt_cost + gov_east_completion_cost
        gov_west_total_cost = gov_west_prompt_cost + gov_west_completion_cost

        expected_base_total = expected_base_prompt_cost + expected_base_completion_cost
        expected_gov_total = expected_gov_prompt_cost + expected_gov_completion_cost

        assert abs(base_total_cost - expected_base_total) < 1e-10, (
            f"Base total cost mismatch: got {base_total_cost}, expected {expected_base_total}"
        )
        assert abs(gov_east_total_cost - expected_gov_total) < 1e-10, (
            f"Gov East total cost mismatch: got {gov_east_total_cost}, expected {expected_gov_total}"
        )
        assert abs(gov_west_total_cost - expected_gov_total) < 1e-10, (
            f"Gov West total cost mismatch: got {gov_west_total_cost}, expected {expected_gov_total}"
        )
        assert abs(gov_east_total_cost / base_total_cost - 1.2) < 0.15, (
            f"Gov East total cost should be ~20% higher than base: got {gov_east_total_cost}, base {base_total_cost}"
        )
        assert abs(gov_west_total_cost / base_total_cost - 1.2) < 0.15, (
            f"Gov West total cost should be ~20% higher than base: got {gov_west_total_cost}, base {base_total_cost}"
        )

    @pytest.mark.parametrize(
        "model_name",
        [
            "bedrock/us-gov-east-1/anthropic.claude-haiku-4-5-20251001-v1:0",
            "bedrock/us-gov-west-1/anthropic.claude-3-haiku-20240307-v1:0",
            "bedrock/us-gov-east-1/meta.llama3-8b-instruct-v1:0",
            "bedrock/us-gov-west-1/meta.llama3-70b-instruct-v1:0",
        ],
    )
    def test_govcloud_converse_models(self, model_name):
        """Test that GovCloud Claude and Llama models support Converse API"""
        route = BedrockModelInfo.get_bedrock_route(model_name)
        assert route == "converse"

    @pytest.mark.parametrize(
        "model_name",
        [
            "bedrock/us-gov-east-1/amazon.titan-text-lite-v1",
            "bedrock/us-gov-west-1/amazon.titan-text-express-v1",
            "bedrock/us-gov-east-1/amazon.titan-text-premier-v1:0",
        ],
    )
    def test_govcloud_invoke_models(self, model_name):
        """Test that GovCloud Titan models use Invoke API"""
        route = BedrockModelInfo.get_bedrock_route(model_name)
        assert route == "invoke"


@pytest.mark.parametrize("missing", ["botocore", "unrelated_dependency"])
def test_event_decoder_reports_only_missing_aws_dependency(missing):
    from unittest.mock import patch
    from litellm.llms.bedrock.common_utils import BedrockEventStreamDecoderBase

    failure = ModuleNotFoundError("missing dependency", name=missing)
    with patch("builtins.__import__", side_effect=failure):
        with pytest.raises(ImportError) as error:
            BedrockEventStreamDecoderBase()
    if missing == "botocore":
        assert "pip install boto3" in str(error.value)
        assert error.value.__cause__ is failure
    else:
        assert error.value is failure


@pytest.mark.parametrize(
    ("model", "base_model", "expected"),
    [
        (
            "arn:aws:bedrock:us-east-1:000000000000:application-inference-profile/profile-id",
            "bedrock/us.anthropic.claude-opus-4-8",
            "us.anthropic.claude-opus-4-8",
        ),
        (
            "arn:aws:bedrock:us-east-1:000000000000:application-inference-profile/profile-id",
            None,
            "arn:aws:bedrock:us-east-1:000000000000:application-inference-profile/profile-id",
        ),
        ("us.anthropic.claude-opus-4-8", "anthropic.claude-sonnet-4-5", "us.anthropic.claude-opus-4-8"),
        (
            "invoke/anthropic/arn:aws:bedrock:us-east-1:000000000000:provisioned-model/abc123",
            "bedrock/us.anthropic.claude-opus-4-8",
            "us.anthropic.claude-opus-4-8",
        ),
        (
            "arn:aws:bedrock:us-east-1:000000000000:inference-profile/us.anthropic.claude-opus-4-8",
            "anthropic.claude-sonnet-4-5",
            "arn:aws:bedrock:us-east-1:000000000000:inference-profile/us.anthropic.claude-opus-4-8",
        ),
        (
            "arn:aws:bedrock:us-east-1:000000000000:provisioned-model/abc123",
            "bedrock/us.anthropic.claude-opus-4-8",
            "arn:aws:bedrock:us-east-1:000000000000:provisioned-model/abc123",
        ),
        (
            "arn:aws:bedrock:us-east-1:000000000000:custom-model-deployment/abc123",
            "bedrock/us.anthropic.claude-opus-4-8",
            "arn:aws:bedrock:us-east-1:000000000000:custom-model-deployment/abc123",
        ),
    ],
    ids=[
        "profile-arn-with-base-model",
        "profile-arn-without-base-model",
        "named-model-keeps-its-name",
        "provisioned-arn-with-base-model",
        "system-profile-arn-keeps-the-model-it-names",
        "provisioned-arn-without-a-route-keeps-its-params",
        "custom-deployment-arn-without-a-route-keeps-its-params",
    ],
)
def test_bedrock_capability_model_reads_base_model_only_for_arns_that_name_no_model(model, base_model, expected):
    from litellm.llms.bedrock.common_utils import bedrock_capability_model

    assert bedrock_capability_model(model, base_model) == expected


_PROFILE_ARN: Final = "arn:aws:bedrock:us-east-1:000000000000:application-inference-profile/profile-id"
_PROVISIONED_ARN: Final = "arn:aws:bedrock:us-east-1:000000000000:provisioned-model/abc123"


@pytest.mark.parametrize(
    ("model", "base_model", "native"),
    [
        (f"invoke/anthropic/{_PROFILE_ARN}", None, True),
        (f"invoke/anthropic/{_PROVISIONED_ARN}", None, True),
        (f"invoke/{_PROFILE_ARN}", "us.anthropic.claude-haiku-4-5-20251001-v1:0", True),
        (f"invoke/{_PROVISIONED_ARN}", "bedrock/anthropic.claude-sonnet-4-5-20250929-v1:0", True),
        (f"invoke/us-east-1/anthropic/{_PROFILE_ARN}", None, True),
        ("invoke/us.anthropic.claude-haiku-4-5-20251001-v1:0", None, True),
        (f"invoke/{_PROFILE_ARN}", None, False),
        (f"invoke/{_PROFILE_ARN}", "meta.llama3-70b-instruct-v1:0", False),
        (f"invoke/meta/{_PROFILE_ARN}", "us.anthropic.claude-haiku-4-5-20251001-v1:0", False),
        (_PROFILE_ARN, "us.anthropic.claude-haiku-4-5-20251001-v1:0", False),
        (f"converse/{_PROFILE_ARN}", "us.anthropic.claude-haiku-4-5-20251001-v1:0", False),
    ],
    ids=[
        "anthropic-profile-arn",
        "anthropic-provisioned-arn",
        "profile-arn-with-claude-base-model",
        "provisioned-arn-with-routed-claude-base-model",
        "region-path-anthropic-profile-arn",
        "claude-model-id",
        "profile-arn-without-base-model",
        "profile-arn-with-non-claude-base-model",
        "non-anthropic-provider-before-the-arn",
        "profile-arn-without-the-invoke-route",
        "converse-route",
    ],
)
def test_invoke_arns_of_claude_take_the_native_messages_config(model: str, base_model: str | None, native: bool):
    config: Final = BedrockModelInfo.get_bedrock_provider_config_for_messages_api(model, base_model)

    assert isinstance(config, litellm.AmazonAnthropicClaudeMessagesConfig) is native
    assert (config is None) is not native


_FORMAT_REJECTION: Final = (
    "The model returned the following errors: output_config.format: Extra inputs are not permitted"
)
# Bedrock Converse answered this for anthropic.claude-opus-4-1 with outputConfig set, seen live 2026-12-16
_CONFIG_REJECTION: Final = "The model returned the following errors: output_config: Extra inputs are not permitted"
_COMPILE_REJECTION: Final = (
    "The model returned the following errors: compilation exceeded limits: Schema is too complex."
)
_GRAMMAR_REJECTION: Final = (
    "The model returned the following errors: The compiled grammar is too large, which would cause performance issues. "
    "Simplify your tool schemas or reduce the number of strict tools."
)
_SCHEMA_PATTERN_REJECTION: Final = (
    "The model returned the following errors: output_config.format.schema: Unsupported regex feature in pattern "
    "field: pattern is too complex for structured output: reduce the {n,m} upper bound, narrow the character class "
    "range, or avoid nesting quantified groups"
)


@pytest.mark.parametrize(
    ("status_code", "error_text", "expected"),
    [
        (400, f'{{"message":"{_FORMAT_REJECTION}"}}', True),
        (400, f'{{"message":"{_CONFIG_REJECTION}"}}', True),
        (400, f'{{"message":"{_COMPILE_REJECTION}"}}', True),
        (400, _GRAMMAR_REJECTION, True),
        (400, f'{{"message":"{_SCHEMA_PATTERN_REJECTION}"}}', True),
        (400, '{"message":"This model doesn\'t support the outputConfig field."}', True),
        (400, '{"message":"\'claude-opus-4-1-20250805\' does not support output format."}', True),
        (400, '{"message":"messages.2.output_config: Extra inputs are not permitted"}', False),
        (400, '{"message":"messages.0.output_config.format: Extra inputs are not permitted"}', False),
        (400, "Malformed input request: #: extraneous key [output_config] is not permitted", False),
        (400, "The model returned the following errors: messages.0.content: Field required", False),
        (500, _FORMAT_REJECTION, False),
        (429, _COMPILE_REJECTION, False),
    ],
    ids=[
        "format_not_permitted",
        "config_not_permitted",
        "schema_too_complex",
        "compiled_grammar_too_large",
        "schema_pattern_too_complex",
        "converse_model_without_output_config",
        "invoke_model_without_output_format",
        "per_message_output_config",
        "per_message_output_config_format",
        "other_key_not_permitted",
        "other_400",
        "500",
        "429",
    ],
)
def test_is_bedrock_native_output_rejection_matches_only_the_400s_that_reject_native_output(
    status_code, error_text, expected
):
    assert is_bedrock_native_output_rejection(status_code, error_text) is expected


_COPIED_CATALOG_ROW: Final = {
    "supports_native_structured_output": False,
    "supports_bedrock_native_structured_output": True,
}


@pytest.mark.parametrize(
    ("model", "model_info", "expected", "custom_llm_provider", "expected_native"),
    [
        ("us.anthropic.claude-opus-4-8", None, True, "bedrock", True),
        ("global.anthropic.claude-sonnet-5", None, True, "bedrock", True),
        ("us-gov.anthropic.claude-opus-4-8", None, True, "bedrock", True),
        ("us-gov.anthropic.claude-opus-5-5", None, True, "bedrock", True),
        ("us.anthropic.claude-opus-4-8", {"supports_native_structured_output": False}, False, "bedrock", False),
        ("us.anthropic.claude-opus-4-8", {"supports_bedrock_native_structured_output": False}, False, "bedrock", False),
        ("us.anthropic.claude-4-5", {"supports_bedrock_native_structured_output": True}, True, "bedrock", True),
        ("anthropic.claude-opus-5", None, True, "bedrock_converse", True),
        ("anthropic.claude-opus-5", {"supports_native_structured_output": False}, False, "bedrock_converse", False),
        ("us.anthropic.claude-sonnet-5", _COPIED_CATALOG_ROW, True, "bedrock", True),
        ("us.anthropic.claude-opus-4-1-20250805-v1:0", _COPIED_CATALOG_ROW, False, "bedrock", False),
    ],
    ids=[
        "default_model",
        "default_global_model",
        "default_govcloud_model",
        "default_govcloud_opus_5_5",
        "deployment_opt_out",
        "deprecated_opt_out",
        "deprecated_opt_in_honored",
        "default_bare_model",
        "bare_model_deployment_opt_out",
        "copied_catalog_row_on_a_native_model",
        "copied_catalog_row_on_a_model_without_native_output",
    ],
)
def test_bedrock_native_output_uses_map_defaults_and_deployment_overrides(
    local_model_cost_map: None,
    model: str,
    model_info: dict[str, object] | None,
    expected: bool | None,
    custom_llm_provider: str,
    expected_native: bool,
) -> None:
    assert _bedrock_native_output_flag(model, custom_llm_provider, model_info) is expected
    assert bedrock_chat_uses_native_structured_output(model, custom_llm_provider, model_info) is expected_native


def test_a_model_without_a_native_output_flag_that_cannot_force_a_tool_still_goes_native(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    model: Final = "anthropic.claude-unforceable-test"
    monkeypatch.setitem(
        litellm.model_cost,
        model,
        {"litellm_provider": "bedrock_converse", "mode": "chat", "supports_forced_tool_use": False},
    )

    assert _bedrock_native_output_flag(model, "bedrock_converse", None) is None
    assert bedrock_chat_uses_native_structured_output(model, "bedrock_converse", None) is True


@pytest.mark.parametrize(
    ("row", "native"),
    [
        (
            {
                "bedrock_supports_native_structured_output_by_default_v2": True,
                "supports_bedrock_native_structured_output": False,
            },
            False,
        ),
        ({"supports_bedrock_native_structured_output": True}, True),
        ({"supports_bedrock_native_structured_output": False, "supports_forced_tool_use": False}, False),
    ],
    ids=["map-opt-out-beats-the-default", "map-opt-in-without-a-default", "map-opt-out-beats-the-unforceable-tool"],
)
def test_a_registered_model_row_turns_native_output_on_or_off_for_chat(
    local_model_cost_map: None, monkeypatch: pytest.MonkeyPatch, row: dict[str, object], native: bool
) -> None:
    model: Final = "anthropic.claude-registered-test"
    monkeypatch.setitem(litellm.model_cost, model, {"litellm_provider": "bedrock_converse", "mode": "chat", **row})

    assert bedrock_chat_uses_native_structured_output(model, "bedrock_converse", None) is native


_COMMERCIAL_PROFILE_PREFIXES: Final = ("us.", "eu.", "apac.", "au.", "jp.", "global.", "ca.", "in.")


def _bare_claude_ids_and_their_commercial_profiles() -> Iterator[tuple[str, str]]:
    for bare in tuple(litellm.model_cost):
        if not bare.startswith("anthropic.claude"):
            continue
        profiles: Final = (f"{prefix}{bare}" for prefix in _COMMERCIAL_PROFILE_PREFIXES)
        yield from ((bare, profile) for profile in profiles if profile in litellm.model_cost)


def test_a_deployment_whose_base_model_is_a_bare_claude_id_takes_the_output_path_of_its_profiles(
    local_model_cost_map: None,
) -> None:
    arn: Final = "arn:aws:bedrock:us-east-1:111122223333:application-inference-profile/abc123"
    pairs: Final = tuple(_bare_claude_ids_and_their_commercial_profiles())

    def goes_native(model: str) -> bool:
        return bedrock_chat_uses_native_structured_output(model, "bedrock_converse", None)

    assert pairs
    assert [
        (bare, profile)
        for bare, profile in pairs
        if goes_native(bedrock_capability_model(arn, bare)) != goes_native(profile)
    ] == []


@pytest.mark.parametrize(
    ("model", "deprecated_flag", "expected"),
    [
        ("us.anthropic.claude-opus-4-8", False, False),
        ("us.anthropic.claude-4-5", True, True),
    ],
    ids=["opt-out", "opt-in"],
)
def test_deprecated_native_output_model_info_warns_once(
    local_model_cost_map: None, model: str, deprecated_flag: bool, expected: bool
) -> None:
    _warn_deprecated_bedrock_native_output_model_info.cache_clear()
    model_info: Final = {"supports_bedrock_native_structured_output": deprecated_flag}
    with patch("litellm.llms.bedrock.common_utils.verbose_logger.warning") as warning:
        assert _bedrock_native_output_flag(model, "bedrock", model_info) is expected
        assert _bedrock_native_output_flag(model, "bedrock", model_info) is expected
    assert warning.call_count == 1
    assert "supports_native_structured_output" in warning.call_args.args[0]
    _warn_deprecated_bedrock_native_output_model_info.cache_clear()


def test_for_bedrock_json_tool_retry_turns_native_output_off_and_leaves_the_deployment_alone(
    local_model_cost_map: None,
) -> None:
    litellm_params: Final = {
        "model_info": {
            "id": "deployment-1",
            "supports_native_structured_output": True,
            "supports_bedrock_native_structured_output": True,
        }
    }

    retry_params: Final = for_bedrock_json_tool_retry(litellm_params)

    assert deployment_model_info(retry_params) == {"id": "deployment-1", "supports_native_structured_output": False}
    assert litellm_params["model_info"] == {
        "id": "deployment-1",
        "supports_native_structured_output": True,
        "supports_bedrock_native_structured_output": True,
    }


def test_a_copied_catalog_row_goes_native_and_its_json_tool_retry_does_not(local_model_cost_map: None) -> None:
    model: Final = "us.anthropic.claude-sonnet-5"
    litellm_params: Final = {"model_info": {"id": "deployment-1", **_COPIED_CATALOG_ROW}}

    retry_info: Final = deployment_model_info(for_bedrock_json_tool_retry(litellm_params))

    assert bedrock_chat_uses_native_structured_output(model, "bedrock", litellm_params["model_info"]) is True
    assert bedrock_batch_record_takes_native_output(model, None, litellm_params["model_info"]) is True
    assert bedrock_chat_uses_native_structured_output(model, "bedrock", retry_info) is False


def test_bedrock_claude_model_maps_preserve_legacy_flags_and_match(local_model_cost_map: None) -> None:
    root: Final = Path(__file__).parents[4]
    model_maps: Final = tuple(
        json.loads(path.read_text())
        for path in (
            root / "model_prices_and_context_window.json",
            root / "litellm" / "model_prices_and_context_window_backup.json",
        )
    )
    providers: Final = frozenset({"bedrock", "bedrock_converse", "bedrock_mantle"})
    row_sets: Final = tuple(
        {
            key: value
            for key, value in model_map.items()
            if isinstance(value, dict) and "claude" in key.lower() and value.get("litellm_provider") in providers
        }
        for model_map in model_maps
    )
    assert set(row_sets[0]) == set(row_sets[1])

    for key, row in row_sets[0].items():
        backup_row: Final = row_sets[1][key]
        for flag in (
            "supports_native_structured_output",
            "supports_bedrock_native_structured_output",
            "supports_bedrock_native_structured_output_by_default",
            "bedrock_supports_native_structured_output_by_default_v2",
        ):
            assert row.get(flag) == backup_row.get(flag), key
        legacy_flag: Final = row.get("supports_bedrock_native_structured_output")
        if isinstance(legacy_flag, bool):
            assert bedrock_native_output_default(row) is legacy_flag, key


_CROSS_REGION_PROFILE_KEY: Final = re.compile(r"[a-z]+\.(anthropic\.claude-.+)")
_MODEL_MAP: Final = TypeAdapter(dict[str, Mapping[str, object]])


def _profile_and_bare_keys(model_map: Mapping[str, Mapping[str, object]]) -> Iterator[tuple[str, str]]:
    return ((key, profile.group(1)) for key in model_map if (profile := _CROSS_REGION_PROFILE_KEY.fullmatch(key)))


def _bare_row_defaults_to_native_output(model_map: Mapping[str, Mapping[str, object]], bare_key: str) -> bool:
    bare_row: Final = model_map.get(bare_key)
    return bare_row is None or bedrock_native_output_default(bare_row) is True


def test_bare_bedrock_claude_rows_default_to_native_output_when_their_profiles_do() -> None:
    model_map: Final = _MODEL_MAP.validate_json(
        (Path(__file__).parents[4] / "model_prices_and_context_window.json").read_text()
    )
    disagreeing: Final = tuple(
        (bare_key, profile_key)
        for profile_key, bare_key in _profile_and_bare_keys(model_map)
        if bedrock_native_output_default(model_map[profile_key]) is True
        and not _bare_row_defaults_to_native_output(model_map, bare_key)
    )
    assert disagreeing == ()


def _native_output_default_only_in_the_bedrock_config(provider: str) -> dict[str, object]:
    return {
        "litellm_provider": provider,
        "mode": "chat",
        "supports_native_structured_output": False,
        "bedrock_provider_config": {"supports_native_structured_output_by_default": True},
    }


@pytest.mark.usefixtures("local_model_cost_map")
def test_bedrock_batch_takes_native_output_when_the_row_sets_it_only_in_its_bedrock_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model: Final = "us.anthropic.claude-native-default-in-config"
    monkeypatch.setitem(litellm.model_cost, model, _native_output_default_only_in_the_bedrock_config("bedrock_converse"))
    response_format: Final = {
        "type": "json_schema",
        "json_schema": {"name": "out", "schema": {"type": "object", "properties": {"city": {"type": "string"}}}},
    }

    assert bedrock_batch_record_takes_native_output(model, response_format) is True


@pytest.mark.usefixtures("local_model_cost_map")
def test_mantle_chat_takes_native_output_when_the_row_sets_it_only_in_its_bedrock_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "bedrock_mantle/anthropic.claude-native-default-in-config",
        _native_output_default_only_in_the_bedrock_config("bedrock_mantle"),
    )

    assert _bedrock_native_output_flag("anthropic.claude-native-default-in-config", "bedrock_mantle", None) is True


def test_bedrock_response_stream_shape_is_unavailable_when_botocore_describes_the_service_as_a_list():
    import litellm.llms.bedrock.common_utils as mod

    pytest.importorskip("botocore")
    with (
        patch("botocore.loaders.Loader.load_service_model", return_value=["only-in-the-description"]),
        patch.object(mod.verbose_logger, "warning") as warning,
    ):
        shape: Final = mod._load_bedrock_response_stream_shape()

    assert shape is None
    (logged,) = warning.call_args_list
    assert "only-in-the-description" not in logged.args[0] % logged.args[1:]


def test_bedrock_strict_tools_fallback_drops_only_strict_and_keeps_everything_else():
    strict_tool: Final = {
        "type": "function",
        "cache_control": {"type": "ephemeral"},
        "function": {"name": "lookup", "description": "Look up", "strict": True, "parameters": {"type": "object"}},
    }
    plain_tool: Final = {"type": "function", "function": {"name": "plain", "parameters": {"type": "object"}}}
    anthropic_tool: Final = {"name": "native", "input_schema": {"type": "object"}}
    bedrock_tool: Final = {"toolSpec": {"name": "spec", "strict": True, "inputSchema": {"json": {"type": "object"}}}}
    litellm_params: Final = {"drop_params": True}

    fallback: Final = bedrock_strict_tools_fallback(
        "us.anthropic.claude-sonnet-4-6",
        {"tools": [strict_tool, plain_tool, anthropic_tool, bedrock_tool], "maxTokens": 16, "stream": True},
        litellm_params,
    )

    assert fallback == NativeOutputFallback(
        optional_params={
            "tools": [
                {
                    **strict_tool,
                    "function": {"name": "lookup", "description": "Look up", "parameters": {"type": "object"}},
                },
                plain_tool,
                anthropic_tool,
                {"toolSpec": {"name": "spec", "inputSchema": {"json": {"type": "object"}}}},
            ],
            "maxTokens": 16,
            "stream": True,
        },
        litellm_params=litellm_params,
    )
    assert strict_tool["function"]["strict"] is True
    assert bedrock_tool["toolSpec"]["strict"] is True


@pytest.mark.parametrize(
    "optional_params",
    [
        {"maxTokens": 16},
        {"tools": [{"type": "function", "function": {"name": "plain", "parameters": {}}}]},
        {"tools": [{"toolSpec": {"name": "spec", "inputSchema": {"json": {}}}}]},
        {"maxTokens": 16, "extra_body": {"tools": None}},
    ],
    ids=["no_tools", "no_strict_tool", "no_strict_tool_spec", "null_extra_body_tools"],
)
def test_bedrock_strict_tools_fallback_is_none_without_a_strict_tool(optional_params: dict[str, object]) -> None:
    assert bedrock_strict_tools_fallback("us.anthropic.claude-sonnet-4-6", optional_params, {}) is None


_CLAUDE_PROFILE_ARN: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/claude"


@pytest.mark.parametrize(
    ("model", "litellm_params"),
    [
        ("us.anthropic.claude-sonnet-4-6", {}),
        ("us.amazon.nova-pro-v1:0", {}),
        (_CLAUDE_PROFILE_ARN, {"base_model": "bedrock/us.anthropic.claude-sonnet-4-6"}),
        (_CLAUDE_PROFILE_ARN, {}),
    ],
    ids=["claude", "nova", "claude_profile_with_base_model", "profile_without_base_model"],
)
@pytest.mark.parametrize("strict", [True, False])
def test_bedrock_strict_tools_fallback_retries_only_when_the_request_sent_strict(
    model: str, litellm_params: dict[str, object], strict: bool
) -> None:
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig

    tools: Final = [{"type": "function", "function": {"name": "lookup", "strict": strict, "parameters": {}}}]
    request: Final = AmazonConverseConfig().transform_request(
        model, [{"role": "user", "content": "hi"}], {"tools": tools}, {**litellm_params}, {}
    )
    sent_strict: Final = any("strict" in tool["toolSpec"] for tool in request["toolConfig"]["tools"])

    fallback: Final = bedrock_strict_tools_fallback(model, {"tools": tools}, litellm_params)

    assert (fallback is not None) == sent_strict


def test_normalize_json_schema_custom_types_to_object_reaches_subschemas_under_defs():
    def tool_schema(custom_type: str) -> dict[str, object]:
        return {
            "type": custom_type,
            "properties": {"args": {"type": "array", "items": {"type": custom_type}}},
            "additionalProperties": {"type": custom_type},
            "anyOf": [{"type": custom_type}, {"type": "string"}],
        }

    schema: Final = {
        "type": "custom",
        "properties": {"tool": {"$ref": "#/$defs/Tool"}},
        "$defs": {"Tool": tool_schema("custom")},
    }

    normalize_json_schema_custom_types_to_object(schema)

    assert schema == {
        "type": "object",
        "properties": {"tool": {"$ref": "#/$defs/Tool"}},
        "$defs": {"Tool": tool_schema("object")},
    }


@pytest.mark.parametrize(
    ("model", "model_cost", "expected"),
    [
        ("invoke/qwen.qwen9-unlisted", {"qwen.qwen9-unlisted": {"bedrock_invoke_takes_openai_chat_body": False}}, False),
        (
            "invoke/mistral.mistral-7b-instruct-v9:0",
            {"mistral.mistral-7b-instruct-v9:0": {"bedrock_invoke_takes_openai_chat_body": True}},
            True,
        ),
        ("invoke/meta.llama9", {"bedrock/invoke/meta.llama9": {"bedrock_invoke_takes_openai_chat_body": True}}, True),
        (
            "invoke/us.anthropic.claude-sonnet-9",
            {"anthropic.claude-sonnet-9": {"bedrock_invoke_takes_openai_chat_body": True}},
            False,
        ),
        ("invoke/us.qwen.qwen9-unlisted", {"qwen.qwen9-unlisted": {"mode": "chat"}}, True),
        ("invoke/qwen.qwen9-unlisted", {}, True),
        ("invoke/mistral.mistral-7b-instruct-v9:0", {}, False),
        ("invoke/meta.llama9", {}, False),
    ],
)
def test_invoke_chat_body_reads_the_cost_map_flag_before_the_model_name(
    model: str, model_cost: dict[str, dict[str, object]], expected: bool
) -> None:
    assert invoke_takes_openai_chat_body(model, model_cost.get) is expected


@pytest.mark.parametrize(
    ("model", "model_cost", "expected"),
    [
        ("chat_completions/qwen.qwen9-unlisted", {"qwen.qwen9-unlisted": {"supports_logit_bias": False}}, True),
        (
            "chat_completions/us.mistral.mistral-large-9",
            {"mistral.mistral-large-9": {"supports_logit_bias": False}},
            True,
        ),
        ("eu-west-2/qwen.qwen9-unlisted", {"bedrock/eu-west-2/qwen.qwen9-unlisted": {"supports_logit_bias": False}}, True),
        ("chat_completions/qwen.qwen9-unlisted", {"qwen.qwen9-unlisted": {"supports_logit_bias": True}}, False),
        ("chat_completions/qwen.qwen9-unlisted", {"qwen.qwen9-unlisted": {"mode": "chat"}}, False),
        ("chat_completions/qwen.qwen3-32b-v1:0", {}, False),
    ],
)
def test_logit_bias_refusal_follows_the_cost_map_flag_not_the_model_name(
    model: str, model_cost: dict[str, dict[str, object]], expected: bool
) -> None:
    assert bedrock_refuses_logit_bias(model, model_cost.get) is expected
