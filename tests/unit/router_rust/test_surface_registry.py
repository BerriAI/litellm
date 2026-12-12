import copy
import logging
from typing import Final

import pytest

import litellm
from litellm import Router
from litellm.litellm_core_utils.model_cost_table import publish
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.router_rust.surface.registry import _backend_cost_map_keys
from litellm.types.router import Deployment
from litellm.utils import supports_native_streaming

PROFILE_ARN: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/a5md7k8bk571"
SYSTEM_PROFILE_ARN: Final = "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-haiku-5-5"
UNPRICED_HINT: Final = "records $0 spend"


def _unpriced_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and UNPRICED_HINT in record.getMessage()
    ]


def _profile_deployment(
    model_name: str,
    litellm_params: dict[str, object],
    model_info: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "model_name": model_name,
        "litellm_params": {"aws_region_name": "us-east-1", **litellm_params},
        "model_info": model_info or {},
    }


@pytest.mark.parametrize(
    "model_info",
    [
        None,
        {"regional_processing_uplift_multiplier_us": 1.1},
        {"output_vector_size": 1024},
        {"cache_read_input_token_cost": 0.0000001},
        {"base_model": "anthropic.claude-haiku-5-5-typo"},
        {"base_model": PROFILE_ARN},
    ],
    ids=[
        "no-pricing",
        "uplift-multiplier-only",
        "output-vector-size-only",
        "cache-read-price-only",
        "base_model-the-cost-map-lacks",
        "base_model-is-the-profile-arn",
    ],
)
def test_loading_an_application_profile_arn_without_base_model_warns_once(
    model_info: dict[str, object] | None, caplog: pytest.LogCaptureFixture
):
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        Router(
            model_list=[
                _profile_deployment("claude-arn-nobase", {"model": f"bedrock/converse/{PROFILE_ARN}"}, model_info)
            ]
        )

    warnings: Final = _unpriced_warnings(caplog)
    assert len(warnings) == 1
    assert "'claude-arn-nobase'" in warnings[0]
    assert PROFILE_ARN in warnings[0]


@pytest.mark.parametrize(
    ("litellm_params", "model_info"),
    [
        ({"model": f"bedrock/converse/{PROFILE_ARN}"}, {"base_model": "anthropic.claude-haiku-5-5"}),
        ({"model": f"bedrock/converse/{PROFILE_ARN}"}, {"base_model": "us.anthropic.claude-haiku-5-5"}),
        ({"model": f"bedrock/converse/{PROFILE_ARN}", "base_model": "anthropic.claude-haiku-5-5"}, None),
        (
            {
                "model": f"bedrock/converse/{PROFILE_ARN}",
                "input_cost_per_token": 0.000001,
                "output_cost_per_token": 0.000005,
            },
            None,
        ),
        ({"model": f"bedrock/converse/{PROFILE_ARN}"}, {"input_cost_per_token": 0.000001}),
        ({"model": "bedrock/converse/anthropic.claude-haiku-5-5", "model_id": PROFILE_ARN}, None),
        ({"model": f"bedrock/converse/{SYSTEM_PROFILE_ARN}"}, None),
        ({"model": PROFILE_ARN, "custom_llm_provider": "openai"}, None),
    ],
    ids=[
        "model_info-base_model",
        "model_info-cross-region-base_model",
        "litellm_params-base_model",
        "litellm_params-custom-pricing",
        "model_info-custom-pricing",
        "named-model-with-profile-model_id",
        "system-inference-profile",
        "not-bedrock",
    ],
)
def test_a_deployment_litellm_can_price_loads_without_the_warning(
    litellm_params: dict[str, object],
    model_info: dict[str, object] | None,
    caplog: pytest.LogCaptureFixture,
):
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        Router(model_list=[_profile_deployment("claude-arn", litellm_params, model_info)])

    assert _unpriced_warnings(caplog) == []


@pytest.mark.parametrize(
    ("litellm_params_base_model", "model_info_base_model", "named_field"),
    [
        ("anthropic.claude-haiku-5-5-typo", "us.anthropic.claude-haiku-5-5", "litellm_params.base_model"),
        (PROFILE_ARN, "us.anthropic.claude-haiku-5-5", "litellm_params.base_model"),
        ("us.anthropic.claude-haiku-5-5", "anthropic.claude-haiku-5-5-typo", None),
        (None, "us.anthropic.claude-haiku-5-5", None),
        (None, "anthropic.claude-haiku-5-5-typo", "model_info.base_model"),
        ("", "us.anthropic.claude-haiku-5-5", None),
        ("", "anthropic.claude-haiku-5-5-typo", "model_info.base_model"),
    ],
    ids=[
        "unpriced-litellm_params-over-priced-model_info",
        "profile-arn-litellm_params-over-priced-model_info",
        "priced-litellm_params-over-unpriced-model_info",
        "priced-model_info-only",
        "unpriced-model_info-only",
        "empty-litellm_params-over-priced-model_info",
        "empty-litellm_params-over-unpriced-model_info",
    ],
)
def test_the_warning_fires_exactly_when_calls_log_zero_spend_and_names_the_base_model_that_wins(
    litellm_params_base_model: str | None,
    model_info_base_model: str,
    named_field: str | None,
    caplog: pytest.LogCaptureFixture,
):
    base_model_param: Final = {} if litellm_params_base_model is None else {"base_model": litellm_params_base_model}
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        router: Final = Router(
            model_list=[
                _profile_deployment(
                    "claude-arn",
                    {"model": f"bedrock/converse/{PROFILE_ARN}", **base_model_param},
                    {"base_model": model_info_base_model},
                )
            ]
        )
    warnings: Final = _unpriced_warnings(caplog)

    response: Final = router.completion(
        model="claude-arn", messages=[{"role": "user", "content": "hi"}], mock_response="hello there"
    )

    assert (response._hidden_params["response_cost"] == 0.0) == (named_field is not None)
    assert [named_field in warning for warning in warnings] == ([] if named_field is None else [True])


def test_a_profile_arn_reached_through_model_id_under_a_label_the_cost_map_lacks_warns_and_logs_zero_spend(
    caplog: pytest.LogCaptureFixture,
):
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        router: Final = Router(
            model_list=[
                _profile_deployment("claude-label", {"model": "bedrock/converse/my-claude", "model_id": PROFILE_ARN})
            ]
        )
    warnings: Final = _unpriced_warnings(caplog)

    response: Final = router.completion(
        model="claude-label", messages=[{"role": "user", "content": "hi"}], mock_response="hello there"
    )

    assert response._hidden_params["response_cost"] == 0.0
    assert len(warnings) == 1
    assert f"'{PROFILE_ARN}'" in warnings[0]


def test_an_application_profile_arn_priced_through_register_model_loads_without_the_warning(
    caplog: pytest.LogCaptureFixture,
):
    model: Final = f"bedrock/converse/{PROFILE_ARN}"
    litellm.register_model(
        {
            model: {
                "input_cost_per_token": 0.000001,
                "output_cost_per_token": 0.000005,
                "litellm_provider": "bedrock",
                "mode": "chat",
            }
        }
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        Router(model_list=[_profile_deployment("claude-arn-registered", {"model": model})])

    assert _unpriced_warnings(caplog) == []
    assert litellm.cost_per_token(model=model, prompt_tokens=1000, completion_tokens=1000) == (0.001, 0.005)


def test_an_application_profile_arn_registered_with_only_a_multiplier_still_warns(caplog: pytest.LogCaptureFixture):
    model: Final = f"bedrock/converse/{PROFILE_ARN}"
    litellm.register_model(
        {model: {"regional_processing_uplift_multiplier_us": 1.1, "litellm_provider": "bedrock", "mode": "chat"}}
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        Router(model_list=[_profile_deployment("claude-arn-multiplier-only", {"model": model})])

    assert len(_unpriced_warnings(caplog)) == 1
    assert litellm.cost_per_token(model=model, prompt_tokens=1000, completion_tokens=1000) == (0.0, 0.0)


def test_the_warning_names_a_team_model_by_the_name_the_admin_gave_it(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        Router(
            model_list=[
                _profile_deployment(
                    "model_name_team-1_0b9f2c4e",
                    {"model": f"bedrock/converse/{PROFILE_ARN}"},
                    {"team_id": "team-1", "team_public_model_name": "claude-team"},
                )
            ]
        )

    warnings: Final = _unpriced_warnings(caplog)
    assert len(warnings) == 1
    assert "'claude-team'" in warnings[0]


def test_an_application_profile_arn_deployment_skipped_for_this_environment_does_not_warn(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setenv("LITELLM_ENVIRONMENT", "development")

    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        router: Final = Router(
            model_list=[
                _profile_deployment(
                    "claude-arn-prod-only",
                    {"model": f"bedrock/converse/{PROFILE_ARN}"},
                    {"supported_environments": ["production"]},
                )
            ]
        )

    assert router.get_model_names() == []
    assert _unpriced_warnings(caplog) == []


def test_adding_an_application_profile_arn_without_base_model_warns_once_per_deployment(
    caplog: pytest.LogCaptureFixture,
):
    router: Final = Router(model_list=[])
    deployment: Final = Deployment(
        **_profile_deployment(  # pyright: ignore[reportArgumentType]  # the dict carries Deployment's fields
            "claude-arn-added",
            {"model": f"bedrock/converse/{PROFILE_ARN}"},
            {"id": "claude-arn-added-id"},
        )
    )

    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        router.add_deployment(deployment)
        router.add_deployment(deployment)

    warnings: Final = _unpriced_warnings(caplog)
    assert len(warnings) == 1
    assert "'claude-arn-added'" in warnings[0]


def _restore_model_cost(original: dict[str, object]) -> None:
    for key, value in original.items():
        if value is None:
            litellm.model_cost.pop(key, None)
        else:
            litellm.model_cost[key] = value
    publish(litellm.model_cost)


def test_explicit_azure_provider_registers_a_prefixed_model_once_and_keeps_native_streaming() -> None:
    """azure/x with provider azure is the cost-map key azure/x, so a stream stays native."""
    keys: Final = _backend_cost_map_keys("azure/x", "azure")
    assert "azure/x" in keys
    assert "azure/azure/x" not in keys
    assert _backend_cost_map_keys("x", "azure") == ("azure/x",)

    model: Final = "azure/my-ptu-deploy-37800"
    doubled: Final = "azure/azure/my-ptu-deploy-37800"
    deployment_id: Final = "ptu-37800"
    saved: Final = {key: copy.deepcopy(litellm.model_cost.get(key)) for key in (model, doubled, deployment_id)}
    try:
        Router(
            model_list=[
                {
                    "model_name": "my-ptu-deploy-37800",
                    "litellm_params": {
                        "model": model,
                        "custom_llm_provider": "azure",
                        "api_key": "local-mock-key",
                        "api_base": "https://mock.invalid",
                    },
                    "model_info": {"id": deployment_id, "supports_native_streaming": True},
                }
            ]
        )
        litellm.get_model_info.cache_clear()

        assert model in litellm.model_cost
        assert doubled not in litellm.model_cost
        assert litellm.model_cost[model].get("supports_native_streaming") is True
        assert supports_native_streaming(model, "azure") is True
        fake_stream: Final = OpenAIResponsesAPIConfig().should_fake_stream(
            model=model, stream=True, custom_llm_provider="azure"
        )
        assert fake_stream is False
    finally:
        _restore_model_cost(saved)
        litellm.get_model_info.cache_clear()
