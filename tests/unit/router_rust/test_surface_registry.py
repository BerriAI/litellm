import logging
from typing import Final

import pytest

from litellm import Router
from litellm.types.router import Deployment

PROFILE_ARN: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/a5md7k8bk571"
SYSTEM_PROFILE_ARN: Final = "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-haiku-5-5"
UNPRICED_HINT: Final = "model_info.base_model"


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


def test_loading_an_application_profile_arn_without_base_model_warns_once(caplog: pytest.LogCaptureFixture):
    with caplog.at_level(logging.WARNING, logger="LiteLLM Router"):
        Router(model_list=[_profile_deployment("claude-arn-nobase", {"model": f"bedrock/converse/{PROFILE_ARN}"})])

    warnings: Final = _unpriced_warnings(caplog)
    assert len(warnings) == 1
    assert "'claude-arn-nobase'" in warnings[0]
    assert PROFILE_ARN in warnings[0]


@pytest.mark.parametrize(
    ("litellm_params", "model_info"),
    [
        ({"model": f"bedrock/converse/{PROFILE_ARN}"}, {"base_model": "anthropic.claude-haiku-5-5"}),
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
