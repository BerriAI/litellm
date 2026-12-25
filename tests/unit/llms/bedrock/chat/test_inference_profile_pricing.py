from typing import Final

import pytest

from litellm.llms.bedrock.application_inference_profile import FoundationModelFound
from litellm.llms.bedrock.chat.inference_profile_pricing import priced_profile_model, request_profile_pricing

_ARN: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/a1b2c3d4e5f6"
_MODEL: Final = "anthropic.claude-sonnet-5-5"
_OTHER_MODEL: Final = "anthropic.claude-haiku-5-5"


def _foundation_model(region: str, model_id: str = _MODEL) -> str:
    return f"arn:aws:bedrock:{region}::foundation-model/{model_id}"


@pytest.mark.parametrize(
    ("model_arns", "priced_as"),
    (
        pytest.param((_foundation_model("us-east-1"),), _MODEL, id="one-model-in-one-region"),
        pytest.param(
            (_foundation_model("us-east-1"), _foundation_model("us-east-1", _OTHER_MODEL)), None, id="two-models"
        ),
        pytest.param(
            (_foundation_model("us-east-1"), "arn:aws:bedrock:us-east-1:123456789012:custom-model/abc"),
            None,
            id="a-model-that-is-not-a-foundation-model",
        ),
    ),
)
def test_a_profile_is_priced_only_when_every_model_it_routes_to_is_one_foundation_model(
    model_arns: tuple[str, ...], priced_as: str | None
) -> None:
    found: Final = FoundationModelFound(model_id=_MODEL, model_arns=model_arns)

    assert priced_profile_model(found) == priced_as


@pytest.mark.parametrize(
    ("model", "provider", "priced"),
    (
        pytest.param(f"bedrock/invoke/anthropic/{_ARN}", "bedrock", True, id="invoke"),
        pytest.param(f"bedrock/converse/{_ARN}", "bedrock", True, id="converse"),
        pytest.param(f"bedrock/{_ARN}", "bedrock", True, id="default-route"),
        pytest.param(f"bedrock/mantle/{_ARN}", "bedrock", False, id="mantle"),
        pytest.param(f"bedrock/invoke/{_ARN}", "sagemaker", False, id="another-provider"),
        pytest.param(f"bedrock/invoke/{_MODEL}", "bedrock", False, id="a-model-id"),
    ),
)
def test_a_request_is_priced_by_its_profile_only_on_a_bedrock_invoke_or_converse_profile_arn(
    model: str, provider: str, priced: bool
) -> None:
    pricing: Final = request_profile_pricing(model, provider, {})

    assert (pricing.arn if pricing is not None else None) == (_ARN if priced else None)
