import re
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx

import litellm
from litellm.llms.bedrock.image_generation.image_handler import BedrockImageGeneration


def test_bedrock_image_prepare_request_with_arn() -> None:
    """Test that ARN model identifiers are correctly URL-encoded in the request endpoint."""
    dummy_arn = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abcdefghi123"

    image_generation = BedrockImageGeneration()

    with (
        patch(
            "litellm.llms.bedrock.image_generation.image_handler.BedrockImageGeneration."
            "_get_boto_credentials_from_optional_params"
        ),
        patch(
            "litellm.llms.bedrock.image_generation.image_handler.BedrockImageGeneration.get_request_headers"
        ),
    ):
        request = image_generation._prepare_request(
            model="amazon.nova-canvas-v1:0",
            prompt="A cute baby sea otter",
            optional_params={
                "model_id": dummy_arn,
            },
            api_base="https://bedrock-runtime.test.com",
            extra_headers=None,
            api_key=None,
            logging_obj=MagicMock(),
        )

    assert (
        request.endpoint_url
        == "https://bedrock-runtime.test.com/model/arn%3Aaws%3Abedrock%3Aus-east-1%3A123456789012"
        "%3Aapplication-inference-profile%2Fabcdefghi123/invoke"
    )


def test_bedrock_image_prepare_request_without_arn() -> None:
    """Test that regular model identifiers are used directly in the request endpoint."""
    image_generation = BedrockImageGeneration()

    with (
        patch(
            "litellm.llms.bedrock.image_generation.image_handler.BedrockImageGeneration."
            "_get_boto_credentials_from_optional_params"
        ),
        patch(
            "litellm.llms.bedrock.image_generation.image_handler.BedrockImageGeneration.get_request_headers"
        ),
    ):
        request = image_generation._prepare_request(
            model="amazon.nova-canvas-v1:0",
            prompt="A cute baby sea otter",
            optional_params={},
            api_base="https://bedrock-runtime.test.com",
            extra_headers=None,
            api_key=None,
            logging_obj=MagicMock(),
        )

    assert (
        request.endpoint_url
        == "https://bedrock-runtime.test.com/model/amazon.nova-canvas-v1:0/invoke"
    )


@pytest.mark.respx(assert_all_called=True)
def test_image_generation_goes_to_the_model_id_arn_region_over_the_model_path_region(
    respx_mock: respx.Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    route = respx_mock.post(
        re.compile(r"https://bedrock-runtime\.us-east-1\.amazonaws\.com/model/arn%3Aaws%3Abedrock%3Aus-east-1%3A[^/]+/invoke")
    ).mock(return_value=httpx.Response(200, json={"images": ["aW1hZ2U="]}))

    response = litellm.image_generation(
        model="bedrock/us-west-2/amazon.nova-canvas-v1:0",
        prompt="A lighthouse",
        model_id="arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123",
        aws_access_key_id="<AWS_ACCESS_KEY_ID>",
        aws_secret_access_key="<AWS_SECRET_ACCESS_KEY>",
    )

    assert response.data[0].b64_json == "aW1hZ2U="
    assert "/us-east-1/bedrock/aws4_request" in route.calls[0].request.headers["authorization"]
