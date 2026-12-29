import base64
import io
import re
from datetime import datetime
from typing import Final
from unittest.mock import Mock

import httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.bedrock.common_utils import BedrockError
from litellm.llms.bedrock.image_edit.handler import BedrockImageEdit
from litellm.llms.bedrock.image_edit.stability_transformation import BedrockStabilityImageEditConfig
from litellm.types.utils import ImageResponse
from tests.unit.conftest import in_operator_error

INPAINT_MODEL: Final = "stability.stable-image-inpaint-v1:0"


def test_transform_image_edit_request_returns_the_json_body_and_no_files():
    request = BedrockStabilityImageEditConfig().transform_image_edit_request(
        model="stability.stable-image-inpaint-v1:0",
        prompt="add a red hat",
        image=b"\x89PNG-bytes",
        image_edit_optional_request_params={},
        litellm_params={},
        headers={},
    )

    assert request == ({"output_format": "png", "prompt": "add a red hat", "image": "iVBORy1ieXRlcw=="}, {})


class _OneWayStream(io.BytesIO):
    def seekable(self) -> bool:
        return False

    def seek(self, offset: int, whence: int = 0, /) -> int:
        raise io.UnsupportedOperation("seek")


def _sent_images(image: io.BytesIO, mask: io.BytesIO) -> tuple[object, object]:
    body, _ = BedrockStabilityImageEditConfig().transform_image_edit_request(
        model=INPAINT_MODEL,
        prompt="add a red hat",
        image=image,
        image_edit_optional_request_params={"mask": mask},
        litellm_params={},
        headers={},
    )
    return body["image"], body["mask"]


def test_transform_image_edit_request_sends_the_whole_image_and_mask_again_on_a_retry():
    image: Final = io.BytesIO(b"image-bytes")
    mask: Final = io.BytesIO(b"mask-bytes")
    expected: Final = (base64.b64encode(b"image-bytes").decode(), base64.b64encode(b"mask-bytes").decode())

    assert _sent_images(image, mask) == expected
    assert _sent_images(image, mask) == expected


def test_transform_image_edit_request_reads_a_stream_that_cannot_be_rewound():
    assert _sent_images(_OneWayStream(b"image-bytes"), _OneWayStream(b"mask-bytes")) == (
        base64.b64encode(b"image-bytes").decode(),
        base64.b64encode(b"mask-bytes").decode(),
    )


def _edit_response(body: object) -> ImageResponse:
    return BedrockStabilityImageEditConfig().transform_image_edit_response(
        model=INPAINT_MODEL,
        raw_response=httpx.Response(200, json=body),
        logging_obj=Logging(
            model=INPAINT_MODEL,
            messages=[],
            stream=False,
            call_type="image_edit",
            start_time=datetime(2026, 1, 1),
            litellm_call_id="stability-edit-call",
            function_id="stability-edit-function",
        ),
    )


@pytest.mark.usefixtures("local_model_cost_map")
def test_transform_image_edit_response_returns_every_non_empty_image_in_order():
    response = _edit_response({"images": ["aW1hZ2Ux", "", "aW1hZ2Uy"], "finish_reasons": [None], "seeds": [7]})

    assert [(image.b64_json, image.url) for image in response.data] == [("aW1hZ2Ux", None), ("aW1hZ2Uy", None)]


@pytest.mark.parametrize(
    ("body", "status_code", "message"),
    [
        ({"errors": ["prompt was flagged"]}, 200, "Bedrock Stability error: ['prompt was flagged']"),
        (
            {"images": [], "finish_reasons": ["Filter reason: prompt"]},
            400,
            "Bedrock Stability error: Filter reason: prompt",
        ),
    ],
)
def test_transform_image_edit_response_raises_the_error_bedrock_reports(body: object, status_code: int, message: str):
    with pytest.raises(BedrockError) as error:
        _edit_response(body)

    assert (error.value.status_code, error.value.message) == (status_code, message)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (5, in_operator_error(5)),
        ({"finish_reasons": 5}, "'int' object is not subscriptable"),
    ],
)
def test_transform_image_edit_response_rejects_a_scalar_where_bedrock_sends_a_container(body: object, message: str):
    with pytest.raises(TypeError, match=re.escape(message)):
        _edit_response(body)


def test_prepare_request_bearer_token_never_runs_the_sigv4_credential_chain(monkeypatch: pytest.MonkeyPatch):
    """The deployment's AWS profile does not exist, so resolving SigV4 credentials
    raises; a bearer-token deployment must still sign the request with the
    bearer token alone."""
    bearer_token: Final = "-".join(["bearer", "value", "from", "env"])
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", bearer_token)

    request = BedrockImageEdit()._prepare_request(
        model=INPAINT_MODEL,
        image=[io.BytesIO(b"fake-png")],
        prompt="make it warmer",
        optional_params={"aws_region_name": "us-west-2", "aws_profile_name": "litellm-no-such-aws-profile"},
        api_base=None,
        extra_headers=None,
        logging_obj=Mock(),
        api_key=None,
    )

    assert request.prepped.headers["Authorization"] == f"Bearer {bearer_token}"


@pytest.mark.respx(assert_all_called=True)
def test_image_edit_goes_to_the_model_id_arn_region_over_the_model_path_region(
    respx_mock: respx.Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    route = respx_mock.post(
        re.compile(
            r"https://bedrock-runtime\.us-east-1\.amazonaws\.com/model/arn%3Aaws%3Abedrock%3Aus-east-1%3A[^/]+/invoke"
        )
    ).mock(return_value=httpx.Response(200, json={"images": ["aW1hZ2U="]}))

    response = litellm.image_edit(
        model=f"bedrock/us-west-2/{INPAINT_MODEL}",
        image=io.BytesIO(b"img-bytes"),
        prompt="Add a lighthouse",
        model_id="arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123",
        aws_access_key_id="<AWS_ACCESS_KEY_ID>",
        aws_secret_access_key="<AWS_SECRET_ACCESS_KEY>",
    )

    assert response.data[0].b64_json == "aW1hZ2U="
    assert "/us-east-1/bedrock/aws4_request" in route.calls[0].request.headers["authorization"]
