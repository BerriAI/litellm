"""Unit tests for Bedrock Amazon Nova Canvas image edit (issue #24267)."""

import base64
import io
from typing import cast
from unittest.mock import Mock

import re

import httpx
import pytest
import respx

import litellm
from litellm.llms.bedrock.image_edit.amazon_nova_canvas_image_edit_transformation import (
    BedrockAmazonNovaCanvasImageEditConfig,
    get_bedrock_image_edit_config_for_model,
)
from litellm.llms.bedrock.image_edit.handler import BedrockImageEdit
from litellm.llms.bedrock.image_edit.stability_transformation import (
    BedrockStabilityImageEditConfig,
)
from litellm.types.images.main import ImageEditOptionalRequestParams
from litellm.types.llms.openai import FileTypes


@pytest.fixture(autouse=True)
def ensure_nova_canvas_image_edit_model_cost_flags(monkeypatch):
    """Routing uses ``supports_nova_canvas_image_edit`` on ``litellm.model_cost``.

    Full ``model_prices_and_context_window.json`` includes these flags, but CI or
    alternate cost maps may omit them—merge minimal entries so tests match production.
    """
    from litellm.litellm_core_utils.model_cost_table import publish

    for key in (
        "amazon.nova-canvas-v1:0",
        "us.amazon.nova-canvas-v1:0",
    ):
        entry = litellm.model_cost.get(key) or {}
        if entry.get("supports_nova_canvas_image_edit") is True:
            continue
        monkeypatch.setitem(
            litellm.model_cost,
            key,
            {
                **entry,
                "litellm_provider": entry.get("litellm_provider", "bedrock"),
                "mode": entry.get("mode", "image_generation"),
                "supports_nova_canvas_image_edit": True,
            },
        )
        publish(litellm.model_cost)

    yield

    publish(litellm.model_cost)


def test_get_config_class_nova_canvas():
    """Nova Canvas model resolves to BedrockAmazonNovaCanvasImageEditConfig."""
    cls = BedrockImageEdit.get_config_class("amazon.nova-canvas-v1:0")
    assert cls is BedrockAmazonNovaCanvasImageEditConfig


def test_get_config_class_us_cross_region_nova_canvas():
    """Cross-region inference id us.amazon.nova-canvas-v1:0 maps via model_prices."""
    cls = BedrockImageEdit.get_config_class("us.amazon.nova-canvas-v1:0")
    assert cls is BedrockAmazonNovaCanvasImageEditConfig


def test_get_config_class_stability_unchanged():
    """Stability edit models still use stability config."""
    cls = BedrockImageEdit.get_config_class(
        "stability.stable-image-inpaint-v1:0",
    )
    assert cls is BedrockStabilityImageEditConfig


def test_provider_config_router_returns_nova_for_canvas():
    """ProviderConfigManager routes Nova Canvas to Nova image-edit config."""
    cfg = get_bedrock_image_edit_config_for_model("amazon.nova-canvas-v1:0")
    assert isinstance(cfg, BedrockAmazonNovaCanvasImageEditConfig)


def test_provider_config_router_returns_stability_for_sd():
    """Non-Nova Bedrock image edit still uses Stability config."""
    cfg = get_bedrock_image_edit_config_for_model(
        "stability.stable-image-inpaint-v1:0",
    )
    assert isinstance(cfg, BedrockStabilityImageEditConfig)


def test_get_bedrock_helper_matches_handler_get_config_class():
    """Handler and get_bedrock_image_edit_config_for_model must agree."""
    for model in (
        "amazon.nova-canvas-v1:0",
        "stability.stable-image-inpaint-v1:0",
    ):
        handler_cls = BedrockImageEdit.get_config_class(model)
        helper_cfg = get_bedrock_image_edit_config_for_model(model)
        assert isinstance(helper_cfg, handler_cls)


def test_get_config_class_unknown_bedrock_image_model_raises():
    with pytest.raises(ValueError, match="Unsupported Bedrock image-edit model"):
        BedrockImageEdit.get_config_class("amazon.titan-image-generator-v1")


def test_get_bedrock_image_edit_config_unknown_raises():
    with pytest.raises(ValueError, match="Unsupported Bedrock image-edit model"):
        get_bedrock_image_edit_config_for_model("amazon.titan-image-generator-v1")


def test_provider_config_manager_bedrock_nova_canvas():
    """ProviderConfigManager.get_provider_image_edit_config matches handler routing."""
    from litellm.utils import ProviderConfigManager

    cfg = ProviderConfigManager.get_provider_image_edit_config(
        "amazon.nova-canvas-v1:0",
        litellm.LlmProviders.BEDROCK,
    )
    assert isinstance(cfg, BedrockAmazonNovaCanvasImageEditConfig)


def test_provider_config_manager_bedrock_stability_inpaint():
    """ProviderConfigManager returns Stability config for Stability edit models."""
    from litellm.utils import ProviderConfigManager

    cfg = ProviderConfigManager.get_provider_image_edit_config(
        "stability.stable-image-inpaint-v1:0",
        litellm.LlmProviders.BEDROCK,
    )
    assert isinstance(cfg, BedrockStabilityImageEditConfig)


def test_provider_config_manager_bedrock_unknown_raises():
    from litellm.utils import ProviderConfigManager

    with pytest.raises(ValueError, match="Unsupported Bedrock image-edit model"):
        ProviderConfigManager.get_provider_image_edit_config(
            "amazon.titan-image-generator-v1",
            litellm.LlmProviders.BEDROCK,
        )


def test_provider_config_manager_bedrock_dispatches_to_nova_transform_outpainting():
    """
    Full dispatch: utils.ProviderConfigManager -> get_bedrock_image_edit_config_for_model
    -> Nova config.transform_image_edit_request (not only direct helper calls).
    """
    from litellm.utils import ProviderConfigManager

    cfg = ProviderConfigManager.get_provider_image_edit_config(
        "amazon.nova-canvas-v1:0",
        litellm.LlmProviders.BEDROCK,
    )
    assert cfg is not None
    img = io.BytesIO(b"scene")
    mask = io.BytesIO(b"mask-bytes")
    body, _ = cfg.transform_image_edit_request(
        model="amazon.nova-canvas-v1:0",
        prompt="expand left",
        image=img,
        image_edit_optional_request_params={
            "taskType": "OUTPAINTING",
            "mask": mask,
        },
        litellm_params={},  # type: ignore[arg-type]
        headers={},
    )
    assert body["taskType"] == "OUTPAINTING"
    assert "maskImage" in body["outPaintingParams"]


def test_transform_request_image_variation_without_mask():
    """No mask -> IMAGE_VARIATION with images + text."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    img = io.BytesIO(b"fake-png")
    body, _ = config.transform_image_edit_request(
        model="amazon.nova-canvas-v1:0",
        prompt="make it warmer",
        image=img,
        image_edit_optional_request_params={},
        litellm_params={},  # type: ignore[arg-type]
        headers={},
    )
    assert body["taskType"] == "IMAGE_VARIATION"
    assert body["imageVariationParams"]["text"] == "make it warmer"
    assert len(body["imageVariationParams"]["images"]) == 1


def test_transform_request_image_pathlike_input(tmp_path):
    """PathLike image input should be read and base64-encoded."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    image_path = tmp_path / "img.bin"
    image_bytes = b"pathlike-image-bytes"
    image_path.write_bytes(image_bytes)

    body, _ = config.transform_image_edit_request(
        model="amazon.nova-canvas-v1:0",
        prompt="pathlike",
        image=image_path,
        image_edit_optional_request_params={},
        litellm_params={},  # type: ignore[arg-type]
        headers={},
    )

    assert body["taskType"] == "IMAGE_VARIATION"
    assert body["imageVariationParams"]["images"][0] == base64.b64encode(image_bytes).decode("utf-8")


def test_transform_request_inpainting_with_mask():
    """Mask present -> INPAINTING with inPaintingParams (AWS field names)."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    main = io.BytesIO(b"img-bytes")
    mask = io.BytesIO(b"mask-bytes")
    body, _ = config.transform_image_edit_request(
        model="amazon.nova-canvas-v1:0",
        prompt="add a hat",
        image=main,
        image_edit_optional_request_params={"mask": mask},
        litellm_params={},  # type: ignore[arg-type]
        headers={},
    )
    assert body["taskType"] == "INPAINTING"
    ip = body["inPaintingParams"]
    assert ip["text"] == "add a hat"
    assert "maskImage" in ip
    assert ip["image"]  # base64


def test_transform_request_explicit_image_variation_with_mask_honors_task_type():
    """Explicit taskType=IMAGE_VARIATION must not be overridden by mask presence."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    main = io.BytesIO(b"img-bytes")
    mask = io.BytesIO(b"mask-bytes")
    body, _ = config.transform_image_edit_request(
        model="amazon.nova-canvas-v1:0",
        prompt="vary style",
        image=main,
        image_edit_optional_request_params={
            "taskType": "IMAGE_VARIATION",
            "mask": mask,
        },
        litellm_params={},  # type: ignore[arg-type]
        headers={},
    )
    assert body["taskType"] == "IMAGE_VARIATION"
    assert "imageVariationParams" in body
    assert body["imageVariationParams"]["text"] == "vary style"
    assert len(body["imageVariationParams"]["images"]) == 1


def test_transform_request_outpainting_with_mask():
    """OUTPAINTING with OpenAI mask -> outPaintingParams.maskImage."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    main = io.BytesIO(b"img")
    mask = io.BytesIO(b"mask")
    body, _ = config.transform_image_edit_request(
        model="amazon.nova-canvas-v1:0",
        prompt="extend the sky",
        image=main,
        image_edit_optional_request_params={
            "taskType": "OUTPAINTING",
            "mask": mask,
        },
        litellm_params={},  # type: ignore[arg-type]
        headers={},
    )
    assert body["taskType"] == "OUTPAINTING"
    assert "maskImage" in body["outPaintingParams"]
    assert body["outPaintingParams"]["text"] == "extend the sky"


def test_transform_request_outpainting_with_mask_prompt():
    """OUTPAINTING with maskPrompt only (no binary mask)."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    img = io.BytesIO(b"img")
    body, _ = config.transform_image_edit_request(
        model="amazon.nova-canvas-v1:0",
        prompt="new background",
        image=img,
        image_edit_optional_request_params={
            "taskType": "OUTPAINTING",
            "maskPrompt": "the area behind the subject",
        },
        litellm_params={},  # type: ignore[arg-type]
        headers={},
    )
    assert body["taskType"] == "OUTPAINTING"
    assert body["outPaintingParams"]["maskPrompt"] == "the area behind the subject"


def test_transform_request_outpainting_prefers_mask_prompt_over_binary_mask():
    """OUTPAINTING chooses maskPrompt over maskImage when both are set (_nova_canvas_task_body)."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    main = io.BytesIO(b"img")
    mask = io.BytesIO(b"mask")
    body, _ = config.transform_image_edit_request(
        model="amazon.nova-canvas-v1:0",
        prompt="extend scene",
        image=main,
        image_edit_optional_request_params={
            "taskType": "OUTPAINTING",
            "mask": mask,
            "maskPrompt": "sky region",
        },
        litellm_params={},  # type: ignore[arg-type]
        headers={},
    )
    assert body["taskType"] == "OUTPAINTING"
    op = body["outPaintingParams"]
    assert op["maskPrompt"] == "sky region"
    assert "maskImage" not in op


def test_transform_request_outpainting_with_out_painting_mode():
    """OUTPAINTING forwards outPaintingMode into outPaintingParams."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    img = io.BytesIO(b"img")
    mask = io.BytesIO(b"m")
    body, _ = config.transform_image_edit_request(
        model="amazon.nova-canvas-v1:0",
        prompt="widen",
        image=img,
        image_edit_optional_request_params={
            "taskType": "OUTPAINTING",
            "mask": mask,
            "outPaintingMode": "PRECISE",
        },
        litellm_params={},  # type: ignore[arg-type]
        headers={},
    )
    assert body["taskType"] == "OUTPAINTING"
    assert body["outPaintingParams"]["outPaintingMode"] == "PRECISE"


def test_get_supported_openai_params_includes_outpainting_fields():
    """Documented OUTPAINTING-related optional params are advertised for routing/UI."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    supported = config.get_supported_openai_params("amazon.nova-canvas-v1:0")
    assert "taskType" in supported
    assert "maskPrompt" in supported
    assert "outPaintingMode" in supported
    assert "mask" in supported


@pytest.mark.parametrize(
    ("image", "prompt", "optional_params", "expected_message"),
    [
        (None, "edit", {}, "requires an image input"),
        (("in.png", b"img"), "edit", {}, "does not support tuple FileTypes"),
        (b"img", "extend", {"taskType": "OUTPAINTING"}, "OUTPAINTING requires either a mask image or a mask prompt"),
        (b"img", "fix it", {"taskType": "INPAINTING"}, "INPAINTING requires either maskPrompt or maskImage"),
        (b"img", "x", {"taskType": "TEXT_IMAGE"}, "Unsupported Amazon Nova Canvas taskType"),
        (b"img", "", {"taskType": "INPAINTING", "maskPrompt": "the sky"}, "INPAINTING requires a text prompt"),
        (b"img", None, {"taskType": "OUTPAINTING", "maskPrompt": "the sky"}, "OUTPAINTING requires a text prompt"),
    ],
    ids=[
        "missing_image",
        "tuple_image",
        "outpainting_without_mask",
        "inpainting_without_mask",
        "unknown_task_type",
        "inpainting_without_prompt",
        "outpainting_without_prompt",
    ],
)
def test_image_edit_rejects_invalid_request_with_bad_request_error(
    image: FileTypes | None,
    prompt: str | None,
    optional_params: dict[str, str],
    expected_message: str,
) -> None:
    with respx.mock(assert_all_called=False) as bedrock:
        invoke = bedrock.post(url__regex=r"https://bedrock-runtime\..*").mock(return_value=httpx.Response(500))
        with pytest.raises(litellm.BadRequestError, match=re.escape(expected_message)) as exc_info:
            litellm.image_edit(
                model="bedrock/amazon.nova-canvas-v1:0",
                image=image,
                prompt=prompt,
                aws_access_key_id="<AWS_ACCESS_KEY_ID>",
                aws_secret_access_key="<AWS_SECRET_ACCESS_KEY>",
                aws_region_name="us-east-1",
                **optional_params,
            )

    assert exc_info.value.status_code == 400
    assert exc_info.value.llm_provider == "bedrock"
    assert invoke.call_count == 0, "an invalid request must be rejected before Bedrock is called"


def test_transform_request_background_removal():
    """taskType BACKGROUND_REMOVAL builds minimal body."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    img = io.BytesIO(b"x")
    body, _ = config.transform_image_edit_request(
        model="amazon.nova-canvas-v1:0",
        prompt="ignored",
        image=img,
        image_edit_optional_request_params={"taskType": "BACKGROUND_REMOVAL"},
        litellm_params={},  # type: ignore[arg-type]
        headers={},
    )
    assert body["taskType"] == "BACKGROUND_REMOVAL"
    assert "image" in body["backgroundRemovalParams"]


def test_transform_request_background_removal_omits_image_generation_config():
    """AWS Nova Canvas does not allow imageGenerationConfig on BACKGROUND_REMOVAL."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    img = io.BytesIO(b"x")
    body, _ = config.transform_image_edit_request(
        model="amazon.nova-canvas-v1:0",
        prompt="ignored",
        image=img,
        image_edit_optional_request_params={
            "taskType": "BACKGROUND_REMOVAL",
            "size": "512x512",
            "seed": 42,
            "quality": "standard",
            "cfgScale": 7.5,
            "n": 2,
        },
        litellm_params={},  # type: ignore[arg-type]
        headers={},
    )
    assert body["taskType"] == "BACKGROUND_REMOVAL"
    assert "imageGenerationConfig" not in body


def test_transform_request_image_variation_includes_image_generation_config():
    """Non-BACKGROUND_REMOVAL tasks may include imageGenerationConfig when params are set."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    img = io.BytesIO(b"x")
    body, _ = config.transform_image_edit_request(
        model="amazon.nova-canvas-v1:0",
        prompt="warm",
        image=img,
        image_edit_optional_request_params={"size": "1024x1024", "seed": 1},
        litellm_params={},  # type: ignore[arg-type]
        headers={},
    )
    assert body["taskType"] == "IMAGE_VARIATION"
    assert "imageGenerationConfig" in body
    assert body["imageGenerationConfig"]["width"] == 1024
    assert body["imageGenerationConfig"]["height"] == 1024
    assert body["imageGenerationConfig"]["seed"] == 1


def test_map_openai_params_unknown_quality_not_silently_dropped():
    """Non-Nova quality strings (e.g. OpenAI 'auto') must remain for downstream handling."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    mapped = config.map_openai_params(
        cast(ImageEditOptionalRequestParams, {"quality": "auto"}),
        model="amazon.nova-canvas-v1:0",
        drop_params=False,
    )
    assert mapped.get("quality") == "auto"


def test_transform_request_unknown_quality_reaches_image_generation_config():
    """Unknown quality after map_openai_params is forwarded so callers are not silently ignored."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    img = io.BytesIO(b"x")
    op = config.map_openai_params(
        cast(ImageEditOptionalRequestParams, {"quality": "auto"}),
        model="amazon.nova-canvas-v1:0",
        drop_params=False,
    )
    body, _ = config.transform_image_edit_request(
        model="amazon.nova-canvas-v1:0",
        prompt="x",
        image=img,
        image_edit_optional_request_params=op,
        litellm_params={},  # type: ignore[arg-type]
        headers={},
    )
    assert body["imageGenerationConfig"]["quality"] == "auto"


def test_transform_response_to_openai_format():
    """Response maps images[] to ImageResponse.data b64_json."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    resp = httpx.Response(
        200,
        json={"images": ["YmFzZTY0X2E=", "YmFzZTY0X2I="]},
    )
    model_response = config.transform_image_edit_response(
        model="amazon.nova-canvas-v1:0",
        raw_response=resp,
        logging_obj=None,  # type: ignore[arg-type]
    )
    assert model_response.data is not None
    assert len(model_response.data) == 2
    assert model_response.data[0].b64_json == "YmFzZTY0X2E="


def test_transform_response_non_200_raises():
    """HTTP 4xx/5xx with JSON body surfaces a structured error."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    resp = httpx.Response(
        400,
        json={"message": "ValidationException: invalid input"},
    )
    with pytest.raises(Exception, match="Nova Canvas image edit error"):
        config.transform_image_edit_response(
            model="amazon.nova-canvas-v1:0",
            raw_response=resp,
            logging_obj=None,  # type: ignore[arg-type]
        )


def test_transform_response_errors_field_raises():
    """Align with Bedrock Stability: top-level ``errors`` in body."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    resp = httpx.Response(
        200,
        json={"errors": ["upstream failure"]},
    )
    with pytest.raises(Exception, match="Nova Canvas image edit error"):
        config.transform_image_edit_response(
            model="amazon.nova-canvas-v1:0",
            raw_response=resp,
            logging_obj=None,  # type: ignore[arg-type]
        )


def test_transform_response_allows_errors_field_with_images():
    """Do not treat ``errors`` as fatal when ``images`` is present."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    resp = httpx.Response(
        200,
        json={"errors": ["non-fatal warning"], "images": ["YmFzZTY0X2E="]},
    )
    model_response = config.transform_image_edit_response(
        model="amazon.nova-canvas-v1:0",
        raw_response=resp,
        logging_obj=None,  # type: ignore[arg-type]
    )
    assert model_response.data is not None
    assert len(model_response.data) == 1
    assert model_response.data[0].b64_json == "YmFzZTY0X2E="


def test_transform_response_message_or_error_field_raises():
    """API-level error payload when there are no images (status 200)."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    resp = httpx.Response(
        200,
        json={"message": "ValidationException: task rejected"},
    )
    with pytest.raises(Exception, match="Nova Canvas image edit error"):
        config.transform_image_edit_response(
            model="amazon.nova-canvas-v1:0",
            raw_response=resp,
            logging_obj=None,  # type: ignore[arg-type]
        )


def test_transform_response_allows_informational_message_with_images():
    """Do not treat ``message`` as fatal when ``images`` is present (SDK wrappers)."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    resp = httpx.Response(
        200,
        json={
            "message": "ok",
            "images": ["YmFzZTY0X2E="],
        },
    )
    model_response = config.transform_image_edit_response(
        model="amazon.nova-canvas-v1:0",
        raw_response=resp,
        logging_obj=None,  # type: ignore[arg-type]
    )
    assert model_response.data is not None
    assert len(model_response.data) == 1
    assert model_response.data[0].b64_json == "YmFzZTY0X2E="


def test_transform_response_content_filtered_via_error_field():
    """AWS Nova Canvas signals failures (e.g. content filter) via top-level ``error``, not ``finish_reasons``."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    resp = httpx.Response(
        200,
        json={"images": [], "error": "CONTENT_FILTERED"},
    )
    with pytest.raises(Exception, match="Nova Canvas image edit error"):
        config.transform_image_edit_response(
            model="amazon.nova-canvas-v1:0",
            raw_response=resp,
            logging_obj=None,  # type: ignore[arg-type]
        )


def test_transform_response_empty_images_without_error_raises():
    """200 with empty ``images`` and no error fields must not return silent empty ImageResponse."""
    config = BedrockAmazonNovaCanvasImageEditConfig()
    resp = httpx.Response(200, json={"images": []})
    with pytest.raises(Exception, match="returned no images"):
        config.transform_image_edit_response(
            model="amazon.nova-canvas-v1:0",
            raw_response=resp,
            logging_obj=None,  # type: ignore[arg-type]
        )


def test_prepare_request_bearer_token_never_runs_the_sigv4_credential_chain(monkeypatch):
    """The deployment's AWS profile does not exist, so resolving SigV4 credentials
    raises; a bearer-token deployment must still sign the request with the
    bearer token alone."""
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "env-bearer-token-12345")

    request = BedrockImageEdit()._prepare_request(
        model="amazon.nova-canvas-v1:0",
        image=[io.BytesIO(b"fake-png")],
        prompt="make it warmer",
        optional_params={"aws_region_name": "us-west-2", "aws_profile_name": "litellm-no-such-aws-profile"},
        api_base=None,
        extra_headers=None,
        logging_obj=Mock(),
        api_key=None,
    )

    assert request.prepped.headers["Authorization"] == "Bearer env-bearer-token-12345"


@pytest.mark.respx(assert_all_called=True)
def test_image_edit_goes_to_the_model_id_arn_region_over_the_model_path_region(
    respx_mock: respx.Router, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AWS_BEDROCK_RUNTIME_ENDPOINT", raising=False)
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    route = respx_mock.post(
        re.compile(r"https://bedrock-runtime\.us-east-1\.amazonaws\.com/model/arn%3Aaws%3Abedrock%3Aus-east-1%3A[^/]+/invoke")
    ).mock(return_value=httpx.Response(200, json={"images": ["aW1hZ2U="]}))

    response = litellm.image_edit(
        model="bedrock/us-west-2/amazon.nova-canvas-v1:0",
        image=io.BytesIO(b"img-bytes"),
        prompt="Add a lighthouse",
        model_id="arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123",
        aws_access_key_id="<AWS_ACCESS_KEY_ID>",
        aws_secret_access_key="<AWS_SECRET_ACCESS_KEY>",
    )

    assert response.data[0].b64_json == "aW1hZ2U="
    assert "/us-east-1/bedrock/aws4_request" in route.calls[0].request.headers["authorization"]
