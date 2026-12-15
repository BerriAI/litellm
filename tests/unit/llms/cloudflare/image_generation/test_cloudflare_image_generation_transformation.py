import base64
import traceback
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest

import litellm
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.cloudflare.image_generation import CloudflareImageGenerationConfig
from litellm.types.utils import ImageResponse
from litellm.utils import ProviderConfigManager, get_optional_params_image_gen

MODEL: Final = "@cf/black-forest-labs/flux-1-schnell"
JPEG_BYTES: Final = b"\xff\xd8\xff\xe0 not a real jpeg \xff\xd9"
JPEG_B64: Final = base64.b64encode(JPEG_BYTES).decode("ascii")


def _config() -> CloudflareImageGenerationConfig:
    config: Final = ProviderConfigManager.get_provider_image_generation_config(
        model=MODEL, provider=litellm.LlmProviders.CLOUDFLARE
    )
    assert isinstance(config, CloudflareImageGenerationConfig)
    return config


def _request_body(**call_params: object) -> dict[str, object]:
    config: Final = _config()
    optional_params: Final = get_optional_params_image_gen(
        model=MODEL, custom_llm_provider="cloudflare", provider_config=config, **call_params
    )
    return config.transform_image_generation_request(
        model=MODEL, prompt="a cyberpunk lizard", optional_params=optional_params, litellm_params={}, headers={}
    )


def _transform(response: httpx.Response) -> ImageResponse:
    return _config().transform_image_generation_response(
        model=MODEL,
        raw_response=response,
        model_response=ImageResponse(),
        logging_obj=MagicMock(),
        request_data={},
        optional_params={},
        litellm_params={},
        encoding=None,
    )


@pytest.mark.parametrize(
    ("call_params", "expected_body"),
    [
        ({}, {"prompt": "a cyberpunk lizard"}),
        ({"steps": 4}, {"prompt": "a cyberpunk lizard", "steps": 4}),
        ({"size": "512x768"}, {"prompt": "a cyberpunk lizard", "width": 512, "height": 768}),
        ({"n": 2, "response_format": "b64_json"}, {"prompt": "a cyberpunk lizard"}),
        (
            {"extra_body": {"seed": 7, "guidance": 3.5}, "extra_headers": {"x-trace": "1"}, "num_steps": 10},
            {"prompt": "a cyberpunk lizard", "num_steps": 10, "seed": 7, "guidance": 3.5},
        ),
        (
            {"negative_prompt": "blurry", "guidance": 3.5, "seed": 7, "num_steps": 10},
            {"prompt": "a cyberpunk lizard", "negative_prompt": "blurry", "guidance": 3.5, "seed": 7, "num_steps": 10},
        ),
    ],
)
def test_request_body_carries_only_workers_ai_fields(call_params, expected_body):
    assert _request_body(**call_params) == expected_body


def test_n_is_served_by_one_upstream_request_per_image():
    config: Final = _config()
    optional_params: Final = get_optional_params_image_gen(
        model=MODEL, custom_llm_provider="cloudflare", provider_config=config, n=3
    )
    assert config.get_request_count(MODEL, optional_params) == 3
    assert config.get_request_count(MODEL, {}) == 1


@pytest.mark.parametrize("size", ["large", "1024", "1024x", "x1024", "1024x-1"])
def test_malformed_size_is_rejected_before_calling_cloudflare(size):
    with pytest.raises(ValueError, match="Invalid size"):
        _request_body(size=size)


def test_url_response_format_is_rejected_because_workers_ai_only_returns_base64():
    with pytest.raises(litellm.UnsupportedParamsError):
        _request_body(response_format="url")


@pytest.mark.parametrize(
    "api_base",
    [
        None,
        "https://api.cloudflare.com/client/v4/accounts/acct-123/ai/run",
        "https://api.cloudflare.com/client/v4/accounts/acct-123/ai/run/",
        "https://api.cloudflare.com/client/v4/accounts/acct-123/ai/v1",
    ],
)
def test_url_targets_the_workers_ai_run_endpoint_of_the_model(api_base, monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acct-123")
    url: Final = _config().get_complete_url(
        api_base=api_base, api_key=None, model=MODEL, optional_params={}, litellm_params={}
    )
    assert url == f"https://api.cloudflare.com/client/v4/accounts/acct-123/ai/run/{MODEL}"


def test_missing_account_id_and_api_base_is_reported(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    with pytest.raises(ValueError, match="CLOUDFLARE_ACCOUNT_ID"):
        _config().get_complete_url(api_base=None, api_key=None, model=MODEL, optional_params={}, litellm_params={})


def test_api_key_param_wins_over_environment_and_keeps_caller_headers(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_API_KEY", "from-env")
    config: Final = _config()
    kwargs: Final = {"model": MODEL, "messages": [], "optional_params": {}, "litellm_params": {}}
    assert config.validate_environment(headers={"x-trace": "1"}, api_key="from-param", **kwargs) == {
        "x-trace": "1",
        "Authorization": "Bearer from-param",
    }
    assert config.validate_environment(headers={}, **kwargs) == {"Authorization": "Bearer from-env"}


def test_missing_api_key_is_reported(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="CLOUDFLARE_API_KEY"):
        _config().validate_environment(headers={}, model=MODEL, messages=[], optional_params={}, litellm_params={})


def test_json_envelope_image_is_returned_as_b64_json():
    response: Final = httpx.Response(
        200,
        json={
            "result": {"image": JPEG_B64, "usage": {"neurons": 172.8}},
            "success": True,
            "errors": [],
            "messages": [],
        },
    )
    assert [image.b64_json for image in _transform(response).data] == [JPEG_B64]


def test_binary_image_body_is_base64_encoded():
    response: Final = httpx.Response(200, content=JPEG_BYTES, headers={"content-type": "image/jpeg"})
    assert [image.b64_json for image in _transform(response).data] == [JPEG_B64]


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, json={"result": {}, "success": True, "errors": [], "messages": []}),
        httpx.Response(200, json={"result": {"image": None}, "success": True}),
        httpx.Response(200, content=b"<html>gateway</html>", headers={"content-type": "text/html"}),
    ],
)
def test_response_without_an_image_raises_instead_of_returning_an_empty_result(response):
    with pytest.raises(BaseLLMException, match="returned no image") as raised:
        _transform(response)
    assert raised.value.status_code == 502


def test_response_without_an_image_reports_the_cloudflare_error_text():
    response: Final = httpx.Response(
        200, json={"result": {}, "success": False, "errors": [{"code": 3030, "message": "prompt was flagged"}]}
    )
    with pytest.raises(BaseLLMException, match="prompt was flagged"):
        _transform(response)


@pytest.mark.parametrize(
    "body",
    [
        b'{"result": {"description": "CANARY-REPLY-TEXT',
        b'{"result": {"description": "CANARY-REPLY-TEXT"}, "success": true, "errors": []}',
    ],
)
def test_reply_without_an_image_keeps_the_reply_text_out_of_the_error(body: bytes):
    response: Final = httpx.Response(
        200,
        content=body,
        headers={"content-type": "application/json"},
        request=httpx.Request("POST", "https://example.invalid"),
    )
    with pytest.raises(BaseLLMException, match="returned no image") as raised:
        _transform(response)
    assert raised.value.status_code == 502
    assert "CANARY-REPLY-TEXT" not in str(raised.value)
    assert "CANARY-REPLY-TEXT" not in "".join(traceback.format_exception(raised.value))
