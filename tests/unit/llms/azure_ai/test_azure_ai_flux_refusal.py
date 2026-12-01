import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from functools import partial
from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest
import respx

import litellm
from litellm.llms.azure_ai.image_generation import AzureFoundryFluxImageGenerationConfig
from litellm.llms.openai.image_generation import GPTImageGenerationConfig
from litellm.types.utils import ImageResponse


@pytest.mark.parametrize(
    "generate",
    (partial(asyncio.to_thread, litellm.image_generation), litellm.aimage_generation),
    ids=("sync", "async"),
)
@pytest.mark.parametrize(
    ("reason", "images"),
    (
        ("refusal", []),
        ("refusal", [{"b64_json": "aW1n"}]),
        ("content_filter", []),
        ("content_filtered", []),
        ("Content Moderated", []),
        ("Request Moderated", []),
    ),
)
async def test_flux_refusal_reaches_image_generation_callers(
    generate: Callable[..., Awaitable[object]],
    reason: str,
    images: Sequence[Mapping[str, str]],
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")
    api_base: Final = "https://example.services.ai.azure.com"
    payload: Final = {"data": images, "stop_reason": reason, "request_meta": {"cost": 3.0}}
    respx_mock.post(f"{api_base}/providers/blackforestlabs/v1/flux-2-pro?api-version=preview").respond(
        200, json=payload
    )

    with pytest.raises(litellm.ContentPolicyViolationError, match="refusal") as raised:
        await generate(
            model="azure_ai/flux.2-pro",
            prompt="A photograph",
            api_base=api_base,
            api_key="test-key",
            api_version="preview",
        )

    assert raised.value.llm_provider == "azure_ai"
    assert raised.value.status_code == raised.value.response.status_code == 400
    assert raised.value.response.json() == payload
    assert "api-key" not in raised.value.response.request.headers


@pytest.mark.parametrize(
    ("config", "model", "body"),
    (
        (AzureFoundryFluxImageGenerationConfig(), "flux.2-pro", {"data": []}),
        (AzureFoundryFluxImageGenerationConfig(), "flux.2-pro", {"data": [], "stop_reason": "stop"}),
        (
            AzureFoundryFluxImageGenerationConfig(),
            "flux.2-pro",
            {"data": [{"b64_json": "aW1n"}], "stop_reason": "content_filter"},
        ),
        (GPTImageGenerationConfig(), "gpt-image-1", {"data": [], "stop_reason": "refusal"}),
    ),
)
def test_image_generation_preserves_other_responses(
    config: GPTImageGenerationConfig, model: str, body: Mapping[str, object]
) -> None:
    response: Final = config.transform_image_generation_response(
        model=model,
        raw_response=httpx.Response(200, json=body),
        model_response=ImageResponse(),
        logging_obj=MagicMock(),
        request_data={},
        optional_params={},
        litellm_params={},
        encoding=None,
    )
    assert [image.model_dump(exclude_none=True) for image in response.data or ()] == body["data"]
