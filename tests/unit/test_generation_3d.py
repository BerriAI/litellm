import asyncio
import json
import time
from asyncio import FIRST_COMPLETED, Event, Semaphore, create_task, gather, wait
from base64 import urlsafe_b64decode
from collections.abc import Callable
from datetime import datetime, timezone, tzinfo
from io import BytesIO
from secrets import token_urlsafe
from typing import Final, Literal
from zipfile import ZIP_DEFLATED, ZIP_LZMA, ZipFile

import httpx
import pytest
import respx
from fastapi import HTTPException, Request, Response

import litellm
from litellm.caching.llm_caching_handler import LLMClientCache
from litellm.cost.generation_3d import generation_3d_cost
from litellm.exceptions import APIError, BadRequestError, RateLimitError
from litellm.generation_3d import aget_3d_generation_content
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.batch_utils import ChargeOnceJob, charged_3d_generation_id, job_to_charge_once
from litellm.llms import get_guardrail_translation_mapping
from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite
from litellm.llms.volcengine import generation_3d
from litellm.proxy import generation_3d_endpoints, proxy_server
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.generation_3d_endpoints import (
    Create3DRequest,
    create_generation,
    dispatch_3d,
    get_generation_content,
)
from litellm.proxy.route_llm_request import request_logging_obj
from litellm.proxy.spend_tracking.spend_tracking_utils import get_spend_logs_id
from litellm.router import Router
from litellm.types.generation_3d import (
    GENERATION_3D_SETTLEMENT_ID,
    Detail3D,
    Generation3D,
    Generation3DId,
    Generation3DUsage,
    OutputFormat3D,
)
from litellm.types.utils import CallTypes, GenericGuardrailAPIInputs

_MODEL: Final = "doubao-seed3d-2-0-260328"
_HITEM3D: Final = "hitem3d-2-0-251223"
_HYPER3D: Final = "hyper3d-gen2-260112"
_IMAGE: Final = "https://example.com/product.png"
_TASKS_URL: Final = "https://ark.cn-beijing.volces.com/api/v3/contents/generations/tasks"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "host", "output_format", "detail", "image"),
    [
        ("volcengine", "ark.cn-beijing.volces.com", "glb", "low", _IMAGE),
        ("volcengine", "ark.cn-beijing.volces.com", "usdz", "high", "data:image/png;base64,AA=="),
        ("byteplus", "ark.ap-southeast.bytepluses.com", "obj", "medium", _IMAGE),
        ("byteplus", "ark.ap-southeast.bytepluses.com", "usd", "low", _IMAGE),
    ],
)
async def test_create_forwards_unified_options(
    provider: str, host: str, output_format: OutputFormat3D, detail: Detail3D, image: str
) -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == f"https://{host}/api/v3/contents/generations/tasks"
        assert request.headers["authorization"] == "Bearer <API_KEY>"
        assert json.loads(request.content) == {
            "model": _MODEL,
            "content": [{"type": "image_url", "image_url": {"url": image}}],
            "file_format": output_format,
            "subdivision_level": detail,
            "extra_option": True,
        }
        return httpx.Response(200, json={"id": "task-1"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        result: Final = await litellm.acreate_3d_generation(
            f"{provider}/{_MODEL}",
            image=image,
            output_format=output_format,
            detail=detail,
            client=client,
            api_key="<API_KEY>",
            extra_option=True,
        )
    decoded: Final = Generation3DId.decode(result.id)
    assert (decoded.upstream_id, decoded.provider, decoded.model, decoded.output_format) == (
        "task-1",
        provider,
        _MODEL,
        output_format,
    )
    assert result.model_dump() == {
        "id": result.id,
        "object": "3d.generation",
        "status": "queued",
        "model": f"{provider}/{_MODEL}",
        "output_format": output_format,
        "created_at": decoded.created_at,
        "error": None,
        "usage": None,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "host", "output_format", "detail", "options", "command"),
    [
        (
            "volcengine",
            "ark.cn-beijing.volces.com",
            "glb",
            "low",
            {},
            "--resolution 1536 --request_type 3 --ff 2 --face 100000",
        ),
        (
            "volcengine",
            "ark.cn-beijing.volces.com",
            "obj",
            "medium",
            {"request_type": 1},
            "--resolution 1536 --request_type 1 --ff 1 --face 500000",
        ),
        (
            "byteplus",
            "ark.ap-southeast.bytepluses.com",
            "stl",
            "high",
            {"resolution": "1536pro", "request_type": 1},
            "--resolution 1536pro --request_type 1 --ff 3 --face 1000000",
        ),
        (
            "byteplus",
            "ark.ap-southeast.bytepluses.com",
            "fbx",
            "low",
            {"resolution": "1536pro", "face": 2_000_000},
            "--resolution 1536pro --request_type 3 --ff 4 --face 2000000",
        ),
        (
            "volcengine",
            "ark.cn-beijing.volces.com",
            "usdz",
            "high",
            {"resolution": 1536, "face": 100_000},
            "--resolution 1536 --request_type 3 --ff 5 --face 100000",
        ),
    ],
)
async def test_hitem3d_create_sends_unified_options_as_a_text_command(
    provider: str, host: str, output_format: OutputFormat3D, detail: Detail3D, options: dict[str, object], command: str
) -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == f"https://{host}/api/v3/contents/generations/tasks"
        assert json.loads(request.content) == {
            "model": _HITEM3D,
            "content": [{"type": "text", "text": command}, {"type": "image_url", "image_url": {"url": _IMAGE}}],
            "callback_url": "https://example.com/hook",
        }
        return httpx.Response(200, json={"id": "task-1"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        result: Final = await litellm.acreate_3d_generation(
            f"{provider}/{_HITEM3D}",
            image=_IMAGE,
            output_format=output_format,
            detail=detail,
            client=client,
            api_key="<API_KEY>",
            callback_url="https://example.com/hook",
            **options,
        )
    decoded: Final = Generation3DId.decode(result.id)
    assert (decoded.upstream_id, decoded.provider, decoded.model, decoded.output_format, result.status) == (
        "task-1",
        provider,
        _HITEM3D,
        output_format,
        "queued",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"output_format": "usd"}, "output_format"),
        ({"prompt": "a lamp"}, "text prompt"),
        ({"image": "data:image/png;base64,AA=="}, "image URL"),
        ({"face": 99_999}, "face 100000 to 2000000"),
        ({"face": 2_000_001}, "face 100000 to 2000000"),
        ({"face": "100000 --ff 1"}, "face 100000 to 2000000"),
        ({"resolution": "2048"}, "resolution 1536 or 1536pro"),
        ({"resolution": "1536 --face 1"}, "resolution 1536 or 1536pro"),
        ({"resolution": ["1536 --face 1"]}, "resolution 1536 or 1536pro"),
        ({"resolution": {"value": "1536 --face 1"}}, "resolution 1536 or 1536pro"),
        ({"request_type": [1, "--ff 1"]}, "request_type 1 or 3"),
        ({"face": ["100000 --ff 1"]}, "face 100000 to 2000000"),
        ({"request_type": 2}, "request_type 1 or 3"),
        ({"ff": 1}, "unified 3D fields"),
        ({"fileformat": 1}, "unified 3D fields"),
        ({"content": []}, "unified 3D fields"),
        ({"multi_images_bit": "1010"}, "unified 3D fields"),
    ],
)
async def test_hitem3d_rejects_options_it_cannot_send_before_credentials(
    options: dict[str, object], message: str
) -> None:
    with pytest.raises(BadRequestError, match=message):
        await litellm.acreate_3d_generation(f"volcengine/{_HITEM3D}", **{"image": _IMAGE, **options})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "row", "hitem3d_commands"),
    [
        ("future-3d-model", {"provider_specific_entry": {"ark_3d_hitem3d_commands": 1}}, True),
        ("hitem3d-renamed", {"mode": "3d_generation"}, False),
        ("hitem3d-unmapped", None, True),
        ("seed3d-unmapped", None, False),
    ],
    ids=["flagged_row", "unflagged_row_ignores_name", "unmapped_hitem3d_name", "unmapped_other_name"],
)
async def test_cost_map_flag_selects_the_hitem3d_request_before_the_model_name(
    monkeypatch: pytest.MonkeyPatch, model: str, row: dict[str, object] | None, hitem3d_commands: bool
) -> None:
    if row is not None:
        monkeypatch.setitem(litellm.model_cost, f"volcengine/{model}", row)

    def upstream(request: httpx.Request) -> httpx.Response:
        text: Final = "".join(part.get("text", "") for part in json.loads(request.content)["content"])
        assert ("--request_type" in text) is hitem3d_commands
        return httpx.Response(200, json={"id": "task-1"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        result: Final = await litellm.acreate_3d_generation(
            f"volcengine/{model}", image=_IMAGE, client=client, api_key="<API_KEY>"
        )

    assert result.status == "queued"


def test_hitem3d_tiers_are_priced_from_the_tokens_ark_reports() -> None:
    def cost(provider: str, tokens: int) -> float | None:
        return generation_3d_cost(
            Generation3D(
                id=_job(),
                model=f"{provider}/{_HITEM3D}",
                status="completed",
                output_format="glb",
                created_at=100,
                usage=Generation3DUsage(completion_tokens=tokens, total_tokens=tokens),
            ),
            "aget_3d_generation",
        )

    # Tier tokens and prices from https://ark.volcengine.com/region:cn-beijing/docs/model-pricing (2026-12-08).
    # The cost map converts CNY at 7.0 per USD, as its other volcengine rows do.
    assert [cost("volcengine", tokens) for tokens in (72_500, 126_875, 108_750, 163_125)] == pytest.approx(
        [5.80 / 7, 10.15 / 7, 8.70 / 7, 13.05 / 7]
    )
    # Tier tokens and prices from https://docs.byteplus.com/en/docs/modelark/model-pricing (2026-12-08).
    assert [cost("byteplus", tokens) for tokens in (40_000, 70_000, 60_000, 90_000)] == pytest.approx(
        [0.80, 1.40, 1.20, 1.80]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "host", "unified", "options", "body"),
    [
        (
            "volcengine",
            "ark.cn-beijing.volces.com",
            {"prompt": "A small wooden chair"},
            {},
            {"content": [{"type": "text", "text": "A small wooden chair --fileformat glb --subdivisionlevel medium"}]},
        ),
        (
            "byteplus",
            "ark.ap-southeast.bytepluses.com",
            {"image": _IMAGE, "output_format": "stl", "detail": "high"},
            {},
            {
                "content": [
                    {"type": "text", "text": "--fileformat stl --subdivisionlevel high"},
                    {"type": "image_url", "image_url": {"url": _IMAGE}},
                ]
            },
        ),
        (
            "volcengine",
            "ark.cn-beijing.volces.com",
            {"image": "data:image/png;base64,AA==", "prompt": "A robot", "output_format": "fbx", "detail": "low"},
            {
                "material": "None",
                "mesh_mode": "Raw",
                "quality_override": 5000,
                "hd_texture": True,
                "bbox_condition": [100, 80, 60],
                "seed": 7,
                "callback_url": "https://example.com/hook",
            },
            {
                "content": [
                    {
                        "type": "text",
                        "text": "A robot --fileformat fbx --subdivisionlevel low --material None --mesh_mode Raw"
                        " --quality_override 5000 --hd_texture true --bbox_condition [100,80,60]",
                    },
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                ],
                "seed": 7,
                "callback_url": "https://example.com/hook",
            },
        ),
    ],
    ids=["text_only", "image_only", "image_prompt_and_provider_options"],
)
async def test_hyper3d_create_sends_unified_fields_as_text_commands(
    provider: str, host: str, unified: dict[str, str], options: dict[str, object], body: dict[str, object]
) -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == f"https://{host}/api/v3/contents/generations/tasks"
        assert json.loads(request.content) == {"model": _HYPER3D, **body}
        return httpx.Response(200, json={"id": "task-1"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        result: Final = await litellm.acreate_3d_generation(
            f"{provider}/{_HYPER3D}", client=client, api_key="<API_KEY>", **unified, **options
        )
    decoded: Final = Generation3DId.decode(result.id)
    assert (decoded.upstream_id, decoded.model, decoded.output_format) == (
        "task-1",
        _HYPER3D,
        unified.get("output_format", "glb"),
    )
    assert (result.status, result.model) == ("queued", f"{provider}/{_HYPER3D}")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({}, "image, a text prompt, or both"),
        ({"prompt": ""}, "image, a text prompt, or both"),
        ({"prompt": "A chair --fileformat obj"}, "provider options"),
        ({"prompt": "A chair", "output_format": "usd"}, "output_format"),
        ({"prompt": "A chair", "image": "http://example.com/chair.png"}, "https URL"),
        ({"prompt": "A chair", "fileformat": "obj"}, "unified 3D fields"),
        ({"prompt": "A chair", "mesh_mode": "Raw --fileformat obj"}, "cannot contain -- commands"),
        ({"prompt": "A chair", "addons": ["HighPack --fileformat obj"]}, "cannot contain -- commands"),
        ({"prompt": "A chair", "material": {"kind": "PBR --subdivisionlevel low"}}, "cannot contain -- commands"),
        ({"prompt": "A chair", "sl": "high"}, "unified 3D fields"),
        ({"prompt": "A chair", "content": []}, "unified 3D fields"),
    ],
)
async def test_hyper3d_rejects_requests_ark_would_misread_before_credentials(
    options: dict[str, object], message: str
) -> None:
    with pytest.raises(BadRequestError, match=message):
        await litellm.acreate_3d_generation(f"volcengine/{_HYPER3D}", **options)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "row", "text_commands"),
    [
        ("future-3d-model", {"provider_specific_entry": {"ark_3d_text_commands": 1}}, True),
        ("hyper3d-renamed", {"mode": "3d_generation"}, False),
        ("hyper3d-unmapped", None, True),
        ("seed3d-unmapped", None, False),
    ],
    ids=["flagged_row", "unflagged_row_ignores_name", "unmapped_hyper3d_name", "unmapped_other_name"],
)
async def test_cost_map_flag_selects_the_text_command_request_before_the_model_name(
    monkeypatch: pytest.MonkeyPatch, model: str, row: dict[str, object] | None, text_commands: bool
) -> None:
    if row is not None:
        monkeypatch.setitem(litellm.model_cost, f"volcengine/{model}", row)

    def upstream(request: httpx.Request) -> httpx.Response:
        body: Final = json.loads(request.content)
        assert ("file_format" not in body) is text_commands
        assert (body["content"][0]["type"] == "text") is text_commands
        return httpx.Response(200, json={"id": "task-1"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        result: Final = await litellm.acreate_3d_generation(
            f"volcengine/{model}", image=_IMAGE, client=client, api_key="<API_KEY>"
        )
    assert result.status == "queued"


@pytest.mark.parametrize("provider", ["volcengine", "byteplus"])
def test_hyper3d_completed_task_is_priced_from_the_bundled_cost_map(provider: str) -> None:
    model: Final = f"{provider}/{_HYPER3D}"
    rate: Final = litellm.model_cost[model]["output_cost_per_token"]
    result: Final = Generation3D(
        id="generation",
        model=model,
        status="completed",
        output_format="glb",
        created_at=100,
        usage=Generation3DUsage(completion_tokens=30000, total_tokens=30000),
    )
    assert rate > 0
    assert generation_3d_cost(result, "aget_3d_generation") == pytest.approx(30000 * rate)


def _job() -> str:
    return Generation3DId(
        upstream_id="task-1", provider="volcengine", model=_MODEL, output_format="glb", created_at=100
    ).encode()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("upstream_status", "status"),
    [
        ("queued", "queued"),
        ("running", "in_progress"),
        ("succeeded", "completed"),
        ("expired", "failed"),
        ("failed", "failed"),
        ("cancelled", "cancelled"),
    ],
)
async def test_poll_normalizes_status_and_preserves_usage(upstream_status: str, status: str) -> None:
    def upstream(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/api/v3/contents/generations/tasks/task-1"
        return httpx.Response(
            200,
            json={
                "id": "task-1",
                "status": upstream_status,
                "created_at": 100,
                "usage": {"completion_tokens": 23, "total_tokens": 23},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        result: Final = await litellm.aget_3d_generation(_job(), api_key="<API_KEY>", client=client)
    assert (result.id, result.status, result.usage) == (
        _job(),
        status,
        Generation3DUsage(
            completion_tokens=23,
            total_tokens=23,
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options",
    [{"detail": "extreme"}, {"output_format": "ply"}, {"output_format": "stl"}, {"prompt": "a lamp"}],
)
async def test_unsupported_options_fail_before_credentials(options: dict[str, str]) -> None:
    with pytest.raises(BadRequestError, match=r"output_format|text prompt"):
        await litellm.acreate_3d_generation(f"volcengine/{_MODEL}", image=_IMAGE, **options)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("url", "allowed"),
    [("https://assets.volces.com/model.zip", True), ("https://assets.volces.com.example.com/model.zip", False)],
)
async def test_download_requires_trusted_host_and_returns_model_bytes(url: str, allowed: bool) -> None:
    with BytesIO() as buffer:
        with ZipFile(buffer, "w") as archive:
            archive.writestr("assets/model.glb", b"model bytes")
            archive.writestr("readme.txt", b"metadata")
        archive_bytes: Final = buffer.getvalue()

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.url.host == "ark.cn-beijing.volces.com":
            return httpx.Response(
                200,
                json={
                    "id": "task-1",
                    "status": "succeeded",
                    "created_at": 100,
                    "content": {"file_url": url},
                },
            )
        assert request.url.host == "assets.volces.com"
        assert "authorization" not in request.headers
        return httpx.Response(200, content=archive_bytes)

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        if allowed:
            assert (
                await litellm.aget_3d_generation_content(_job(), api_key="<API_KEY>", client=client) == b"model bytes"
            )
        else:
            with pytest.raises(APIError, match="untrusted 3D content URL"):
                await litellm.aget_3d_generation_content(_job(), api_key="<API_KEY>", client=client)


def test_cost_uses_completion_tokens_when_poll_or_download_observes_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    model: Final = f"volcengine/{_MODEL}"
    rate: Final = 0.002
    monkeypatch.setattr(litellm, "model_cost", {model: {"output_cost_per_token": rate}})
    result: Final = Generation3D(
        id=_job(),
        model=model,
        status="completed",
        output_format="glb",
        created_at=100,
        usage=Generation3DUsage(completion_tokens=23, total_tokens=29),
    )
    assert generation_3d_cost(result, "aget_3d_generation") == pytest.approx(23 * rate)
    assert generation_3d_cost(result, "aget_3d_generation_content") == 23 * rate
    assert generation_3d_cost(result, "adelete_3d_generation") == 23 * rate
    assert generation_3d_cost(result, "acreate_3d_generation") == 0


@pytest.mark.parametrize("call_type", ["aget_3d_generation", "aget_3d_generation_content", "adelete_3d_generation"])
def test_poll_download_and_delete_share_one_spend_claim(call_type: str) -> None:
    kwargs: Final = {"call_type": call_type, GENERATION_3D_SETTLEMENT_ID: "same-task", "response_cost": 0.4}
    assert charged_3d_generation_id(kwargs, 0.4) == "same-task"
    assert charged_3d_generation_id(kwargs, 0) is None
    assert job_to_charge_once(kwargs, {"id": "task"}, 0.4) == ChargeOnceJob(kind="3d_generation", job_id="same-task")
    poll: Final = {**kwargs, "call_type": "aget_3d_generation"}
    receipt: Final = get_spend_logs_id("aget_3d_generation", {"id": "task"}, poll)
    assert receipt is not None
    assert get_spend_logs_id(call_type, {"id": "task"}, kwargs) == receipt


@pytest.mark.asyncio
async def test_oversized_model_is_rejected_even_when_compressed_archive_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generation_3d, "_MAX_ASSET_BYTES", 1024)
    with BytesIO() as buffer:
        with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("model.glb", bytes(2048))
        payload: Final = buffer.getvalue()
    assert len(payload) < 1024

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.url.host == "assets.volces.com":
            return httpx.Response(200, content=payload)
        return httpx.Response(
            200,
            json={
                "id": "task-1",
                "status": "succeeded",
                "created_at": 100,
                "content": {"file_url": "https://assets.volces.com/model.zip"},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        with pytest.raises(APIError, match="Could not read Ark's 3D output archive"):
            await aget_3d_generation_content(_job(), api_key="<API_KEY>", client=client)


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", [None, "a prompt"])
async def test_create_guardrail_scans_and_can_rewrite_the_image(prompt: str | None) -> None:
    safe_image: Final = "https://example.com/safe.png"

    class RewriteImage(CustomGuardrail):
        async def apply_guardrail(
            self,
            inputs: GenericGuardrailAPIInputs,
            request_data: dict[str, object],
            input_type: Literal["request", "response"],
            logging_obj: object = None,
        ) -> GenericGuardrailAPIInputs:
            assert inputs.get("images") == [_IMAGE]
            assert inputs.get("texts") == ([prompt] if prompt is not None else [])
            assert input_type == "request"
            return {**inputs, "images": [safe_image]}

    handler: Final = get_guardrail_translation_mapping(CallTypes.acreate_3d_generation)()
    data: Final[dict[str, object]] = {"model": _MODEL, "image": _IMAGE, "prompt": prompt}
    assert await handler.process_input_messages(data, RewriteImage()) == {**data, "image": safe_image}


@pytest.mark.asyncio
async def test_create_guardrail_scans_and_can_rewrite_provider_option_text() -> None:
    class Redact(CustomGuardrail):
        async def apply_guardrail(
            self,
            inputs: GenericGuardrailAPIInputs,
            request_data: dict[str, object],
            input_type: Literal["request", "response"],
            logging_obj: object = None,
        ) -> GenericGuardrailAPIInputs:
            return {**inputs, "texts": [text.replace("secret", "[redacted]") for text in inputs.get("texts", [])]}

    handler: Final = get_guardrail_translation_mapping(CallTypes.acreate_3d_generation)()
    data: Final[dict[str, object]] = {
        "model": _MODEL,
        "prompt": "a secret prompt",
        "extra_body": {"material": "secret metal", "addons": ["plain", "secret pack"], "hd_texture": True},
    }
    assert await handler.process_input_messages(data, Redact()) == {
        **data,
        "prompt": "a [redacted] prompt",
        "extra_body": {"material": "[redacted] metal", "addons": ["plain", "[redacted] pack"], "hd_texture": True},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("kept", [[], ["a prompt"]], ids=["every text is removed", "the option text is removed"])
async def test_create_is_rejected_when_a_guardrail_removes_text_instead_of_rewriting_it(kept: list[str]) -> None:
    class Remove(CustomGuardrail):
        async def apply_guardrail(
            self,
            inputs: GenericGuardrailAPIInputs,
            request_data: dict[str, object],
            input_type: Literal["request", "response"],
            logging_obj: object = None,
        ) -> GenericGuardrailAPIInputs:
            return {**inputs, "texts": kept}

    handler: Final = get_guardrail_translation_mapping(CallTypes.acreate_3d_generation)()
    data: Final[dict[str, object]] = {"model": _MODEL, "prompt": "a prompt", "extra_body": {"material": "metal"}}
    with pytest.raises(UnappliableRequestRewrite):
        await handler.process_input_messages(data, Remove())


def _deployment_router(**model_info: object) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "seed3d",
                "litellm_params": {
                    "model": f"volcengine/{_MODEL}",
                    "api_key": "<API_KEY>",
                    "max_parallel_requests": 1,
                },
                "model_info": {"id": "deployment", **model_info},
            }
        ]
    )


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("rate", [0.003, 0.0], ids=["priced", "free"])
async def test_settlement_keeps_submission_access_groups_and_deployment_price(
    monkeypatch: pytest.MonkeyPatch, rate: float
) -> None:
    monkeypatch.setattr(proxy_server, "master_key", token_urlsafe())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    monkeypatch.setattr(litellm, "model_cost", {})
    router: Final = _deployment_router(output_cost_per_token=rate)
    created_auth: Final = UserAPIKeyAuth(token="owner", matched_model_access_groups=["submission-group"])
    polled_auth: Final = UserAPIKeyAuth(token="owner", matched_model_access_groups=["different-group"])
    respx.post(_TASKS_URL).respond(json={"id": "task-1"})
    respx.get(f"{_TASKS_URL}/task-1").respond(
        json={
            "id": "task-1",
            "status": "succeeded",
            "created_at": 100,
            "usage": {"completion_tokens": 10, "total_tokens": 10},
        }
    )
    request: Final = {"model": "seed3d", "image": _IMAGE}
    create_logging: Final = request_logging_obj(request, "acreate_3d_generation")
    create_logging.defer_async_logging = True
    created: Final = await dispatch_3d(
        "acreate_3d_generation", {**request, "litellm_logging_obj": create_logging}, router, created_auth
    )
    assert isinstance(created, Generation3D)

    poll: Final = {"model": "seed3d", "generation_id": created.id}
    logging: Final = request_logging_obj(poll, "aget_3d_generation")
    logging.defer_async_logging = True
    result: Final = await dispatch_3d(
        "aget_3d_generation", {**poll, "litellm_logging_obj": logging}, router, polled_auth
    )
    cost: Final = logging.prepare_response_cost(result, datetime.now(timezone.utc))
    assert cost is not None
    assert cost.payload["request_model_access_groups"] == ("submission-group",)
    assert cost.payload["model_id"] == "deployment"
    assert cost.amount == 10 * rate


@pytest.mark.asyncio
@respx.mock
async def test_job_accepted_at_a_catalog_price_is_charged_after_the_catalog_loses_that_price(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rate: Final = 0.004
    monkeypatch.setattr(proxy_server, "master_key", token_urlsafe())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    monkeypatch.setattr(litellm, "model_cost", {f"volcengine/{_MODEL}": {"output_cost_per_token": rate}})
    router: Final = _deployment_router()
    auth: Final = UserAPIKeyAuth(token="owner")
    respx.post(_TASKS_URL).respond(json={"id": "task-1"})
    respx.get(f"{_TASKS_URL}/task-1").respond(
        json={
            "id": "task-1",
            "status": "succeeded",
            "created_at": 100,
            "usage": {"completion_tokens": 10, "total_tokens": 10},
        }
    )
    created: Final = await dispatch_3d("acreate_3d_generation", {"model": "seed3d", "image": _IMAGE}, router, auth)
    assert isinstance(created, Generation3D)
    monkeypatch.setattr(litellm, "model_cost", {})

    poll: Final = {"model": "seed3d", "generation_id": created.id}
    logging: Final = request_logging_obj(poll, "aget_3d_generation")
    logging.defer_async_logging = True
    result: Final = await dispatch_3d("aget_3d_generation", {**poll, "litellm_logging_obj": logging}, router, auth)
    cost: Final = logging.prepare_response_cost(result, datetime.now(timezone.utc))
    assert cost is not None
    assert cost.amount == 10 * rate


@pytest.mark.asyncio
@respx.mock
async def test_create_holds_the_deployment_slot_until_the_upstream_request_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(proxy_server, "master_key", token_urlsafe())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    router: Final = _deployment_router()
    auth: Final = UserAPIKeyAuth(token="owner")
    started: Final = Event()
    release: Final = Event()

    async def upstream(request: httpx.Request) -> httpx.Response:
        started.set()
        await release.wait()
        return httpx.Response(200, json={"id": "task-1"})

    endpoint: Final = respx.post(_TASKS_URL).mock(side_effect=upstream)
    request: Final = {"model": "seed3d", "image": _IMAGE}
    logging: Final = request_logging_obj(request, "acreate_3d_generation")
    logging.defer_async_logging = True
    first: Final = create_task(
        dispatch_3d("acreate_3d_generation", {**request, "litellm_logging_obj": logging}, router, auth)
    )
    upstream_started: Final = create_task(started.wait())
    try:
        await wait((first, upstream_started), return_when=FIRST_COMPLETED)
        assert started.is_set()
        with pytest.raises(RateLimitError, match="max_parallel_requests"):
            await dispatch_3d("acreate_3d_generation", request, router, auth)
    finally:
        _ = upstream_started.cancel()
        release.set()
        result: Final = await first
    assert isinstance(result, Generation3D)
    assert endpoint.call_count == 1


@pytest.mark.asyncio
@respx.mock
async def test_create_refused_for_bad_input_does_not_use_the_deployment_rpm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "master_key", token_urlsafe())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    router: Final = Router(
        model_list=[
            {
                "model_name": "seed3d",
                "litellm_params": {"model": f"volcengine/{_MODEL}", "api_key": "<API_KEY>", "rpm": 1},
                "model_info": {"id": "deployment", "output_cost_per_token": 0.003},
            }
        ],
        routing_strategy="usage-based-routing-v2",
    )
    auth: Final = UserAPIKeyAuth(token="owner")
    endpoint: Final = respx.post(_TASKS_URL).respond(json={"id": "task-1"})
    with pytest.raises(BadRequestError):
        await dispatch_3d(
            "acreate_3d_generation", {"model": "seed3d", "image": "ftp://example.com/a.png"}, router, auth
        )
    assert isinstance(
        await dispatch_3d("acreate_3d_generation", {"model": "seed3d", "image": _IMAGE}, router, auth), Generation3D
    )
    assert endpoint.call_count == 1


@pytest.mark.asyncio
@respx.mock
async def test_create_counts_against_the_deployment_rpm_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "master_key", token_urlsafe())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    router: Final = Router(
        model_list=[
            {
                "model_name": "seed3d",
                "litellm_params": {"model": f"volcengine/{_MODEL}", "api_key": "<API_KEY>", "rpm": 1},
                "model_info": {"id": "deployment", "output_cost_per_token": 0.003},
            }
        ],
        routing_strategy="usage-based-routing-v2",
    )
    auth: Final = UserAPIKeyAuth(token="owner")
    endpoint: Final = respx.post(_TASKS_URL).respond(json={"id": "task-1"})
    request: Final = {"model": "seed3d", "image": _IMAGE}
    assert isinstance(await dispatch_3d("acreate_3d_generation", request, router, auth), Generation3D)
    with pytest.raises(RateLimitError):
        await dispatch_3d("acreate_3d_generation", request, router, auth)
    assert endpoint.call_count == 1


@pytest.mark.asyncio
@respx.mock
async def test_jobs_stay_pollable_after_rpm_rejections_cool_their_deployments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "master_key", token_urlsafe())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    router: Final = Router(
        model_list=[
            {
                "model_name": "seed3d",
                "litellm_params": {"model": f"volcengine/{_MODEL}", "api_key": "<API_KEY>", "rpm": 1},
                "model_info": {"id": deployment, "output_cost_per_token": 0.003},
            }
            for deployment in ("first", "second")
        ],
        optional_pre_call_checks=["enforce_model_rate_limits"],
    )
    auth: Final = UserAPIKeyAuth(token="owner")
    _ = respx.post(_TASKS_URL).respond(json={"id": "task-1"})
    _ = respx.get(f"{_TASKS_URL}/task-1").respond(json={"id": "task-1", "status": "queued", "created_at": 100})
    request: Final = {"model": "seed3d", "image": _IMAGE}
    attempts: Final = [
        await asyncio.gather(dispatch_3d("acreate_3d_generation", request, router, auth), return_exceptions=True)
        for _ in range(4)
    ]
    created: Final = [job for (job,) in attempts if isinstance(job, Generation3D)]
    assert [type(error) for (error,) in attempts if isinstance(error, BaseException)] == [RateLimitError] * 2
    polled: Final = [
        await dispatch_3d("aget_3d_generation", {"generation_id": job.id}, router, auth) for job in created
    ]
    assert [job.id for job in polled if isinstance(job, Generation3D)] == [job.id for job in created]
    assert len(polled) == 2


@pytest.mark.parametrize(
    "closure",
    [
        pytest.param({"blocked": True}, id="paused by an admin"),
        pytest.param(
            {
                "access_windows": [
                    {"start": start, "end": end, "timezone": "UTC", "team_ids": ["another-team"]}
                    for start, end in (("00:00", "12:00"), ("12:00", "00:00"))
                ]
            },
            id="reserved for another team",
        ),
        pytest.param({"team_id": "another-team"}, id="moved to another team"),
    ],
)
@pytest.mark.asyncio
@respx.mock
async def test_deployment_closed_to_the_caller_while_cooling_down_does_not_serve_its_jobs(
    monkeypatch: pytest.MonkeyPatch, closure: dict[str, object]
) -> None:
    monkeypatch.setattr(proxy_server, "master_key", token_urlsafe())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    router: Final = Router(
        model_list=[
            {
                "model_name": "seed3d",
                "litellm_params": {"model": f"volcengine/{_MODEL}", "api_key": "<API_KEY>", "rpm": 1},
                "model_info": {"id": deployment, "output_cost_per_token": 0.003},
            }
            for deployment in ("first", "second")
        ],
        optional_pre_call_checks=["enforce_model_rate_limits"],
    )
    auth: Final = UserAPIKeyAuth(token="owner")
    _ = respx.post(_TASKS_URL).respond(json={"id": "task-1"})
    status: Final = respx.get(f"{_TASKS_URL}/task-1").respond(
        json={"id": "task-1", "status": "queued", "created_at": 100}
    )
    request: Final = {"model": "seed3d", "image": _IMAGE}
    attempts: Final = [
        await asyncio.gather(dispatch_3d("acreate_3d_generation", request, router, auth), return_exceptions=True)
        for _ in range(4)
    ]
    created: Final = [job for (job,) in attempts if isinstance(job, Generation3D)]
    assert len(created) == 2
    assert await router.health().cooldowns.async_get_active_cooldowns(["first", "second"], None)
    for deployment in router.registry().all():
        deployment["model_info"].update(closure)
    for job in created:
        with pytest.raises(HTTPException) as refused:
            await dispatch_3d("aget_3d_generation", {"generation_id": job.id}, router, auth)
        assert refused.value.status_code == 404
    assert status.call_count == 0


@pytest.mark.asyncio
async def test_blank_salt_key_refuses_3d_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "master_key", token_urlsafe())
    monkeypatch.setenv("LITELLM_SALT_KEY", " ")
    with pytest.raises(HTTPException) as refused:
        await dispatch_3d(
            "acreate_3d_generation",
            {"model": "seed3d", "image": _IMAGE},
            _deployment_router(output_cost_per_token=0.003),
            UserAPIKeyAuth(token="owner"),
        )
    assert refused.value.status_code == 503


@pytest.mark.asyncio
@respx.mock
async def test_create_rejected_upstream_holds_no_deployment_token_reservation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "master_key", token_urlsafe())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    router: Final = Router(
        model_list=[
            {
                "model_name": "seed3d",
                "litellm_params": {"model": f"volcengine/{_MODEL}", "api_key": "<API_KEY>", "itpm": 1, "otpm": 1},
                "model_info": {"id": "deployment", "output_cost_per_token": 0.003},
            }
        ],
        optional_pre_call_checks=["enforce_model_rate_limits"],
    )
    auth: Final = UserAPIKeyAuth(token="owner")
    endpoint: Final = respx.post(_TASKS_URL).mock(
        side_effect=[
            httpx.Response(400, json={"error": {"message": "rejected"}}),
            httpx.Response(200, json={"id": "task-1"}),
        ]
    )
    request: Final = {"model": "seed3d", "image": _IMAGE}
    with pytest.raises(Exception, match="rejected"):
        await dispatch_3d("acreate_3d_generation", request, router, auth)
    assert isinstance(await dispatch_3d("acreate_3d_generation", request, router, auth), Generation3D)
    assert endpoint.call_count == 2


@pytest.mark.asyncio
@respx.mock
async def test_job_id_hides_spend_attribution_from_the_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "master_key", token_urlsafe())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    respx.post(_TASKS_URL).respond(json={"id": "task-1"})
    auth: Final = UserAPIKeyAuth(token="owner", team_id="private-team", matched_model_access_groups=["private-group"])
    created: Final = await dispatch_3d(
        "acreate_3d_generation",
        {"model": "seed3d", "image": _IMAGE},
        _deployment_router(output_cost_per_token=0.003),
        auth,
    )
    assert isinstance(created, Generation3D)
    readable: Final = b"".join(
        urlsafe_b64decode(part + "=" * (-len(part) % 4)) for part in created.id.split(".") if part
    )
    for private in (b"private-team", b"private-group", b"deployment", b"task-1"):
        assert private not in readable, f"{private!r} is readable in the job ID"


@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("provider", ["volcengine", "byteplus"])
async def test_create_is_refused_before_the_upstream_call_when_no_price_is_known(
    monkeypatch: pytest.MonkeyPatch, provider: str
) -> None:
    monkeypatch.setattr(proxy_server, "master_key", token_urlsafe())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    monkeypatch.setattr(litellm, "model_cost", {})
    upstream: Final = respx.post(url__regex=r".*/contents/generations/tasks$").respond(json={"id": "task-1"})
    router: Final = Router(
        model_list=[
            {
                "model_name": "seed3d",
                "litellm_params": {"model": f"{provider}/{_MODEL}", "api_key": "<API_KEY>"},
                "model_info": {"id": "deployment"},
            }
        ]
    )
    with pytest.raises(HTTPException) as refused:
        await dispatch_3d(
            "acreate_3d_generation", {"model": "seed3d", "image": _IMAGE}, router, UserAPIKeyAuth(token="owner")
        )
    assert refused.value.status_code == 400
    assert upstream.call_count == 0


@pytest.mark.asyncio
async def test_downloads_beyond_the_concurrency_cap_are_refused_until_one_finishes() -> None:
    with BytesIO() as buffer:
        with ZipFile(buffer, "w") as archive:
            archive.writestr("model.glb", b"model bytes")
        archive_bytes: Final = buffer.getvalue()
    cap: Final = generation_3d._MAX_CONCURRENT_DOWNLOADS
    started: Final = Semaphore(0)
    release: Final = Event()

    async def upstream(request: httpx.Request) -> httpx.Response:
        if request.url.host == "assets.volces.com":
            started.release()
            await release.wait()
            return httpx.Response(200, content=archive_bytes)
        return httpx.Response(
            200,
            json={
                "id": "task-1",
                "status": "succeeded",
                "created_at": 100,
                "content": {"file_url": "https://assets.volces.com/model.zip"},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        held: Final = tuple(
            create_task(aget_3d_generation_content(_job(), api_key="<API_KEY>", client=client)) for _ in range(cap)
        )
        try:
            for _ in range(cap):
                await started.acquire()
            with pytest.raises(APIError, match="Too many 3D downloads") as refused:
                await aget_3d_generation_content(_job(), api_key="<API_KEY>", client=client)
            assert refused.value.status_code == 429
        finally:
            release.set()
        assert await gather(*held) == [b"model bytes"] * cap
        assert await aget_3d_generation_content(_job(), api_key="<API_KEY>", client=client) == b"model bytes"


@pytest.mark.asyncio
async def test_archive_with_unbounded_compression_is_rejected() -> None:
    with BytesIO() as buffer:
        with ZipFile(buffer, "w", compression=ZIP_LZMA) as archive:
            archive.writestr("model.glb", b"model bytes")
        payload: Final = buffer.getvalue()

    def upstream(request: httpx.Request) -> httpx.Response:
        if request.url.host == "assets.volces.com":
            return httpx.Response(200, content=payload)
        return httpx.Response(
            200,
            json={
                "id": "task-1",
                "status": "succeeded",
                "created_at": 100,
                "content": {"file_url": "https://assets.volces.com/model.zip"},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        with pytest.raises(APIError, match="Could not read Ark's 3D output archive"):
            await aget_3d_generation_content(_job(), api_key="<API_KEY>", client=client)
        assert generation_3d._downloads.acquire(blocking=False), "the failed download kept its slot"
        generation_3d._downloads.release()


@pytest.mark.asyncio
@respx.mock
async def test_one_key_cannot_run_two_downloads_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "master_key", token_urlsafe())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    with BytesIO() as buffer:
        with ZipFile(buffer, "w") as archive:
            archive.writestr("model.glb", b"model bytes")
        archive_bytes: Final = buffer.getvalue()
    started: Final = Event()
    release: Final = Event()

    async def asset(_: httpx.Request) -> httpx.Response:
        started.set()
        await release.wait()
        return httpx.Response(200, content=archive_bytes)

    respx.post(_TASKS_URL).respond(json={"id": "task-1"})
    respx.get(f"{_TASKS_URL}/task-1").respond(
        json={
            "id": "task-1",
            "status": "succeeded",
            "created_at": 100,
            "content": {"file_url": "https://assets.volces.com/model.zip"},
        }
    )
    respx.get("https://assets.volces.com/model.zip").mock(side_effect=asset)
    router: Final = _deployment_router(output_cost_per_token=0.003)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    busy_key: Final = UserAPIKeyAuth(token="busy-key")
    created: Final = await dispatch_3d("acreate_3d_generation", {"model": "seed3d", "image": _IMAGE}, router, busy_key)
    assert isinstance(created, Generation3D)

    async def download() -> Response:
        scope: Final = {
            "type": "http",
            "method": "GET",
            "path": "/v1/3d/generations",
            "headers": [],
            "query_string": b"",
        }
        delivered: Final = await get_generation_content(created.id, Request(scope), Response(), busy_key)
        assert isinstance(delivered, Response)
        return delivered

    first: Final = create_task(download())
    try:
        await started.wait()
        with pytest.raises(HTTPException) as refused:
            await download()
        assert refused.value.status_code == 429
    finally:
        release.set()
    undelivered: Final = await first
    with pytest.raises(HTTPException) as refused_before_delivery:
        await download()
    assert refused_before_delivery.value.status_code == 429
    sent: Final[list[bytes]] = []  # mutable-ok: collects the ASGI body the response sends

    async def receive() -> dict[str, object]:
        return {"type": "http.disconnect"}

    async def send(message: dict[str, object]) -> None:
        body: Final = message.get("body")
        if isinstance(body, bytes):
            sent.append(body)

    await undelivered({"type": "http", "method": "GET"}, receive, send)
    assert b"".join(sent) == b"model bytes"

    class _RejectsResponses(CustomLogger):
        async def async_post_call_success_hook(self, *_: object, **__: object) -> None:
            raise HTTPException(status_code=400, detail="response rejected")

    monkeypatch.setattr(litellm, "callbacks", [_RejectsResponses()])
    with pytest.raises(ProxyException) as rejected:
        await download()
    assert rejected.value.code == "400"
    monkeypatch.setattr(litellm, "callbacks", [])
    assert (await download()).body == b"model bytes"


@pytest.mark.asyncio
async def test_create_answers_400_when_a_guardrail_rewrite_cannot_be_applied(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Unappliable(CustomLogger):
        async def async_pre_call_hook(self, *_: object, **__: object) -> None:
            raise UnappliableRequestRewrite("redactor")

    monkeypatch.setattr(proxy_server, "llm_router", _deployment_router(output_cost_per_token=0.003))
    monkeypatch.setattr(litellm, "callbacks", [_Unappliable()])
    scope: Final = {"type": "http", "method": "POST", "path": "/v1/3d/generations", "headers": [], "query_string": b""}
    with pytest.raises(ProxyException) as rejected:
        await create_generation(
            Create3DRequest(model="seed3d", image=_IMAGE), Request(scope), Response(), UserAPIKeyAuth(token="a-key")
        )
    assert rejected.value.code == "400"


def _cancel_download(_: httpx.Request) -> httpx.Response:
    raise asyncio.CancelledError


@pytest.mark.parametrize(
    ("download_outcome", "raised"),
    [(httpx.Response(500), APIError), (_cancel_download, asyncio.CancelledError)],
)
@pytest.mark.asyncio
@respx.mock
async def test_completed_job_is_charged_once_when_its_download_fails(
    monkeypatch: pytest.MonkeyPatch,
    download_outcome: httpx.Response | Callable[[httpx.Request], httpx.Response],
    raised: type[BaseException],
) -> None:
    rate: Final = 0.003
    monkeypatch.setattr(proxy_server, "master_key", token_urlsafe())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    monkeypatch.setattr(litellm, "model_cost", {})
    router: Final = _deployment_router(output_cost_per_token=rate)
    auth: Final = UserAPIKeyAuth(token="owner")
    respx.post(_TASKS_URL).respond(json={"id": "task-1"})
    respx.get(f"{_TASKS_URL}/task-1").respond(
        json={
            "id": "task-1",
            "status": "succeeded",
            "created_at": 100,
            "usage": {"completion_tokens": 10, "total_tokens": 10},
            "content": {"file_url": "https://assets.volces.com/model.zip"},
        }
    )
    respx.get("https://assets.volces.com/model.zip").mock(
        side_effect=download_outcome if callable(download_outcome) else [download_outcome]
    )
    created: Final = await dispatch_3d("acreate_3d_generation", {"model": "seed3d", "image": _IMAGE}, router, auth)
    assert isinstance(created, Generation3D)

    download: Final = {"model": "seed3d", "generation_id": created.id}
    logging: Final = request_logging_obj(download, "aget_3d_generation_content")
    logging.defer_async_logging = True
    settled: Final[list[object]] = []
    monkeypatch.setattr(logging, "mark_async_success_log_enqueued", lambda: settled.append(logging.prepared_cost))
    with pytest.raises(raised):
        await dispatch_3d("aget_3d_generation_content", {**download, "litellm_logging_obj": logging}, router, auth)

    assert len(settled) == 1
    assert logging.enqueue_deferred_logging is None
    assert logging.finalized_cost is None
    cost: Final = logging.prepare_response_cost(None, datetime.now(timezone.utc))
    assert cost is not None
    assert cost.amount == 10 * rate


@pytest.mark.asyncio
@respx.mock
async def test_completed_job_is_charged_when_its_delete_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    rate: Final = 0.003
    monkeypatch.setattr(proxy_server, "master_key", token_urlsafe())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    monkeypatch.setattr(litellm, "model_cost", {})
    router: Final = _deployment_router(output_cost_per_token=rate)
    auth: Final = UserAPIKeyAuth(token="owner")
    respx.post(_TASKS_URL).respond(json={"id": "task-1"})
    respx.get(f"{_TASKS_URL}/task-1").respond(
        json={
            "id": "task-1",
            "status": "succeeded",
            "created_at": 100,
            "usage": {"completion_tokens": 10, "total_tokens": 10},
        }
    )
    respx.delete(f"{_TASKS_URL}/task-1").respond(500)
    created: Final = await dispatch_3d("acreate_3d_generation", {"model": "seed3d", "image": _IMAGE}, router, auth)
    assert isinstance(created, Generation3D)

    delete: Final = {"model": "seed3d", "generation_id": created.id}
    logging: Final = request_logging_obj(delete, "adelete_3d_generation")
    logging.defer_async_logging = True
    settled: Final[list[object]] = []
    monkeypatch.setattr(logging, "mark_async_success_log_enqueued", lambda: settled.append(logging.prepared_cost))
    with pytest.raises(APIError):
        await dispatch_3d("adelete_3d_generation", {**delete, "litellm_logging_obj": logging}, router, auth)

    assert len(settled) == 1
    cost: Final = logging.prepare_response_cost(None, datetime.now(timezone.utc))
    assert cost is not None
    assert cost.amount == 10 * rate


@pytest.mark.asyncio
@respx.mock
async def test_deployment_timeout_bounds_every_upstream_3d_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "master_key", token_urlsafe())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    router: Final = Router(
        model_list=[
            {
                "model_name": "seed3d",
                "litellm_params": {"model": f"volcengine/{_MODEL}", "api_key": "<API_KEY>", "timeout": 7},
                "model_info": {"id": "deployment", "output_cost_per_token": 0.001},
            }
        ]
    )
    auth: Final = UserAPIKeyAuth(token="owner")
    create: Final = respx.post(_TASKS_URL).respond(json={"id": "task-1"})
    poll: Final = respx.get(f"{_TASKS_URL}/task-1").respond(
        json={"id": "task-1", "status": "queued", "created_at": 100}
    )
    cancel: Final = respx.delete(f"{_TASKS_URL}/task-1").respond(json={})
    created: Final = await dispatch_3d("acreate_3d_generation", {"model": "seed3d", "image": _IMAGE}, router, auth)
    assert isinstance(created, Generation3D)
    existing: Final = {"model": "seed3d", "generation_id": created.id}
    await dispatch_3d("aget_3d_generation", existing, router, auth)
    await dispatch_3d("adelete_3d_generation", existing, router, auth)

    for route in (create, poll, cancel):
        assert {call.request.extensions["timeout"]["read"] for call in route.calls} == {7}


@pytest.mark.asyncio
@respx.mock
async def test_logged_duration_is_not_skewed_by_the_host_utc_offset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TZ", "Asia/Tokyo")
    time.tzset()
    try:
        monkeypatch.setattr(proxy_server, "master_key", token_urlsafe())
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
        respx.post(_TASKS_URL).respond(json={"id": "task-1"})
        started_at: Final = 1_800_000_000

        class _FrozenClock(datetime):
            @classmethod
            def now(cls, tz: tzinfo | None = None) -> datetime:
                return datetime.fromtimestamp(started_at + 5, tz)

        monkeypatch.setattr(generation_3d_endpoints, "datetime", _FrozenClock)
        request: Final = {"model": "seed3d", "image": _IMAGE}
        logging: Final = request_logging_obj(request, "acreate_3d_generation")
        logging.defer_async_logging = True
        logging.start_time = datetime.fromtimestamp(started_at)
        await dispatch_3d(
            "acreate_3d_generation",
            {**request, "litellm_logging_obj": logging},
            _deployment_router(output_cost_per_token=0.001),
            UserAPIKeyAuth(token="owner"),
        )
        parked: Final = logging.deferred_success_result
        assert parked is not None
        assert (parked[2] - parked[1]).total_seconds() == 5
    finally:
        monkeypatch.undo()
        time.tzset()


@pytest.mark.asyncio
@respx.mock
async def test_delivered_download_leaves_its_charge_for_the_response_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "master_key", token_urlsafe())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    router: Final = _deployment_router(output_cost_per_token=0.003)
    auth: Final = UserAPIKeyAuth(token="owner")
    with BytesIO() as buffer:
        with ZipFile(buffer, "w") as files:
            files.writestr("model.glb", b"model bytes")
        archive: Final = buffer.getvalue()
    respx.post(_TASKS_URL).respond(json={"id": "task-1"})
    respx.get(f"{_TASKS_URL}/task-1").respond(
        json={
            "id": "task-1",
            "status": "succeeded",
            "created_at": 100,
            "usage": {"completion_tokens": 10, "total_tokens": 10},
            "content": {"file_url": "https://assets.volces.com/model.zip"},
        }
    )
    respx.get("https://assets.volces.com/model.zip").respond(content=archive)
    created: Final = await dispatch_3d("acreate_3d_generation", {"model": "seed3d", "image": _IMAGE}, router, auth)
    assert isinstance(created, Generation3D)

    download: Final = {"model": "seed3d", "generation_id": created.id}
    logging: Final = request_logging_obj(download, "aget_3d_generation_content")
    logging.defer_async_logging = True
    delivered: Final = await dispatch_3d(
        "aget_3d_generation_content", {**download, "litellm_logging_obj": logging}, router, auth
    )

    assert isinstance(delivered, Response)
    assert delivered.body == b"model bytes"
    assert logging.enqueue_deferred_logging is not None
    assert logging.finalized_cost is None


@pytest.mark.asyncio
@respx.mock
async def test_job_on_a_lower_priority_deployment_stays_reachable_while_a_higher_priority_one_is_healthy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(proxy_server, "master_key", token_urlsafe())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    fallback: Final = {
        "model_name": "seed3d",
        "litellm_params": {"model": f"volcengine/{_MODEL}", "api_key": "<API_KEY>", "order": 2},
        "model_info": {"id": "fallback", "output_cost_per_token": 0.001},
    }
    primary: Final = {
        "model_name": "seed3d",
        "litellm_params": {"model": f"volcengine/{_MODEL}", "api_key": "<API_KEY>", "order": 1},
        "model_info": {"id": "primary", "output_cost_per_token": 0.001},
    }
    auth: Final = UserAPIKeyAuth(token="owner")
    respx.post(_TASKS_URL).respond(json={"id": "task-1"})
    respx.get(f"{_TASKS_URL}/task-1").respond(json={"id": "task-1", "status": "queued", "created_at": 100})
    created: Final = await dispatch_3d(
        "acreate_3d_generation", {"model": "seed3d", "image": _IMAGE}, Router(model_list=[fallback]), auth
    )
    assert isinstance(created, Generation3D)

    polled: Final = await dispatch_3d(
        "aget_3d_generation", {"generation_id": created.id}, Router(model_list=[primary, fallback]), auth
    )

    assert isinstance(polled, Generation3D)
    assert polled.status == "queued"


@pytest.mark.parametrize(
    ("request_options", "sent_resolution"),
    [
        pytest.param({}, "1536pro", id="the deployment's option applies when the caller sets none"),
        pytest.param({"extra_body": {"resolution": "1536"}}, "1536", id="the caller's option wins"),
    ],
)
@pytest.mark.asyncio
@respx.mock
async def test_create_sends_provider_options_configured_on_the_deployment(
    monkeypatch: pytest.MonkeyPatch, request_options: dict[str, object], sent_resolution: str
) -> None:
    monkeypatch.setattr(proxy_server, "master_key", token_urlsafe())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    router: Final = Router(
        model_list=[
            {
                "model_name": "hitem3d",
                "litellm_params": {
                    "model": f"volcengine/{_HITEM3D}",
                    "api_key": "<API_KEY>",
                    "extra_body": {"resolution": "1536pro"},
                },
                "model_info": {"id": "deployment", "output_cost_per_token": 0.001},
            }
        ]
    )
    create: Final = respx.post(_TASKS_URL).respond(json={"id": "task-1"})

    await dispatch_3d(
        "acreate_3d_generation",
        {"model": "hitem3d", "image": _IMAGE, **request_options},
        router,
        UserAPIKeyAuth(token="owner"),
    )

    command: Final = json.loads(create.calls.last.request.content)["content"][0]["text"]
    assert f"--resolution {sent_resolution} " in command


@pytest.mark.asyncio
@respx.mock
async def test_deleting_a_finished_job_that_was_never_polled_charges_for_it(monkeypatch: pytest.MonkeyPatch) -> None:
    rate: Final = 0.003
    monkeypatch.setattr(proxy_server, "master_key", token_urlsafe())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", LLMClientCache())
    monkeypatch.setattr(litellm, "model_cost", {})
    router: Final = _deployment_router(output_cost_per_token=rate)
    auth: Final = UserAPIKeyAuth(token="owner")
    respx.post(_TASKS_URL).respond(json={"id": "task-1"})
    respx.get(f"{_TASKS_URL}/task-1").respond(
        json={
            "id": "task-1",
            "status": "succeeded",
            "created_at": 100,
            "usage": {"completion_tokens": 10, "total_tokens": 10},
        }
    )
    respx.delete(f"{_TASKS_URL}/task-1").respond(json={})
    created: Final = await dispatch_3d("acreate_3d_generation", {"model": "seed3d", "image": _IMAGE}, router, auth)
    assert isinstance(created, Generation3D)

    delete: Final = {"model": "seed3d", "generation_id": created.id}
    logging: Final = request_logging_obj(delete, "adelete_3d_generation")
    logging.defer_async_logging = True
    result: Final = await dispatch_3d("adelete_3d_generation", {**delete, "litellm_logging_obj": logging}, router, auth)

    cost: Final = logging.prepare_response_cost(result, datetime.now(timezone.utc))
    assert cost is not None
    assert cost.amount == 10 * rate
    assert logging.model_call_details[GENERATION_3D_SETTLEMENT_ID]
