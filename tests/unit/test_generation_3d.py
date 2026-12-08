import json
from io import BytesIO
from typing import Final
from zipfile import ZipFile

import httpx
import pytest

import litellm
from litellm.cost.generation_3d import generation_3d_cost
from litellm.exceptions import APIError, BadRequestError
from litellm.types.generation_3d import Detail3D, Generation3D, Generation3DId, Generation3DUsage, OutputFormat3D

_MODEL: Final = "doubao-seed3d-2-0-260328"
_IMAGE: Final = "https://example.com/product.png"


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
    [{"detail": "extreme"}, {"output_format": "stl"}, {"prompt": "a lamp"}],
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


def test_cost_uses_completion_tokens_and_only_charges_completed_poll(monkeypatch: pytest.MonkeyPatch) -> None:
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
    assert generation_3d_cost(result, "adelete_3d_generation") == 0
