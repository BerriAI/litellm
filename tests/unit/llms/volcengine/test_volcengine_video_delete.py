"""Volcengine Ark video task cancellation and deletion."""

from typing import Final
from unittest.mock import MagicMock

import httpx
import pytest

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.volcengine.videos.transformation import VolcEngineVideoConfig
from litellm.types.router import GenericLiteLLMParams
from litellm.types.videos.utils import encode_video_id_with_provider
from litellm.videos.delete import avideo_delete

API_BASE: Final = "https://ark.cn-beijing.volces.com"
TASKS_URL: Final = f"{API_BASE}/api/v3/contents/generations/tasks"
TASK_ID: Final = "cgt-2026-abc"
SEEDANCE: Final = "doubao-seedance-2-5-260628"
ENCODED_VIDEO_ID: Final = encode_video_id_with_provider(TASK_ID, "volcengine", "seedance-2.5")


def test_the_delete_request_targets_the_original_task_id():
    url, data = VolcEngineVideoConfig().transform_video_delete_request(
        video_id=ENCODED_VIDEO_ID,
        api_base=API_BASE,
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )

    assert (url, data) == (f"{TASKS_URL}/{TASK_ID}", {})


def test_an_empty_delete_response_names_the_task_from_the_request_url():
    raw_response: Final = httpx.Response(
        200,
        json={},
        request=httpx.Request("DELETE", f"{TASKS_URL}/{TASK_ID}"),
    )

    video: Final = VolcEngineVideoConfig().transform_video_delete_response(
        raw_response=raw_response,
        logging_obj=MagicMock(),
    )

    assert (video.id, video.object, video.status) == (TASK_ID, "video", "deleted")


async def _delete(status_code: int = 200, payload: object = None) -> tuple[object, list[httpx.Request]]:
    sent: Final[list[httpx.Request]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(status_code, json={} if payload is None else payload, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        handler: Final = AsyncHTTPHandler()
        await handler.close()
        handler.client = http_client
        result: Final = await avideo_delete(
            video_id=ENCODED_VIDEO_ID,
            custom_llm_provider="volcengine",
            model=f"volcengine/{SEEDANCE}",
            api_key="sk-test",
            api_base=API_BASE,
            client=handler,
        )
    return result, sent


@pytest.mark.asyncio
async def test_a_queued_task_is_cancelled_upstream_and_the_task_is_returned():
    result, sent = await _delete()

    (request,) = sent
    assert (request.method, str(request.url)) == ("DELETE", f"{TASKS_URL}/{TASK_ID}")
    assert request.headers["authorization"] == "Bearer sk-test"
    assert request.content == b""
    assert getattr(result, "id") == TASK_ID
    assert getattr(result, "status") == "deleted"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "message", "error_type"),
    [(409, "task is running", litellm.APIError), (404, "task not found", litellm.NotFoundError)],
)
async def test_the_upstream_status_is_kept_when_ark_refuses_the_delete(
    status_code: int, message: str, error_type: type[BaseException]
):
    with pytest.raises(error_type) as raised:
        await _delete(status_code, {"error": {"code": "InvalidParameter", "message": message}})

    assert getattr(raised.value, "status_code", None) == status_code
    assert message in str(raised.value)
