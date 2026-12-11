"""DELETE /v1/videos/{video_id}: route registration, request assembly, and response ids."""

from contextlib import ExitStack
from dataclasses import dataclass
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import APIRouter, FastAPI, Response
from fastapi.testclient import TestClient

import litellm
from litellm.proxy import proxy_server, route_llm_request
from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.utils import ProxyLogging
from litellm.proxy.video_endpoints import delete_endpoint
from litellm.router import Router
from litellm.types.videos.main import VideoObject
from litellm.types.videos.utils import decode_video_id_with_provider, encode_video_id_with_provider
from tests.unit.proxy.router_entry_point_stubs import route_entry_points_to_stubs

VIDEO_MODEL_ID: Final = "deployment-123"
ENCODED_VIDEO_ID: Final = encode_video_id_with_provider("video_orig123", "volcengine", VIDEO_MODEL_ID)
RESOLVED_MODELS: Final = {VIDEO_MODEL_ID: "seedance-2.5"}


class FakeRequest:
    def __init__(self, headers: dict[str, str] | None = None, query: dict[str, str] | None = None):
        self.headers = headers or {}
        self.query_params = query or {}

    async def body(self) -> bytes:
        return b"{}"


@dataclass
class Harness:
    base_process: MagicMock
    handle_exc: AsyncMock
    router: MagicMock
    resolve_model: MagicMock
    ownership: AsyncMock

    def processor(self, index: int = -1) -> ProxyBaseLLMRequestProcessing:
        return self.base_process.call_args_list[index].args[0]

    def processor_data(self, index: int = -1) -> dict[str, object]:
        return dict(self.processor(index).data)

    def route_type(self) -> str:
        return self.base_process.call_args.kwargs["route_type"]


@pytest.fixture
def harness():
    logging = MagicMock(spec=ProxyLogging)
    router = route_entry_points_to_stubs(MagicMock(spec=Router))
    resolve_model = MagicMock(side_effect=lambda model_id, custom_llm_provider=None: RESOLVED_MODELS.get(model_id))
    router.resolve_model_name_from_model_id = resolve_model
    router.get_deployment.return_value = None

    with ExitStack() as stack:
        base_process = stack.enter_context(
            patch.object(ProxyBaseLLMRequestProcessing, "base_process_llm_request", autospec=True)
        )
        handle_exc = stack.enter_context(
            patch.object(
                ProxyBaseLLMRequestProcessing,
                "handle_llm_api_exception",
                AsyncMock(return_value=RuntimeError("handled")),
            )
        )
        stack.enter_context(
            patch.object(delete_endpoint, "get_custom_llm_provider_from_request_body", AsyncMock(return_value=None))
        )
        ownership = stack.enter_context(
            patch.object(delete_endpoint, "video_belongs_to_caller", AsyncMock(return_value=True))
        )
        stack.enter_context(patch("litellm.proxy.video_endpoints.ownership._signing_secret", return_value=None))
        stack.enter_context(patch.object(proxy_server, "llm_router", router))
        stack.enter_context(patch.object(proxy_server, "prisma_client", None))
        stack.enter_context(patch.object(proxy_server, "master_key", None))
        stack.enter_context(patch.object(proxy_server, "proxy_logging_obj", logging))
        stack.enter_context(patch.object(proxy_server, "general_settings", {}))
        stack.enter_context(patch.object(proxy_server, "proxy_config", MagicMock()))
        stack.enter_context(patch.object(proxy_server, "select_data_generator", MagicMock()))
        stack.enter_context(patch.object(proxy_server, "user_model", None))
        stack.enter_context(patch.object(proxy_server, "user_temperature", None))
        stack.enter_context(patch.object(proxy_server, "user_request_timeout", None))
        stack.enter_context(patch.object(proxy_server, "user_max_tokens", None))
        stack.enter_context(patch.object(proxy_server, "user_api_base", None))
        stack.enter_context(patch.object(proxy_server, "version", "test-version"))

        yield Harness(
            base_process=base_process,
            handle_exc=handle_exc,
            router=router,
            resolve_model=resolve_model,
            ownership=ownership,
        )


def _user() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key="sk-test")


async def call_delete(
    harness: Harness,
    video_id: str,
    *,
    headers: dict[str, str] | None = None,
    query: dict[str, str] | None = None,
):
    return await delete_endpoint.video_delete(
        video_id=video_id,
        request=FakeRequest(headers=headers, query=query),  # pyright: ignore[reportArgumentType]  # the handler only reads headers and query params
        fastapi_response=Response(),
        user_api_key_dict=_user(),
    )


@pytest.mark.asyncio
async def test_delete__encoded_id_routes_to_avideo_delete_with_provider_and_model(harness: Harness):
    response: Final = VideoObject(id="video_orig123", object="video", status="deleted")
    harness.base_process.return_value = response

    result = await call_delete(harness, ENCODED_VIDEO_ID)

    assert isinstance(result, VideoObject)
    assert result.status == "deleted"
    assert harness.route_type() == "avideo_delete"
    harness.resolve_model.assert_called_once_with(VIDEO_MODEL_ID, "volcengine")
    assert harness.processor_data() == {
        "video_id": ENCODED_VIDEO_ID,
        "custom_llm_provider": "volcengine",
        "model": "seedance-2.5",
    }
    assert harness.processor().served_model is None


@pytest.mark.asyncio
async def test_delete__plain_id_defaults_to_openai(harness: Harness):
    harness.base_process.return_value = VideoObject(id="video_plain", object="video", status="deleted")

    await call_delete(harness, "video_plain")

    harness.resolve_model.assert_not_called()
    assert harness.processor_data() == {
        "video_id": "video_plain",
        "custom_llm_provider": "openai",
    }


@pytest.mark.asyncio
async def test_delete__provider_override_that_conflicts_with_the_id_is_rejected(harness: Harness):
    with pytest.raises(ProxyException) as raised:
        await call_delete(harness, ENCODED_VIDEO_ID, headers={"custom-llm-provider": "azure"})

    assert raised.value.code == "400"
    assert raised.value.param == "custom_llm_provider"
    harness.resolve_model.assert_not_called()
    harness.base_process.assert_not_called()


@pytest.mark.asyncio
async def test_delete__provider_override_matching_the_id_is_accepted(harness: Harness):
    harness.base_process.return_value = VideoObject(id="video_orig123", object="video", status="deleted")

    await call_delete(harness, ENCODED_VIDEO_ID, headers={"custom-llm-provider": "volcengine"})

    data: Final = harness.processor_data()
    assert data["custom_llm_provider"] == "volcengine"
    assert data["model"] == "seedance-2.5"


@pytest.mark.asyncio
async def test_delete__plain_id_uses_the_requested_provider(harness: Harness):
    harness.base_process.return_value = VideoObject(id="video_plain", object="video", status="deleted")

    await call_delete(harness, "video_plain", headers={"custom-llm-provider": "azure"})

    assert harness.processor_data()["custom_llm_provider"] == "azure"


@pytest.mark.asyncio
async def test_delete__video_owned_by_another_key_or_team_is_rejected(harness: Harness):
    harness.ownership.return_value = False

    with pytest.raises(ProxyException) as raised:
        await call_delete(harness, ENCODED_VIDEO_ID)

    assert raised.value.code == "403"
    harness.base_process.assert_not_called()


@pytest.mark.asyncio
async def test_delete__video_owned_by_the_caller_is_allowed(harness: Harness):
    harness.ownership.return_value = True
    harness.base_process.return_value = VideoObject(id="video_orig123", object="video", status="deleted")

    await call_delete(harness, ENCODED_VIDEO_ID)

    harness.ownership.assert_awaited_once()
    assert harness.ownership.call_args.kwargs["video_id"] == ENCODED_VIDEO_ID
    harness.base_process.assert_called_once()


@pytest.mark.asyncio
async def test_delete__an_unsigned_video_without_an_ownership_record_is_rejected(harness: Harness):
    harness.ownership.return_value = None

    with pytest.raises(ProxyException) as raised:
        await call_delete(harness, ENCODED_VIDEO_ID)

    assert raised.value.code == "403"
    harness.base_process.assert_not_called()


@pytest.mark.asyncio
async def test_delete__restamps_the_response_id_with_the_decoded_model_id(harness: Harness):
    harness.base_process.return_value = VideoObject(
        id=encode_video_id_with_provider("video_orig123", "volcengine", ""),
        object="video",
        status="deleted",
    )

    result: Final = await call_delete(harness, ENCODED_VIDEO_ID)

    assert isinstance(result, VideoObject)
    assert decode_video_id_with_provider(result.id) == {
        "custom_llm_provider": "volcengine",
        "model_id": VIDEO_MODEL_ID,
        "video_id": "video_orig123",
    }


@pytest.mark.asyncio
async def test_delete__exception_is_routed_through_the_proxy_handler(harness: Harness):
    harness.base_process.side_effect = ValueError("provider boom")

    with pytest.raises(RuntimeError, match="handled"):
        await call_delete(harness, "video_plain")

    harness.handle_exc.assert_awaited_once()
    assert harness.handle_exc.call_args.kwargs["e"].args[0] == "provider boom"


def test_delete_route_accepts_delete_on_both_paths_and_reaches_the_handler(harness: Harness):
    harness.base_process.return_value = VideoObject(id="video_plain", object="video", status="deleted")
    app: Final = FastAPI()
    router: Final = APIRouter()
    delete_endpoint.register_video_delete_route(router)
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = _user

    with TestClient(app) as client:
        response: Final = client.delete(
            "/v1/videos/video_plain",
            headers={"custom-llm-provider": "volcengine"},
        )
        alternate_path: Final = client.delete("/videos/video_plain")

    assert response.status_code == 200, response.text
    assert response.json() == {
        "id": "video_plain",
        "object": "video",
        "status": "deleted",
        "created_at": None,
        "completed_at": None,
        "expires_at": None,
        "error": None,
        "progress": None,
        "remixed_from_video_id": None,
        "seconds": None,
        "size": None,
        "model": None,
        "usage": None,
    }
    assert alternate_path.status_code == 200, alternate_path.text
    assert harness.route_type() == "avideo_delete"
    assert harness.processor_data(0)["custom_llm_provider"] == "volcengine"


@pytest.mark.asyncio
async def test_route_request_sends_avideo_delete_to_the_sdk(monkeypatch: pytest.MonkeyPatch):
    called = AsyncMock(return_value=VideoObject(id="video_plain", object="video", status="deleted"))
    monkeypatch.setattr(litellm, "avideo_delete", called)

    endpoint: Final = await route_llm_request.route_request(
        data={"video_id": "video_plain", "custom_llm_provider": "volcengine"},
        llm_router=Router(model_list=[]),
        user_model=None,
        route_type="avideo_delete",
        user_api_key_dict=_user(),
    )
    result: Final = await endpoint

    assert result is called.return_value
    assert called.await_args is not None
    assert called.await_args.kwargs["video_id"] == "video_plain"
    assert called.await_args.kwargs["custom_llm_provider"] == "volcengine"
