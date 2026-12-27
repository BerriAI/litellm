import base64
import io
import json
from pathlib import Path
from typing import Final, cast

import httpx
import pytest
import respx

import litellm
from litellm import Router
from litellm.exceptions import AuthenticationError, UnsupportedParamsError
from litellm.litellm_core_utils.url_utils import SSRFError
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.tencent.videos.transformation import (
    TOKENHUB_VIDEO_TASKS_PATH,
    TencentVideoConfig,
    TencentVideoError,
    is_tokenhub_video_model,
)
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders
from litellm.types.videos.main import VideoCreateOptionalRequestParams, VideoObject
from litellm.types.videos.utils import decode_video_id_with_provider, encode_video_id_with_provider
from litellm.utils import ProviderConfigManager
from litellm.videos.main import avideo_content, avideo_generation, video_content

PNG_BYTES: Final = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
PNG_DATA_URL: Final = f"data:image/png;base64,{base64.b64encode(PNG_BYTES).decode()}"

API_BASE: Final = "https://tokenhub-intl.tencentcloudmaas.com/v1"
TASKS_URL: Final = f"{API_BASE}{TOKENHUB_VIDEO_TASKS_PATH}"
WAND_LITE: Final = "wand-vega-video-1.0-lite"
TASK_ID: Final = "wand-task-2026-001"
COS_SIGNED_URL: Final = (
    "https://wand-1250000000.cos.ap-guangzhou.myqcloud.com/outputs/cat.mp4"
    "?q-sign-algorithm=sha1&q-ak=AKIDtest&q-sign-time=1700000000;1700043200"
    "&q-key-time=1700000000;1700043200&q-header-list=host&q-url-param-list=&q-signature=deadbeef"
)


def _response(payload: object, status_code: int = 200) -> httpx.Response:
    return httpx.Response(status_code, json=payload, request=httpx.Request("GET", TASKS_URL))


def _create_body(
    params: dict[str, object], model: str = WAND_LITE, drop_params: bool | None = None
) -> dict[str, object]:
    config: Final = TencentVideoConfig()
    mapped: Final = config.map_openai_params(
        video_create_optional_params=cast(VideoCreateOptionalRequestParams, params),
        model=model,
        drop_params=drop_params is True,
    )
    body, files, url = config.transform_video_create_request(
        model=model,
        prompt="a cat walking across a bridge",
        api_base=API_BASE,
        video_create_optional_request_params=mapped,
        litellm_params=GenericLiteLLMParams(drop_params=drop_params),
        headers={},
    )
    assert (files, url) == ((), TASKS_URL)
    return body


def test_provider_config_registration():
    assert is_tokenhub_video_model(WAND_LITE)
    assert is_tokenhub_video_model(f"tencent/{WAND_LITE}")
    assert not is_tokenhub_video_model("hunyuan-turbo")
    assert not is_tokenhub_video_model("wand-vega-previs-1.0-lite")

    assert isinstance(
        ProviderConfigManager.get_provider_video_config(model=WAND_LITE, provider=LlmProviders.TENCENT),
        TencentVideoConfig,
    )
    assert isinstance(
        ProviderConfigManager.get_provider_video_config(model=None, provider=LlmProviders.TENCENT),
        TencentVideoConfig,
    )
    assert ProviderConfigManager.get_provider_video_config(model="hunyuan-turbo", provider=LlmProviders.TENCENT) is None


@pytest.mark.parametrize(
    ("api_base", "expected"),
    [
        (None, API_BASE),
        ("https://tokenhub-intl.tencentcloudmaas.com", API_BASE),
        ("https://tokenhub-intl.tencentcloudmaas.com/v1/", API_BASE),
        ("https://proxy.example.com/custom/v1", "https://proxy.example.com/custom/v1"),
        (TASKS_URL, API_BASE),
    ],
)
def test_complete_url_normalization(monkeypatch: pytest.MonkeyPatch, api_base: str | None, expected: str):
    monkeypatch.delenv("TENCENT_API_BASE", raising=False)
    assert TencentVideoConfig().get_complete_url(WAND_LITE, api_base, {}) == expected


def test_validate_environment_requires_api_key_and_ignores_global_litellm_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("TENCENT_API_KEY", raising=False)
    monkeypatch.setattr(litellm, "api_key", "sk-openai-should-not-leak")

    with pytest.raises(AuthenticationError, match="TENCENT_API_KEY"):
        TencentVideoConfig().validate_environment(headers={}, model=WAND_LITE)

    headers = TencentVideoConfig().validate_environment(headers={}, model=WAND_LITE, api_key="sk-tencent")
    assert headers["Authorization"] == "Bearer sk-tencent"
    assert headers["Content-Type"] == "application/json"


def test_seconds_and_prompt_mapping():
    body = _create_body({"seconds": "6"})

    assert body == {
        "model": WAND_LITE,
        "content": [{"type": "text", "text": "a cat walking across a bridge"}],
        "duration": 6,
    }


@pytest.mark.parametrize(
    ("size", "expected_ratio", "expected_resolution"),
    [
        ("1920x1080", "16:9", "1080P"),
        ("1080x1920", "9:16", "1080P"),
        ("768x768", "1:1", "768P"),
        ("1366x768", "16:9", "768P"),
        ("2560x1440", "16:9", "2K"),
        ("3840x2160", "16:9", "4K"),
        # Unsupported tier (720P) must be forwarded verbatim so upstream returns 400 rather than downgrading.
        ("1280x720", "16:9", "720P"),
    ],
)
def test_size_maps_to_ratio_and_resolution_without_downgrading(
    size: str, expected_ratio: str, expected_resolution: str
):
    body = _create_body({"size": size})

    assert body["ratio"] == expected_ratio
    assert body["resolution"] == expected_resolution


def test_explicit_resolution_and_ratio_passthrough():
    body = _create_body({"resolution": "720P", "ratio": "adaptive", "options": {"return_last_frame": True}})

    assert body["resolution"] == "720P"
    assert body["ratio"] == "adaptive"
    assert body["options"] == {"return_last_frame": True}


@pytest.mark.parametrize(
    "input_reference",
    [
        "https://cdn.example.com/first.png",
        PNG_BYTES,
        io.BytesIO(PNG_BYTES),
        ("frame.png", PNG_BYTES, "image/png"),
    ],
    ids=["url", "bytes", "bytesio", "tuple"],
)
def test_input_reference_maps_to_first_frame(input_reference: object):
    body = _create_body({"input_reference": input_reference})
    expected_url = input_reference if isinstance(input_reference, str) else PNG_DATA_URL

    assert body["content"] == [
        {"type": "text", "text": "a cat walking across a bridge"},
        {"type": "image_url", "image_url": {"url": expected_url}, "role": "first_frame"},
    ]


def test_input_reference_path_reads_file(tmp_path: Path):
    frame = tmp_path / "first.png"
    frame.write_bytes(PNG_BYTES)

    body = _create_body({"input_reference": frame})

    assert body["content"] == [
        {"type": "text", "text": "a cat walking across a bridge"},
        {"type": "image_url", "image_url": {"url": PNG_DATA_URL}, "role": "first_frame"},
    ]


def test_tokenhub_content_blocks_and_options_passthrough():
    extra_blocks = [
        {"type": "image_url", "image_url": {"url": "https://cdn.example.com/last.png"}, "role": "last_frame"},
        {"type": "video_url", "video_url": {"url": "https://cdn.example.com/ref.mp4"}, "role": "reference_video"},
        {"type": "audio_url", "audio_url": {"url": "https://cdn.example.com/ref.wav"}, "role": "reference_audio"},
    ]
    body = _create_body(
        {
            "input_reference": "https://cdn.example.com/first.png",
            "content": extra_blocks,
            "options": {"return_last_frame": True},
        }
    )

    assert body["content"] == [
        {"type": "text", "text": "a cat walking across a bridge"},
        {"type": "image_url", "image_url": {"url": "https://cdn.example.com/first.png"}, "role": "first_frame"},
        *extra_blocks,
    ]
    assert body["options"] == {"return_last_frame": True}


def test_text_item_in_content_is_rejected_to_preserve_guardrails_unless_drop_params():
    text_block = {"type": "text", "text": "unscanned prompt text"}
    media_block = {"type": "image_url", "image_url": {"url": "https://cdn.example.com/last.png"}, "role": "last_frame"}

    with pytest.raises(UnsupportedParamsError, match="put the text in prompt"):
        _create_body({"content": [text_block, media_block]})

    dropped = _create_body({"content": [text_block, media_block]}, drop_params=True)
    assert dropped["content"] == [
        {"type": "text", "text": "a cat walking across a bridge"},
        media_block,
    ]


def test_invalid_seconds_or_unknown_params_raise_unless_drop_params():
    with pytest.raises(UnsupportedParamsError):
        _create_body({"seconds": "not-a-number"})

    with pytest.raises(UnsupportedParamsError):
        _create_body({"seconds": "6", "duration": 8})

    with pytest.raises(UnsupportedParamsError):
        _create_body({"unexpected_field": 123})

    with pytest.raises(UnsupportedParamsError):
        _create_body({"callback_url": "http://169.254.169.254/hook"})

    dropped = _create_body({"seconds": "not-a-number", "unexpected_field": 123}, drop_params=True)
    assert "duration" not in dropped
    assert "unexpected_field" not in dropped


def test_create_response_201_encodes_provider_id():
    config = TencentVideoConfig()
    video = config.transform_video_create_response(
        model=WAND_LITE,
        raw_response=_response({"id": TASK_ID, "status": "queued", "created_at": 1700000000}, status_code=201),
        logging_obj=None,  # pyright: ignore[reportArgumentType]  # only litellm_params is read
        custom_llm_provider="tencent",
        request_data={"duration": 6, "resolution": "1080P", "ratio": "16:9"},
    )

    assert video.status == "queued"
    assert video.seconds == "6"
    assert video.size == "1920x1080"
    assert video.model == WAND_LITE
    decoded = decode_video_id_with_provider(video.id)
    assert decoded.get("video_id") == TASK_ID
    assert decoded.get("custom_llm_provider") == "tencent"


@pytest.mark.parametrize(
    ("upstream_status", "expected_status"),
    [
        ("queued", "queued"),
        ("running", "in_progress"),
        ("succeeded", "completed"),
        ("failed", "failed"),
        ("cancelled", "cancelled"),
    ],
)
def test_status_retrieve_maps_states_and_errors(upstream_status: str, expected_status: str):
    config = TencentVideoConfig()
    payload: dict[str, object] = {
        "id": TASK_ID,
        "status": upstream_status,
        "model": WAND_LITE,
        "resolution": "1080P",
        "ratio": "16:9",
        "duration": 6,
        "created_at": 1700000000,
        "updated_at": 1700000060,
    }
    if upstream_status == "failed":
        payload["error"] = {"code": "InvalidParameter", "message": "resolution 720P not supported"}

    video = config.transform_video_status_retrieve_response(
        raw_response=_response(payload),
        logging_obj=None,  # pyright: ignore[reportArgumentType]  # only litellm_params is read
        custom_llm_provider="tencent",
    )

    assert video.status == expected_status
    assert decode_video_id_with_provider(video.id).get("video_id") == TASK_ID
    if upstream_status == "failed":
        assert video.error == {"code": "InvalidParameter", "message": "resolution 720P not supported"}
        assert video.completed_at == 1700000060


@pytest.mark.parametrize("url", ["http://169.254.169.254/latest/meta-data/", "http://127.0.0.1:8080/x.mp4"])
def test_sync_content_download_refuses_internal_ssrf_urls(url: str):
    with pytest.raises(SSRFError):
        TencentVideoConfig().transform_video_content_response(
            raw_response=_response({"id": TASK_ID, "status": "succeeded", "content": {"video_url": url}}),
            logging_obj=None,  # pyright: ignore[reportArgumentType]  # unused by transform
        )


@pytest.mark.asyncio
async def test_async_content_download_refuses_internal_ssrf_urls():
    with pytest.raises(SSRFError):
        await TencentVideoConfig().async_transform_video_content_response(
            raw_response=_response(
                {
                    "id": TASK_ID,
                    "status": "succeeded",
                    "content": {"video_url": "http://169.254.169.254/latest/meta-data/"},
                }
            ),
            logging_obj=None,  # pyright: ignore[reportArgumentType]  # unused by transform
        )


@pytest.mark.asyncio
async def test_async_content_download_preserves_cos_signed_query_and_strips_auth(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "user_url_validation", False)
    seen_requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        if request.url.host.endswith(".myqcloud.com"):
            return httpx.Response(200, content=b"fake-mp4-bytes")
        return httpx.Response(
            200,
            json={"id": TASK_ID, "status": "succeeded", "content": {"video_url": COS_SIGNED_URL}},
        )

    encoded_id = encode_video_id_with_provider(TASK_ID, "tencent", WAND_LITE)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond),
        headers={"Authorization": "Bearer should-not-leak-to-cos"},
    ) as http_client:
        handler = AsyncHTTPHandler()
        await handler.close()
        handler.client = http_client
        content = await avideo_content(
            video_id=encoded_id,
            custom_llm_provider="tencent",
            api_key="sk-tencent",
            api_base=API_BASE,
            client=handler,
        )

    assert content == b"fake-mp4-bytes"
    assert len(seen_requests) == 2

    task_req, cos_req = seen_requests
    assert str(task_req.url) == f"{TASKS_URL}/{TASK_ID}"
    assert task_req.headers["authorization"] == "Bearer sk-tencent"

    # COS pre-signed URL query must not be re-encoded (semicolons preserved verbatim) and must omit Authorization.
    assert str(cos_req.url) == COS_SIGNED_URL
    assert b"q-sign-time=1700000000;1700043200" in cos_req.url.raw_path
    assert b"q-key-time=1700000000;1700043200" in cos_req.url.raw_path
    assert "authorization" not in cos_req.headers


def test_sync_content_download_preserves_cos_signed_query_and_strips_auth(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "user_url_validation", False)
    seen_requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        if request.url.host.endswith(".myqcloud.com"):
            return httpx.Response(200, content=b"sync-mp4-bytes")
        return httpx.Response(
            200,
            json={"id": TASK_ID, "status": "succeeded", "content": {"video_url": COS_SIGNED_URL}},
        )

    encoded_id = encode_video_id_with_provider(TASK_ID, "tencent", WAND_LITE)
    with httpx.Client(
        transport=httpx.MockTransport(respond),
        headers={"Authorization": "Bearer should-not-leak-to-cos"},
    ) as http_client:
        handler = HTTPHandler()
        handler.close()
        handler.client = http_client
        content = video_content(
            video_id=encoded_id,
            custom_llm_provider="tencent",
            api_key="sk-tencent",
            api_base=API_BASE,
            client=handler,
        )

    assert content == b"sync-mp4-bytes"
    assert len(seen_requests) == 2
    cos_req = seen_requests[1]
    assert str(cos_req.url) == COS_SIGNED_URL
    assert b"q-key-time=1700000000;1700043200" in cos_req.url.raw_path
    assert "authorization" not in cos_req.headers


def test_content_download_rejects_pending_and_failed_tasks():
    config = TencentVideoConfig()

    with pytest.raises(TencentVideoError) as pending_exc:
        config.transform_video_content_response(
            raw_response=_response({"id": TASK_ID, "status": "running"}),
            logging_obj=None,  # pyright: ignore[reportArgumentType]  # unused by transform
        )
    assert pending_exc.value.status_code == 400

    with pytest.raises(TencentVideoError) as failed_exc:
        config.transform_video_content_response(
            raw_response=_response(
                {"id": TASK_ID, "status": "failed", "error": {"code": "ContentPolicy", "message": "blocked"}}
            ),
            logging_obj=None,  # pyright: ignore[reportArgumentType]  # unused by transform
        )
    assert failed_exc.value.status_code == 400
    assert "blocked" in failed_exc.value.message


@pytest.mark.asyncio
async def test_extra_body_tokenhub_content_and_options_reach_the_wire():
    sent: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(201, json={"id": TASK_ID, "status": "queued"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http_client:
        handler = AsyncHTTPHandler()
        await handler.close()
        handler.client = http_client
        created = await avideo_generation(
            model=f"tencent/{WAND_LITE}",
            prompt="a cat walking across a bridge",
            seconds="6",
            size="1920x1080",
            api_key="sk-tencent",
            api_base=API_BASE,
            client=handler,
            extra_body={
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://cdn.example.com/last.png"},
                        "role": "last_frame",
                    }
                ],
                "options": {"return_last_frame": True},
            },
        )

    assert created.status == "queued"
    assert len(sent) == 1
    wire_body = cast(dict[str, object], json.loads(sent[0].content))
    assert wire_body == {
        "model": WAND_LITE,
        "content": [
            {"type": "text", "text": "a cat walking across a bridge"},
            {"type": "image_url", "image_url": {"url": "https://cdn.example.com/last.png"}, "role": "last_frame"},
        ],
        "ratio": "16:9",
        "resolution": "1080P",
        "duration": 6,
        "options": {"return_last_frame": True},
    }


def _wand_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "wand-video",
                "litellm_params": {
                    "model": f"tencent/{WAND_LITE}",
                    "api_key": "sk-tencent",
                    "api_base": API_BASE,
                },
            }
        ]
    )


@respx.mock
def test_sync_end_to_end_create_status_content_through_router(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "user_url_validation", False)
    litellm.in_memory_llm_clients_cache.flush_cache()
    create_route = respx.post(TASKS_URL).mock(
        return_value=httpx.Response(201, json={"id": TASK_ID, "status": "queued"})
    )
    status_route = respx.get(f"{TASKS_URL}/{TASK_ID}").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": TASK_ID,
                "status": "succeeded",
                "model": WAND_LITE,
                "content": {"video_url": COS_SIGNED_URL},
            },
        )
    )
    cos_route = respx.get(COS_SIGNED_URL).mock(return_value=httpx.Response(200, content=b"router-mp4"))

    router = _wand_router()
    created = cast(
        VideoObject,
        router.video_generation(  # pyright: ignore[reportAny]  # Router.video_generation returns Any
            model="wand-video",
            prompt="a cat walking across a bridge",
            seconds="6",
        ),
    )
    assert created.status == "queued"
    assert create_route.called

    polled = cast(
        VideoObject,
        router.video_status(  # pyright: ignore[reportAny]  # Router.video_status returns Any
            model="wand-video", video_id=created.id
        ),
    )
    assert polled.status == "completed"

    mp4 = cast(
        bytes,
        router.video_content(  # pyright: ignore[reportAny]  # Router.video_content returns Any
            model="wand-video", video_id=created.id
        ),
    )
    assert mp4 == b"router-mp4"

    assert len(status_route.calls) == 2
    assert len(cos_route.calls) == 1
    cos_req = cast(httpx.Request, cos_route.calls[0].request)
    assert str(cos_req.url) == COS_SIGNED_URL
    assert b"q-key-time=1700000000;1700043200" in cos_req.url.raw_path
    assert "authorization" not in cos_req.headers


@pytest.mark.asyncio
async def test_async_end_to_end_create_status_content_through_router(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "user_url_validation", False)
    monkeypatch.setattr(AsyncHTTPHandler, "should_use_aiohttp_transport", staticmethod(lambda: False))
    litellm.in_memory_llm_clients_cache.flush_cache()
    with respx.mock(assert_all_called=True) as mock_router:
        create_route = mock_router.post(TASKS_URL).mock(
            return_value=httpx.Response(201, json={"id": TASK_ID, "status": "queued"})
        )
        status_route = mock_router.get(f"{TASKS_URL}/{TASK_ID}").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": TASK_ID,
                    "status": "succeeded",
                    "model": WAND_LITE,
                    "content": {"video_url": COS_SIGNED_URL},
                },
            )
        )
        cos_route = mock_router.get(COS_SIGNED_URL).mock(return_value=httpx.Response(200, content=b"router-async-mp4"))

        router = _wand_router()
        created = cast(
            VideoObject,
            await router.avideo_generation(  # pyright: ignore[reportAny]  # Router.avideo_generation returns Any
                model="wand-video",
                prompt="a cat walking across a bridge",
                seconds="6",
            ),
        )
        assert created.status == "queued"
        assert create_route.called

        polled = cast(
            VideoObject,
            await router.avideo_status(  # pyright: ignore[reportAny]  # Router.avideo_status returns Any
                model="wand-video", video_id=created.id
            ),
        )
        assert polled.status == "completed"

        mp4 = cast(
            bytes,
            await router.avideo_content(  # pyright: ignore[reportAny]  # Router.avideo_content returns Any
                model="wand-video", video_id=created.id
            ),
        )
        assert mp4 == b"router-async-mp4"

        assert len(status_route.calls) == 2
        assert len(cos_route.calls) == 1
        cos_req = cast(httpx.Request, cos_route.calls[0].request)
        assert str(cos_req.url) == COS_SIGNED_URL
        assert b"q-key-time=1700000000;1700043200" in cos_req.url.raw_path
        assert "authorization" not in cos_req.headers
