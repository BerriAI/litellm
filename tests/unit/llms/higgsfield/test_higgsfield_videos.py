import json
from collections.abc import Mapping
from typing import Final

import httpx
import pytest

import litellm
from litellm.llms.custom_httpx import llm_http_handler
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.higgsfield.common_utils import HiggsfieldError, auth_headers, submit_url
from litellm.llms.higgsfield.videos.transformation import HiggsfieldVideoConfig
from litellm.types.videos.main import VideoObject
from litellm.types.videos.utils import decode_video_id_with_provider, encode_video_id_with_provider

BASE: Final = "https://higgsfield.test"
MODEL: Final = "meta/muse-video-2.0/text-to-video"
UNQUOTED_MODEL: Final = "kling-video/omni/first-last-frame"
QUOTE: Final = {"type": "estimate", "usd": "0.160"}
DESCRIPTION: Final = {"type": "description", "pricing_description": "Rates per second"}
VIDEO_URL: Final = "https://files.higgsfield.test/result.mp4"


async def _create(
    is_async: bool, model: str = MODEL, estimate: Mapping[str, object] = QUOTE, **params: object
) -> tuple[VideoObject, Mapping[str, object]]:
    sent: Final[dict[str, object]] = {}

    def answer(request: httpx.Request) -> httpx.Response:
        sent[request.url.path] = json.loads(request.content)
        if request.url.path.startswith("/estimate/"):
            return httpx.Response(200, json=estimate)
        return httpx.Response(200, json={"request_id": "r1", "status": "queued"})

    call: Final = {
        "model": f"higgsfield/{model}",
        "prompt": "a fox",
        "api_key": "id:secret",
        "api_base": BASE,
        **params,
    }
    if is_async:
        client: Final = AsyncHTTPHandler()
        client.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
        return await litellm.avideo_generation(**call, client=client), sent
    sync_client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(answer)))
    return litellm.video_generation(**call, client=sync_client), sent


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_create_bills_the_price_higgsfield_quotes_for_the_same_body(is_async: bool) -> None:
    video, sent = await _create(is_async, seconds="4", size="1280x720", extra_body={"seed": 7})

    expected: Final = {"prompt": "a fox", "duration": 4, "resolution": "720p", "aspect_ratio": "16:9", "seed": 7}
    assert sent == {f"/{MODEL}": expected, f"/estimate/{MODEL}": expected}
    assert (video.status, video.seconds) == ("queued", "4")
    assert decode_video_id_with_provider(video.id)["video_id"] == "r1"
    assert litellm.completion_cost(video, custom_llm_provider="higgsfield", call_type="create_video") == pytest.approx(
        0.16
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    ("params", "tier", "seconds"),
    [
        ({"seconds": "10", "extra_body": {"mode": "std"}}, "output_cost_per_second_720p", 10),
        ({"seconds": "10", "extra_body": {"mode": "pro"}}, "output_cost_per_second_1080p", 10),
        ({"seconds": "10", "size": "1280x720"}, "output_cost_per_second_720p", 10),
        ({"seconds": "10", "size": "1280x720", "extra_body": {"mode": "pro"}}, "output_cost_per_second_1080p", 10),
        (
            {
                "seconds": "3",
                "extra_body": {"multi_shots": True, "multi_prompt": [{"duration": 8}, {"duration": 7}]},
            },
            "output_cost_per_second",
            15,
        ),
        ({}, "output_cost_per_second", 5),
    ],
)
async def test_create_without_a_quote_bills_the_rate_of_the_requested_mode(
    is_async: bool, params: Mapping[str, object], tier: str, seconds: int
) -> None:
    video, _ = await _create(is_async, UNQUOTED_MODEL, DESCRIPTION, **params)

    rate: Final = litellm.model_cost[f"higgsfield/{UNQUOTED_MODEL}"][tier]
    assert litellm.completion_cost(video, custom_llm_provider="higgsfield", call_type="create_video") == pytest.approx(
        rate * seconds
    )


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("kling-video/v3.0/pro/image-to-video", {"image_url": "https://example.com/a.png"}),
        (
            "kling-video/o3/first-last-frame",
            {"first_frame_url": "https://example.com/a.png", "mode": "pro", "aspect_ratio": "9:16"},
        ),
        (
            "bytedance/seedance-2.5/reference-to-video",
            {"image_urls": ["https://example.com/a.png"], "resolution": "1080p", "aspect_ratio": "9:16"},
        ),
    ],
)
def test_image_and_size_go_in_the_fields_the_endpoint_has(model: str, expected: Mapping[str, object]) -> None:
    mapped: Final = HiggsfieldVideoConfig().map_openai_params(
        {"input_reference": "https://example.com/a.png", "size": "1080x1920"}, model, False
    )

    assert mapped == expected


@pytest.mark.parametrize(
    ("model", "size", "resolution"),
    [
        ("minimax/h3/text-to-video", "2560x1440", "2K"),
        ("lightricks/ltx-2.5/text-to-video/fast", "2560x1440", "2k"),
        ("bytedance/seedance-2.0/text-to-video", "3840x2160", "4k"),
    ],
)
def test_large_sizes_use_the_resolution_names_of_the_endpoint(model: str, size: str, resolution: str) -> None:
    mapped: Final = HiggsfieldVideoConfig().map_openai_params({"size": size}, model, False)

    assert mapped == {"resolution": resolution, "aspect_ratio": "16:9"}


@pytest.mark.asyncio
async def test_omitted_seconds_are_billed_at_the_default_length_of_the_model() -> None:
    video, _ = await _create(False, MODEL, DESCRIPTION)

    assert video.usage is not None
    assert video.usage["duration_seconds"] == 10


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("refusal", ["timeout", 503, 429])
@pytest.mark.parametrize(
    ("model", "card", "starts"),
    [(MODEL, {}, False), (MODEL, {"output_cost_per_second": 0.5}, True), (UNQUOTED_MODEL, {}, True)],
)
async def test_nothing_is_generated_without_a_quote_or_a_rate(
    is_async: bool, refusal: int | str, model: str, card: Mapping[str, float], starts: bool
) -> None:
    seen: Final[list[tuple[str, object]]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.path, request.extensions["timeout"]["read"]))
        if not request.url.path.startswith("/estimate/"):
            return httpx.Response(200, json={"request_id": "r1"})
        if refusal == "timeout":
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(int(refusal))

    async def create() -> VideoObject:
        call: Final = {"model": f"higgsfield/{model}", "prompt": "a", "api_key": "id:secret", "api_base": BASE, **card}
        if is_async:
            client: Final = AsyncHTTPHandler()
            client.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
            return await litellm.avideo_generation(**call, timeout=300, client=client)
        return litellm.video_generation(
            **call, timeout=300, client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(answer)))
        )

    if starts:
        await create()
    else:
        with pytest.raises(Exception, match="so nothing was generated"):
            await create()

    quotes: Final = [(f"/estimate/{model}", 10)] * 2
    assert seen == [*quotes, (f"/{model}", 300)] if starts else seen == quotes


def test_image_input_goes_as_a_url_and_keeps_its_own_aspect_ratio() -> None:
    mapped: Final = HiggsfieldVideoConfig().map_openai_params(
        {"input_reference": "https://example.com/a.png", "size": "1080x1920"},
        "alibaba/happy-horse/image-to-video",
        False,
    )

    assert mapped == {"image_url": "https://example.com/a.png", "resolution": "1080p"}


@pytest.mark.parametrize("reference", [b"\x89PNG\r\n\x1a\n", "http://example.com/a.png", "/etc/hosts"])
def test_image_input_that_higgsfield_cannot_fetch_is_refused(reference: object) -> None:
    with pytest.raises(HiggsfieldError, match="public https URL"):
        HiggsfieldVideoConfig().map_openai_params({"input_reference": reference}, MODEL, False)


def _status_transport(answer: Mapping[str, object]) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        if str(request.url) == VIDEO_URL:
            return httpx.Response(200, content=b"mp4")
        assert request.url.path == "/requests/r1/status"
        return httpx.Response(200, json={"request_id": "r1", **answer})

    return httpx.MockTransport(respond)


def _status_client(answer: Mapping[str, object]) -> HTTPHandler:
    return HTTPHandler(client=httpx.Client(transport=_status_transport(answer)))


@pytest.mark.parametrize(
    ("answer", "status", "error"),
    [
        ({"status": "in_progress"}, "in_progress", None),
        ({"status": "completed", "video": {"url": VIDEO_URL}}, "completed", None),
        ({"status": "failed", "error": "bad input"}, "failed", {"code": "failed", "message": "bad input"}),
        (
            {"status": "nsfw"},
            "failed",
            {"code": "nsfw", "message": "The generation was rejected by the content policy"},
        ),
    ],
)
def test_status_keeps_the_id_and_explains_failures(
    answer: Mapping[str, object], status: str, error: Mapping[str, str] | None
) -> None:
    video_id: Final = encode_video_id_with_provider("r1", "higgsfield", MODEL)

    video: Final = litellm.video_status(
        video_id=video_id, api_key="id:secret", api_base=BASE, client=_status_client(answer)
    )

    assert (video.id, video.status, video.error) == (video_id, status, error)


async def _content(status: Mapping[str, object], is_async: bool) -> bytes:
    call: Final = {
        "video_id": encode_video_id_with_provider("r1", "higgsfield", MODEL),
        "api_key": "id:secret",
        "api_base": BASE,
    }
    if not is_async:
        return litellm.video_content(**call, client=_status_client(status))
    client: Final = AsyncHTTPHandler()
    client.client = httpx.AsyncClient(transport=_status_transport(status))
    return await litellm.avideo_content(**call, client=client)


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_content_downloads_the_finished_file(monkeypatch: pytest.MonkeyPatch, is_async: bool) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)

    assert await _content({"status": "completed", "video": {"url": VIDEO_URL}}, is_async) == b"mp4"


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_content_of_an_unfinished_video_says_to_poll(is_async: bool) -> None:
    with pytest.raises(litellm.BadRequestError, match="not ready"):
        await _content({"status": "queued"}, is_async)


@pytest.mark.parametrize(
    ("model", "params"),
    [
        ("alibaba/happy-wan/video-edit", {"size": "1280x720"}),
        ("bytedance/seedance-2.5/video-edit", {"seconds": "5"}),
        ("kling-video/omni/image-reference", {"size": "3840x2160"}),
        ("minimax/h3/text-to-video", {"size": "1280x720"}),
    ],
)
def test_what_the_endpoint_has_no_field_for_is_refused_unless_dropped(model: str, params: Mapping[str, str]) -> None:
    config: Final = HiggsfieldVideoConfig()

    with pytest.raises(litellm.UnsupportedParamsError):
        config.map_openai_params({**params}, model, False)

    dropped: Final = config.map_openai_params({**params}, model, True)
    assert not {"duration", "mode"} & dropped.keys()
    assert dropped.get("resolution") in (None, "720p")


def test_a_first_frame_keeps_the_requested_shape_where_the_endpoint_takes_one() -> None:
    mapped: Final = HiggsfieldVideoConfig().map_openai_params(
        {"input_reference": "https://example.com/a.png", "size": "1080x1920"},
        "kling-video/omni/first-last-frame",
        False,
    )

    assert mapped == {"first_frame_url": "https://example.com/a.png", "mode": "pro", "aspect_ratio": "9:16"}


def test_litellm_options_stay_out_of_the_provider_body() -> None:
    bodies: Final[list[object]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"usd": 0.1, "request_id": "r1"})

    litellm.video_generation(
        model=f"higgsfield/{MODEL}",
        prompt="a",
        api_key="id:secret",
        api_base=BASE,
        drop_params=True,
        extra_query={"a": 1},
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(answer))),
    )

    assert bodies == [{"prompt": "a"}, {"prompt": "a"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_a_refused_estimate_is_asked_for_once_more(is_async: bool) -> None:
    estimates: Final[list[httpx.Request]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        if not request.url.path.startswith("/estimate/"):
            return httpx.Response(200, json={"request_id": "r1"})
        estimates.append(request)
        return httpx.Response(503) if len(estimates) == 1 else httpx.Response(200, json={"usd": 0.5})

    call: Final = {"model": f"higgsfield/{MODEL}", "prompt": "a", "api_key": "id:secret", "api_base": BASE}
    if is_async:
        client: Final = AsyncHTTPHandler()
        client.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
        video = await litellm.avideo_generation(**call, client=client)
    else:
        video = litellm.video_generation(
            **call, client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(answer)))
        )

    assert len(estimates) == 2
    assert video.usage is not None
    assert video.usage.get("provider_reported_cost_usd") == 0.5


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "params", "cost"),
    [
        ("alibaba/wan-3.0/text-to-video", {}, 5 * 0.15),
        ("alibaba/wan-3.0/text-to-video", {"seconds": "4", "size": "854x480"}, 4 * 0.0375),
        ("kling-video/v4.5-preview/text-to-video", {"seconds": "6"}, 6 * 0.197),
        ("kling-video/v4.5-preview/text-to-video", {"seconds": "6", "extra_body": {"draft": True}}, 6 * 0.049),
        ("bytedance/seedance-2.0/text-to-video", {"seconds": "5", "size": "3840x2160"}, 5 * 0.8907),
        ("kling-video/motion-control/pro", {"extra_body": {"video_url": "https://example.com/a.mp4"}}, 30 * 0.0779),
    ],
)
async def test_endpoints_priced_only_in_prose_are_billed_at_the_published_rate(
    model: str, params: Mapping[str, object], cost: float
) -> None:
    video, _ = await _create(False, model, DESCRIPTION, **params)

    assert litellm.completion_cost(video, custom_llm_provider="higgsfield", call_type="create_video") == pytest.approx(
        cost
    )


def test_default_video_rate_is_one_of_the_published_tiers() -> None:
    rows: Final = [
        row
        for name, row in litellm.model_cost.items()
        if name.startswith("higgsfield/") and "output_cost_per_second" in row
    ]

    assert len(rows) > 60
    for row in rows:
        tiers = {rate for name, rate in row.items() if name.startswith("output_cost_per_second_")}
        assert not tiers or row["output_cost_per_second"] in tiers


@pytest.mark.parametrize(("custom_price", "cost"), [({}, 0.16), ({"output_cost_per_second": 0.5}, 2.0)])
def test_a_price_set_by_the_operator_wins_over_the_quote(
    monkeypatch: pytest.MonkeyPatch, custom_price: Mapping[str, float], cost: float
) -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"usd": 0.16, "request_id": "r1"})

    client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(answer)))
    monkeypatch.setattr(llm_http_handler, "get_httpx_client", lambda **_: client)
    params: Final = {"model": f"higgsfield/{MODEL}", "api_key": "id:secret", "api_base": BASE, **custom_price}
    router: Final = litellm.Router(model_list=[{"model_name": "clip", "litellm_params": params}])

    video: Final = router.video_generation(model="clip", prompt="a", seconds="4")

    assert video._hidden_params["response_cost"] == pytest.approx(cost)


REFERENCE: Final = ["https://example.com/a.mp4"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "seconds", "fields", "cost"),
    [
        ("alibaba/wan-3.0/text-to-video", "15", {"draft": True}, 15 * 0.15),
        ("alibaba/wan-3.0/text-to-video", "15", {"mode": "std"}, 15 * 0.15),
        ("alibaba/wan-3.0/text-to-video", "15", {"multi_shots": True, "multi_prompt": [{"duration": 1}]}, 15 * 0.15),
        ("alibaba/wan-3.0/text-to-video", "15", {"resolution": " 480p"}, 15 * 0.15),
        ("alibaba/wan-3.0/text-to-video", None, {"duration": 0.001}, 5 * 0.15),
        ("kling-video/v3/motion-control/pro", None, {"duration": 1}, 30 * 0.1189),
        ("kling-video/o3/image-reference", "5", {"mode": "unknown"}, 5 * 0.086),
        ("kling-video/v4.5-preview/text-to-video", "6", {"draft": True, "resolution": "1080p"}, 6 * 0.197),
    ],
)
async def test_fields_the_endpoint_does_not_have_cannot_lower_the_cost(
    model: str, seconds: str | None, fields: Mapping[str, object], cost: float
) -> None:
    video, _ = await _create(
        False, model, DESCRIPTION, extra_body=fields, **({"seconds": seconds} if seconds is not None else {})
    )

    assert litellm.completion_cost(video, custom_llm_provider="higgsfield", call_type="create_video") == pytest.approx(
        cost
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    ("model", "fields", "cost"),
    [
        (
            "alibaba/happy-wan-prime/reference-to-video",
            {"video_urls": REFERENCE, "duration": 2, "resolution": "4k"},
            45 * 0.279 + 2 * 0.459,
        ),
        ("alibaba/happy-wan-prime/text-to-video", {"resolution": "4k", "dynamic_range": "hdr"}, 5 * 0.531),
        ("alibaba/happy-wan-prime/text-to-video", {"resolution": "4k", "dynamic_range": "sdr"}, 5 * 0.459),
        ("alibaba/wan-3.0/reference-to-video", {"video_urls": REFERENCE}, 5 * 0.3011),
        ("kling-video/o3/image-reference", {"sound": "on", "mode": "pro"}, 5 * 0.1075),
        ("kling-video/o3/image-reference", {"sound": "off", "mode": "pro"}, 5 * 0.086),
        ("minimax/h3/reference-to-video", {"image_urls": ["https://example.com/a.png"] * 7}, 5 * 0.13 + 2 * 0.08),
        ("higgsfield/cinema-studio/4.0", {"video_urls": REFERENCE}, (5 + 30) * 0.277344),
    ],
)
async def test_paid_options_are_part_of_the_published_price(
    is_async: bool, model: str, fields: Mapping[str, object], cost: float
) -> None:
    video, _ = await _create(is_async, model, DESCRIPTION, extra_body=fields)

    assert litellm.completion_cost(video, custom_llm_provider="higgsfield", call_type="create_video") == pytest.approx(
        cost
    )


@pytest.mark.parametrize("model", ["requests/r1/cancel", "files/generate-upload-url", "/estimate/a", "Requests/r1"])
def test_a_model_name_cannot_reach_another_api_route(model: str) -> None:
    with pytest.raises(HiggsfieldError, match="is not a Higgsfield model"):
        submit_url(BASE, model)


def test_caller_headers_cannot_carry_other_higgsfield_credentials() -> None:
    headers: Final = auth_headers({"HF-API-Key": "a", "hf-secret": "b", "X-Trace": "t"}, "id:secret")

    assert headers == {"X-Trace": "t", "Authorization": "Key id:secret", "Content-Type": "application/json"}
