import asyncio
import base64
import copy
import threading
import time
import uuid
from typing import Final
from unittest.mock import MagicMock

import pytest
from httpx import HTTPStatusError, Request, Response, TooManyRedirects

import litellm
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.litellm_core_utils.prompt_templates import image_handling
from litellm.litellm_core_utils.prompt_templates.image_handling import (
    MAX_CONCURRENT_REMOTE_MEDIA_FETCHES,
    RemoteMedia,
    async_convert_url_to_base64,
    async_fetch_remote_image,
    async_format_pdf_links,
    async_inline_remote_media,
    async_serves_pdf,
    convert_url_to_base64,
    fetch_remote_image,
    format_pdf_links,
    inline_remote_media,
    is_unformatted_pdf_link_image,
    serves_pdf,
)
from litellm.litellm_core_utils.url_utils import SSRFError
from tests.unit.litellm_core_utils.image_probe_server import (
    LARGE_IMAGE_REPEATS,
    MEBIBYTE,
    PDF_BODY,
    PNG_BODY,
    Served,
    large_chunked_image,
)


@pytest.fixture(autouse=True)
def _bypass_ssrf(monkeypatch):
    """Bypass SSRF validation in image handling tests — tests use fake URLs."""
    monkeypatch.setattr(
        image_handling,
        "safe_get",
        lambda client, url, **kw: client.get(url, follow_redirects=True),
    )


def test_data_url_is_returned_unchanged_without_fetch(monkeypatch):
    """
    A data URL is already inline base64 image data, so convert_url_to_base64
    must return it as-is instead of attempting an HTTP fetch.
    """

    class ExplodingClient:
        def get(self, url, follow_redirects=True):
            raise AssertionError("data URLs must not trigger an HTTP fetch")

    monkeypatch.setattr(litellm, "module_level_client", ExplodingClient())

    data_url = "data:image/png;base64,iVBORw0KGgo="

    assert convert_url_to_base64(data_url) == data_url


@pytest.mark.asyncio
async def test_async_data_url_is_returned_unchanged_without_fetch(monkeypatch):
    """
    The async path must short-circuit data URLs identically to the sync path,
    otherwise async OCR flows would attempt an impossible HTTP fetch.
    """

    class ExplodingAsyncClient:
        async def get(self, url, follow_redirects=True):
            raise AssertionError("data URLs must not trigger an HTTP fetch")

    monkeypatch.setattr(litellm, "module_level_aclient", ExplodingAsyncClient())

    data_url = "data:image/png;base64,iVBORw0KGgo="

    assert await async_convert_url_to_base64(data_url) == data_url


async def test_async_inline_remote_media_inlines_every_remote_part_shape(async_only_image_fetch):
    image_url = f"http://img.example/{uuid.uuid4()}.png"
    pdf_url = f"http://docs.example/{uuid.uuid4()}.pdf"
    messages = [
        {"role": "system", "content": "be terse"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this?"},
                {"type": "image_url", "image_url": {"url": image_url, "detail": "low"}},
                {"type": "image_url", "image_url": image_url},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                {"type": "file", "file": {"file_id": pdf_url}},
                {"type": "file", "file": {"file_id": image_url, "format": "image/png"}},
                {"type": "document", "source": {"type": "url", "url": pdf_url}, "title": "the doc"},
                {"type": "image", "source": {"type": "url", "url": image_url}},
                {"type": "document", "source": {"type": "file", "file_id": "file_abc"}},
            ],
        },
    ]
    snapshot = copy.deepcopy(messages)

    inlined = await async_inline_remote_media(messages)

    data_url = async_only_image_fetch.data_url
    base64_png = async_only_image_fetch.base64_png
    assert inlined[0] == {"role": "system", "content": "be terse"}
    assert inlined[1]["content"] == [
        {"type": "text", "text": "what is this?"},
        {"type": "image_url", "image_url": {"url": data_url, "detail": "low"}},
        {"type": "image_url", "image_url": data_url},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
        {"type": "file", "file": {"format": "application/pdf", "file_data": data_url}},
        {"type": "file", "file": {"format": "image/png", "file_data": data_url}},
        {
            "type": "document",
            "source": {"type": "base64", "media_type": "application/pdf", "data": base64_png},
            "title": "the doc",
        },
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64_png}},
        {"type": "document", "source": {"type": "file", "file_id": "file_abc"}},
    ]
    assert sorted(async_only_image_fetch.fetched) == sorted([image_url, pdf_url])
    assert messages == snapshot


def test_inline_remote_media_inlines_every_remote_part_shape(monkeypatch):
    image_url = f"http://img.example/{uuid.uuid4()}.png"
    pdf_url = f"http://docs.example/{uuid.uuid4()}.pdf"
    fetched = []

    def fake_convert(url):
        fetched.append(url)
        return f"data:image/png;base64,{url}"

    monkeypatch.setattr(image_handling, "convert_url_to_base64", fake_convert)
    messages = [
        {"role": "system", "content": "be terse"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this?"},
                {"type": "image_url", "image_url": {"url": image_url, "detail": "low"}},
                {"type": "image_url", "image_url": image_url},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                {"type": "image_url", "image_url": {"url": "s3://bucket/key.png"}},
                {"type": "file", "file": {"file_id": pdf_url}},
                {"type": "document", "source": {"type": "url", "url": pdf_url}, "title": "the doc"},
            ],
        },
    ]
    snapshot = copy.deepcopy(messages)

    inlined = inline_remote_media(messages, should_inline=image_handling.inline_remote_image_urls)

    data_url = f"data:image/png;base64,{image_url}"
    assert inlined[0] == {"role": "system", "content": "be terse"}
    assert inlined[1]["content"] == [
        {"type": "text", "text": "what is this?"},
        {"type": "image_url", "image_url": {"url": data_url, "detail": "low"}},
        {"type": "image_url", "image_url": data_url},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
        {"type": "image_url", "image_url": {"url": "s3://bucket/key.png"}},
        {"type": "file", "file": {"file_id": pdf_url}},
        {"type": "document", "source": {"type": "url", "url": pdf_url}, "title": "the doc"},
    ]
    assert fetched == [image_url]
    assert messages == snapshot


async def test_async_inline_remote_media_inlines_only_the_parts_the_predicate_accepts(async_only_image_fetch):
    files_api_prefix = "https://generativelanguage.googleapis.com/v1beta/files/"
    files_api_pdf = f"{files_api_prefix}{uuid.uuid4().hex}"
    hinted_image = f"https://img.example/{uuid.uuid4()}.png"
    plain_image = f"https://img.example/{uuid.uuid4()}.png"
    hinted_document = f"https://docs.example/{uuid.uuid4()}.pdf"
    seen = []

    def inline_unhinted_outside_files_api(media: RemoteMedia) -> bool:
        seen.append(media)
        return not media.url.startswith(files_api_prefix) and "format" not in media.fields

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "file", "file": {"file_id": files_api_pdf}},
                {"type": "image_url", "image_url": {"url": hinted_image, "format": "image/png"}},
                {"type": "image_url", "image_url": {"url": plain_image}},
                {"type": "image_url", "image_url": plain_image},
                {"type": "document", "source": {"type": "url", "url": hinted_document, "format": "application/pdf"}},
            ],
        }
    ]
    snapshot = copy.deepcopy(messages)

    inlined = await async_inline_remote_media(messages, should_inline=inline_unhinted_outside_files_api)

    assert inlined[0]["content"] == [
        {"type": "file", "file": {"file_id": files_api_pdf}},
        {"type": "image_url", "image_url": {"url": hinted_image, "format": "image/png"}},
        {"type": "image_url", "image_url": {"url": async_only_image_fetch.data_url}},
        {"type": "image_url", "image_url": async_only_image_fetch.data_url},
        {"type": "document", "source": {"type": "url", "url": hinted_document, "format": "application/pdf"}},
    ]
    assert async_only_image_fetch.fetched == [plain_image]
    assert [(media.url, dict(media.fields)) for media in seen[:5]] == [
        (files_api_pdf, {"file_id": files_api_pdf}),
        (hinted_image, {"url": hinted_image, "format": "image/png"}),
        (plain_image, {"url": plain_image}),
        (plain_image, {}),
        (hinted_document, {"type": "url", "url": hinted_document, "format": "application/pdf"}),
    ]
    assert messages == snapshot


async def test_async_inline_remote_media_inlines_a_shared_url_only_where_the_predicate_accepts_it(
    async_only_image_fetch,
):
    shared = f"https://img.example/{uuid.uuid4()}.png"
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": shared, "format": "image/png"}},
                {"type": "image_url", "image_url": {"url": shared}},
            ],
        }
    ]

    inlined = await async_inline_remote_media(messages, should_inline=lambda media: "format" not in media.fields)

    assert inlined[0]["content"] == [
        {"type": "image_url", "image_url": {"url": shared, "format": "image/png"}},
        {"type": "image_url", "image_url": {"url": async_only_image_fetch.data_url}},
    ]
    assert async_only_image_fetch.fetched == [shared]


async def test_async_inline_remote_media_cancels_the_other_fetches_when_one_fails(monkeypatch):
    missing = f"http://img.example/{uuid.uuid4()}-missing.png"
    slow = f"http://img.example/{uuid.uuid4()}-slow.png"
    slow_fetch_outcomes = []

    async def serve(client, url, **kwargs):
        if url == missing:
            return Response(404, request=Request("GET", url))
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            slow_fetch_outcomes.append("cancelled")
            raise
        slow_fetch_outcomes.append("finished")
        return Response(200, content=b"\x89PNG", headers={"content-type": "image/png"}, request=Request("GET", url))

    monkeypatch.setattr(image_handling, "async_safe_get", serve)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": missing}},
                {"type": "image_url", "image_url": {"url": slow}},
            ],
        }
    ]
    started = time.perf_counter()

    with pytest.raises(litellm.ImageFetchError, match="Status code: 404"):
        await async_inline_remote_media(messages)

    assert slow_fetch_outcomes == ["cancelled"]
    assert time.perf_counter() - started < 1


_SSRF_VERDICTS = (
    SSRFError(
        "URL targets a blocked address (10.0.0.8). If this is a legitimate internal service, "
        "add the host to `user_url_allowed_hosts` in litellm_settings."
    ),
    SSRFError("DNS resolution failed for 'internal.example': [Errno 8] nodename nor servname provided, or not known"),
    SSRFError("No addresses found for 'internal.example'"),
)


def _assert_verdict_free_messages(messages, url):
    assert len(messages) == len(_SSRF_VERDICTS)
    assert len(set(messages)) == 1, "a caller must not be able to tell a blocked host from one that does not resolve"
    message = messages[0]
    assert "The proxy could not resolve this host or its URL policy rejected it" in message
    assert "user_url_allowed_hosts" in message
    assert url in message
    assert "10.0.0.8" not in message
    assert "DNS" not in message
    assert "No addresses" not in message


async def test_async_convert_url_to_base64_hides_the_ssrf_verdict_and_does_not_retry(monkeypatch):
    attempts = []
    messages = []
    url = f"http://internal.example/{uuid.uuid4()}.png"

    for verdict in _SSRF_VERDICTS:

        async def block(client, fetched_url, verdict=verdict, **kwargs):
            attempts.append(fetched_url)
            raise verdict

        monkeypatch.setattr(image_handling, "async_safe_get", block)
        with pytest.raises(litellm.ImageFetchError) as raised:
            await async_convert_url_to_base64(url)
        messages.append(raised.value.message)

    assert attempts == [url] * len(_SSRF_VERDICTS)
    _assert_verdict_free_messages(messages, url)


def test_convert_url_to_base64_hides_the_ssrf_verdict_and_does_not_retry(monkeypatch):
    attempts = []
    messages = []
    url = f"http://internal.example/{uuid.uuid4()}.png"

    for verdict in _SSRF_VERDICTS:

        def block(client, fetched_url, verdict=verdict, **kwargs):
            attempts.append(fetched_url)
            raise verdict

        monkeypatch.setattr(image_handling, "safe_get", block)
        with pytest.raises(litellm.ImageFetchError) as raised:
            convert_url_to_base64(url)
        messages.append(raised.value.message)

    assert attempts == [url] * len(_SSRF_VERDICTS)
    _assert_verdict_free_messages(messages, url)


def test_convert_url_to_base64_retries_within_one_deadline(monkeypatch):
    timeouts = []

    def time_out(client, url, timeout=None, **kwargs):
        timeouts.append(timeout)
        time.sleep(timeout)
        raise litellm.Timeout(message="timed out", model="", llm_provider="")

    monkeypatch.setattr(image_handling, "safe_get", time_out)
    started = time.monotonic()
    with pytest.raises(litellm.ImageFetchError, match="after 3 attempts"):
        convert_url_to_base64(f"https://slow.example/{uuid.uuid4()}.png", timeout=0.3)

    assert time.monotonic() - started < 0.6
    assert len(timeouts) == 1 and 0 < timeouts[0] <= 0.3


async def test_async_convert_url_to_base64_retries_within_one_deadline(monkeypatch):
    timeouts = []

    async def time_out(client, url, timeout=None, **kwargs):
        timeouts.append(timeout)
        await asyncio.sleep(timeout)
        raise litellm.Timeout(message="timed out", model="", llm_provider="")

    monkeypatch.setattr(image_handling, "async_safe_get", time_out)
    started = time.monotonic()
    with pytest.raises(litellm.ImageFetchError, match="after 3 attempts"):
        await async_convert_url_to_base64(f"https://slow.example/{uuid.uuid4()}.png", timeout=0.3)

    assert time.monotonic() - started < 0.6
    assert len(timeouts) == 1 and 0 < timeouts[0] <= 0.3


def test_convert_url_to_base64_still_retries_fast_failures_three_times(monkeypatch):
    attempts = []

    def refuse(client, url, timeout=None, **kwargs):
        attempts.append(timeout)
        raise ConnectionError("refused")

    monkeypatch.setattr(image_handling, "safe_get", refuse)
    with pytest.raises(litellm.ImageFetchError, match="after 3 attempts"):
        convert_url_to_base64(f"https://down.example/{uuid.uuid4()}.png", timeout=30.0)

    assert len(attempts) == 3 and all(0 < timeout <= 30.0 for timeout in attempts)


async def test_async_inline_remote_media_caps_in_flight_fetches_per_request(monkeypatch):
    in_flight = {"now": 0, "peak": 0}

    async def serve_png_slowly(client, url, **kwargs):
        in_flight["now"] += 1
        in_flight["peak"] = max(in_flight["peak"], in_flight["now"])
        await asyncio.sleep(0.01)
        in_flight["now"] -= 1
        return Response(200, content=b"\x89PNG", headers={"content-type": "image/png"}, request=Request("GET", url))

    monkeypatch.setattr(image_handling, "async_safe_get", serve_png_slowly)
    urls = [f"https://img.example/{uuid.uuid4()}.png" for _ in range(MAX_CONCURRENT_REMOTE_MEDIA_FETCHES + 5)]
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}} for url in urls]}]

    inlined = await async_inline_remote_media(messages)

    assert in_flight["peak"] == MAX_CONCURRENT_REMOTE_MEDIA_FETCHES
    assert all(part["image_url"]["url"].startswith("data:image/png;base64,") for part in inlined[0]["content"])


async def test_async_inline_remote_media_leaves_messages_without_remote_parts_alone(async_only_image_fetch):
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}],
        },
    ]

    assert await async_inline_remote_media(messages) is messages
    assert async_only_image_fetch.fetched == []


async def test_async_inline_remote_media_raises_image_fetch_error_when_the_fetch_fails(monkeypatch):
    async def serve_404(client, url, **kwargs):
        return Response(404, request=Request("GET", url))

    monkeypatch.setattr(image_handling, "async_safe_get", serve_404)
    url = f"http://img.example/{uuid.uuid4()}.png"

    with pytest.raises(litellm.ImageFetchError, match="Status code: 404"):
        await async_inline_remote_media([{"role": "user", "content": [{"type": "image_url", "image_url": url}]}])


async def _serves_pdf(mode: str, url: str, **kwargs) -> bool:
    return serves_pdf(url, **kwargs) if mode == "sync" else await async_serves_pdf(url, **kwargs)


async def _format_pdf_links(mode, messages):
    if mode == "sync":
        return format_pdf_links(messages, should_probe=is_unformatted_pdf_link_image)
    return await async_format_pdf_links(messages, should_probe=is_unformatted_pdf_link_image)


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_serves_pdf_asks_for_only_the_leading_kilobyte(probe_server, mode):
    url = probe_server.serve("/files/report.pdf", Served())

    assert await _serves_pdf(mode, url) is True
    assert probe_server.seen == [("/files/report.pdf", "bytes=0-1023")]


@pytest.mark.parametrize("mode", ("sync", "async"))
@pytest.mark.parametrize(
    ("served", "expected"),
    (
        (Served(content_type="application/pdf", body=PNG_BODY), True),
        (Served(content_type="Application/X-PDF; charset=binary", body=b""), True),
        (Served(content_type="binary/octet-stream", body=PDF_BODY), True),
        (Served(content_type=None, body=PDF_BODY), True),
        (Served(content_type="application/octet-stream", body=b"\n" * 1000 + PDF_BODY), True),
        (Served(content_type="application/octet-stream", body=b"\n" * 1024 + PDF_BODY), False),
        (Served(content_type="binary/octet-stream", body=PNG_BODY), False),
        (Served(content_type="image/png", body=PDF_BODY), False),
        (Served(content_type="text/html", body=b"<html>%PDF-</html>"), False),
        (Served(status=404, content_type="application/pdf"), False),
        (Served(honors_range=False), True),
    ),
    ids=(
        "served-pdf",
        "served-x-pdf",
        "generic-type-pdf-bytes",
        "no-type-pdf-bytes",
        "signature-inside-the-first-kilobyte",
        "signature-past-the-first-kilobyte",
        "generic-type-png-bytes",
        "served-png",
        "served-html",
        "not-found",
        "range-ignored",
    ),
)
async def test_serves_pdf_trusts_a_specific_served_type_and_sniffs_a_generic_one(probe_server, mode, served, expected):
    url = probe_server.serve(f"/{uuid.uuid4()}/report.pdf", served)

    assert await _serves_pdf(mode, url) is expected


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_serves_pdf_makes_no_request_when_url_downloads_are_disabled(probe_server, monkeypatch, mode):
    monkeypatch.setattr(image_handling, "MAX_IMAGE_URL_DOWNLOAD_SIZE_MB", 0)
    url = probe_server.serve("/report.pdf", Served(content_type="application/pdf"))

    assert await _serves_pdf(mode, url) is False
    assert probe_server.seen == []


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_serves_pdf_is_false_when_the_host_refuses_the_connection(probe_server, mode):
    assert await _serves_pdf(mode, "http://127.0.0.1:1/report.pdf") is False


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_serves_pdf_is_false_without_a_request_when_the_ssrf_check_blocks_the_link(probe_server, monkeypatch, mode):
    monkeypatch.setattr(litellm, "user_url_validation", True)
    url = probe_server.serve("/report.pdf", Served(content_type="application/pdf"))

    assert await _serves_pdf(mode, url) is False
    assert probe_server.seen == []


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_serves_pdf_stops_reading_after_the_leading_kilobyte_when_the_host_ignores_range(probe_server, mode):
    rest_of_body_sent = threading.Event()
    url = probe_server.serve(
        "/report.pdf", Served(honors_range=False, declared_length=1024**3, hold_open_until=rest_of_body_sent)
    )

    try:
        assert await _serves_pdf(mode, url) is True
    finally:
        rest_of_body_sent.set()


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_serves_pdf_gives_up_within_its_timeout_when_the_host_sends_one_byte_at_a_time(probe_server, mode):
    url = probe_server.serve("/report.pdf", Served(body=b"0" * 1024, honors_range=False, drip_every=0.02))
    started = time.monotonic()

    assert await _serves_pdf(mode, url, timeout=0.5) is False
    assert time.monotonic() - started < 3


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_serves_pdf_reuses_a_link_verdict_instead_of_probing_the_link_again(probe_server, mode):
    pdf_link = probe_server.serve("/a/report.pdf", Served())
    png_link = probe_server.serve("/a/page.pdf", Served(content_type="image/png", body=PNG_BODY))

    verdicts = [await _serves_pdf(mode, url) for url in (pdf_link, png_link, pdf_link, png_link)]

    assert verdicts == [True, False, True, False]
    assert [path for path, _ in probe_server.seen] == ["/a/report.pdf", "/a/page.pdf"]


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_serves_pdf_remembers_a_timed_out_probe_so_the_next_turn_does_not_wait_again(probe_server, mode):
    host_answers = threading.Event()
    url = probe_server.serve("/report.pdf", Served(respond_after=host_answers))

    try:
        first = await _serves_pdf(mode, url, timeout=0.3)
        started = time.monotonic()
        second = await _serves_pdf(mode, url, timeout=0.3)
        second_took = time.monotonic() - started
    finally:
        host_answers.set()

    assert (first, second) == (False, False)
    assert second_took < 0.1
    assert probe_server.seen == [("/report.pdf", "bytes=0-1023")]


@pytest.mark.parametrize("mode", ("sync", "async"))
@pytest.mark.parametrize("status", (404, 503))
async def test_serves_pdf_probes_a_link_again_a_minute_after_its_host_answered_an_error(
    probe_server, monkeypatch, mode, status
):
    clock: Final = MagicMock(return_value=1_000.0)
    monkeypatch.setattr(image_handling, "pdf_probe_verdicts", InMemoryCache(clock=clock))
    url = probe_server.serve("/report.pdf", Served(status=status))

    while_down = await _serves_pdf(mode, url)
    probe_server.serve("/report.pdf", Served())
    clock.return_value = 1_030.0
    within_the_minute = await _serves_pdf(mode, url)
    clock.return_value = 1_061.0
    after_the_minute = await _serves_pdf(mode, url)

    assert (while_down, within_the_minute, after_the_minute) == (False, False, True)
    assert len(probe_server.seen) == 2


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_format_pdf_links_marks_only_links_that_serve_a_pdf(probe_server, mode):
    pdf_link = probe_server.serve("/a/report.pdf", Served())
    query_link = probe_server.serve("/a/download?file=summary.pdf", Served(content_type="application/pdf"))
    png_at_pdf_link = probe_server.serve("/a/page.pdf?fm=png", Served(content_type="image/png", body=PNG_BODY))
    png_link = f"{probe_server.base_url}/a/photo.png"
    messages = [
        {"role": "system", "content": "read the files"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "compare"},
                {"type": "image_url", "image_url": {"url": pdf_link, "detail": "high"}, "cache_control": {"type": "ephemeral"}},
                {"type": "image_url", "image_url": query_link},
                {"type": "image_url", "image_url": {"url": png_at_pdf_link}},
                {"type": "image_url", "image_url": {"url": png_link}},
                {"type": "image_url", "image_url": {"url": pdf_link, "format": "image/png"}},
            ],
        },
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": pdf_link}}]},
    ]
    original = copy.deepcopy(messages)

    formatted = await _format_pdf_links(mode, messages)

    assert messages == original
    assert formatted == (
        messages[0],
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "compare"},
                {
                    "type": "image_url",
                    "image_url": {"url": pdf_link, "detail": "high", "format": "application/pdf"},
                    "cache_control": {"type": "ephemeral"},
                },
                {"type": "image_url", "image_url": {"url": query_link, "format": "application/pdf"}},
                {"type": "image_url", "image_url": {"url": png_at_pdf_link}},
                {"type": "image_url", "image_url": {"url": png_link}},
                {"type": "image_url", "image_url": {"url": pdf_link, "format": "image/png"}},
            ],
        },
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": pdf_link, "format": "application/pdf"}}]},
    )
    assert sorted(path for path, _ in probe_server.seen) == ["/a/download?file=summary.pdf", "/a/page.pdf?fm=png", "/a/report.pdf"]


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_format_pdf_links_probes_every_link_at_once(probe_server, mode):
    both_in_flight = threading.Barrier(2, timeout=5)
    links = [probe_server.serve(f"/{name}.pdf", Served(barrier=both_in_flight)) for name in ("first", "second")]
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": link}} for link in links]}]

    formatted = await _format_pdf_links(mode, messages)

    assert [part["image_url"]["format"] for part in formatted[0]["content"]] == ["application/pdf", "application/pdf"]


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_format_pdf_links_leaves_messages_without_pdf_links_alone(probe_server, mode):
    messages = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"{probe_server.base_url}/a.png"}}]},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:application/pdf;base64,JVBERi0="}}]},
    ]

    assert await _format_pdf_links(mode, messages) == tuple(messages)
    assert probe_server.seen == []


async def _convert_url_to_base64(mode: str, url: str) -> str:
    return convert_url_to_base64(url) if mode == "sync" else await async_convert_url_to_base64(url)


def _image_path() -> str:
    return f"/{uuid.uuid4()}.png"


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_convert_url_to_base64_raises_on_an_error_status(probe_server, mode):
    url = probe_server.serve(_image_path(), Served(status=404, content_type="text/plain", body=b"missing"))

    with pytest.raises(litellm.ImageFetchError, match="Status code: 404"):
        await _convert_url_to_base64(mode, url)


def test_completion_with_invalid_image_url(probe_server):
    url = probe_server.serve(_image_path(), Served(status=404, content_type="text/plain", body=b"missing"))
    messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {"url": url}}]}]

    with pytest.raises(litellm.ImageFetchError) as excinfo:
        litellm.completion(model="gemini/gemini-pro", messages=messages, api_key="test")

    assert excinfo.value.status_code == 400
    assert "Unable to fetch image" in str(excinfo.value)


@pytest.mark.parametrize("mode", ("sync", "async"))
@pytest.mark.parametrize("chunked", (True, False), ids=("chunked", "declared_length"))
async def test_convert_url_to_base64_stops_reading_an_image_at_the_size_limit(probe_server, monkeypatch, mode, chunked):
    monkeypatch.setattr(image_handling, "MAX_IMAGE_URL_DOWNLOAD_SIZE_MB", 1)
    path = _image_path()
    finished = threading.Event()
    served = Served(
        content_type="image/png", body=b"0" * MEBIBYTE, repeats=LARGE_IMAGE_REPEATS, chunked=chunked, finished=finished
    )
    url = probe_server.serve(path, served)

    with pytest.raises(litellm.ImageFetchError, match=r"exceeds maximum allowed size \(1MB\)"):
        await _convert_url_to_base64(mode, url)

    assert await asyncio.to_thread(finished.wait, 30)
    assert probe_server.sent[path] < LARGE_IMAGE_REPEATS * MEBIBYTE // 4


@pytest.mark.parametrize("mode", ("sync", "async"))
@pytest.mark.parametrize(("size", "fits"), ((1024, True), (1025, False)))
async def test_convert_url_to_base64_accepts_an_image_of_exactly_the_size_limit(
    probe_server, monkeypatch, mode, size, fits
):
    monkeypatch.setattr(image_handling, "MAX_IMAGE_URL_DOWNLOAD_SIZE_MB", 1 / 1024)
    body = PNG_BODY.ljust(size, b"0")
    url = probe_server.serve(_image_path(), Served(content_type="image/png", body=body, chunked=True))

    if fits:
        assert await _convert_url_to_base64(mode, url) == f"data:image/png;base64,{base64.b64encode(body).decode()}"
        return
    with pytest.raises(litellm.ImageFetchError, match="exceeds maximum allowed size"):
        await _convert_url_to_base64(mode, url)


COMPRESSIBLE_BODY: Final = PNG_BODY.ljust(64 * 1024, b"0")


async def _convert_url_to_base64_within_budget(mode: str, url: str, max_bytes: int) -> str:
    if mode == "sync":
        return convert_url_to_base64(url, max_bytes=max_bytes)
    return await async_convert_url_to_base64(url, max_bytes=max_bytes)


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_convert_url_to_base64_lets_the_host_compress_the_image(probe_server, mode):
    path = _image_path()
    finished = threading.Event()
    url = probe_server.serve(
        path, Served(content_type="image/png", body=COMPRESSIBLE_BODY, gzip="when_accepted", finished=finished)
    )

    assert await _convert_url_to_base64(mode, url) == (
        f"data:image/png;base64,{base64.b64encode(COMPRESSIBLE_BODY).decode()}"
    )
    assert await asyncio.to_thread(finished.wait, 30)
    assert probe_server.sent[path] < len(COMPRESSIBLE_BODY) // 4


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_convert_url_to_base64_asks_for_an_uncompressed_image_within_a_request_budget(probe_server, mode):
    path = _image_path()
    finished = threading.Event()
    url = probe_server.serve(
        path, Served(content_type="image/png", body=COMPRESSIBLE_BODY, gzip="when_accepted", finished=finished)
    )

    assert await _convert_url_to_base64_within_budget(mode, url, MEBIBYTE) == (
        f"data:image/png;base64,{base64.b64encode(COMPRESSIBLE_BODY).decode()}"
    )
    assert await asyncio.to_thread(finished.wait, 30)
    assert probe_server.sent[path] == len(COMPRESSIBLE_BODY)


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_convert_url_to_base64_refuses_a_gzipped_image_within_a_request_budget(probe_server, mode):
    url = probe_server.serve(_image_path(), Served(content_type="image/png", body=COMPRESSIBLE_BODY, gzip="always"))

    with pytest.raises(litellm.ImageFetchError, match="compressed the image with gzip"):
        await _convert_url_to_base64_within_budget(mode, url, MEBIBYTE)


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_convert_url_to_base64_decodes_an_image_gzipped_against_the_request(probe_server, mode):
    url = probe_server.serve(_image_path(), Served(content_type="image/png", body=PNG_BODY, gzip="always"))

    assert await _convert_url_to_base64(mode, url) == f"data:image/png;base64,{base64.b64encode(PNG_BODY).decode()}"


@pytest.mark.parametrize("mode", ("sync", "async"))
@pytest.mark.parametrize("content_encoding", ("br", "zstd", "gzip, gzip", "gzip, br"))
async def test_convert_url_to_base64_refuses_a_compression_with_no_size_bound(probe_server, mode, content_encoding):
    url = probe_server.serve(
        _image_path(), Served(content_type="image/png", body=PNG_BODY, content_encoding=content_encoding)
    )

    with pytest.raises(litellm.ImageFetchError, match=f"compressed the image with {content_encoding}"):
        await _convert_url_to_base64(mode, url)


@pytest.mark.parametrize("mode", ("sync", "async"))
@pytest.mark.parametrize("content_encoding", ("identity", "none", "x-unknown"))
async def test_convert_url_to_base64_reads_an_image_whose_encoding_is_not_a_compression(
    probe_server, mode, content_encoding
):
    url = probe_server.serve(
        _image_path(), Served(content_type="image/png", body=PNG_BODY, content_encoding=content_encoding)
    )

    assert await _convert_url_to_base64(mode, url) == f"data:image/png;base64,{base64.b64encode(PNG_BODY).decode()}"


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_convert_url_to_base64_sends_the_query_string_unchanged(probe_server, mode):
    path = f"{_image_path()}?size=1&size=2&raw&sig=a%2Fb"
    url = probe_server.serve(path, Served(content_type="image/png", body=PNG_BODY))

    assert await _convert_url_to_base64(mode, url) == f"data:image/png;base64,{base64.b64encode(PNG_BODY).decode()}"
    assert probe_server.seen == [(path, None)]


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_convert_url_to_base64_names_the_requested_url_when_a_redirect_target_is_refused(probe_server, mode):
    target = probe_server.serve(_image_path(), Served(content_type="image/png", body=PNG_BODY, content_encoding="br"))
    url = probe_server.serve(_image_path(), Served(status=302, body=b"", location=target))

    with pytest.raises(litellm.ImageFetchError) as excinfo:
        await _convert_url_to_base64(mode, url)

    assert str(excinfo.value).endswith(f"url={url}")


async def _fetch_remote_image(mode: str, url: str) -> Response:
    if mode == "sync":
        return fetch_remote_image(litellm.module_level_client.client, url)
    return await async_fetch_remote_image(litellm.module_level_aclient.client, url)


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_fetch_remote_image_stops_reading_at_the_size_limit(probe_server, monkeypatch, mode):
    monkeypatch.setattr(image_handling, "MAX_IMAGE_URL_DOWNLOAD_SIZE_MB", 1)
    path = _image_path()
    finished = threading.Event()
    url = probe_server.serve(path, large_chunked_image(finished))

    with pytest.raises(litellm.ImageFetchError, match=r"exceeds maximum allowed size \(1MB\)"):
        await _fetch_remote_image(mode, url)

    assert await asyncio.to_thread(finished.wait, 30)
    assert probe_server.sent[path] < LARGE_IMAGE_REPEATS * MEBIBYTE // 4


def _redirect_with_a_large_body(location: str, finished: threading.Event) -> Served:
    return Served(
        status=302,
        content_type="text/html",
        body=b"0" * MEBIBYTE,
        honors_range=False,
        repeats=LARGE_IMAGE_REPEATS,
        chunked=True,
        location=location,
        finished=finished,
    )


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_fetch_remote_image_follows_a_redirect_without_reading_the_redirect_body(probe_server, mode):
    finished = threading.Event()
    image = probe_server.serve(_image_path(), Served(content_type="image/png", body=PNG_BODY))
    path = _image_path()
    url = probe_server.serve(path, _redirect_with_a_large_body(image, finished))

    assert (await _fetch_remote_image(mode, url)).content == PNG_BODY
    assert await asyncio.to_thread(finished.wait, 30)
    assert probe_server.sent[path] < LARGE_IMAGE_REPEATS * MEBIBYTE // 4


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_serves_pdf_follows_a_redirect_without_reading_the_redirect_body(probe_server, mode):
    finished = threading.Event()
    pdf = probe_server.serve("/files/report.pdf", Served(content_type="application/pdf"))
    url = probe_server.serve("/moved/report.pdf", _redirect_with_a_large_body(pdf, finished))

    assert await _serves_pdf(mode, url) is True
    assert await asyncio.to_thread(finished.wait, 30)
    assert probe_server.sent["/moved/report.pdf"] < LARGE_IMAGE_REPEATS * MEBIBYTE // 4


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_fetch_remote_image_stops_after_too_many_redirects(probe_server, mode):
    url = probe_server.serve("/loop.png", Served(status=302, body=b"", location="/loop.png"))

    with pytest.raises(TooManyRedirects):
        await _fetch_remote_image(mode, url)

    assert len(probe_server.seen) == litellm.module_level_client.client.max_redirects + 1


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_fetch_remote_image_returns_the_status_and_body_the_host_sent(probe_server, mode):
    image = probe_server.serve(_image_path(), Served(content_type="image/png", body=PNG_BODY, gzip="always"))
    missing = probe_server.serve(_image_path(), Served(status=404, content_type="text/plain", body=b"missing"))

    fetched = await _fetch_remote_image(mode, image)
    not_found = await _fetch_remote_image(mode, missing)

    assert (fetched.status_code, fetched.content, fetched.headers["content-type"]) == (200, PNG_BODY, "image/png")
    assert not_found.status_code == 404
    with pytest.raises(HTTPStatusError, match="404"):
        not_found.raise_for_status()


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_fetch_remote_image_makes_no_request_when_url_downloads_are_disabled(probe_server, monkeypatch, mode):
    monkeypatch.setattr(image_handling, "MAX_IMAGE_URL_DOWNLOAD_SIZE_MB", 0)
    url = probe_server.serve(_image_path(), Served(content_type="image/png", body=PNG_BODY))

    with pytest.raises(litellm.ImageFetchError, match="MAX_IMAGE_URL_DOWNLOAD_SIZE_MB=0"):
        await _fetch_remote_image(mode, url)

    assert probe_server.seen == []


@pytest.mark.parametrize(
    ("path", "content_type", "body", "expected_prefix"),
    [
        ("/image", "application/octet-stream", PNG_BODY, "data:image/png;base64,"),
        ("/image.png", "image/jpeg", PNG_BODY, "data:image/jpeg;base64,"),
        ("/document.pdf", "application/pdf; qs=0.001", b"pdf", "data:application/pdf;base64,"),
        ("/image.png", "image/png; charset=binary", b"pdf", "data:image/png;base64,"),
        ("/document.pdf", "application/octet-stream; charset=binary", b"pdf", "data:application/pdf;base64,"),
    ],
)
def test_convert_url_to_base64_takes_the_type_from_the_bare_content_type_or_the_content(
    probe_server, path, content_type, body, expected_prefix
):
    url = probe_server.serve(f"/{uuid.uuid4()}{path}", Served(content_type=content_type, body=body))

    assert convert_url_to_base64(url) == expected_prefix + base64.b64encode(body).decode()


def test_convert_url_to_base64_raises_when_no_content_type_is_determinable(probe_server):
    url = probe_server.serve(
        f"/{uuid.uuid4()}", Served(content_type="application/octet-stream", body=b"\x00\x01\x02\x03not-an-image")
    )

    with pytest.raises(litellm.ImageFetchError) as excinfo:
        convert_url_to_base64(url)

    assert url in str(excinfo.value)


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_convert_url_to_base64_makes_no_request_when_url_downloads_are_disabled(probe_server, monkeypatch, mode):
    monkeypatch.setattr(image_handling, "MAX_IMAGE_URL_DOWNLOAD_SIZE_MB", 0)
    url = probe_server.serve(_image_path(), Served(content_type="image/png", body=PNG_BODY))

    with pytest.raises(litellm.ImageFetchError, match="MAX_IMAGE_URL_DOWNLOAD_SIZE_MB=0"):
        await _convert_url_to_base64(mode, url)

    assert probe_server.seen == []
