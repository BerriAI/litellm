import asyncio
import base64
import copy
import gzip
import os
import struct
import sys
import time
import tracemalloc
import uuid
import zlib
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import reduce
from itertools import chain, repeat
from types import SimpleNamespace
from typing import Final

import pytest
from httpx import Client, MockTransport, Request, Response

import litellm
from litellm.litellm_core_utils.prompt_templates import image_handling
from litellm.litellm_core_utils.prompt_templates.image_handling import (
    MAX_CONCURRENT_REMOTE_MEDIA_FETCHES,
    RemoteMedia,
    async_convert_url_to_base64,
    async_inline_remote_media,
    content_bytes,
    convert_url_to_base64,
    inline_remote_media,
)
from litellm.litellm_core_utils.url_utils import SSRFError
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler


@pytest.fixture(autouse=True)
def _bypass_ssrf(monkeypatch):
    """Bypass SSRF validation in image handling tests — tests use fake URLs."""
    monkeypatch.setattr(
        image_handling,
        "safe_get",
        lambda client, url, **kw: client.get(url, follow_redirects=True),
    )


class DummyClient:
    def get(self, url, follow_redirects=True):
        return Response(status_code=404, request=Request("GET", url))


def test_invalid_image_url_raises_bad_request(monkeypatch):
    monkeypatch.setattr(litellm, "module_level_client", DummyClient())
    with pytest.raises(litellm.ImageFetchError) as excinfo:
        convert_url_to_base64("https://invalid.example/image.png")
    assert "Unable to fetch image" in str(excinfo.value)


def test_completion_with_invalid_image_url(monkeypatch):
    monkeypatch.setattr(litellm, "module_level_client", DummyClient())
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hi"},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://invalid.example/image.png"},
                },
            ],
        }
    ]
    with pytest.raises(litellm.ImageFetchError) as excinfo:
        litellm.completion(model="gemini/gemini-pro", messages=messages, api_key="test")
    assert excinfo.value.status_code == 400
    assert "Unable to fetch image" in str(excinfo.value)


class LargeImageClient:
    """
    Client that returns a large image exceeding size limit.
    """

    def __init__(self, size_mb=100, include_content_length=True):
        self.size_mb = size_mb
        self.include_content_length = include_content_length

    def get(self, url, follow_redirects=True):
        size_bytes = int(self.size_mb * 1024 * 1024)
        headers = {"Content-Type": "image/jpeg"}
        if self.include_content_length:
            headers["Content-Length"] = str(size_bytes)
        return Response(
            status_code=200,
            headers=headers,
            content=b"x" * size_bytes,
            request=Request("GET", url),
        )


class StreamingLargeImageClient:
    """
    Client that streams a large image to test streaming download protection.
    This simulates a huge file without actually creating it all in memory.
    """

    def __init__(self, size_mb=100, include_content_length=False):
        self.size_mb = size_mb
        self.include_content_length = include_content_length

    def get(self, url, follow_redirects=True):
        size_bytes = int(self.size_mb * 1024 * 1024)
        headers = {"Content-Type": "image/jpeg"}
        if self.include_content_length:
            headers["Content-Length"] = str(size_bytes)

        # Create a generator that yields chunks without creating the whole file in memory
        def generate_chunks(total_size, chunk_size=8192):
            bytes_sent = 0
            while bytes_sent < total_size:
                chunk = b"x" * min(chunk_size, total_size - bytes_sent)
                bytes_sent += len(chunk)
                yield chunk

        # Create response with streaming content
        response = Response(
            status_code=200,
            headers=headers,
            request=Request("GET", url),
        )
        # Mock the iter_bytes method to return our generator
        response.iter_bytes = lambda chunk_size=8192: generate_chunks(size_bytes, chunk_size)
        return response


def test_image_exceeds_size_limit_with_content_length(monkeypatch):
    """
    Test that images exceeding MAX_IMAGE_URL_DOWNLOAD_SIZE_MB are rejected when Content-Length header is present.
    """
    monkeypatch.setattr(litellm, "module_level_client", LargeImageClient(size_mb=100))

    with pytest.raises(litellm.ImageFetchError) as excinfo:
        convert_url_to_base64("https://example.com/large-image.jpg")

    assert "exceeds maximum allowed size" in str(excinfo.value)
    assert "100.00MB" in str(excinfo.value)
    assert "50.0MB" in str(excinfo.value)


def test_image_exceeds_size_limit_without_content_length(monkeypatch):
    """
    Test that images exceeding MAX_IMAGE_URL_DOWNLOAD_SIZE_MB are rejected even without Content-Length header.
    This uses the old non-streaming mock for backward compatibility.
    """
    monkeypatch.setattr(
        litellm,
        "module_level_client",
        LargeImageClient(size_mb=100, include_content_length=False),
    )

    with pytest.raises(litellm.ImageFetchError) as excinfo:
        convert_url_to_base64("https://example.com/large-image.jpg")

    assert "exceeds maximum allowed size" in str(excinfo.value)


def test_streaming_download_protects_against_huge_files(monkeypatch):
    """
    Test that streaming download aborts early when file exceeds size limit,
    preventing memory exhaustion from huge files (e.g., petabyte-sized files).

    This test verifies that the streaming implementation doesn't download the entire
    file into memory before checking size. Instead, it should abort as soon as the
    limit is exceeded during streaming.
    """
    # Simulate a 1GB file - far larger than the 50MB default limit
    client = StreamingLargeImageClient(size_mb=1024, include_content_length=False)
    monkeypatch.setattr(litellm, "module_level_client", client)

    with pytest.raises(litellm.ImageFetchError) as excinfo:
        convert_url_to_base64("https://example.com/huge-image.jpg")

    # Verify the error message shows it was caught during streaming
    assert "exceeds maximum allowed size" in str(excinfo.value)

    # The error should be raised after downloading just slightly more than the limit
    # not after downloading the full 1GB


class SmallImageClient:
    """
    Client that returns a small valid image.
    """

    def get(self, url, follow_redirects=True):
        size_bytes = 1024
        headers = {
            "Content-Type": "image/jpeg",
            "Content-Length": str(size_bytes),
        }
        return Response(
            status_code=200,
            headers=headers,
            content=b"x" * size_bytes,
            request=Request("GET", url),
        )


def test_image_within_size_limit(monkeypatch):
    """
    Test that images within size limit are processed successfully.
    """
    monkeypatch.setattr(litellm, "module_level_client", SmallImageClient())

    result = convert_url_to_base64("https://example.com/small-image.jpg")

    assert result.startswith("data:image/jpeg;base64,")


def test_streaming_download_handles_petabyte_file(monkeypatch):
    """
    Test that streaming download can handle extremely large file URLs (e.g., petabyte-sized)
    without attempting to download the entire file or causing memory exhaustion.

    This simulates what happens if a malicious actor or misconfiguration provides
    a URL to an extremely large file.
    """
    # Simulate a 1 petabyte file (1,000,000 GB)
    # Without streaming protection, this would cause OOM or hang indefinitely
    client = StreamingLargeImageClient(size_mb=1_000_000_000, include_content_length=False)
    monkeypatch.setattr(litellm, "module_level_client", client)

    with pytest.raises(litellm.ImageFetchError) as excinfo:
        convert_url_to_base64("https://example.com/petabyte-file.jpg")

    # Should fail fast without downloading anywhere near 1 petabyte
    assert "exceeds maximum allowed size" in str(excinfo.value)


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


REAL_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


def _stub_image_client(content, content_type):
    class _Client:
        def get(self, url, follow_redirects=True):
            headers = {} if content_type is None else {"Content-Type": content_type}
            return Response(200, content=content, headers=headers, request=Request("GET", url))

    return _Client()


def test_convert_url_to_base64_infers_the_type_when_the_server_sends_octet_stream(monkeypatch):
    monkeypatch.setattr(litellm, "module_level_client", _stub_image_client(REAL_PNG_BYTES, "application/octet-stream"))

    result = convert_url_to_base64(f"http://img.example/{uuid.uuid4()}")

    assert result.startswith("data:image/png;base64,")


def test_convert_url_to_base64_keeps_a_real_content_type(monkeypatch):
    monkeypatch.setattr(litellm, "module_level_client", _stub_image_client(REAL_PNG_BYTES, "image/jpeg"))

    result = convert_url_to_base64(f"http://img.example/{uuid.uuid4()}.png")

    assert result.startswith("data:image/jpeg;base64,")


@pytest.mark.parametrize(
    ("url", "content_type", "expected"),
    [
        (
            "https://docs.example/document.pdf",
            "application/pdf; qs=0.001",
            "data:application/pdf;base64,cGRm",
        ),
        (
            "https://img.example/image.png",
            "image/png; charset=binary",
            "data:image/png;base64,cGRm",
        ),
        (
            "https://docs.example/document.pdf",
            "application/octet-stream; charset=binary",
            "data:application/pdf;base64,cGRm",
        ),
    ],
)
def test_convert_url_to_base64_uses_bare_content_type(
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    content_type: str,
    expected: str,
) -> None:
    monkeypatch.setattr(litellm, "module_level_client", _stub_image_client(b"pdf", content_type))

    assert convert_url_to_base64(url) == expected


def test_convert_url_to_base64_raises_when_no_content_type_is_determinable(monkeypatch):
    monkeypatch.setattr(
        litellm,
        "module_level_client",
        _stub_image_client(b"\x00\x01\x02\x03not-an-image", "application/octet-stream"),
    )
    url = f"http://img.example/{uuid.uuid4()}"

    with pytest.raises(litellm.ImageFetchError) as excinfo:
        convert_url_to_base64(url)

    assert url in str(excinfo.value)


def test_image_size_limit_disabled(monkeypatch):
    """
    Test that setting MAX_IMAGE_URL_DOWNLOAD_SIZE_MB to 0 disables all image URL downloads.
    """
    from litellm.litellm_core_utils.prompt_templates import image_handling

    monkeypatch.setattr(litellm, "module_level_client", SmallImageClient())
    monkeypatch.setattr(image_handling, "MAX_IMAGE_URL_DOWNLOAD_SIZE_MB", 0)

    with pytest.raises(litellm.ImageFetchError) as excinfo:
        convert_url_to_base64("https://example.com/image.jpg")

    assert "Image URL download is disabled" in str(excinfo.value)
    assert "MAX_IMAGE_URL_DOWNLOAD_SIZE_MB=0" in str(excinfo.value)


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

    def fake_convert(url, timeout=None):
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


def test_content_bytes_counts_text_as_utf8_and_inline_media_as_its_media_type_and_decoded_bytes():
    inline_png: Final = f"data:image/png;base64,{base64.b64encode(b'bb').decode()}"
    messages: Final = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "héllo"},
                {"type": "image_url", "image_url": {"url": inline_png}},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "ZGRkZA=="}},
            ],
        },
    ]

    assert content_bytes(messages) == (
        len("user") + len("text") + len("héllo".encode()) + len("image_url") + len("image/png") + 2 + len("image") + 4
    )
    assert content_bytes([{"function": {"name": "get_weather", "strict": True}}]) == len("get_weather")


@pytest.mark.parametrize("text", ("data:," + "=" * 1000, "data:text/plain;base64," + "=" * 1000))
def test_content_bytes_counts_text_shaped_like_a_data_url_by_its_utf8_length(text):
    same_length: Final = "x" * len(text)

    assert content_bytes([{"role": "user", "content": text}]) == content_bytes(
        [{"role": "user", "content": same_length}]
    )
    assert content_bytes([{"role": "user", "content": [{"type": "text", "text": text}]}]) == content_bytes(
        [{"role": "user", "content": [{"type": "text", "text": same_length}]}]
    )


def test_content_bytes_counts_raw_base64_audio_by_its_decoded_size():
    def measured(decoded: bytes) -> int:
        audio: Final = {"data": base64.b64encode(decoded).decode(), "format": "wav"}
        return content_bytes([{"role": "user", "content": [{"type": "input_audio", "input_audio": audio}]}])

    assert measured(bytes(3000)) - measured(b"") == 3000


def test_content_bytes_measures_a_value_nested_past_the_recursion_limit_without_failing():
    nested: Final = reduce(lambda inner, _: [inner], range(sys.getrecursionlimit() + 1), "deep")

    assert content_bytes(["text", nested]) == len("text")


PNG_BODY: Final = b"\x89PNG\r\n\x1a\n" + b"0" * 64
_INLINED_PNG_BYTES: Final = len("image/png") + len(PNG_BODY)


@pytest.fixture
def png_requests():
    return []


@pytest.fixture
def two_png_links(monkeypatch, png_requests):
    def serve(request):
        png_requests.append(str(request.url))
        return Response(200, content=PNG_BODY, headers={"content-type": "image/png"})

    transport: Final = MockTransport(serve)
    monkeypatch.setattr(litellm, "user_url_validation", False)
    monkeypatch.setattr(litellm, "module_level_client", HTTPHandler(client=Client(transport=transport)))
    monkeypatch.setattr(litellm, "module_level_aclient", AsyncHTTPHandler(transport=transport))
    urls: Final = tuple(f"http://img.example/{uuid.uuid4()}.png" for _ in range(2))
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}} for url in urls]}]


async def _inline_remote_media(mode, messages, **kwargs):
    if mode == "sync":
        return inline_remote_media(messages, **kwargs)
    return await async_inline_remote_media(messages, **kwargs)


async def _convert_url(mode, url, **kwargs):
    if mode == "sync":
        return convert_url_to_base64(url, **kwargs)
    return await async_convert_url_to_base64(url, **kwargs)


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_inline_remote_media_downloads_every_link_when_their_total_fits_the_budget(two_png_links, mode):
    inlined: Final = await _inline_remote_media(mode, two_png_links, max_total_bytes=2 * _INLINED_PNG_BYTES)

    assert [part["image_url"]["url"] for part in inlined[0]["content"]] == [
        f"data:image/png;base64,{base64.b64encode(PNG_BODY).decode()}"
    ] * 2


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_inline_remote_media_refuses_a_link_it_downloaded_before_once_it_passes_the_budget(
    two_png_links, png_requests, mode
):
    await _inline_remote_media(mode, two_png_links)

    with pytest.raises(litellm.ImageFetchError, match="remaining request budget"):
        await _inline_remote_media(mode, two_png_links, max_total_bytes=2 * len(PNG_BODY) - 1)
    assert len(png_requests) == 2


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_inline_remote_media_fails_when_the_links_together_pass_the_budget(two_png_links, mode):
    with pytest.raises(litellm.ImageFetchError, match="remaining request budget"):
        await _inline_remote_media(mode, two_png_links, max_total_bytes=2 * _INLINED_PNG_BYTES - 1)


def _serve_png_links(monkeypatch, served: Response, *links: str):
    fetched: Final[list[str]] = []

    def serve(request: Request) -> Response:
        fetched.append(str(request.url))
        return served

    transport: Final = MockTransport(serve)
    monkeypatch.setattr(litellm, "user_url_validation", False)
    monkeypatch.setattr(litellm, "module_level_client", HTTPHandler(client=Client(transport=transport)))
    monkeypatch.setattr(litellm, "module_level_aclient", AsyncHTTPHandler(transport=transport))
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}} for url in links]}], fetched


def _one_png_link_twice(monkeypatch):
    url: Final = f"http://img.example/{uuid.uuid4()}.png"
    return _serve_png_links(
        monkeypatch, Response(200, content=PNG_BODY, headers={"content-type": "image/png"}), url, url
    )


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_inline_remote_media_downloads_a_repeated_link_once_when_every_copy_fits_the_budget(monkeypatch, mode):
    links, fetched = _one_png_link_twice(monkeypatch)

    inlined: Final = await _inline_remote_media(mode, links, max_total_bytes=2 * _INLINED_PNG_BYTES)

    assert [part["image_url"]["url"] for part in inlined[0]["content"]] == [
        f"data:image/png;base64,{base64.b64encode(PNG_BODY).decode()}"
    ] * 2
    assert len(fetched) == 1


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_inline_remote_media_fails_when_the_copies_of_a_repeated_link_together_pass_the_budget(monkeypatch, mode):
    links, _ = _one_png_link_twice(monkeypatch)

    with pytest.raises(litellm.ImageFetchError, match="remaining request budget"):
        await _inline_remote_media(mode, links, max_total_bytes=2 * _INLINED_PNG_BYTES - 1)


async def _streamed(chunks: Iterable[bytes]):
    for chunk in chunks:
        yield chunk


def _serve_streamed_png(
    monkeypatch, mode: str, content_encoding: str | tuple[str, ...] | None, chunks: Callable[[], Iterable[bytes]]
):
    encodings: Final = (content_encoding,) if isinstance(content_encoding, str) else content_encoding or ()
    headers: Final = [("content-type", "image/png"), *(("content-encoding", coding) for coding in encodings)]
    fetched: Final[list[str]] = []

    def serve(request: Request) -> Response:
        fetched.append(str(request.url))
        return Response(200, headers=headers, content=iter(chunks()) if mode == "sync" else _streamed(chunks()))

    transport: Final = MockTransport(serve)
    monkeypatch.setattr(litellm, "user_url_validation", False)
    monkeypatch.setattr(litellm, "module_level_client", HTTPHandler(client=Client(transport=transport)))
    monkeypatch.setattr(litellm, "module_level_aclient", AsyncHTTPHandler(transport=transport))
    return f"http://img.example/{uuid.uuid4()}.png", fetched


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_a_download_with_a_byte_limit_decodes_a_compressed_response_and_limits_its_decoded_size(
    monkeypatch, mode
):
    within_limit, _ = _serve_streamed_png(monkeypatch, mode, "gzip", lambda: (gzip.compress(PNG_BODY),))
    assert await _convert_url(mode, within_limit, max_bytes=len(PNG_BODY)) == (
        f"data:image/png;base64,{base64.b64encode(PNG_BODY).decode()}"
    )

    past_limit, _ = _serve_streamed_png(monkeypatch, mode, "gzip", lambda: (gzip.compress(PNG_BODY),))
    with pytest.raises(litellm.ImageFetchError, match="remaining request budget"):
        await _convert_url(mode, past_limit, max_bytes=len(PNG_BODY) - 1)


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_a_download_with_a_byte_limit_applies_it_to_a_response_its_client_already_read(monkeypatch, mode):
    transport: Final = MockTransport(
        lambda request: Response(200, headers={"content-type": "image/png"}, content=PNG_BODY)
    )
    monkeypatch.setattr(litellm, "user_url_validation", False)
    monkeypatch.setattr(litellm, "module_level_client", HTTPHandler(client=Client(transport=transport)))
    monkeypatch.setattr(litellm, "module_level_aclient", AsyncHTTPHandler(transport=transport))

    assert await _convert_url(mode, f"http://img.example/{uuid.uuid4()}.png", max_bytes=len(PNG_BODY)) == (
        f"data:image/png;base64,{base64.b64encode(PNG_BODY).decode()}"
    )
    with pytest.raises(litellm.ImageFetchError, match="remaining request budget"):
        await _convert_url(mode, f"http://img.example/{uuid.uuid4()}.png", max_bytes=len(PNG_BODY) - 1)


@pytest.mark.parametrize("mode", ("sync", "async"))
@pytest.mark.parametrize(("encoding", "decoder"), (("gzip", "zlib"), ("br", "brotli"), ("zstd", "zstandard")))
async def test_a_download_with_a_byte_limit_fails_on_a_corrupt_compressed_body(monkeypatch, mode, encoding, decoder):
    pytest.importorskip(decoder)
    url, fetched = _serve_streamed_png(monkeypatch, mode, encoding, lambda: (b"not a compressed stream",))

    with pytest.raises(litellm.ImageFetchError, match="compressed media body is invalid"):
        await _convert_url(mode, url, max_bytes=len(PNG_BODY))
    assert fetched == [url]


def _raw_deflate(data: bytes) -> bytes:
    compressor: Final = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    return compressor.compress(data) + compressor.flush()


def _unencoded(data: bytes) -> bytes:
    return data


def _brotli(data: bytes) -> bytes:
    return pytest.importorskip("brotli").compress(data)


def _zstd(data: bytes) -> bytes:
    return pytest.importorskip("zstandard").ZstdCompressor().compress(data)


def _gzip_twice(data: bytes) -> bytes:
    return gzip.compress(gzip.compress(data))


def _gzip_over_brotli(data: bytes) -> bytes:
    return gzip.compress(_brotli(data))


def _gzip_over_zstd(data: bytes) -> bytes:
    return gzip.compress(_zstd(data))


@pytest.mark.parametrize("mode", ("sync", "async"))
@pytest.mark.parametrize(
    ("content_encoding", "encode"),
    (
        ("UTF-8", _unencoded),
        ("aws-chunked", _unencoded),
        ("identity", _unencoded),
        ("deflate", zlib.compress),
        ("deflate", _raw_deflate),
        ("X-GZIP", gzip.compress),
        ("gzip, identity", gzip.compress),
        ("compress", _unencoded),
        ("x-compress", _unencoded),
        ("compress, gzip", gzip.compress),
        ("zstd", _zstd),
        ("br", _brotli),
        ("gzip, gzip", _gzip_twice),
        ("br, gzip", _gzip_over_brotli),
    ),
)
async def test_a_download_with_a_byte_limit_decodes_each_coding_it_can_bound_and_ignores_unknown_labels(
    monkeypatch, mode, content_encoding, encode
):
    url, _ = _serve_streamed_png(monkeypatch, mode, content_encoding, lambda: (encode(PNG_BODY),))

    assert await _convert_url(mode, url, max_bytes=len(PNG_BODY)) == (
        f"data:image/png;base64,{base64.b64encode(PNG_BODY).decode()}"
    )


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_a_download_with_a_byte_limit_decodes_every_frame_of_a_zstd_body(monkeypatch, mode):
    first_frame: Final = _zstd(PNG_BODY[:20])
    body: Final = first_frame + _zstd(PNG_BODY[20:40]) + _zstd(PNG_BODY[40:])
    url, _ = _serve_streamed_png(
        monkeypatch, mode, "zstd", lambda: (body[: len(first_frame) + 3], body[len(first_frame) + 3 :])
    )

    assert await _convert_url(mode, url, max_bytes=len(PNG_BODY)) == (
        f"data:image/png;base64,{base64.b64encode(PNG_BODY).decode()}"
    )


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_a_download_with_a_byte_limit_decodes_a_zstd_body_of_1024_frames(monkeypatch, mode):
    body: Final = _zstd(b"") * 1023 + _zstd(PNG_BODY)
    url, _ = _serve_streamed_png(monkeypatch, mode, "zstd", lambda: (body,))

    assert await _convert_url(mode, url, max_bytes=len(PNG_BODY)) == (
        f"data:image/png;base64,{base64.b64encode(PNG_BODY).decode()}"
    )


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_a_download_with_a_byte_limit_reads_a_zstd_body_that_fills_its_limit_then_skips_a_long_frame_quickly(
    monkeypatch, mode
):
    limit: Final = 2 * 1024**2
    skippable_frame: Final = struct.pack("<II", 0x184D2A50, limit) + bytes(limit)
    body: Final = _zstd(bytes(limit - 1)) + skippable_frame
    url, _ = _serve_streamed_png(monkeypatch, mode, "zstd", lambda: (body,))
    started: Final = time.monotonic()

    assert await _convert_url(mode, url, max_bytes=limit) == (
        f"data:image/png;base64,{base64.b64encode(bytes(limit - 1)).decode()}"
    )
    assert time.monotonic() - started < 1


@pytest.mark.parametrize("mode", ("sync", "async"))
@pytest.mark.parametrize("encoding", ("gzip", "x-gzip"))
async def test_a_download_with_a_byte_limit_decodes_every_member_of_a_gzip_body(monkeypatch, mode, encoding):
    first_member: Final = gzip.compress(PNG_BODY[:20])
    body: Final = first_member + gzip.compress(PNG_BODY[20:40]) + gzip.compress(PNG_BODY[40:])
    url, _ = _serve_streamed_png(
        monkeypatch, mode, encoding, lambda: (body[: len(first_member) + 1], body[len(first_member) + 1 :])
    )

    assert await _convert_url(mode, url, max_bytes=len(PNG_BODY)) == (
        f"data:image/png;base64,{base64.b64encode(PNG_BODY).decode()}"
    )


@pytest.mark.parametrize("mode", ("sync", "async"))
@pytest.mark.parametrize("trailer", (b"\x00", b"\x00" * 512, b"\x1f"))
async def test_a_download_with_a_byte_limit_ignores_bytes_after_a_gzip_member_that_start_no_member(
    monkeypatch, mode, trailer
):
    body: Final = gzip.compress(PNG_BODY) + trailer
    url, _ = _serve_streamed_png(monkeypatch, mode, "gzip", lambda: (body,))

    assert await _convert_url(mode, url, max_bytes=len(PNG_BODY)) == (
        f"data:image/png;base64,{base64.b64encode(PNG_BODY).decode()}"
    )


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_a_download_with_a_byte_limit_refuses_a_gzip_body_of_more_than_1024_members(monkeypatch, mode):
    body: Final = gzip.compress(b"") * 1024 + gzip.compress(PNG_BODY)
    url, _ = _serve_streamed_png(monkeypatch, mode, "gzip", lambda: (body,))

    with pytest.raises(litellm.ImageFetchError, match="gzip media body has more than 1024 members"):
        await _convert_url(mode, url, max_bytes=len(PNG_BODY))


@dataclass(frozen=True)
class _BrotliDecompressorWithoutOutputLimit:
    process: Callable[[bytes], bytes]
    is_finished: Callable[[], bool]


def _brotli_binding_without_an_output_limit() -> SimpleNamespace:
    brotli: Final = pytest.importorskip("brotli")

    def decompressor() -> _BrotliDecompressorWithoutOutputLimit:
        real: Final = brotli.Decompressor()
        return _BrotliDecompressorWithoutOutputLimit(lambda data: real.process(data), real.is_finished)

    return SimpleNamespace(error=brotli.error, Decompressor=decompressor)


@pytest.mark.parametrize("mode", ("sync", "async"))
@pytest.mark.parametrize("binding", ("brotli", "brotlicffi"))
async def test_a_download_with_a_byte_limit_holds_about_its_limit_in_memory_for_br_from_an_unlimited_binding(
    monkeypatch, mode, binding
):
    limit: Final = 200_000
    body: Final = _brotli(bytes(20 * limit))
    stand_in: Final = _brotli_binding_without_an_output_limit()
    monkeypatch.setitem(sys.modules, "brotli", None)
    monkeypatch.setitem(sys.modules, binding, stand_in)
    monkeypatch.setattr(image_handling, "_LAYER_DECODERS", image_handling._layer_decoders())
    url, _ = _serve_streamed_png(monkeypatch, mode, "br", lambda: (body,))

    tracemalloc.start()
    try:
        with pytest.raises(litellm.ImageFetchError):
            await _convert_url(mode, url, max_bytes=limit)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 5 * limit


_DECODER_PACKAGES: Final = {"br": ("brotli", "brotlicffi"), "zstd": ("zstandard",)}


@pytest.mark.parametrize("mode", ("sync", "async"))
@pytest.mark.parametrize("encoding", ("br", "zstd"))
async def test_a_download_with_a_byte_limit_refuses_a_body_in_a_coding_no_installed_package_decodes(
    monkeypatch, mode, encoding
):
    for package in _DECODER_PACKAGES[encoding]:
        monkeypatch.setitem(sys.modules, package, None)
    monkeypatch.setattr(image_handling, "_LAYER_DECODERS", image_handling._layer_decoders())
    url, fetched = _serve_streamed_png(monkeypatch, mode, encoding, lambda: (PNG_BODY,))

    with pytest.raises(litellm.ImageFetchError, match=f"no {encoding} decoder that limits its output is installed"):
        await _convert_url(mode, url, max_bytes=len(PNG_BODY))
    assert fetched == [url]


_LZW_BODY: Final = b"\x1f\x9d\x90" + PNG_BODY


@pytest.mark.parametrize("mode", ("sync", "async"))
@pytest.mark.parametrize(
    ("content_encodings", "encode", "lzw_coding"),
    (
        (("compress",), _unencoded, "compress"),
        (("x-compress",), _unencoded, "x-compress"),
        (("compress, identity",), _unencoded, "compress"),
        (("gzip, compress",), _unencoded, "compress"),
        (("compress, gzip",), gzip.compress, "compress"),
        (("x-compress, gzip, gzip",), _gzip_twice, "x-compress"),
        (("compress", "gzip"), gzip.compress, "compress"),
    ),
)
async def test_a_download_with_a_byte_limit_refuses_an_lzw_body_it_cannot_decode(
    monkeypatch, mode, content_encodings, encode, lzw_coding
):
    url, _ = _serve_streamed_png(monkeypatch, mode, content_encodings, lambda: (encode(_LZW_BODY),))

    with pytest.raises(litellm.ImageFetchError, match=f"no {lzw_coding} decoder"):
        await _convert_url(mode, url, max_bytes=len(_LZW_BODY))


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_a_download_with_a_byte_limit_stops_reading_once_the_body_passes_its_limit(monkeypatch, mode):
    sent: Final[list[bytes]] = []

    def endless_body() -> Iterator[bytes]:
        for _ in range(1000):
            sent.append(PNG_BODY)
            yield PNG_BODY

    url, _ = _serve_streamed_png(monkeypatch, mode, None, endless_body)

    with pytest.raises(litellm.ImageFetchError, match="remaining request budget"):
        await _convert_url(mode, url, max_bytes=len(PNG_BODY))
    assert len(sent) < 1000


def _drip(body: bytes, seconds_per_byte: float):
    for byte in body:
        time.sleep(seconds_per_byte)
        yield bytes([byte])


def test_a_sync_download_with_a_byte_limit_outside_the_cache_reads_a_steady_body_past_its_timeout(monkeypatch):
    url: Final = f"http://img.example/{uuid.uuid4()}.png"
    dripping: Final = Response(200, content=_drip(PNG_BODY, 0.02), headers={"content-type": "image/png"})
    _serve_png_links(monkeypatch, dripping, url)
    started: Final = time.monotonic()

    assert convert_url_to_base64(url, timeout=0.5, max_bytes=len(PNG_BODY)) == (
        f"data:image/png;base64,{base64.b64encode(PNG_BODY).decode()}"
    )
    assert time.monotonic() - started > 0.5


def test_a_download_with_a_byte_limit_sent_in_tiny_chunks_holds_about_its_limit_in_memory(monkeypatch):
    limit: Final = 200_000
    url: Final = f"http://img.example/{uuid.uuid4()}.png"
    chunks: Final = (os.urandom(2) for _ in range(limit))
    _serve_png_links(monkeypatch, Response(200, content=chunks, headers={"content-type": "image/png"}), url)

    tracemalloc.start()
    try:
        with pytest.raises(litellm.ImageFetchError, match="remaining request budget"):
            convert_url_to_base64(url, max_bytes=limit)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 5 * limit


@pytest.mark.parametrize("mode", ("sync", "async"))
@pytest.mark.parametrize(
    ("encoding", "compress"),
    (
        ("gzip", gzip.compress),
        ("deflate", zlib.compress),
        ("deflate", _raw_deflate),
        ("br", _brotli),
        ("zstd", _zstd),
        ("gzip, gzip", _gzip_twice),
        ("zstd, gzip", _gzip_over_zstd),
    ),
)
async def test_a_download_with_a_byte_limit_holds_about_its_limit_in_memory_for_a_compressed_body(
    monkeypatch, mode, encoding, compress
):
    limit: Final = 200_000
    body: Final = compress(bytes(20 * limit))
    url, _ = _serve_streamed_png(monkeypatch, mode, encoding, lambda: (body,))

    tracemalloc.start()
    try:
        with pytest.raises(litellm.ImageFetchError, match="remaining request budget"):
            await _convert_url(mode, url, max_bytes=limit)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 5 * limit


@pytest.mark.parametrize("mode", ("sync", "async"))
@pytest.mark.parametrize(
    ("encoding", "compress"),
    (
        ("gzip", gzip.compress),
        ("deflate", zlib.compress),
        ("deflate", _raw_deflate),
        ("br", _brotli),
        ("zstd", _zstd),
        ("gzip, gzip", _gzip_twice),
    ),
)
async def test_a_download_with_a_byte_limit_decodes_a_compressed_body_sent_one_byte_at_a_time(
    monkeypatch, mode, encoding, compress
):
    body: Final = compress(PNG_BODY)
    url, _ = _serve_streamed_png(monkeypatch, mode, encoding, lambda: (body[i : i + 1] for i in range(len(body))))

    assert await _convert_url(mode, url, max_bytes=len(PNG_BODY)) == (
        f"data:image/png;base64,{base64.b64encode(PNG_BODY).decode()}"
    )


@pytest.mark.parametrize("mode", ("sync", "async"))
@pytest.mark.parametrize(("encoding", "compress"), (("gzip", gzip.compress), ("br", _brotli)))
async def test_a_download_with_a_byte_limit_ignores_bytes_sent_after_its_compressed_body_ends(
    monkeypatch, mode, encoding, compress
):
    body: Final = compress(PNG_BODY)
    url, _ = _serve_streamed_png(monkeypatch, mode, encoding, lambda: (body, b"\r\n"))

    assert await _convert_url(mode, url, max_bytes=len(PNG_BODY)) == (
        f"data:image/png;base64,{base64.b64encode(PNG_BODY).decode()}"
    )


@pytest.mark.parametrize("mode", ("sync", "async"))
@pytest.mark.parametrize(
    ("encoding", "compress"), (("gzip", gzip.compress), ("deflate", _raw_deflate), ("br", _brotli))
)
async def test_a_download_with_a_byte_limit_stops_reading_once_its_compressed_body_ends(
    monkeypatch, mode, encoding, compress
):
    rest_of_response: Final = repeat(bytes(64 * 1024), 64)
    body: Final = compress(PNG_BODY)
    url, _ = _serve_streamed_png(monkeypatch, mode, encoding, lambda: chain((body,), rest_of_response))

    assert await _convert_url(mode, url, max_bytes=len(PNG_BODY)) == (
        f"data:image/png;base64,{base64.b64encode(PNG_BODY).decode()}"
    )
    assert next(rest_of_response, None) is not None


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_a_download_with_a_byte_limit_stops_reading_a_compressed_body_sent_in_small_reads_once_it_passes_its_limit(
    monkeypatch, mode
):
    reads: Final = _pieces(gzip.compress(PNG_BODY[:8] + os.urandom(64 * 1024), compresslevel=1), 64)
    url, _ = _serve_streamed_png(monkeypatch, mode, "gzip", lambda: reads)

    with pytest.raises(litellm.ImageFetchError, match="remaining request budget"):
        await _convert_url(mode, url, max_bytes=1024)
    assert next(reads, None) is not None


_EMPTY_DEFLATE_BLOCKS: Final = b"\x00\x00\x00\xff\xff" * 819


def _gzip_after_empty_blocks(data: bytes, empty_blocks: Iterator[bytes]) -> Iterator[bytes]:
    return chain(
        (gzip.compress(b"")[:10],),
        empty_blocks,
        (_raw_deflate(data), struct.pack("<II", zlib.crc32(data), len(data))),
    )


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_a_download_with_a_byte_limit_decodes_a_compressed_body_up_to_twice_its_limit_on_the_wire(
    monkeypatch, mode
):
    limit: Final = 64 * 1024
    padding_chunks: Final = 3 * limit // 2 // len(_EMPTY_DEFLATE_BLOCKS)
    url, _ = _serve_streamed_png(
        monkeypatch,
        mode,
        "gzip",
        lambda: _gzip_after_empty_blocks(PNG_BODY, repeat(_EMPTY_DEFLATE_BLOCKS, padding_chunks)),
    )

    assert await _convert_url(mode, url, max_bytes=limit) == (
        f"data:image/png;base64,{base64.b64encode(PNG_BODY).decode()}"
    )


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_a_download_with_a_byte_limit_refuses_a_compressed_body_still_sending_past_twice_its_limit(
    monkeypatch, mode
):
    limit: Final = 64 * 1024
    empty_blocks: Final = repeat(_EMPTY_DEFLATE_BLOCKS, 5 * limit // 2 // len(_EMPTY_DEFLATE_BLOCKS))
    url, _ = _serve_streamed_png(monkeypatch, mode, "gzip", lambda: _gzip_after_empty_blocks(PNG_BODY, empty_blocks))

    with pytest.raises(litellm.ImageFetchError, match="compressed media body is larger than"):
        await _convert_url(mode, url, max_bytes=limit)
    assert next(empty_blocks, None) is not None


_EMPTY_FIXED_HUFFMAN_DEFLATE_BLOCKS: Final = b"\x02\x08\x20\x80\x00" * 13107


@pytest.mark.parametrize("mode", ("sync", "async"))
@pytest.mark.parametrize("read_size", (64 * 1024, 256))
async def test_a_download_with_a_byte_limit_refuses_a_compressed_body_that_burns_cpu_without_decoding_to_anything(
    monkeypatch, mode, read_size
):
    empty_blocks: Final = repeat(_EMPTY_FIXED_HUFFMAN_DEFLATE_BLOCKS, 4096)
    url, _ = _serve_streamed_png(
        monkeypatch,
        mode,
        "gzip",
        lambda: chain.from_iterable(
            _pieces(chunk, read_size) for chunk in _gzip_after_empty_blocks(PNG_BODY, empty_blocks)
        ),
    )

    with pytest.raises(litellm.ImageFetchError, match="took too much CPU time"):
        await _convert_url(mode, url, max_bytes=1024**3)
    assert next(empty_blocks, None) is not None


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_a_download_with_a_byte_limit_refuses_a_zstd_body_of_one_byte_frames_that_burns_cpu(monkeypatch, mode):
    one_byte_frames: Final = repeat(pytest.importorskip("zstandard").compress(b"\x00") * 6000, 4096)
    url, _ = _serve_streamed_png(monkeypatch, mode, "zstd", lambda: one_byte_frames)

    with pytest.raises(litellm.ImageFetchError, match="took too much CPU time"):
        await _convert_url(mode, url, max_bytes=1024**3)
    assert next(one_byte_frames, None) is not None


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_a_download_with_a_byte_limit_refuses_a_stacked_body_whose_inner_layer_burns_cpu_without_decoding(
    monkeypatch, mode
):
    inner_layer: Final = b"".join(_gzip_after_empty_blocks(PNG_BODY, repeat(_EMPTY_FIXED_HUFFMAN_DEFLATE_BLOCKS, 1024)))
    outer_layer: Final = gzip.compress(inner_layer, compresslevel=1)
    url, _ = _serve_streamed_png(monkeypatch, mode, ("gzip", "gzip"), lambda: (outer_layer,))

    with pytest.raises(litellm.ImageFetchError, match="took too much CPU time"):
        await _convert_url(mode, url, max_bytes=2 * len(inner_layer))


@dataclass
class _CpuClock:
    seconds: float = 0.0
    per_reading: float = 0.0

    def thread_time(self) -> float:
        self.seconds += self.per_reading
        return self.seconds

    def spend(self, seconds: float) -> None:
        self.seconds += seconds


def _decode_on_cpu_clock(monkeypatch, clock: _CpuClock) -> None:
    monkeypatch.setattr(
        image_handling, "time", SimpleNamespace(monotonic=time.monotonic, thread_time=clock.thread_time)
    )


def _pieces(data: bytes, size: int) -> Iterator[bytes]:
    return (data[start : start + size] for start in range(0, len(data), size))


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_a_download_with_a_byte_limit_decodes_a_body_sent_in_small_reads_that_each_cost_cpu(monkeypatch, mode):
    image: Final = PNG_BODY + os.urandom(4 * 1024 * 1024)
    body: Final = gzip.compress(image, compresslevel=1)
    url, _ = _serve_streamed_png(monkeypatch, mode, "gzip", lambda: _pieces(body, 256))
    _decode_on_cpu_clock(monkeypatch, _CpuClock(per_reading=40e-6))

    assert await _convert_url(mode, url, max_bytes=len(image)) == (
        f"data:image/png;base64,{base64.b64encode(image).decode()}"
    )


_ZERO_FILL_SECONDS_PER_BYTE: Final = 0.2e-9


def _brotli_binding_that_zero_fills_its_output_limit(clock: _CpuClock) -> SimpleNamespace:
    brotli: Final = pytest.importorskip("brotli")

    def decompressor() -> SimpleNamespace:
        real: Final = brotli.Decompressor()

        def process(data: bytes, output_buffer_limit: int = -1) -> bytes:
            clock.spend(output_buffer_limit * _ZERO_FILL_SECONDS_PER_BYTE)
            return real.process(data, output_buffer_limit=output_buffer_limit)

        return SimpleNamespace(process=process, is_finished=real.is_finished)

    return SimpleNamespace(error=brotli.error, Decompressor=decompressor)


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_a_download_with_a_byte_limit_decodes_br_from_a_binding_that_zero_fills_its_whole_output_limit(
    monkeypatch, mode
):
    clock: Final = _CpuClock()
    binding: Final = _brotli_binding_that_zero_fills_its_output_limit(clock)
    image: Final = PNG_BODY + os.urandom(2 * 1024 * 1024) + bytes(2 * 1024 * 1024)
    body: Final = pytest.importorskip("brotli").compress(image, quality=0)
    monkeypatch.setitem(sys.modules, "brotli", None)
    monkeypatch.setitem(sys.modules, "brotlicffi", binding)
    monkeypatch.setattr(image_handling, "_LAYER_DECODERS", image_handling._layer_decoders())
    url, _ = _serve_streamed_png(monkeypatch, mode, "br", lambda: _pieces(body, 4096))
    _decode_on_cpu_clock(monkeypatch, clock)

    assert await _convert_url(mode, url, max_bytes=50 * 1024 * 1024) == (
        f"data:image/png;base64,{base64.b64encode(image).decode()}"
    )


def test_inline_remote_media_stops_a_budgeted_download_still_arriving_when_its_timeout_passes(monkeypatch):
    dripping: Final = Response(200, content=_drip(PNG_BODY, 0.05), headers={"content-type": "image/png"})
    links, _ = _serve_png_links(monkeypatch, dripping, f"http://img.example/{uuid.uuid4()}.png")
    started: Final = time.monotonic()

    with pytest.raises(litellm.ImageFetchError, match="did not finish"):
        inline_remote_media(links, max_total_bytes=10 * _INLINED_PNG_BYTES, timeout=0.5)
    assert time.monotonic() - started < 2


@pytest.mark.parametrize("mode", ("sync", "async"))
async def test_a_cached_image_is_held_to_the_same_byte_limit_as_its_download(monkeypatch, mode):
    url: Final = f"http://img.example/{uuid.uuid4()}.png"
    _, fetched = _serve_png_links(
        monkeypatch, Response(200, content=PNG_BODY, headers={"content-type": "image/png"}), url
    )
    downloaded: Final = await _convert_url(mode, url, max_bytes=len(PNG_BODY))

    assert await _convert_url(mode, url, max_bytes=len(PNG_BODY)) == downloaded
    with pytest.raises(litellm.ImageFetchError, match="remaining request budget"):
        await _convert_url(mode, url, max_bytes=len(PNG_BODY) - 1)
    assert len(fetched) == 1
