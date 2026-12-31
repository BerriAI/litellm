"""
Tests for credential leak prevention in HTTP handlers.

Covers:
- MaskedHTTPStatusError construction and masking behavior
- _safe_get_response_text, _safe_aread_response, _safe_read_response helpers
- _raise_masked_sync_error and _raise_masked_async_error
"""

import json
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest


from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    MaskedHTTPStatusError,
    _raise_masked_async_error,
    _raise_masked_sync_error,
    _safe_aread_response,
    _safe_get_response_text,
    _safe_read_response,
)


def _make_httpx_status_error(
    status_code: int = 400,
    url: str = "https://example.com/v1/models?key=SECRET_KEY_123",
    body: str = "Bad Request",
) -> httpx.HTTPStatusError:
    """Create a real httpx.HTTPStatusError for testing."""
    request = httpx.Request("POST", url)
    response = httpx.Response(status_code, request=request, content=body.encode())
    return httpx.HTTPStatusError(
        message=f"Client error '{status_code}' for url '{url}'",
        request=request,
        response=response,
    )


class TestMaskedHTTPStatusError:
    def test_masks_url_in_request(self):
        orig = _make_httpx_status_error(url="https://api.example.com?key=MY_SECRET")
        masked = MaskedHTTPStatusError(orig)

        assert "MY_SECRET" not in str(masked.request.url)
        assert "[REDACTED_API_KEY]" in str(masked.request.url)

    def test_masks_original_message(self):
        orig = _make_httpx_status_error(url="https://api.example.com?key=SUPER_SECRET")
        masked = MaskedHTTPStatusError(orig)

        assert "SUPER_SECRET" not in str(masked)
        assert "[REDACTED_API_KEY]" in str(masked)

    def test_preserves_status_code(self):
        orig = _make_httpx_status_error(status_code=403)
        masked = MaskedHTTPStatusError(orig)

        assert masked.status_code == 403
        assert masked.response.status_code == 403

    def test_preserves_message_and_text_attrs(self):
        orig = _make_httpx_status_error()
        masked = MaskedHTTPStatusError(orig, message="custom msg", text="custom text")

        assert masked.message == "custom msg"
        assert masked.text == "custom text"

    def test_handles_response_content_decompression_failure(self):
        """If response.content raises (e.g. zlib error), should fall back to b''."""
        orig = _make_httpx_status_error()

        with patch.object(
            type(orig.response),
            "content",
            new_callable=lambda: property(
                lambda self: (_ for _ in ()).throw(Exception("zlib error"))
            ),
        ):
            masked = MaskedHTTPStatusError(orig)

        assert masked.response.content == b""
        assert masked.status_code == 400

    def test_response_request_is_set(self):
        """response.request must be set so downstream code can read it safely.

        Regression: if the inner httpx.Response is constructed without
        request=..., accessing masked.response.request raises
        RuntimeError("The .request property has not been set.").
        """
        orig = _make_httpx_status_error(url="https://api.example.com?key=KEY_X")
        masked = MaskedHTTPStatusError(orig)

        # Must not raise RuntimeError.
        req = masked.response.request
        assert req is not None
        # The attached request must be the masked one, not the original.
        assert "KEY_X" not in str(req.url)

    def test_the_masked_error_request_hides_credential_headers(self):
        request: Final = httpx.Request(
            "POST",
            "https://example.com/v1/models",
            headers={
                "x-goog-api-key": "AIza" + "SyRawSecret0123456789",
                "Authorization": "Bearer sk-" + "raw-secret-0123",
                "x-api-key": "sk-ant-" + "raw-secret",
                "api-key": "azure-raw-" + "secret-0123",
                "anthropic-beta": "tools-2024",
            },
        )
        response: Final = httpx.Response(402, request=request, content=b"billing")
        masked: Final = MaskedHTTPStatusError(
            httpx.HTTPStatusError(message="Payment required", request=request, response=response)
        )

        for headers in (masked.request.headers, masked.response.request.headers):
            assert headers["anthropic-beta"] == "tools-2024"
            assert {
                name: headers[name] for name in ("x-goog-api-key", "authorization", "x-api-key", "api-key")
            } == dict.fromkeys(("x-goog-api-key", "authorization", "x-api-key", "api-key"), "[REDACTED_API_KEY]")

    def test_handles_streaming_request_content(self):
        """MaskedHTTPStatusError must not crash when request body is streamed."""
        streaming_request = httpx.Request(
            "POST",
            "https://api.openai.com/v1/images/edits?key=SECRET_KEY",
            stream=httpx.ByteStream(b"multipart-data"),
        )
        response = httpx.Response(
            400,
            request=streaming_request,
            content=b'{"error": "bad request"}',
        )
        orig = httpx.HTTPStatusError(
            message="400 Bad Request",
            request=streaming_request,
            response=response,
        )

        masked = MaskedHTTPStatusError(orig)

        assert masked.status_code == 400
        assert masked.response.status_code == 400
        assert masked.response.request is not None
        assert "SECRET_KEY" not in str(masked.request.url)

    def test_strips_content_encoding_to_avoid_double_decode(self):
        """If the upstream response declared Content-Encoding (e.g. gzip),
        the rebuilt Response must not carry that header over — otherwise httpx
        tries to decode the already-decoded bytes again and raises DecodingError.
        """
        # Build a gzipped upstream response so .content decodes once cleanly.
        import gzip

        body = b'{"error": "bad request"}'
        gzipped = gzip.compress(body)
        request = httpx.Request("POST", "https://api.example.com?key=KEY")
        response = httpx.Response(
            status_code=400,
            content=gzipped,
            headers={
                "content-encoding": "gzip",
                "content-length": str(len(gzipped)),
                "content-type": "application/json",
            },
            request=request,
        )
        orig = httpx.HTTPStatusError("400", request=request, response=response)

        # Previously this raised httpx.DecodingError; must now succeed.
        masked = MaskedHTTPStatusError(orig)

        # Content must be the once-decoded bytes, not a double-decode attempt.
        assert masked.response.content == body
        # Content-Encoding must have been stripped from the rebuilt headers.
        assert "content-encoding" not in {k.lower() for k in masked.response.headers}


class _UnreadBody(httpx.SyncByteStream):
    def __iter__(self) -> Iterator[bytes]:
        yield b"never read"


class TestSafeResponseHelpers:
    def test_safe_get_response_text_normal(self):
        response = httpx.Response(200, content=b"hello world")
        assert _safe_get_response_text(response) == "hello world"

    def test_safe_get_response_text_of_an_unread_body_is_empty(self):
        response: Final = httpx.Response(200, stream=_UnreadBody())
        assert _safe_get_response_text(response) == ""

    @pytest.mark.parametrize("charset", ["utf-32", "punycode", "not-a-codec"])
    def test_safe_get_response_text_reads_a_mislabeled_body_as_utf8(self, charset: str):
        response: Final = httpx.Response(
            200, content="Café".encode(), headers={"content-type": f"text/plain; charset={charset}"}
        )
        assert _safe_get_response_text(response) == "Café"

    def test_safe_read_response_normal(self):
        response = httpx.Response(200, content=b"raw bytes")
        result = _safe_read_response(response)
        assert result == b"raw bytes"

    def test_safe_read_response_error(self):
        response = MagicMock(spec=httpx.Response)
        response.read.side_effect = Exception("read failure")
        assert _safe_read_response(response) == b""

    @pytest.mark.asyncio
    async def test_safe_aread_response_normal(self):
        response = MagicMock(spec=httpx.Response)
        response.aread = AsyncMock(return_value=b"async bytes")
        result = await _safe_aread_response(response)
        assert result == b"async bytes"

    @pytest.mark.asyncio
    async def test_safe_aread_response_error(self):
        response = MagicMock(spec=httpx.Response)
        response.aread = AsyncMock(side_effect=Exception("async read failure"))
        result = await _safe_aread_response(response)
        assert result == b""


class TestRaiseMaskedError:
    def test_sync_non_stream(self):
        orig = _make_httpx_status_error(
            url="https://api.example.com?key=LEAKED_KEY", body="error body"
        )
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            _raise_masked_sync_error(orig, stream=False)

        err = exc_info.value
        assert "LEAKED_KEY" not in str(err.request.url)
        assert err.status_code == 400
        assert err.text == "error body"

    def test_sync_stream(self):
        orig = _make_httpx_status_error(
            url="https://api.example.com?key=LEAKED_KEY", body="stream body"
        )
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            _raise_masked_sync_error(orig, stream=True)

        err = exc_info.value
        assert "LEAKED_KEY" not in str(err.request.url)
        assert err.message is not None

    def test_sync_breaks_exception_chain(self):
        orig = _make_httpx_status_error()
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            _raise_masked_sync_error(orig, stream=False)

        assert exc_info.value.__cause__ is None

    @pytest.mark.asyncio
    async def test_async_non_stream(self):
        orig = _make_httpx_status_error(
            url="https://api.example.com?key=LEAKED_KEY", body="async error"
        )
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            await _raise_masked_async_error(orig, stream=False)

        err = exc_info.value
        assert "LEAKED_KEY" not in str(err.request.url)
        assert err.status_code == 400
        assert err.text == "async error"

    @pytest.mark.asyncio
    async def test_async_stream(self):
        orig = _make_httpx_status_error(
            url="https://api.example.com?key=LEAKED_KEY", body="async stream"
        )
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            await _raise_masked_async_error(orig, stream=True)

        err = exc_info.value
        assert "LEAKED_KEY" not in str(err.request.url)
        assert err.message is not None

    @pytest.mark.asyncio
    async def test_async_breaks_chain(self):
        orig = _make_httpx_status_error()
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            await _raise_masked_async_error(orig, stream=False)

        assert exc_info.value.__cause__ is None


_AWS_SESSION_TOKEN: Final = "".join(("Fwo", "GZXIvYXdzEXAMPLE/session+token=="))
_S3_ACCESS_KEY_ID: Final = "".join(("ASIA", "EXAMPLEKEYID1234"))
_S3_REJECTIONS: Final = (
    pytest.param(
        "<Error><Code>InvalidToken</Code><Message>The provided token is malformed or otherwise invalid.</Message>"
        f"<Token-0>{_AWS_SESSION_TOKEN}</Token-0></Error>",
        id="invalid_token",
    ),
    pytest.param(
        f"<Error><Code>SignatureDoesNotMatch</Code><AWSAccessKeyId>{_S3_ACCESS_KEY_ID}</AWSAccessKeyId>"
        "<StringToSign>AWS4-HMAC-SHA256\n20261222T072030Z</StringToSign><SignatureProvided>9f2c41d0b7e5a3c8"
        f"</SignatureProvided><CanonicalRequest>PUT\n/b/k\nx-amz-security-token:{_AWS_SESSION_TOKEN}"
        "</CanonicalRequest></Error>",
        id="signature_mismatch",
    ),
)
_S3_SIGNING_DETAILS: Final = (
    _AWS_SESSION_TOKEN,
    _S3_ACCESS_KEY_ID,
    "AWS4-HMAC-SHA256",
    "9f2c41d0b7e5a3c8",
    "PUT\n/b/k",
)


@pytest.mark.parametrize("stream", (False, True), ids=("buffered", "streamed"))
@pytest.mark.parametrize("s3_rejection", _S3_REJECTIONS)
def test_sync_provider_error_drops_the_echoed_aws_signing_details(stream: bool, s3_rejection: str) -> None:
    with pytest.raises(MaskedHTTPStatusError) as exc_info:
        _raise_masked_sync_error(_make_httpx_status_error(body=s3_rejection), stream=stream)

    assert "<Error><Code>" in exc_info.value.text
    assert not [detail for detail in _S3_SIGNING_DETAILS if detail in exc_info.value.text]
    assert exc_info.value.message == exc_info.value.text


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True), ids=("buffered", "streamed"))
@pytest.mark.parametrize("s3_rejection", _S3_REJECTIONS)
async def test_async_provider_error_drops_the_echoed_aws_signing_details(stream: bool, s3_rejection: str) -> None:
    with pytest.raises(MaskedHTTPStatusError) as exc_info:
        await _raise_masked_async_error(_make_httpx_status_error(body=s3_rejection), stream=stream)

    assert "<Error><Code>" in exc_info.value.text
    assert not [detail for detail in _S3_SIGNING_DETAILS if detail in exc_info.value.text]
    assert exc_info.value.message == exc_info.value.text


_PAYLOAD_HASH: Final = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
_JSON_SERVICE_REJECTION: Final = json.dumps(
    {
        "message": "The request signature we calculated does not match the signature you provided.\n\n"
        "The Canonical String for this request should have been\n'POST\n/model/m/converse\n\n"
        f"host:bedrock-runtime.us-west-2.amazonaws.com\nx-amz-security-token:{_AWS_SESSION_TOKEN}\n\n"
        f"host;x-amz-security-token\n{_PAYLOAD_HASH}'\n\nThe String-to-Sign should have been\n'AWS4-HMAC-SHA256\n"
        f"20261222T072030Z\n20261222/us-west-2/bedrock/aws4_request\n{_PAYLOAD_HASH}'\n"
    }
)


def _kept_aws_error(body: str) -> str:
    if body.startswith("<"):
        return ET.fromstring(body).findtext("Code") or ""
    return json.loads(body)["message"].split("\n")[0]


async def _raised_masked_error(asynchronous: bool, stream: bool, body: str) -> MaskedHTTPStatusError:
    try:
        if asynchronous:
            await _raise_masked_async_error(_make_httpx_status_error(status_code=403, body=body), stream=stream)
        else:
            _raise_masked_sync_error(_make_httpx_status_error(status_code=403, body=body), stream=stream)
    except MaskedHTTPStatusError as raised:
        return raised
    raise AssertionError("no MaskedHTTPStatusError was raised")


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", (False, True), ids=("sync", "async"))
@pytest.mark.parametrize("stream", (False, True), ids=("buffered", "streamed"))
@pytest.mark.parametrize(
    "aws_rejection",
    (*_S3_REJECTIONS, pytest.param(_JSON_SERVICE_REJECTION, id="json_service_signature_mismatch")),
)
async def test_the_raised_errors_response_keeps_the_aws_reply_without_its_signing_details(
    asynchronous: bool, stream: bool, aws_rejection: str
) -> None:
    raised: Final = await _raised_masked_error(asynchronous, stream, aws_rejection)

    assert raised.response.status_code == 403
    assert _kept_aws_error(raised.response.text) == _kept_aws_error(aws_rejection)
    signing_details: Final = (*_S3_SIGNING_DETAILS, "/model/m/converse", _PAYLOAD_HASH)
    assert not [detail for detail in signing_details if detail in raised.response.text]


class TestHTTPHandlerErrorPaths:
    """Test that HTTP handler methods raise MaskedHTTPStatusError on HTTPStatusError."""

    @pytest.fixture
    def sync_handler(self):
        handler = HTTPHandler()
        yield handler
        handler.close()

    @pytest.fixture
    async def async_handler(self):
        handler = AsyncHTTPHandler()
        yield handler
        await handler.close()

    @pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
    def test_sync_raises_masked_error(self, sync_handler, method):
        with patch.object(
            sync_handler.client,
            "send",
            side_effect=_make_httpx_status_error(url="https://api.test.com?key=SECRET"),
        ):
            kwargs = {"url": "https://api.test.com?key=SECRET"}
            if method != "delete":
                kwargs["data"] = {"test": 1}

            with pytest.raises(MaskedHTTPStatusError) as exc_info:
                getattr(sync_handler, method)(**kwargs)

            assert "SECRET" not in str(exc_info.value.request.url)

    @pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
    @pytest.mark.asyncio
    async def test_async_raises_masked_error(self, async_handler, method):
        with patch.object(
            async_handler.client,
            "send",
            new_callable=AsyncMock,
            side_effect=_make_httpx_status_error(url="https://api.test.com?key=SECRET"),
        ):
            kwargs = {"url": "https://api.test.com?key=SECRET"}
            if method != "delete":
                kwargs["data"] = {"test": 1}

            with pytest.raises(MaskedHTTPStatusError) as exc_info:
                await getattr(async_handler, method)(**kwargs)

            assert "SECRET" not in str(exc_info.value.request.url)


async def _raise_masked(error: httpx.HTTPStatusError, stream: bool, is_async: bool) -> None:
    if is_async:
        await _raise_masked_async_error(error, stream=stream)
    _raise_masked_sync_error(error, stream=stream)


class TestStreamErrorBodyIsText:
    """Streaming error bodies must reach exception mapping as text, not a bytes repr."""

    body: Final = '{"error":{"code":429,"message":"Café ☕ quota"}}'

    def test_sync_stream_message_is_decoded_text(self):
        orig: Final = _make_httpx_status_error(status_code=503, body=self.body)
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            _raise_masked_sync_error(orig, stream=True)

        err: Final = exc_info.value
        assert isinstance(err.message, str)
        assert err.message == self.body
        assert err.text == self.body

    @pytest.mark.asyncio
    async def test_async_stream_message_is_decoded_text(self):
        orig: Final = _make_httpx_status_error(status_code=503, body=self.body)
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            await _raise_masked_async_error(orig, stream=True)

        err: Final = exc_info.value
        assert isinstance(err.message, str)
        assert err.message == self.body

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [True, False])
    @pytest.mark.parametrize("is_async", [True, False])
    async def test_attached_response_body_key_is_masked(self, stream: bool, is_async: bool):
        orig: Final = _make_httpx_status_error(body="upstream echoed https://x/y?key=LEAKED_KEY")
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            await _raise_masked(orig, stream=stream, is_async=is_async)

        assert "LEAKED_KEY" not in exc_info.value.response.text
        assert exc_info.value.response.text == exc_info.value.text

    @pytest.mark.parametrize("stream", [True, False])
    def test_echoed_key_in_json_body_keeps_the_body_parseable(self, stream: bool):
        body: Final = '{"error":{"message":"rejected https://x/y?key=LEAKED_KEY","code":429}}'
        orig: Final = _make_httpx_status_error(status_code=503, body=body)
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            _raise_masked_sync_error(orig, stream=stream)

        parsed: Final = json.loads(exc_info.value.response.text)
        assert "LEAKED_KEY" not in exc_info.value.response.text
        assert parsed["error"]["code"] == 429

    def test_sync_stream_body_key_is_masked(self):
        orig: Final = _make_httpx_status_error(body="upstream echoed https://x/y?key=LEAKED_KEY")
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            _raise_masked_sync_error(orig, stream=True)

        assert "LEAKED_KEY" not in exc_info.value.message

    @pytest.mark.parametrize("stream", [True, False])
    @pytest.mark.parametrize("charset", ["latin-1", "utf-16"])
    def test_a_masked_body_keeps_the_charset_upstream_declared(self, stream: bool, charset: str):
        body: Final = json.dumps({"error": {"code": 429, "message": "Café quota for key=LEAKED_KEY"}}, ensure_ascii=False)
        content_type: Final = f"application/json; charset={charset}; profile=x"
        request: Final = httpx.Request("POST", "https://example.com/v1/models")
        response: Final = httpx.Response(
            503, request=request, content=body.encode(charset), headers={"content-type": content_type}
        )
        orig: Final = httpx.HTTPStatusError(message="Server error", request=request, response=response)
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            _raise_masked_sync_error(orig, stream=stream)

        err: Final = exc_info.value
        assert err.response.headers["content-type"] == content_type
        assert err.response.headers["content-length"] == str(len(body.encode(charset)))
        assert err.response.text == err.text
        assert json.loads(err.response.content.decode(charset))["error"]["message"] == (
            "Café quota for key=[REDACTED_API_KEY]"
        )

    @pytest.mark.parametrize("stream", [True, False])
    @pytest.mark.parametrize("charset", ["utf-32", "x-unknown"])
    def test_a_masked_body_its_declared_charset_misreads_keeps_the_upstream_headers(self, stream: bool, charset: str):
        body: Final = json.dumps({"error": {"code": 429, "message": "Café quota for key=LEAKED_KEY"}}, ensure_ascii=False)
        content_type: Final = f"application/json; charset={charset}; profile=x"
        request: Final = httpx.Request("POST", "https://example.com/v1/models")
        response: Final = httpx.Response(
            503, request=request, content=body.encode("utf-8"), headers={"content-type": content_type}
        )
        orig: Final = httpx.HTTPStatusError(message="Server error", request=request, response=response)
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            _raise_masked_sync_error(orig, stream=stream)

        err: Final = exc_info.value
        assert err.response.headers["content-type"] == content_type
        assert err.response.headers["content-length"] == str(len(body.encode("utf-8")))
        assert err.response.text == err.text
        assert json.loads(err.response.text)["error"]["message"] == "Café quota for key=[REDACTED_API_KEY]"

    @pytest.mark.parametrize("stream", [True, False])
    @pytest.mark.parametrize(
        ("content", "content_type"),
        [
            ('{"error":{"code":429,"message":"Café quota"}}'.encode("latin-1"), "application/json; charset=iso-8859-1; profile=x"),
            ('{"error":{"code":429,"message":"Café quota"}}'.encode("utf-8"), "application/json; charset=x-unknown"),
            (b'{"error":{"code":429,"message":"Caf\xe9 quota"}}', "application/json; charset=utf-8"),
            ('{"error":{"code":429,"message":"Café quota"}}'.encode("utf-8"), "application/json; charset=us-ascii"),
        ],
    )
    def test_a_body_with_nothing_to_mask_keeps_the_upstream_bytes_and_headers(
        self, stream: bool, content: bytes, content_type: str
    ):
        request: Final = httpx.Request("POST", "https://example.com/v1/models")
        response: Final = httpx.Response(503, request=request, content=content, headers={"content-type": content_type})
        orig: Final = httpx.HTTPStatusError(message="Server error", request=request, response=response)
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            _raise_masked_sync_error(orig, stream=stream)

        err: Final = exc_info.value
        assert err.response.content == content
        assert err.response.headers["content-type"] == content_type
        assert err.response.headers["content-length"] == str(len(content))
        assert json.loads(err.text)["error"]["code"] == 429

    @pytest.mark.parametrize("stream", [True, False])
    @pytest.mark.parametrize(
        ("charset", "content_type"),
        [
            ("utf-32", "application/json; charset=utf-32; profile=x"),
            ("utf-32-le", "application/json; charset=utf-32-le; profile=x"),
            ("base64", "application/json; profile=x; charset=utf-8"),
        ],
    )
    def test_a_body_its_declared_charset_misreads_reads_as_its_text_with_nothing_to_mask(
        self, stream: bool, charset: str, content_type: str
    ):
        body: Final = '{"error":{"code":429,"message":"Café quota"}}'
        request: Final = httpx.Request("POST", "https://example.com/v1/models")
        response: Final = httpx.Response(
            503,
            request=request,
            content=body.encode("utf-8"),
            headers={"content-type": f"application/json; charset={charset}; profile=x"},
        )
        orig: Final = httpx.HTTPStatusError(message="Server error", request=request, response=response)
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            _raise_masked_sync_error(orig, stream=stream)

        err: Final = exc_info.value
        assert err.response.headers["content-type"] == content_type
        assert err.response.text == body
        assert err.text == body

    def test_rebuilt_response_keeps_a_utf8_content_type_as_sent(self):
        request: Final = httpx.Request("POST", "https://example.com/v1/models")
        response: Final = httpx.Response(
            503, request=request, content=self.body.encode(), headers={"content-type": "application/json"}
        )
        orig: Final = httpx.HTTPStatusError(message="Server error", request=request, response=response)
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            _raise_masked_sync_error(orig, stream=True)

        assert exc_info.value.response.headers["content-type"] == "application/json"
        assert exc_info.value.response.text == self.body


class TestEchoedKeyMasking:
    @pytest.mark.parametrize("stream", [True, False])
    @pytest.mark.parametrize(
        "echoed",
        [
            "key='SECRET_VALUE'",
            'key="SECRET_VALUE"',
            'key=" SECRET_VALUE"',
            'key="\tSECRET_VALUE"',
            'key=\\"SECRET VALUE\\"',
        ],
    )
    def test_a_quoted_key_value_is_masked_up_to_its_closing_quote(self, stream: bool, echoed: str):
        orig: Final = _make_httpx_status_error(body=f"Invalid credentials: {echoed} was rejected")
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            _raise_masked_sync_error(orig, stream=stream)

        err: Final = exc_info.value
        assert "SECRET" not in err.text
        assert "SECRET" not in err.response.text
        assert err.text.endswith(" was rejected")

    @pytest.mark.parametrize("stream", [True, False])
    @pytest.mark.parametrize(
        ("echoed", "masked"),
        [
            ("key=SECRET_VALUE", "key=[REDACTED_API_KEY]"),
            ("key='SECRET_VALUE", "key='[REDACTED_API_KEY]"),
            ('key="SECRET_VALUE', 'key="[REDACTED_API_KEY]'),
            ('key=" SECRET_VALUE', 'key=" [REDACTED_API_KEY]'),
        ],
    )
    def test_an_unquoted_or_unclosed_key_value_is_masked_up_to_the_next_space(
        self, stream: bool, echoed: str, masked: str
    ):
        orig: Final = _make_httpx_status_error(body=f"Invalid credentials: {echoed} was rejected\nretry later")
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            _raise_masked_sync_error(orig, stream=stream)

        err: Final = exc_info.value
        assert err.text == f"Invalid credentials: {masked} was rejected\nretry later"
        assert err.response.text == err.text

    @pytest.mark.parametrize("stream", [True, False])
    @pytest.mark.parametrize(
        "message",
        [
            'bad key=\\"SECRET_VALUE\\" given',
            "bad key='SECRET_VALUE' given",
            "bad key=SECRET_VALUE given",
            "missing key=",
        ],
    )
    def test_masking_a_key_inside_a_json_body_keeps_it_parseable(self, stream: bool, message: str):
        body: Final = f'{{"error": {{"message": "{message}", "code": 429}}}}'
        orig: Final = _make_httpx_status_error(status_code=503, body=body)
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            _raise_masked_sync_error(orig, stream=stream)

        parsed: Final = json.loads(exc_info.value.response.text)
        assert "SECRET_VALUE" not in parsed["error"]["message"]
        assert parsed["error"]["code"] == 429

    @pytest.mark.parametrize("stream", [True, False])
    @pytest.mark.parametrize(
        "body",
        [
            '{"error": {"message": "missing key=" , "code": 429}}',
            '{"error": {"message": "missing key="\t, "code": 429}}',
            '{"error": {"message": "missing key=" }, "code": 429}',
            '{"error": {"details": ["missing key=" ], "code": 429}}',
            '{"error": {"message": "empty key=\\"\\" or key=\'\'", "code": 429}}',
        ],
    )
    def test_an_empty_key_value_is_left_as_sent(self, stream: bool, body: str):
        orig: Final = _make_httpx_status_error(status_code=503, body=body)
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            _raise_masked_sync_error(orig, stream=stream)

        assert exc_info.value.text == body
        assert json.loads(exc_info.value.response.text) == json.loads(body)


class TestEchoedRequestCredentialMasking:
    secret: Final = "ck_live_" + "shortsecretvalue"

    @pytest.mark.parametrize("stream", [True, False])
    @pytest.mark.parametrize(
        "echo", ["key=<SECRET>", "key=\\u0027SECRET\\u0027", 'key="SECRET', "key=\nSECRET", "token SECRET"]
    )
    @pytest.mark.parametrize(
        ("url", "headers"),
        [
            (f"https://example.com/v1/m:generateContent?key={secret}", {}),
            ("https://example.com/v1/m:generateContent", {"x-goog-api-key": secret}),
            ("https://example.com/v1/chat/completions", {"authorization": f"Bearer {secret}"}),
            (
                "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/e/invocations",
                {"x-amz-security-token": secret},
            ),
        ],
    )
    def test_the_credential_the_request_sent_is_masked_in_any_echo_format(
        self, stream: bool, echo: str, url: str, headers: dict[str, str]
    ):
        request: Final = httpx.Request("POST", url, headers=headers)
        body: Final = f"rejected {echo.replace('SECRET', self.secret)}\nhere"
        orig: Final = httpx.HTTPStatusError(
            message=f"Client error for url '{request.url}'",
            request=request,
            response=httpx.Response(400, request=request, content=body.encode()),
        )
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            _raise_masked_sync_error(orig, stream=stream)

        err: Final = exc_info.value
        assert self.secret not in err.text
        assert self.secret not in err.message
        assert self.secret not in err.response.text
        assert self.secret not in str(err)
        assert self.secret not in str(err.request.headers)
        assert err.text.endswith("\nhere")

    @pytest.mark.parametrize("placeholder", ["short", "anything", "placeholderkey"])
    def test_a_placeholder_credential_is_not_masked_out_of_ordinary_words(self, placeholder: str):
        request: Final = httpx.Request("POST", "https://example.com/v1/models", headers={"x-api-key": placeholder})
        body: Final = f"You cannot do {placeholder} right now"
        orig: Final = httpx.HTTPStatusError(
            message="Client error",
            request=request,
            response=httpx.Response(400, request=request, content=body.encode()),
        )
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            _raise_masked_sync_error(orig, stream=False)

        assert exc_info.value.text == body

    def test_a_long_letters_only_credential_is_masked(self):
        secret: Final = "abcdefghijklmnopqrstuvwxyz"
        request: Final = httpx.Request("POST", "https://example.com/v1/models", headers={"x-api-key": secret})
        orig: Final = httpx.HTTPStatusError(
            message="Client error",
            request=request,
            response=httpx.Response(400, request=request, content=f"bad key {secret}".encode()),
        )
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            _raise_masked_sync_error(orig, stream=False)

        assert exc_info.value.text == "bad key [REDACTED_API_KEY]"


class TestRequestUrlKeyMasking:
    url: Final = "https://example.com/v1/models/m:streamGenerateContent?alt=sse&key=AIza'TAIL_SECRET"

    def test_key_value_with_a_quote_is_fully_masked_in_url_and_message(self):
        request: Final = httpx.Request("POST", self.url)
        orig: Final = httpx.HTTPStatusError(
            message=f"Client error '400 Bad Request' for url '{request.url}'",
            request=request,
            response=httpx.Response(400, request=request, content=b"bad"),
        )
        with pytest.raises(MaskedHTTPStatusError) as exc_info:
            _raise_masked_sync_error(orig, stream=False)

        err: Final = exc_info.value
        assert "TAIL_SECRET" not in str(err.request.url)
        assert "TAIL_SECRET" not in str(err)
        assert err.request.url.params["alt"] == "sse"
