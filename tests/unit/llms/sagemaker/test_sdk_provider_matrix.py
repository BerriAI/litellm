from __future__ import annotations

import json
import struct
import zlib
from collections.abc import Mapping, Sequence
from typing import Final

import httpx
import pytest
import respx
from botocore.awsrequest import AWSPreparedRequest, AWSResponse
from botocore.httpsession import URLLib3Session

import litellm
from tests._support.sdk_blackbox import disable_aiohttp_transport, openai_chat_response

AWS_ACCESS_KEY: Final = "test-aws-access-key"
AWS_SECRET_KEY: Final = "test-aws-secret-key"
AWS_SESSION_TOKEN: Final = "test-aws-session-token"


def _set_aws_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    region: str = "us-west-2",
    session_token: str | None = None,
) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", AWS_ACCESS_KEY)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", AWS_SECRET_KEY)
    monkeypatch.setenv("AWS_REGION_NAME", region)
    monkeypatch.delenv("AWS_REGION", raising=False)
    if session_token is not None:
        monkeypatch.setenv("AWS_SESSION_TOKEN", session_token)
    else:
        monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)


def _assert_sagemaker_sigv4(
    request: httpx.Request,
    *,
    region: str,
    expect_session_token: bool = False,
) -> None:
    auth = request.headers.get("authorization", "")
    assert auth.startswith("AWS4-HMAC-SHA256 "), f"expected SigV4 header, got: {auth!r}"
    assert f"Credential={AWS_ACCESS_KEY}/" in auth
    assert f"/{region}/sagemaker/aws4_request" in auth
    assert "x-amz-date" in request.headers
    if expect_session_token:
        assert request.headers.get("x-amz-security-token") == AWS_SESSION_TOKEN


def _encode_event_stream_message(
    headers: Mapping[str, str],
    payload: bytes,
) -> bytes:
    header_parts = tuple(
        bytes([len(name.encode("utf-8"))])
        + name.encode("utf-8")
        + bytes([7])
        + struct.pack("!H", len(value.encode("utf-8")))
        + value.encode("utf-8")
        for name, value in headers.items()
    )
    encoded_headers = b"".join(header_parts)
    total_length = 12 + len(encoded_headers) + len(payload) + 4
    prelude = struct.pack("!II", total_length, len(encoded_headers))
    prelude_crc = struct.pack("!I", zlib.crc32(prelude) & 0xFFFFFFFF)
    body = prelude + prelude_crc + encoded_headers + payload
    message_crc = struct.pack("!I", zlib.crc32(body) & 0xFFFFFFFF)
    return body + message_crc


def _sagemaker_sse_event_stream(tokens: Sequence[str], *, model: str = "my-chat-endpoint") -> bytes:
    frames = tuple(
        f"data: {json.dumps({'id': 'chatcmpl-sm-1', 'object': 'chat.completion.chunk', 'created': 1700000000, 'model': model, 'choices': [{'index': 0, 'delta': {'content': token}, 'finish_reason': None}]})}\n\n"
        for token in tokens
    ) + (
        f"data: {json.dumps({'id': 'chatcmpl-sm-1', 'object': 'chat.completion.chunk', 'created': 1700000000, 'model': model, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]})}\n\n",
        "data: [DONE]\n\n",
    )
    return b"".join(
        _encode_event_stream_message(
            {
                ":event-type": "PayloadPart",
                ":content-type": "application/octet-stream",
                ":message-type": "event",
            },
            frame.encode("utf-8"),
        )
        for frame in frames
    )


@pytest.mark.asyncio
async def test_sagemaker_completion_and_acompletion_with_sigv4_and_param_mapping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_aws_env(monkeypatch, region="us-west-2", session_token=AWS_SESSION_TOKEN)
    disable_aiohttp_transport(monkeypatch)
    url = "https://runtime.sagemaker.us-west-2.amazonaws.com/endpoints/my-tgi-endpoint/invocations"

    with respx.mock(assert_all_called=True) as router:
        route = router.post(url).mock(
            side_effect=[
                httpx.Response(200, json=[{"generated_text": "hello from sagemaker"}]),
                httpx.Response(200, json=[{"generated_text": "hello async sagemaker"}]),
            ]
        )
        sync_resp = litellm.completion(
            model="sagemaker/my-tgi-endpoint",
            messages=[{"role": "user", "content": "Say hi"}],
            temperature=0,
            max_tokens=0,
            n=2,
            top_p=0.9,
            model_id="ic-component-1",
        )
        async_resp = await litellm.acompletion(
            model="my-tgi-endpoint",
            custom_llm_provider="sagemaker",
            messages=[{"role": "user", "content": "Say hi async"}],
            max_tokens=32,
        )

    assert len(route.calls) == 2
    _assert_sagemaker_sigv4(route.calls[0].request, region="us-west-2", expect_session_token=True)
    assert route.calls[0].request.headers.get("x-amzn-sagemaker-inference-component") == "ic-component-1"
    sent_body = json.loads(route.calls[0].request.content.decode("utf-8"))
    assert "Say hi" in sent_body["inputs"]
    assert sent_body["parameters"]["temperature"] == pytest.approx(0.01)
    assert sent_body["parameters"]["max_new_tokens"] == 1
    assert sent_body["parameters"]["best_of"] == 2
    assert sent_body["parameters"]["do_sample"] is True
    assert sent_body["parameters"]["top_p"] == pytest.approx(0.9)

    assert sync_resp.choices[0].message.content == "hello from sagemaker"
    assert async_resp.choices[0].message.content == "hello async sagemaker"


def test_sagemaker_embedding_via_botocore_http_edge(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_aws_env(monkeypatch, region="eu-west-1")
    captured: list[AWSPreparedRequest] = []

    def _fake_send(self: URLLib3Session, request: AWSPreparedRequest) -> AWSResponse:
        captured.append(request)
        return AWSResponse(
            url=request.url,
            status_code=200,
            headers={"content-type": "application/json"},
            raw=httpx.ByteStream(json.dumps([[0.1, 0.2, 0.3]]).encode("utf-8")),
        )

    class _ReadableRaw:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload
            self._offset = 0

        def read(self, amt: int | None = None) -> bytes:
            if amt is None:
                chunk = self._payload[self._offset :]
                self._offset = len(self._payload)
                return chunk
            chunk = self._payload[self._offset : self._offset + amt]
            self._offset += len(chunk)
            return chunk

        def stream(self, amt: int = 1024, decode_content: bool = False):
            yield self.read()

    def _fake_botocore_send(self: URLLib3Session, request: AWSPreparedRequest) -> AWSResponse:
        captured.append(request)
        return AWSResponse(
            url=request.url,
            status_code=200,
            headers={"content-type": "application/json"},
            raw=_ReadableRaw(json.dumps([[0.1, 0.2, 0.3]]).encode("utf-8")),
        )

    del _fake_send
    monkeypatch.setattr(URLLib3Session, "send", _fake_botocore_send)

    resp_prefix = litellm.embedding(
        model="sagemaker/my-embed-endpoint",
        input=["hello world"],
        model_id="ic-embed-1",
    )
    resp_custom = litellm.embedding(
        model="my-embed-endpoint",
        custom_llm_provider="sagemaker",
        input=["hello custom"],
    )

    assert len(captured) == 2
    assert captured[0].url == "https://runtime.sagemaker.eu-west-1.amazonaws.com/endpoints/my-embed-endpoint/invocations"
    auth_header = captured[0].headers.get("Authorization")
    auth_str = auth_header.decode("utf-8") if isinstance(auth_header, bytes) else str(auth_header)
    assert auth_str.startswith("AWS4-HMAC-SHA256 ")
    assert "/eu-west-1/sagemaker/aws4_request" in auth_str
    ic_header = captured[0].headers.get("X-Amzn-SageMaker-Inference-Component")
    ic_str = ic_header.decode("utf-8") if isinstance(ic_header, bytes) else str(ic_header)
    assert ic_str == "ic-embed-1"
    assert resp_prefix.data[0]["embedding"] == [0.1, 0.2, 0.3]
    assert resp_custom.data[0]["embedding"] == [0.1, 0.2, 0.3]


@pytest.mark.parametrize("status_code", [400, 403, 429, 500])
def test_sagemaker_completion_error_mapping(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    _set_aws_env(monkeypatch, region="us-west-2")
    url = "https://runtime.sagemaker.us-west-2.amazonaws.com/endpoints/my-tgi-endpoint/invocations"

    with respx.mock(assert_all_called=True) as router:
        router.post(url).mock(return_value=httpx.Response(status_code, json={"Message": "sagemaker error"}))
        with pytest.raises(litellm.ServiceUnavailableError) as exc_info:
            litellm.completion(
                model="sagemaker/my-tgi-endpoint",
                messages=[{"role": "user", "content": "fail"}],
            )

    assert exc_info.value.status_code == 503


@pytest.mark.asyncio
async def test_sagemaker_chat_completion_acompletion_streaming_and_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_aws_env(monkeypatch, region="us-east-1")
    disable_aiohttp_transport(monkeypatch)
    invoke_url = "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/my-chat-endpoint/invocations"
    stream_url = (
        "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/my-chat-endpoint/invocations-response-stream"
    )
    stream_payload = _sagemaker_sse_event_stream(("chat ", "stream"))

    with respx.mock(assert_all_called=True) as router:
        invoke_route = router.post(invoke_url).mock(
            side_effect=[
                httpx.Response(200, json=openai_chat_response(content="sm chat sync", model="my-chat-endpoint")),
                httpx.Response(200, json=openai_chat_response(content="sm chat async", model="my-chat-endpoint")),
            ]
        )
        stream_route = router.post(stream_url).mock(
            side_effect=[
                httpx.Response(
                    200,
                    headers={"content-type": "application/vnd.amazon.eventstream"},
                    content=stream_payload,
                ),
                httpx.Response(
                    200,
                    headers={"content-type": "application/vnd.amazon.eventstream"},
                    content=stream_payload,
                ),
            ]
        )

        sync_resp = litellm.completion(
            model="sagemaker_chat/my-chat-endpoint",
            messages=[{"role": "user", "content": "hello chat"}],
            hf_model_name="meta-llama/Llama-3.1-8B-Instruct",
            model_id="ic-chat-1",
        )
        async_resp = await litellm.acompletion(
            model="my-chat-endpoint",
            custom_llm_provider="sagemaker_chat",
            messages=[{"role": "user", "content": "hello async chat"}],
        )
        sync_chunks = list(
            litellm.completion(
                model="sagemaker_chat/my-chat-endpoint",
                messages=[{"role": "user", "content": "stream sync"}],
                stream=True,
            )
        )
        async_stream = await litellm.acompletion(
            model="sagemaker_chat/my-chat-endpoint",
            messages=[{"role": "user", "content": "stream async"}],
            stream=True,
        )
        async_chunks = [chunk async for chunk in async_stream]

    _assert_sagemaker_sigv4(invoke_route.calls[0].request, region="us-east-1")
    assert invoke_route.calls[0].request.headers.get("x-amzn-sagemaker-inference-component") == "ic-chat-1"
    sent_body = json.loads(invoke_route.calls[0].request.content.decode("utf-8"))
    assert sent_body["model"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert sync_resp.choices[0].message.content == "sm chat sync"
    assert async_resp.choices[0].message.content == "sm chat async"

    assert len(stream_route.calls) == 2
    assert "".join(c.choices[0].delta.content or "" for c in sync_chunks if c.choices) == "chat stream"
    assert "".join(c.choices[0].delta.content or "" for c in async_chunks if c.choices) == "chat stream"


@pytest.mark.asyncio
async def test_sagemaker_nova_strips_model_forwards_nova_params_and_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_aws_env(monkeypatch, region="us-east-1")
    disable_aiohttp_transport(monkeypatch)
    invoke_url = "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/my-nova-endpoint/invocations"
    stream_url = (
        "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/my-nova-endpoint/invocations-response-stream"
    )
    stream_payload = _sagemaker_sse_event_stream(("nova ", "sagemaker"), model="my-nova-endpoint")

    with respx.mock(assert_all_called=True) as router:
        invoke_route = router.post(invoke_url).mock(
            side_effect=[
                httpx.Response(200, json=openai_chat_response(content="nova sync", model="my-nova-endpoint")),
                httpx.Response(200, json=openai_chat_response(content="nova async", model="my-nova-endpoint")),
            ]
        )
        stream_route = router.post(stream_url).mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "application/vnd.amazon.eventstream"},
                content=stream_payload,
            )
        )

        sync_resp = litellm.completion(
            model="sagemaker_nova/my-nova-endpoint",
            messages=[{"role": "user", "content": "hi nova"}],
            top_k=40,
            reasoning_effort="medium",
        )
        async_resp = await litellm.acompletion(
            model="my-nova-endpoint",
            custom_llm_provider="sagemaker_nova",
            messages=[{"role": "user", "content": "hi async nova"}],
        )
        stream_resp = await litellm.acompletion(
            model="sagemaker_nova/my-nova-endpoint",
            messages=[{"role": "user", "content": "stream nova"}],
            stream=True,
        )
        stream_chunks = [chunk async for chunk in stream_resp]

    _assert_sagemaker_sigv4(invoke_route.calls[0].request, region="us-east-1")
    sent_body = json.loads(invoke_route.calls[0].request.content.decode("utf-8"))
    assert "model" not in sent_body
    assert sent_body["top_k"] == 40
    assert sent_body["reasoning_effort"] == "medium"
    assert sync_resp.choices[0].message.content == "nova sync"
    assert async_resp.choices[0].message.content == "nova async"

    stream_body = json.loads(stream_route.calls[0].request.content.decode("utf-8"))
    assert "model" not in stream_body
    assert stream_body["stream"] is True
    assert "".join(c.choices[0].delta.content or "" for c in stream_chunks if c.choices) == "nova sagemaker"


def test_sagemaker_chat_and_nova_error_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_aws_env(monkeypatch, region="us-east-1")
    chat_url = "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/my-chat-endpoint/invocations"
    nova_url = "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/my-nova-endpoint/invocations"

    with respx.mock(assert_all_called=True) as router:
        router.post(chat_url).mock(return_value=httpx.Response(429, json={"Message": "ThrottlingException"}))
        router.post(nova_url).mock(return_value=httpx.Response(400, json={"Message": "ValidationError"}))

        with pytest.raises(litellm.RateLimitError):
            litellm.completion(
                model="sagemaker_chat/my-chat-endpoint",
                messages=[{"role": "user", "content": "rate limited"}],
            )

        with pytest.raises(litellm.BadRequestError):
            litellm.completion(
                model="sagemaker_nova/my-nova-endpoint",
                messages=[{"role": "user", "content": "bad request"}],
            )
