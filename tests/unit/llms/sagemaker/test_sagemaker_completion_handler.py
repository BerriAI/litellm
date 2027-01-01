"""
Regression tests for LIT-4313: the native `sagemaker/` streaming path must
forward each AWS event-stream frame as it arrives instead of buffering to a
fixed 1024-byte threshold and then draining a burst of tokens.

The buffering came from `response.aiter_bytes(chunk_size=1024)`: httpx's
ByteChunker withholds bytes until `chunk_size` accumulates, so the first token
could not be produced until enough later frames had arrived to cross 1024 bytes,
inflating TTFT and turning a steady provider stream into gap-then-burst delivery.
"""

import binascii
import gc
import json
import struct
import time
from collections.abc import Mapping
from typing import AsyncIterator, Final, Iterator
from unittest.mock import MagicMock

import httpx
import litellm
import pytest
import respx

from litellm.exceptions import MidStreamFallbackError
from litellm.llms.sagemaker.common_utils import SagemakerError
from litellm.llms.sagemaker.completion.handler import SagemakerLLM


@pytest.fixture
def httpx_transport(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    yield
    litellm.in_memory_llm_clients_cache.flush_cache()


def _encode_header(name: str, value: str) -> bytes:
    name_b = name.encode("utf-8")
    value_b = value.encode("utf-8")
    return struct.pack("B", len(name_b)) + name_b + struct.pack("B", 7) + struct.pack(">H", len(value_b)) + value_b


def _encode_event_frame(payload: bytes) -> bytes:
    """Encode one AWS event-stream message that botocore's EventStreamBuffer decodes."""
    headers = {
        ":event-type": "PayloadPart",
        ":content-type": "application/json",
        ":message-type": "event",
    }
    headers_b = b"".join(_encode_header(k, v) for k, v in headers.items())
    total_len = 16 + len(headers_b) + len(payload)
    prelude = struct.pack(">I", total_len) + struct.pack(">I", len(headers_b))
    prelude_crc = struct.pack(">I", binascii.crc32(prelude) & 0xFFFFFFFF)
    message = prelude + prelude_crc + headers_b + payload
    message_crc = struct.pack(">I", binascii.crc32(message) & 0xFFFFFFFF)
    return message + message_crc


def _token_frame(text: str) -> bytes:
    # SageMaker HF TGI streaming payloads are `{"token": {"text": ...}}` blobs.
    sse = "data: " + json.dumps({"token": {"text": text}}) + "\n\n"
    return _encode_event_frame(sse.encode("utf-8"))


def _make_frames(n: int) -> list[bytes]:
    frames = [_token_frame(f"token{i} ") for i in range(n)]
    assert all(len(f) < 1024 for f in frames)
    return frames


class _CountingSyncStream(httpx.SyncByteStream):
    """Yields provider frames one at a time and records how many have been pulled."""

    def __init__(self, frames: list[bytes]) -> None:
        self._frames = frames
        self.consumed = 0

    def __iter__(self) -> Iterator[bytes]:
        for frame in self._frames:
            self.consumed += 1
            yield frame


class _CountingAsyncStream(httpx.AsyncByteStream):
    """Yields provider frames one at a time and records how many have been pulled."""

    def __init__(self, frames: list[bytes]) -> None:
        self._frames = frames
        self.consumed = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for frame in self._frames:
            self.consumed += 1
            yield frame


class _FakeSyncClient:
    def __init__(self, response: httpx.Response) -> None:
        self._response = response

    def post(self, *args, **kwargs) -> httpx.Response:
        return self._response


class _FakeAsyncClient:
    def __init__(self, response: httpx.Response) -> None:
        self._response = response

    async def post(self, *args, **kwargs) -> httpx.Response:
        return self._response


def test_sync_native_streaming_forwards_each_frame_incrementally():
    """Each token must be emitted after exactly one newly-pulled source frame.

    With the old `chunk_size=1024` the httpx chunker would swallow several small
    frames before yielding, so the first token would arrive only after `consumed`
    had already crossed multiple frames, and tokens would then replay in a burst.
    """
    frames = _make_frames(24)
    stream = _CountingSyncStream(frames)
    response = httpx.Response(200, stream=stream)

    completion_stream = SagemakerLLM().make_sync_call(
        api_base="https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/phi-4/invocations-response-stream",
        headers={},
        data="",
        logging_obj=MagicMock(),
        client=_FakeSyncClient(response),
    )

    consumed_at_token = []
    texts = []
    for chunk in completion_stream:
        if chunk is not None and chunk["text"]:
            consumed_at_token.append(stream.consumed)
            texts.append(chunk["text"])

    assert texts == [f"token{i} " for i in range(len(frames))]
    assert consumed_at_token == list(range(1, len(frames) + 1))


def test_sync_native_streaming_raises_sagemaker_error_on_non_200():
    response = httpx.Response(500, text="boom")

    with pytest.raises(SagemakerError) as exc_info:
        SagemakerLLM().make_sync_call(
            api_base="https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/phi-4/invocations-response-stream",
            headers={},
            data="",
            logging_obj=MagicMock(),
            client=_FakeSyncClient(response),
        )

    assert exc_info.value.status_code == 500


@pytest.mark.asyncio
async def test_async_native_streaming_forwards_each_frame_incrementally():
    """Each token must be emitted after exactly one newly-pulled source frame.

    With the old `chunk_size=1024` the httpx chunker would swallow several small
    frames before yielding, so the first token would arrive only after `consumed`
    had already crossed multiple frames, and tokens would then replay in a burst.
    """
    frames = _make_frames(24)
    stream = _CountingAsyncStream(frames)
    response = httpx.Response(200, stream=stream)

    completion_stream = await SagemakerLLM().make_async_call(
        api_base="https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/phi-4/invocations-response-stream",
        headers={},
        data="",
        logging_obj=MagicMock(),
        client=_FakeAsyncClient(response),
    )

    consumed_at_token = []
    texts = []
    async for chunk in completion_stream:
        if chunk is not None and chunk["text"]:
            consumed_at_token.append(stream.consumed)
            texts.append(chunk["text"])

    assert texts == [f"token{i} " for i in range(len(frames))]
    assert consumed_at_token == list(range(1, len(frames) + 1))


def test_load_credentials_assumes_role_with_external_id(monkeypatch):
    """A trust policy requiring sts:ExternalId must be satisfied by the deployment's aws_external_id."""
    import datetime

    import boto3
    from botocore.exceptions import ClientError
    from unittest.mock import patch

    monkeypatch.delenv("AWS_EXTERNAL_ID", raising=False)

    class FakeSTSClient:
        def get_caller_identity(self):
            return {"Arn": "arn:aws:iam::111111111111:user/litellm-proxy-pod"}

        def assume_role(self, **params):
            if params.get("ExternalId") != "external-id-sm-completion":
                raise ClientError(
                    {"Error": {"Code": "AccessDenied", "Message": "is not authorized to perform: sts:AssumeRole"}},
                    "AssumeRole",
                )
            return {
                "Credentials": {
                    "AccessKeyId": "ASIASMCOMPROLEKEY",
                    "SecretAccessKey": "assumed-secret",
                    "SessionToken": "assumed-session-token",
                    "Expiration": datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=30),
                }
            }

    optional_params = {
        "aws_access_key_id": "AKIASMCOMPCALLERKEY",
        "aws_secret_access_key": "pod-caller-secret",
        "aws_region_name": "us-east-1",
        "aws_role_name": "arn:aws:iam::999999999999:role/litellm-sm-completion-role",
        "aws_session_name": "litellm-sm-completion-session",
        "aws_external_id": "external-id-sm-completion",
    }

    with patch.object(boto3, "client", return_value=FakeSTSClient()):
        credentials, aws_region_name = SagemakerLLM()._load_credentials(optional_params)

    assert credentials.access_key == "ASIASMCOMPROLEKEY"
    assert credentials.token == "assumed-session-token"
    assert aws_region_name == "us-east-1"
    assert "aws_external_id" not in optional_params


def test_load_credentials_assumes_role_with_session_tags(monkeypatch):
    """A trust policy gated on sts:TagSession only admits the session when the deployment's tags are sent."""
    import datetime

    import boto3
    from botocore.exceptions import ClientError
    from unittest.mock import patch

    monkeypatch.delenv("AWS_WEB_IDENTITY_TOKEN_FILE", raising=False)
    monkeypatch.delenv("AWS_ROLE_ARN", raising=False)
    tags = [{"Key": "team", "Value": "genai"}]

    class FakeSTSClient:
        def get_caller_identity(self):
            return {"Arn": "arn:aws:iam::111111111111:user/litellm-proxy-pod"}

        def assume_role(self, **params):
            if list(params.get("Tags", ())) != tags:
                raise ClientError(
                    {"Error": {"Code": "AccessDenied", "Message": "is not authorized to perform: sts:TagSession"}},
                    "AssumeRole",
                )
            return {
                "Credentials": {
                    "AccessKeyId": "ASIASMCOMPTAGGED",
                    "SecretAccessKey": "assumed-secret",
                    "SessionToken": "assumed-session-token",
                    "Expiration": datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=30),
                }
            }

    optional_params = {
        "aws_access_key_id": "AKIASMCOMPCALLERKEY",
        "aws_secret_access_key": "pod-caller-secret",
        "aws_region_name": "us-east-1",
        "aws_role_name": "arn:aws:iam::999999999999:role/litellm-sm-completion-role",
        "aws_session_name": "litellm-sm-completion-session",
        "aws_session_tags": tags,
    }

    with patch.object(boto3, "client", return_value=FakeSTSClient()):
        credentials, aws_region_name = SagemakerLLM()._load_credentials(optional_params)

    assert credentials.access_key == "ASIASMCOMPTAGGED"
    assert aws_region_name == "us-east-1"
    assert "aws_session_tags" not in optional_params


def test_missing_botocore_keeps_dependency_identity():
    from unittest.mock import patch

    import pytest

    from litellm.llms.sagemaker.completion.handler import SagemakerLLM

    with patch.dict("sys.modules", {"botocore": None}):
        with pytest.raises(ModuleNotFoundError, match="pip install boto3") as caught:
            SagemakerLLM()._load_credentials({})
    assert caught.value.name == "botocore"


def test_installed_botocore_signs_the_completion_request():
    from botocore.credentials import Credentials

    from litellm.llms.sagemaker.completion.handler import SagemakerLLM

    request = SagemakerLLM()._prepare_request(
        credentials=Credentials("test-key", "test-secret"), model="test-endpoint", data={"inputs": "ping"},
        messages=[], litellm_params={}, optional_params={}, aws_region_name="us-west-2",
    )
    assert request.body == b'{"inputs": "ping"}'
    assert "/us-west-2/sagemaker/aws4_request" in request.headers["Authorization"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
async def test_acompletion_sagemaker_non_stream(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AWS_REGION_NAME", raising=False)
    monkeypatch.delenv("AWS_REGION", raising=False)
    url: Final = (
        "https://runtime.sagemaker.us-west-2.amazonaws.com/endpoints/"
        "jumpstart-dft-hf-textgeneration1-mp-20240815-185614/invocations"
    )
    route: Final = respx_mock.post(url).mock(
        return_value=httpx.Response(200, json={"generated_text": "SageMaker reply"})
    )
    response: Final = await litellm.acompletion(
        model="sagemaker/jumpstart-dft-hf-textgeneration1-mp-20240815-185614",
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.2,
        max_tokens=80,
        cost_per_second=0.000420,
        num_retries=0,
    )

    assert route.called
    assert str(route.calls[0].request.url) == url
    assert json.loads(route.calls[0].request.content) == {
        "inputs": "hi",
        "parameters": {"temperature": 0.2, "max_new_tokens": 80},
    }
    assert response.choices[0].message.content == "SageMaker reply"


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
def test_completion_sagemaker_non_stream(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AWS_REGION_NAME", raising=False)
    monkeypatch.delenv("AWS_REGION", raising=False)
    url: Final = (
        "https://runtime.sagemaker.us-west-2.amazonaws.com/endpoints/"
        "jumpstart-dft-hf-textgeneration1-mp-20240815-185614/invocations"
    )
    route: Final = respx_mock.post(url).mock(
        return_value=httpx.Response(200, json={"generated_text": "SageMaker reply"})
    )
    response: Final = litellm.completion(
        model="sagemaker/jumpstart-dft-hf-textgeneration1-mp-20240815-185614",
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.2,
        max_tokens=80,
        cost_per_second=0.000420,
        num_retries=0,
    )

    assert route.called
    assert str(route.calls[0].request.url) == url
    assert json.loads(route.calls[0].request.content) == {
        "inputs": "hi",
        "parameters": {"temperature": 0.2, "max_new_tokens": 80},
    }
    assert response.choices[0].message.content == "SageMaker reply"


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
def test_completion_sagemaker_sends_the_inference_component_only_as_a_header(respx_mock: respx.MockRouter) -> None:
    url: Final = "https://runtime.sagemaker.us-west-2.amazonaws.com/endpoints/my-endpoint/invocations"
    route: Final = respx_mock.post(url).mock(
        return_value=httpx.Response(200, json={"generated_text": "SageMaker reply"})
    )
    litellm.completion(
        model="sagemaker/my-endpoint",
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.2,
        model_id="my-inference-component",
        aws_region_name="us-west-2",
        num_retries=0,
    )

    request: Final = route.calls[0].request
    assert request.headers["X-Amzn-SageMaker-Inference-Component"] == "my-inference-component"
    assert json.loads(request.content) == {"inputs": "hi", "parameters": {"temperature": 0.2}}


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
def test_completion_sagemaker_non_stream_with_aws_params(respx_mock: respx.MockRouter) -> None:
    url: Final = (
        "https://runtime.sagemaker.us-west-5.amazonaws.com/endpoints/"
        "jumpstart-dft-hf-textgeneration1-mp-20240815-185614/invocations"
    )
    route: Final = respx_mock.post(url).mock(
        return_value=httpx.Response(200, json={"generated_text": "SageMaker reply"})
    )
    response: Final = litellm.completion(
        model="sagemaker/jumpstart-dft-hf-textgeneration1-mp-20240815-185614",
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.2,
        max_tokens=80,
        cost_per_second=0.000420,
        aws_access_key_id="unit-test-access-key",
        aws_secret_access_key="unit-test-secret",
        aws_region_name="us-west-5",
        num_retries=0,
    )

    assert route.called
    assert str(route.calls[0].request.url) == url
    assert json.loads(route.calls[0].request.content) == {
        "inputs": "hi",
        "parameters": {"temperature": 0.2, "max_new_tokens": 80},
    }
    assert response.choices[0].message.content == "SageMaker reply"


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
def test_completion_sagemaker_prompt_template_non_stream(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "known_tokenizer_config", {})
    tokenizer_route: Final = respx_mock.get(
        "https://huggingface.co/deepseek-ai/deepseek-coder-6.7b-instruct/raw/main/tokenizer_config.json"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "bos_token": {"content": "<｜begin▁of▁sentence｜>"},
                "eos_token": {"content": "<|EOT|>"},
                "chat_template": (
                    "{{ bos_token }}You are a coding assistant\n"
                    "{% for message in messages %}### Instruction:\n{{ message['content'] }}\n{% endfor %}"
                    "### Response:"
                ),
            },
        )
    )
    url: Final = (
        "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/deepseek_coder_6.7_instruct/invocations"
    )
    route: Final = respx_mock.post(url).mock(
        return_value=httpx.Response(200, json={"generated_text": "SageMaker reply"})
    )
    response: Final = litellm.completion(
        model="sagemaker/deepseek_coder_6.7_instruct",
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.2,
        max_tokens=80,
        hf_model_name="deepseek-ai/deepseek-coder-6.7b-instruct",
        aws_region_name="us-east-1",
        num_retries=0,
    )

    assert tokenizer_route.call_count == 1
    assert json.loads(route.calls[0].request.content) == {
        "inputs": "<｜begin▁of▁sentence｜>You are a coding assistant\n### Instruction:\nhi\n### Response:",
        "parameters": {"temperature": 0.2, "max_new_tokens": 80},
    }
    assert response.choices[0].message.content == "SageMaker reply"


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize(
    ("environment", "call_kwargs", "expected_region"),
    [
        ({}, {}, "us-west-2"),
        ({"AWS_REGION_NAME": "us-east-1"}, {}, "us-east-1"),
        ({"AWS_REGION_NAME": "eu-west-1"}, {"aws_region_name": "us-east-1"}, "us-east-1"),
    ],
    ids=["default_region", "environment_region", "config_region_beats_environment"],
)
def test_sagemaker_region_resolution(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    environment: dict[str, str],
    call_kwargs: dict[str, str],
    expected_region: str,
) -> None:
    monkeypatch.delenv("AWS_REGION_NAME", raising=False)
    monkeypatch.delenv("AWS_REGION", raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    url: Final = f"https://runtime.sagemaker.{expected_region}.amazonaws.com/endpoints/mock-endpoint/invocations"
    route: Final = respx_mock.post(url).mock(
        return_value=httpx.Response(200, json={"generated_text": "SageMaker reply"})
    )
    litellm.completion(
        model="sagemaker/mock-endpoint",
        messages=[{"role": "user", "content": "Hello, world!"}],
        num_retries=0,
        **call_kwargs,
    )

    assert route.call_count == 1
    assert str(route.calls[0].request.url) == url


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_completion_sagemaker(
    respx_mock: respx.MockRouter,
    sync_mode: bool,
) -> None:
    url: Final = (
        "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/"
        "jumpstart-dft-hf-textgeneration1-mp-20240815-185614/invocations"
    )
    route: Final = respx_mock.post(url).mock(
        return_value=httpx.Response(200, json={"generated_text": "SageMaker reply"})
    )
    rate: Final = 0.000420
    response: Final = (
        litellm.completion(
            model="sagemaker/jumpstart-dft-hf-textgeneration1-mp-20240815-185614",
            messages=[{"role": "user", "content": "hi"}],
            temperature=0.2,
            max_tokens=80,
            cost_per_second=rate,
            aws_region_name="us-east-1",
            num_retries=0,
        )
        if sync_mode
        else await litellm.acompletion(
            model="sagemaker/jumpstart-dft-hf-textgeneration1-mp-20240815-185614",
            messages=[{"role": "user", "content": "hi"}],
            temperature=0.2,
            max_tokens=80,
            cost_per_second=rate,
            aws_region_name="us-east-1",
            num_retries=0,
        )
    )
    response._response_ms = 1000.0

    assert route.called
    assert response.choices[0].message.content == "SageMaker reply"
    assert litellm.completion_cost(completion_response=response, custom_cost_per_second=rate) == pytest.approx(rate)


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
async def test_completion_sagemaker_stream(
    respx_mock: respx.MockRouter,
    sync_mode: bool,
) -> None:
    url: Final = (
        "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/"
        "jumpstart-dft-hf-textgeneration1-mp-20240815-185614/invocations-response-stream"
    )
    route: Final = respx_mock.post(url).mock(
        return_value=httpx.Response(200, content=_token_frame("hello") + _token_frame(" world"))
    )
    stream: Final = (
        litellm.completion(
            model="sagemaker/jumpstart-dft-hf-textgeneration1-mp-20240815-185614",
            messages=[{"role": "user", "content": "hi - what is ur name"}],
            stream=True,
            temperature=0.2,
            max_tokens=80,
            cost_per_second=0.000420,
            aws_region_name="us-east-1",
            num_retries=0,
        )
        if sync_mode
        else await litellm.acompletion(
            model="sagemaker/jumpstart-dft-hf-textgeneration1-mp-20240815-185614",
            messages=[{"role": "user", "content": "hi - what is ur name"}],
            stream=True,
            temperature=0.2,
            max_tokens=80,
            cost_per_second=0.000420,
            aws_region_name="us-east-1",
            num_retries=0,
        )
    )
    chunks: Final = tuple(stream) if sync_mode else tuple([chunk async for chunk in stream])

    assert json.loads(route.calls[0].request.content) == {
        "inputs": "hi - what is ur name",
        "parameters": {"temperature": 0.2, "max_new_tokens": 80},
        "stream": True,
    }
    assert chunks[0].choices[0].delta.role == "assistant"
    assert tuple(chunk.choices[0].delta.content for chunk in chunks) == ("hello", " world", None)
    assert tuple(chunk.choices[0].finish_reason for chunk in chunks) == (None, None, "stop")


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_completion_sagemaker_streaming_bad_request(
    respx_mock: respx.MockRouter,
    sync_mode: bool,
) -> None:
    url: Final = (
        "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/"
        "jumpstart-dft-hf-textgeneration1-mp-20240815-185614/invocations-response-stream"
    )
    route: Final = respx_mock.post(url).mock(
        return_value=httpx.Response(
            400,
            json={"Message": "The request payload failed validation.", "__type": "ValidationException"},
        )
    )

    with pytest.raises(litellm.BadRequestError) as exc_info:
        litellm.completion(
            model="sagemaker/jumpstart-dft-hf-textgeneration1-mp-20240815-185614",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            aws_region_name="us-east-1",
            num_retries=0,
        ) if sync_mode else await litellm.acompletion(
            model="sagemaker/jumpstart-dft-hf-textgeneration1-mp-20240815-185614",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            aws_region_name="us-east-1",
            num_retries=0,
        )

    assert route.called
    assert exc_info.value.status_code == 400
    assert exc_info.value.llm_provider == "sagemaker"


_ENDPOINT_URL: Final = "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/my-endpoint/invocations"
_INFERENCE_COMPONENT_HEADER: Final = "X-Amzn-SageMaker-Inference-Component"


async def _complete_sagemaker(sync_mode: bool, **extra_params: object) -> litellm.ModelResponse:
    params: Final = {
        "model": "sagemaker/my-endpoint",
        "messages": [{"role": "user", "content": "hi"}],
        "aws_region_name": "us-east-1",
        "num_retries": 0,
        **extra_params,
    }
    return litellm.completion(**params) if sync_mode else await litellm.acompletion(**params)


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(
    ("status", "sagemaker_message", "error_class"),
    [
        (400, "The request payload failed validation.", litellm.BadRequestError),
        (403, "User is not authorized to perform: sagemaker:InvokeEndpoint", litellm.PermissionDeniedError),
    ],
)
async def test_completion_sagemaker_non_200_keeps_sagemaker_status_and_message(
    respx_mock: respx.MockRouter,
    sync_mode: bool,
    status: int,
    sagemaker_message: str,
    error_class: type[litellm.APIError],
) -> None:
    respx_mock.post(_ENDPOINT_URL).mock(return_value=httpx.Response(status, json={"message": sagemaker_message}))

    with pytest.raises(error_class) as exc_info:
        await _complete_sagemaker(sync_mode)

    assert exc_info.value.status_code == status
    assert exc_info.value.llm_provider == "sagemaker"
    assert sagemaker_message in exc_info.value.message


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("model", ["sagemaker/my-endpoint", "sagemaker_chat/my-endpoint"])
async def test_completion_sagemaker_names_model_id_when_the_endpoint_needs_an_inference_component(
    respx_mock: respx.MockRouter,
    sync_mode: bool,
    model: str,
) -> None:
    respx_mock.post(_ENDPOINT_URL).mock(
        return_value=httpx.Response(
            400,
            json={"message": "Inference Component Name header is required for endpoints with inference components."},
        )
    )

    with pytest.raises(litellm.BadRequestError) as exc_info:
        await _complete_sagemaker(sync_mode, model=model)

    assert "pass in via `litellm.completion(..., model_id={InferenceComponentName})`" in exc_info.value.message


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("model_id", [["component-a", "component-b"], 123])
async def test_completion_sagemaker_rejects_a_non_string_model_id(
    respx_mock: respx.MockRouter,
    sync_mode: bool,
    model_id: object,
) -> None:
    route: Final = respx_mock.post(_ENDPOINT_URL).mock(
        return_value=httpx.Response(200, json={"generated_text": "SageMaker reply"})
    )

    with pytest.raises(litellm.BadRequestError) as exc_info:
        await _complete_sagemaker(sync_mode, model_id=model_id)

    assert exc_info.value.status_code == 400
    assert "model_id must be the inference component name as a string" in exc_info.value.message
    assert "drop_params" in exc_info.value.message
    assert not route.called


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize(
    ("model_id", "drop_params", "expected_header"),
    [("my-component", False, "my-component"), (["my-component"], True, None)],
)
async def test_completion_sagemaker_inference_component_header(
    respx_mock: respx.MockRouter,
    sync_mode: bool,
    model_id: object,
    drop_params: bool,
    expected_header: str | None,
) -> None:
    route: Final = respx_mock.post(_ENDPOINT_URL).mock(
        return_value=httpx.Response(200, json={"generated_text": "SageMaker reply"})
    )

    response: Final = await _complete_sagemaker(sync_mode, model_id=model_id, drop_params=drop_params)

    assert route.calls[0].request.headers.get(_INFERENCE_COMPONENT_HEADER) == expected_header
    assert response.choices[0].message.content == "SageMaker reply"


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("provider", ["sagemaker", "sagemaker_chat", "sagemaker_nova"])
async def test_completion_sagemaker_error_keeps_the_aws_request_id_header(
    respx_mock: respx.MockRouter, sync_mode: bool, stream: bool, provider: str
) -> None:
    _mock_access_denied(respx_mock)

    with pytest.raises(litellm.PermissionDeniedError) as exc_info:
        await _complete_sagemaker(sync_mode, model=f"{provider}/my-endpoint", stream=stream)

    assert httpx.Headers(exc_info.value.litellm_response_headers).get("x-amzn-requestid") == _AWS_REQUEST_ID


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("stream", [False, True])
async def test_completion_sagemaker_error_response_has_the_aws_headers_but_not_the_signed_request(
    respx_mock: respx.MockRouter, sync_mode: bool, stream: bool
) -> None:
    _mock_access_denied(respx_mock)

    with pytest.raises(litellm.PermissionDeniedError) as exc_info:
        await _complete_sagemaker(sync_mode, model="sagemaker/my-endpoint", stream=stream)

    error_response: Final = exc_info.value.response
    assert error_response.status_code == 403
    assert error_response.headers.get("x-amzn-requestid") == _AWS_REQUEST_ID
    assert "authorization" not in error_response.request.headers


_AWS_REQUEST_ID: Final = "6f2d7a1e-request-id"


def _mock_access_denied(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(url__startswith=_ENDPOINT_URL).mock(
        return_value=httpx.Response(
            403,
            headers={
                "x-amzn-RequestId": _AWS_REQUEST_ID,
                "x-amzn-ErrorType": "AccessDeniedException:http://internal.amazon.com/coral/com.amazon.coral.service/",
            },
            json={"Message": "User is not authorized to perform: sagemaker:InvokeEndpoint"},
        )
    )


def _sagemaker_error_response(status: int, error_type: str, body: Mapping[str, object]) -> httpx.Response:
    return httpx.Response(
        status,
        headers={"x-amzn-ErrorType": f"{error_type}:http://internal.amazon.com/coral/com.amazonaws.sagemaker.runtime/"},
        json=body,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("provider", ["sagemaker", "sagemaker_chat", "sagemaker_nova"])
@pytest.mark.parametrize(
    ("status", "error_type", "body", "error_class"),
    [
        (400, "ThrottlingException", {"message": "Rate exceeded"}, litellm.RateLimitError),
        (
            424,
            "ModelError",
            {"Message": "Received server error (500) from primary", "OriginalStatusCode": 500},
            (litellm.BadRequestError, litellm.ServiceUnavailableError),
        ),
        (
            424,
            "ModelError",
            {"Message": "Received client error (422) from primary", "OriginalStatusCode": 422},
            litellm.BadRequestError,
        ),
        (
            400,
            "ValidationError",
            {"ErrorCode": "NO_SUCH_ENDPOINT", "Message": "Endpoint my-endpoint of account 000000000000 not found."},
            litellm.NotFoundError,
        ),
        (
            530,
            "InternalDependencyException",
            {"Message": "Your request caused an exception with an internal dependency."},
            (litellm.ServiceUnavailableError, litellm.InternalServerError),
        ),
    ],
)
async def test_completion_sagemaker_error_statuses_keep_their_retry_and_failover_signals(
    respx_mock: respx.MockRouter,
    sync_mode: bool,
    stream: bool,
    provider: str,
    status: int,
    error_type: str,
    body: Mapping[str, object],
    error_class: type[litellm.APIError] | tuple[type[litellm.APIError], ...],
) -> None:
    respx_mock.post(url__startswith=_ENDPOINT_URL).mock(return_value=_sagemaker_error_response(status, error_type, body))

    with pytest.raises(error_class) as exc_info:
        await _complete_sagemaker(sync_mode, model=f"{provider}/my-endpoint", stream=stream)

    assert exc_info.value.llm_provider == provider


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize("provider", ["sagemaker_chat"])
@pytest.mark.parametrize("container_status", [0, 401, 404, 409, 424, 500, 503])
async def test_a_request_the_container_fails_keeps_its_only_deployment_in_rotation(
    respx_mock: respx.MockRouter, provider: str, container_status: int
) -> None:
    route: Final = respx_mock.post(url__startswith=_ENDPOINT_URL).mock(
        return_value=_sagemaker_error_response(
            424,
            "ModelError",
            {
                "Message": f"Received client error ({container_status}) from primary",
                "OriginalStatusCode": container_status,
                "OriginalMessage": "the container refused this request",
            },
        )
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "sm",
                "litellm_params": {"model": f"{provider}/my-endpoint", "aws_region_name": "us-east-1"},
            }
        ],
        num_retries=0,
    )

    for _ in range(2):
        with pytest.raises(litellm.BadRequestError) as exc_info:
            await router.acompletion(model="sm", messages=[{"role": "user", "content": "hi"}])
        assert exc_info.value.status_code == 424
        assert "the container refused this request" in exc_info.value.message

    assert route.call_count == 2


_CHAT_REPLY: Final = {
    "id": "chatcmpl-sagemaker",
    "object": "chat.completion",
    "created": 0,
    "model": "my-endpoint",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "SageMaker reply"}, "finish_reason": "stop"}],
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize(
    ("provider", "reply"),
    [("sagemaker", {"generated_text": "SageMaker reply"}), ("sagemaker_chat", _CHAT_REPLY)],
)
async def test_an_inference_component_scaled_to_zero_is_retried_until_it_has_capacity(
    respx_mock: respx.MockRouter, provider: str, reply: Mapping[str, object]
) -> None:
    route: Final = respx_mock.post(url__startswith=_ENDPOINT_URL).mock(
        side_effect=[
            _sagemaker_error_response(
                400,
                "ValidationError",
                {
                    "Message": "Inference Component has no capacity to process this request. ApplicationAutoScaling "
                    "may be in-progress (if configured) or try to increase the capacity by invoking "
                    "UpdateInferenceComponentRuntimeConfig API."
                },
            ),
            httpx.Response(200, json=reply),
        ]
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "sm",
                "litellm_params": {
                    "model": f"{provider}/my-endpoint",
                    "model_id": "my-component",
                    "aws_region_name": "us-east-1",
                },
            }
        ],
        num_retries=1,
        retry_after=0,
    )

    response: Final = await router.acompletion(model="sm", messages=[{"role": "user", "content": "hi"}])

    assert response.choices[0].message.content == "SageMaker reply"
    assert route.call_count == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("provider", ["sagemaker", "sagemaker_chat"])
async def test_a_key_in_the_models_message_is_masked_without_losing_the_containers_status_or_text(
    respx_mock: respx.MockRouter, sync_mode: bool, stream: bool, provider: str
) -> None:
    respx_mock.post(url__startswith=_ENDPOINT_URL).mock(
        return_value=_sagemaker_error_response(
            424,
            "ModelError",
            {
                "Message": "Received client error (422) from primary",
                "OriginalStatusCode": 422,
                "OriginalMessage": '{"error":"could not fetch https://files.example/doc?key=SECRETVALUE1'
                "&api_key=SECRETVALUE2&x-api-key=SECRETVALUE3 and API_KEY='SECRETVALUE4' in us-east-1\"}",
            },
        )
    )

    with pytest.raises(litellm.BadRequestError) as exc_info:
        await _complete_sagemaker(sync_mode, model=f"{provider}/my-endpoint", stream=stream)

    assert exc_info.value.status_code == 422
    assert "could not fetch https://files.example/doc?key=" in exc_info.value.message
    assert "&api_key=" in exc_info.value.message
    assert " in us-east-1" in exc_info.value.message
    assert "SECRETVALUE" not in exc_info.value.message


_SESSION_TOKEN: Final = "-".join(("unit", "session", "token", "value"))


def _signature_rejection(request: httpx.Request) -> httpx.Response:
    echoed: Final = request.headers.get("x-amz-security-token", "")
    return _sagemaker_error_response(
        403,
        "InvalidSignatureException",
        {
            "message": "The request signature we calculated does not match the signature you provided. "
            f"The Canonical String for this request should have been 'POST\nx-amz-security-token:{echoed}\n'"
        },
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize(
    ("model", "sync_mode", "dropped_connection"),
    [
        ("sagemaker/my-endpoint", True, False),
        ("sagemaker/my-endpoint", False, False),
        ("sagemaker/my-endpoint", False, True),
        ("sagemaker_chat/my-endpoint", False, False),
        ("sagemaker_chat/my-endpoint", False, True),
        ("sagemaker_nova/my-endpoint", False, True),
    ],
)
async def test_a_signature_rejection_never_returns_the_session_token_it_echoes(
    respx_mock: respx.MockRouter, model: str, sync_mode: bool, dropped_connection: bool
) -> None:
    rejections: Final = (httpx.ConnectError("connection reset by peer"),) if dropped_connection else ()
    route: Final = respx_mock.post(_ENDPOINT_URL).mock(side_effect=[*rejections, _signature_rejection])

    with pytest.raises(litellm.PermissionDeniedError) as exc_info:
        await _complete_sagemaker(sync_mode, model=model, aws_session_token=_SESSION_TOKEN)

    assert route.calls.last.request.headers["x-amz-security-token"] == _SESSION_TOKEN
    assert exc_info.value.status_code == 403
    assert "The request signature we calculated does not match" in exc_info.value.message
    assert _SESSION_TOKEN not in exc_info.value.message


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
async def test_a_model_rejection_after_a_dropped_connection_keeps_the_containers_status_and_message(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_ENDPOINT_URL).mock(
        side_effect=[
            httpx.ConnectError("connection reset by peer"),
            _sagemaker_error_response(
                424,
                "ModelError",
                {
                    "Message": "Received client error (422) from primary",
                    "OriginalStatusCode": 422,
                    "OriginalMessage": '{"error":"top_p must be < 1, see https://files.example/doc?key=SECRETVALUE1"}',
                },
            ),
        ]
    )

    with pytest.raises(litellm.BadRequestError) as exc_info:
        await _complete_sagemaker(False)

    assert route.call_count == 2
    assert exc_info.value.status_code == 422
    assert "top_p must be < 1" in exc_info.value.message
    assert "SECRETVALUE" not in exc_info.value.message


@pytest.mark.asyncio
@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.parametrize("container_status", [0, 424, 500])
async def test_a_sagemaker_container_failure_is_retried_on_non_streaming_chat_as_before(
    respx_mock: respx.MockRouter, sync_mode: bool, container_status: int
) -> None:
    route: Final = respx_mock.post(url__startswith=_ENDPOINT_URL).mock(
        side_effect=[
            _sagemaker_error_response(
                424,
                "ModelError",
                {
                    "Message": f"Received server error ({container_status}) from primary",
                    "OriginalStatusCode": container_status,
                    "OriginalMessage": "the container failed this request",
                },
            ),
            httpx.Response(200, json={"generated_text": "SageMaker reply"}),
        ]
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "sm",
                "litellm_params": {"model": "sagemaker/my-endpoint", "aws_region_name": "us-east-1"},
            }
        ],
        num_retries=1,
        retry_after=0,
    )
    messages: Final = [{"role": "user", "content": "hi"}]

    response: Final = (
        router.completion(model="sm", messages=messages)
        if sync_mode
        else await router.acompletion(model="sm", messages=messages)
    )

    assert response.choices[0].message.content == "SageMaker reply"
    assert route.call_count == 2


async def _drain_stream(request: Mapping[str, object], sync_mode: bool) -> None:
    if sync_mode:
        _ = tuple(litellm.completion(**request))
        return
    _ = [chunk async for chunk in await litellm.acompletion(**request)]


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_completion_sagemaker_stream_with_an_empty_200_body_raises_bad_gateway(
    respx_mock: respx.MockRouter,
    sync_mode: bool,
) -> None:
    respx_mock.post(
        "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/my-endpoint/invocations-response-stream"
    ).mock(
        return_value=httpx.Response(
            200,
            content=b"",
            headers={"content-type": "application/vnd.amazon.eventstream", "x-amzn-RequestId": "req-sagemaker-1"},
        )
    )
    request: Final = {
        "model": "sagemaker/my-endpoint",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "aws_region_name": "us-east-1",
        "num_retries": 0,
    }

    with pytest.raises(MidStreamFallbackError) as exc_info:
        await _drain_stream(request, sync_mode)

    assert exc_info.value.status_code == 502
    assert exc_info.value.is_pre_first_chunk is True
    assert isinstance(exc_info.value.original_exception, litellm.BadGatewayError)
    assert "decoded to no events" in str(exc_info.value)
    assert "req-sagemaker-1" in str(exc_info.value)


class _BodyThatRecordsClose(httpx.SyncByteStream):
    def __init__(self, frames: tuple[bytes, ...]) -> None:
        self._frames: Final = frames
        self.closed = False

    def __iter__(self) -> Iterator[bytes]:
        yield from self._frames

    def close(self) -> None:
        self.closed = True


def _failed_generation_frame() -> bytes:
    record: Final = {"error": "Request failed during generation: Server error: ", "error_type": "generation"}
    return _encode_event_frame(("data: " + json.dumps(record) + "\n\n").encode("utf-8"))


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
def test_sync_stream_that_fails_mid_generation_closes_its_response(respx_mock: respx.MockRouter) -> None:
    body: Final = _BodyThatRecordsClose((_token_frame("hello"), _failed_generation_frame()))
    respx_mock.post(
        "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/my-endpoint/invocations-response-stream"
    ).mock(return_value=httpx.Response(200, stream=body))
    stream: Final = litellm.completion(
        model="sagemaker/my-endpoint",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        aws_region_name="us-east-1",
        num_retries=0,
    )
    assert isinstance(stream, litellm.CustomStreamWrapper)

    assert next(stream).choices[0].delta.content == "hello"
    with pytest.raises(MidStreamFallbackError) as exc_info:
        _ = tuple(stream)

    assert exc_info.value.is_pre_first_chunk is False
    assert body.closed


class _BodyThatRecordsRelease(httpx.SyncByteStream):
    def __init__(self, frames: tuple[bytes, ...]) -> None:
        self._frames: Final = frames
        self.released = False

    def __iter__(self) -> Iterator[bytes]:
        try:
            yield from self._frames
        finally:
            self.released = True

    def close(self) -> None:
        self.released = True


_STREAM_REQUEST: Final = {
    "model": "sagemaker/my-endpoint",
    "messages": [{"role": "user", "content": "hi"}],
    "stream": True,
    "aws_region_name": "us-east-1",
    "num_retries": 0,
}


def _read_first_chunk_then_drop_the_stream() -> str | None:
    stream: Final = litellm.completion(**_STREAM_REQUEST)
    assert isinstance(stream, litellm.CustomStreamWrapper)
    return next(stream).choices[0].delta.content


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
def test_sync_stream_the_caller_stops_reading_releases_its_response_without_garbage_collection(
    respx_mock: respx.MockRouter,
) -> None:
    body: Final = _BodyThatRecordsRelease(tuple(_token_frame(f"token{i}") for i in range(5)))
    respx_mock.get(url__startswith="https://huggingface.co/my-endpoint/").mock(return_value=httpx.Response(404))
    respx_mock.post(
        "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/my-endpoint/invocations-response-stream"
    ).mock(return_value=httpx.Response(200, stream=body))

    gc.disable()
    try:
        assert _read_first_chunk_then_drop_the_stream() == "token0"
        deadline: Final = time.monotonic() + 5
        while not body.released and time.monotonic() < deadline:
            time.sleep(0.05)
        assert body.released
    finally:
        gc.enable()


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
def test_sync_stream_cut_by_the_max_streaming_duration_closes_its_response(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm.constants, "LITELLM_MAX_STREAMING_DURATION_SECONDS", 0)
    body: Final = _BodyThatRecordsClose(tuple(_token_frame(f"token{i} ") for i in range(5)))
    respx_mock.post(
        "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/my-endpoint/invocations-response-stream"
    ).mock(return_value=httpx.Response(200, stream=body))
    stream: Final = litellm.completion(**_STREAM_REQUEST)
    assert isinstance(stream, litellm.CustomStreamWrapper)

    with pytest.raises(litellm.Timeout) as exc_info:
        _ = next(stream)

    assert "max streaming duration" in str(exc_info.value)
    assert body.closed
    with pytest.raises(litellm.Timeout):
        _ = next(stream)


class _BodyWhoseCloseFails(_BodyThatRecordsClose):
    def close(self) -> None:
        self.closed = True
        raise RuntimeError("close failed")


@pytest.mark.usefixtures("httpx_transport")
@pytest.mark.usefixtures("fake_provider_credentials")
def test_sync_stream_cut_by_the_max_streaming_duration_raises_the_timeout_even_when_closing_fails(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm.constants, "LITELLM_MAX_STREAMING_DURATION_SECONDS", 0)
    body: Final = _BodyWhoseCloseFails(tuple(_token_frame(f"token{i}") for i in range(5)))
    respx_mock.post(
        "https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/my-endpoint/invocations-response-stream"
    ).mock(return_value=httpx.Response(200, stream=body))
    stream: Final = litellm.completion(**_STREAM_REQUEST)
    assert isinstance(stream, litellm.CustomStreamWrapper)

    with pytest.raises(litellm.Timeout):
        _ = next(stream)

    assert body.closed

