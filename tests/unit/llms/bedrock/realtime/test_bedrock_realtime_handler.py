import asyncio
import copy
import json
import sys
import types
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Final, Literal
from unittest.mock import AsyncMock, MagicMock

import pytest
from botocore.credentials import Credentials
from fastapi import HTTPException
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, TypedDict, Unpack

import litellm
from litellm.constants import (
    BEDROCK_REALTIME_SDK_SUPPORTED_RANGE,
    REALTIME_SESSION_ENDED_ABNORMALLY_KEY,
    REALTIME_SESSION_SUCCESS_LOGGED_KEY,
    WEBSOCKET_CLOSE_REASON_MAX_BYTES,
)
from litellm.exceptions import RateLimitError
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
from litellm.litellm_core_utils.realtime_errors import GUARDRAIL_UNAVAILABLE_MESSAGE, websocket_close_reason
from litellm.litellm_core_utils.realtime_guardrails import BLOCKED_TOOL_OUTPUT
from litellm.litellm_core_utils.realtime_turn_limits import RealtimeTurnLimits
from litellm.llms.bedrock.common_utils import BedrockError
from litellm.llms.bedrock.realtime.handler import (
    BedrockRealtime,
    BedrockRealtimeGuardrails,
    SessionEndSignals,
)
from litellm.llms.bedrock.realtime.transformation import BedrockRealtimeConfig
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.realtime_api import main as realtime_main
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import (
    GenericGuardrailAPIInputs,
    StandardLoggingPayload,
    StandardLoggingPayloadErrorInformation,
    Usage,
)
from tests.unit.llms.bedrock.event_loop_probe import host_in_loop_probing_vault


class _EndpointConfig(TypedDict):
    endpoint_uri: ReadOnly[str]


class _EndpointCapture(TypedDict, total=False):
    config_kwargs: ReadOnly[_EndpointConfig]


@pytest.fixture(autouse=True)
def _isolate_host_aws_config(monkeypatch, tmp_path):
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    for env_var in (
        "AWS_PROFILE",
        "AWS_DEFAULT_PROFILE",
        "AWS_BEARER_TOKEN_BEDROCK",
        "AWS_REGION_NAME",
        "AWS_DEFAULT_REGION",
    ):
        monkeypatch.delenv(env_var, raising=False)


def _closing_input() -> SessionEndSignals:
    signals: Final = SessionEndSignals()
    signals.input_closing.set()
    return signals


_SPEND_ROW_METADATA_ADAPTER: Final = TypeAdapter(Mapping[str, object])
_ERROR_INFORMATION_ADAPTER: Final = TypeAdapter(StandardLoggingPayloadErrorInformation | None)
_BEDROCK_INPUT_CHUNK_ADAPTER: Final = TypeAdapter(Mapping[str, Mapping[str, object]])
_STANDARD_LOGGING_PAYLOAD_ADAPTER: Final = TypeAdapter(StandardLoggingPayload)


def _spend_row(
    logging_obj: "FakeLogging | LiteLLMLogging",
) -> tuple[Literal["success", "failure"], StandardLoggingPayloadErrorInformation | None]:
    return _spend_row_of(logging_obj.model_call_details)


def _spend_row_of(
    model_call_details: dict[str, object],
) -> tuple[Literal["success", "failure"], StandardLoggingPayloadErrorInformation | None]:
    now: Final = datetime.now(timezone.utc)
    row: Final = get_logging_payload(kwargs=model_call_details, response_obj=None, start_time=now, end_time=now)
    metadata: Final = _SPEND_ROW_METADATA_ADAPTER.validate_json(row["metadata"])
    return row["status"], _ERROR_INFORMATION_ADAPTER.validate_python(metadata.get("error_information"))


class LoggedEventRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.events: Final[list[tuple[Literal["success", "failure"], dict[str, object]]]] = []

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.events.append(("success", dict(kwargs)))

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.events.append(("failure", dict(kwargs)))

    def payload(self, event: Literal["success", "failure"]) -> StandardLoggingPayload:
        (logged,) = (kwargs for logged_event, kwargs in self.events if logged_event == event)
        return _STANDARD_LOGGING_PAYLOAD_ADAPTER.validate_python(logged["standard_logging_object"])


class HeldSuccessLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.entered: Final = asyncio.Event()
        self.release: Final = asyncio.Event()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.entered.set()
        await self.release.wait()


class FakePayloadPart:
    def __init__(self, bytes_):
        self.bytes_ = bytes_


class FakeInputChunk:
    def __init__(self, value):
        self.value = value


class FakeInputStream:
    def __init__(self):
        self.sent = []
        self.closed = False

    async def send(self, event):
        self.sent.append(event)

    async def close(self):
        self.closed = True


class SendFailingInputStream(FakeInputStream):
    async def send(self, event):
        raise RuntimeError("bedrock send failed")


class FailOnPromptEndStream(FakeInputStream):
    async def send(self, event):
        payload = json.loads(event.value.bytes_.decode("utf-8"))
        if "promptEnd" in payload.get("event", {}):
            raise RuntimeError("bedrock rejected promptEnd")
        self.sent.append(event)


class HangingCloseInputStream(FakeInputStream):
    """Models a CRT input stream on an already-ended h2 stream: close sends and close() never complete"""

    async def send(self, event):
        payload = json.loads(event.value.bytes_.decode("utf-8"))
        if "promptEnd" in payload.get("event", {}) or "sessionEnd" in payload.get("event", {}):
            await asyncio.Future()
        else:
            self.sent.append(event)

    async def close(self):
        await asyncio.Future()


class BodyWriterInputStream(FakeInputStream):
    """Models the SDK input stream, whose request-body writer task only finishes once the stream is closed"""

    def __init__(self):
        super().__init__()
        self._close_requested = asyncio.Event()
        self.body_writer = asyncio.get_running_loop().create_task(self._close_requested.wait())

    async def close(self):
        await super().close()
        self._close_requested.set()


class FakeBedrockStream:
    def __init__(self, input_stream=None):
        self.input_stream = input_stream if input_stream is not None else FakeInputStream()

    async def await_output(self):
        return (None, EndedBedrockReceiver())


class ServiceUnavailableException(Exception):
    """Named like the modeled AWS SDK error so the handler maps it to HTTP 503"""


class ModelStreamErrorException(Exception):
    """Named like the modeled AWS SDK error so the handler maps it to HTTP 424"""


class UnavailableBedrockStream:
    """Lazy duplex stream whose HTTP response only fails once the output is awaited"""

    def __init__(self):
        self.input_stream = FakeInputStream()

    async def await_output(self):
        raise ServiceUnavailableException("fault injected: Bedrock realtime unavailable")


class RecordingRealtimeHandler:
    def __init__(self):
        self.calls = 0

    async def async_realtime(self, **kwargs):
        self.calls += 1


class FakeLogging:
    def __init__(self, trace_id="trace-nova-sonic"):
        self.litellm_trace_id = trace_id
        self.model_call_details = {}

    def attempt_scoped_copy(self):
        attempt = copy.copy(self)
        attempt.model_call_details = dict(self.model_call_details)
        return attempt


class DisconnectingClientWS:
    def __init__(self, messages):
        self._messages = list(messages)
        self.sent_to_client = []
        self.scope = {}

    async def receive_text(self):
        if self._messages:
            return self._messages.pop(0)
        raise RuntimeError("client disconnected")

    async def send_text(self, message: str) -> None:
        self.sent_to_client.append(message)


class GuardrailErrorUndeliveredClientWS(DisconnectingClientWS):
    """Client that disconnects just as the proxy tries to tell it about a guardrail violation"""

    async def send_text(self, message: str) -> None:
        if "guardrail_violation" in message:
            raise RuntimeError("client disconnected")
        await super().send_text(message)


class GoneOnReplyClientWS(DisconnectingClientWS):
    async def send_text(self, message: str) -> None:
        raise RuntimeError("client disconnected")


class ClosableClientWS:
    def __init__(self):
        self.closed = False

    async def close(self):
        self.closed = True


class EndedBedrockReceiver:
    async def receive(self):
        return None


class EndedBedrockStream:
    async def await_output(self):
        return (None, EndedBedrockReceiver())


class RealtimeClientWS:
    def __init__(self, messages=()):
        self.closed = False
        self.close_code = None
        self.sent_to_client = []
        self.scope = {}
        self._messages = list(messages)

    async def receive_text(self):
        if self._messages:
            return self._messages.pop(0)
        raise RuntimeError("client disconnected")

    async def send_text(self, message):
        self.sent_to_client.append(message)

    async def close(self, code=None, reason=None):
        self.closed = True
        self.close_code = code


class ConnectedClientWS(RealtimeClientWS):
    """Client that sends its scripted messages and then stays connected until the server closes it"""

    def __init__(self, messages):
        super().__init__(messages)
        self._closed_event = asyncio.Event()

    async def receive_text(self):
        if self._messages:
            return self._messages.pop(0)
        await self._closed_event.wait()
        raise RuntimeError("client disconnected")

    async def close(self, code=None, reason=None):
        self.closed = True
        self._closed_event.set()


class ScriptedBedrockReceiver:
    def __init__(self, payloads):
        self._payloads = list(payloads)

    async def receive(self):
        if not self._payloads:
            return None
        payload = self._payloads.pop(0)
        return SimpleNamespace(value=SimpleNamespace(bytes_=payload.encode("utf-8")))


class BreakingBedrockReceiver(ScriptedBedrockReceiver):
    """Delivers its payloads, then the provider stream breaks instead of ending normally"""

    async def receive(self):
        if not self._payloads:
            await asyncio.sleep(0)
            raise ModelStreamErrorException("Nova Sonic stream broke")
        return await super().receive()


class DrainedThenOpenBedrockReceiver(ScriptedBedrockReceiver):
    """Delivers its payloads, flags `drained`, then stays open like a live Nova Sonic turn"""

    def __init__(self, payloads):
        super().__init__(payloads)
        self.drained = asyncio.Event()

    async def receive(self):
        if not self._payloads:
            self.drained.set()
            await asyncio.Event().wait()
        return await super().receive()


class ResetOnAudioInputStream(FakeInputStream):
    """Accepts session setup, then the provider resets the input side once the first response was delivered"""

    def __init__(self, drained):
        super().__init__()
        self._drained = drained

    async def send(self, event):
        if "audioInput" in json.loads(event.value.bytes_.decode("utf-8")).get("event", {}):
            await self._drained.wait()
            raise RuntimeError("bedrock input stream reset")
        self.sent.append(event)


class SignallingInputStream(FakeInputStream):
    def __init__(self) -> None:
        super().__init__()
        self.closed_event: Final = asyncio.Event()

    async def close(self) -> None:
        await super().close()
        self.closed_event.set()


class UsageAfterInputClosesReceiver:
    def __init__(self, before_close: Sequence[str], after_close: Sequence[str], input_closed: asyncio.Event) -> None:
        self._before: Final = iter(before_close)
        self._after: Final = iter(after_close)
        self._input_closed: Final = input_closed

    async def receive(self) -> SimpleNamespace | None:
        payload: Final = next(self._before, None) or await self._after_input_closes()
        return None if payload is None else SimpleNamespace(value=SimpleNamespace(bytes_=payload.encode("utf-8")))

    async def _after_input_closes(self) -> str | None:
        await self._input_closed.wait()
        return next(self._after, None)


class ClientSideEndsDuringCloseWS(ConnectedClientWS):
    def __init__(self, input_closed: asyncio.Event) -> None:
        super().__init__([])
        self._input_closed: Final = input_closed

    async def close(self, code: int | None = None, reason: str | None = None) -> None:
        await super().close(code, reason)
        await self._input_closed.wait()
        await asyncio.sleep(0.05)


@dataclass(frozen=True, slots=True)
class UsageAfterInputClosesStream:
    input_stream: SignallingInputStream
    receiver: UsageAfterInputClosesReceiver

    async def await_output(self) -> tuple[None, UsageAfterInputClosesReceiver]:
        return (None, self.receiver)


class ScriptedBedrockStream:
    def __init__(self, payloads, receiver_type=ScriptedBedrockReceiver):
        self.input_stream = FakeInputStream()
        self._receiver = receiver_type(payloads)

    async def await_output(self):
        return (None, self._receiver)


def _sent_event_names(input_stream: FakeInputStream) -> list[str]:
    return [
        next(iter(_BEDROCK_INPUT_CHUNK_ADAPTER.validate_json(chunk.value.bytes_)["event"]))
        for chunk in input_stream.sent
    ]


class SessionEndingInputStream(FakeInputStream):
    def __init__(self):
        super().__init__()
        self.session_ended = asyncio.Event()

    async def send(self, event):
        await super().send(event)
        if "sessionEnd" in json.loads(event.value.bytes_.decode("utf-8")).get("event", {}):
            self.session_ended.set()

    async def close(self):
        await super().close()
        self.session_ended.set()


class SlowClosingInputStream(SessionEndingInputStream):
    async def close(self):
        await asyncio.Event().wait()


class OutputEndsAfterSessionEndReceiver(ScriptedBedrockReceiver):
    def __init__(self, payloads, session_ended):
        super().__init__(payloads)
        self._session_ended = session_ended

    async def receive(self):
        if not self._payloads:
            await self._session_ended.wait()
        return await super().receive()


class SessionBoundBedrockStream:
    def __init__(self, payloads=(), input_stream_type=SessionEndingInputStream):
        self.input_stream = input_stream_type()
        self._receiver = OutputEndsAfterSessionEndReceiver(payloads, self.input_stream.session_ended)

    async def await_output(self):
        return (None, self._receiver)


class ConnectionResetOnAudioInputStream(FakeInputStream):
    def __init__(self, connection_reset):
        super().__init__()
        self._connection_reset = connection_reset

    async def send(self, event):
        await asyncio.sleep(0)
        if self._connection_reset.is_set() or "audioInput" in json.loads(event.value.bytes_.decode("utf-8"))["event"]:
            self._connection_reset.set()
            raise RuntimeError("bedrock connection reset")
        self.sent.append(event)


class OutputEndsAfterConnectionResetReceiver(ScriptedBedrockReceiver):
    def __init__(self, payloads, connection_reset):
        super().__init__(payloads)
        self._connection_reset = connection_reset

    async def receive(self):
        if not self._payloads:
            await self._connection_reset.wait()
        return await super().receive()


class FakeAWSCredentialsIdentity:
    def __init__(self, access_key_id, secret_access_key, session_token=None):
        self.access_key_id = access_key_id
        self.secret_access_key = secret_access_key
        self.session_token = session_token


class FakeStaticCredentialsResolver:
    def __init__(self, identity=None):
        self.identity = identity


class FakeAWSCRTHTTPClient:
    pass


class NoCredentialsBedrockRealtime(BedrockRealtime):
    def get_credentials(self, **kwargs):
        return None


class StubCredentialsBedrockRealtime(BedrockRealtime):
    def __init__(self, frozen_credentials):
        super().__init__()
        self.frozen_credentials = frozen_credentials
        self.get_credentials_kwargs = None

    def get_credentials(self, **kwargs):
        self.get_credentials_kwargs = kwargs
        return SimpleNamespace(get_frozen_credentials=lambda: self.frozen_credentials)


class FakeOperationInput:
    def __init__(self, model_id):
        self.model_id = model_id


def _install_fake_sdk_modules(monkeypatch, client_module, config_module):
    """Wire fake aws_sdk_bedrock_runtime / smithy packages into sys.modules for the handler's lazy imports."""
    package = types.ModuleType("aws_sdk_bedrock_runtime")
    models_module = types.ModuleType("aws_sdk_bedrock_runtime.models")
    models_module.BidirectionalInputPayloadPart = FakePayloadPart
    models_module.InvokeModelWithBidirectionalStreamInputChunk = FakeInputChunk
    models_module.InvokeModelWithBidirectionalStreamOperationInput = FakeOperationInput
    package.client = client_module
    package.config = config_module
    package.models = models_module
    smithy_package = types.ModuleType("smithy_aws_core")
    identity_module = types.ModuleType("smithy_aws_core.identity")
    identity_module.AWSCredentialsIdentity = FakeAWSCredentialsIdentity
    identity_module.StaticCredentialsResolver = FakeStaticCredentialsResolver
    smithy_package.identity = identity_module
    smithy_http_package = types.ModuleType("smithy_http")
    smithy_http_aio = types.ModuleType("smithy_http.aio")
    crt_module = types.ModuleType("smithy_http.aio.crt")
    crt_module.AWSCRTHTTPClient = FakeAWSCRTHTTPClient
    smithy_http_aio.crt = crt_module
    smithy_http_package.aio = smithy_http_aio

    stubbed_modules = {
        "aws_sdk_bedrock_runtime": package,
        "aws_sdk_bedrock_runtime.client": client_module,
        "aws_sdk_bedrock_runtime.config": config_module,
        "aws_sdk_bedrock_runtime.models": models_module,
        "smithy_aws_core": smithy_package,
        "smithy_aws_core.identity": identity_module,
        "smithy_http": smithy_http_package,
        "smithy_http.aio": smithy_http_aio,
        "smithy_http.aio.crt": crt_module,
    }
    for module_name, module in stubbed_modules.items():
        monkeypatch.setitem(sys.modules, module_name, module)


@pytest.fixture
def stub_aws_sdk_client(monkeypatch):
    """Fake of the aws-sdk-bedrock-runtime 0.10/0.11 surface: async config resolve, async client with close()"""
    captured = {}

    class FakeAsyncBedrockRuntimeConfig:
        def __init__(self, kwargs):
            self.kwargs = kwargs

        @classmethod
        async def resolve(cls, **kwargs):
            captured["config_kwargs"] = kwargs
            return cls(kwargs)

    class FakeAsyncBedrockRuntimeClient:
        def __init__(self, config):
            captured["client_config"] = config
            captured["client_closed"] = False

        async def invoke_model_with_bidirectional_stream(self, operation_input):
            captured["operation_input"] = operation_input
            if captured.get("streams"):
                stream = captured["streams"].pop(0)
                if isinstance(stream, Exception):
                    raise stream
                captured["open_stream"] = stream
                return stream
            stream = SessionBoundBedrockStream(captured.get("scripted_payloads", []))
            captured["open_stream"] = stream
            return stream

        async def close(self):
            open_stream = captured.get("open_stream")
            captured["input_closed_before_client_close"] = open_stream is None or open_stream.input_stream.closed
            captured["client_closed"] = True

    client_module = types.ModuleType("aws_sdk_bedrock_runtime.client")
    client_module.AsyncBedrockRuntimeClient = FakeAsyncBedrockRuntimeClient
    config_module = types.ModuleType("aws_sdk_bedrock_runtime.config")
    config_module.AsyncBedrockRuntimeConfig = FakeAsyncBedrockRuntimeConfig
    _install_fake_sdk_modules(monkeypatch, client_module, config_module)

    for env_var in (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AWS_REGION_NAME",
        "AWS_SESSION_NAME",
        "AWS_PROFILE_NAME",
        "AWS_ROLE_NAME",
        "AWS_WEB_IDENTITY_TOKEN",
        "AWS_STS_ENDPOINT",
        "AWS_EXTERNAL_ID",
    ):
        monkeypatch.delenv(env_var, raising=False)

    return captured


class _StaticKeyBoto3Session:
    def __init__(self, *, aws_access_key_id: str, aws_secret_access_key: str, region_name: str | None) -> None:
        self._credentials = Credentials(aws_access_key_id, aws_secret_access_key)

    def get_credentials(self) -> Credentials:
        return self._credentials


@pytest.fixture
def static_key_boto3_session(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("boto3.Session", _StaticKeyBoto3Session)


@pytest.fixture
def stub_aws_models(monkeypatch):
    package = types.ModuleType("aws_sdk_bedrock_runtime")
    models = types.ModuleType("aws_sdk_bedrock_runtime.models")
    models.BidirectionalInputPayloadPart = FakePayloadPart
    models.InvokeModelWithBidirectionalStreamInputChunk = FakeInputChunk
    package.models = models
    monkeypatch.setitem(sys.modules, "aws_sdk_bedrock_runtime", package)
    monkeypatch.setitem(sys.modules, "aws_sdk_bedrock_runtime.models", models)


class TestBedrockRealtimeHandler:
    """Client disconnect must close the Bedrock session gracefully (LIT-2239 regression)"""

    @pytest.mark.asyncio
    async def test_client_disconnect_flushes_session_close_messages(self, stub_aws_models):
        handler = BedrockRealtime()
        config = BedrockRealtimeConfig()
        stream = FakeBedrockStream()
        client_ws = DisconnectingClientWS(
            [json.dumps({"type": "session.update", "session": {"instructions": "You are helpful."}})]
        )

        await handler._forward_client_to_bedrock(
            client_ws, stream, config, "amazon.nova-sonic-v1:0", {}, signals=SessionEndSignals()
        )

        sent_events = [json.loads(chunk.value.bytes_.decode("utf-8")) for chunk in stream.input_stream.sent]
        event_names = [next(iter(event["event"])) for event in sent_events]
        assert event_names[0] == "sessionStart"
        assert event_names[-2:] == ["promptEnd", "sessionEnd"]
        assert stream.input_stream.closed

    @pytest.mark.asyncio
    async def test_client_disconnect_before_session_update_sends_nothing(self, stub_aws_models):
        handler = BedrockRealtime()
        config = BedrockRealtimeConfig()
        stream = FakeBedrockStream()

        await handler._forward_client_to_bedrock(
            DisconnectingClientWS([]), stream, config, "amazon.nova-sonic-v1:0", {}, signals=SessionEndSignals()
        )

        assert stream.input_stream.sent == []
        assert stream.input_stream.closed

    @pytest.mark.asyncio
    async def test_input_stream_closed_even_when_close_flush_fails(self, stub_aws_models):
        handler = BedrockRealtime()
        config = BedrockRealtimeConfig()
        stream = FakeBedrockStream(input_stream=SendFailingInputStream())
        client_ws = DisconnectingClientWS(
            [json.dumps({"type": "session.update", "session": {"instructions": "You are helpful."}})]
        )

        with pytest.raises(BedrockError) as failure:
            await handler._forward_client_to_bedrock(
                client_ws, stream, config, "amazon.nova-sonic-v1:0", {}, signals=SessionEndSignals()
            )

        assert failure.value.status_code == 503
        assert str(failure.value.__cause__) == "bedrock send failed"
        assert stream.input_stream.closed

    @pytest.mark.asyncio
    async def test_close_flush_is_bounded_when_input_stream_never_completes(self, stub_aws_models):
        handler = BedrockRealtime(close_timeout=0.05)
        config = BedrockRealtimeConfig()
        stream = FakeBedrockStream(input_stream=HangingCloseInputStream())
        client_ws = DisconnectingClientWS(
            [json.dumps({"type": "session.update", "session": {"instructions": "You are helpful."}})]
        )

        await asyncio.wait_for(
            handler._forward_client_to_bedrock(
                client_ws, stream, config, "amazon.nova-sonic-v1:0", {}, signals=SessionEndSignals()
            ),
            2,
        )

        assert not stream.input_stream.closed

    @pytest.mark.asyncio
    async def test_close_flush_continues_after_partial_send_failure(self, stub_aws_models):
        handler = BedrockRealtime()
        config = BedrockRealtimeConfig()
        stream = FakeBedrockStream(input_stream=FailOnPromptEndStream())
        client_ws = DisconnectingClientWS(
            [json.dumps({"type": "session.update", "session": {"instructions": "You are helpful."}})]
        )

        await handler._forward_client_to_bedrock(
            client_ws, stream, config, "amazon.nova-sonic-v1:0", {}, signals=SessionEndSignals()
        )

        sent_events = [json.loads(chunk.value.bytes_.decode("utf-8")) for chunk in stream.input_stream.sent]
        event_names = [next(iter(event["event"])) for event in sent_events]
        assert "sessionEnd" in event_names
        assert stream.input_stream.closed

    @pytest.mark.asyncio
    async def test_forwarded_events_are_filtered_to_logged_types_for_spend_logging(self):
        handler = BedrockRealtime()
        stream = ScriptedBedrockStream(
            [
                json.dumps({"event": {"userSpeechStart": {}}}),
                json.dumps({"event": {"contentStart": {"role": "ASSISTANT", "type": "TEXT"}}}),
                json.dumps({"event": {"textOutput": {"content": "Hi"}}}),
                json.dumps({"event": {"contentEnd": {"stopReason": "END_TURN"}}}),
            ]
        )
        client_ws = RealtimeClientWS()

        logged_events = [
            event
            async for event in handler._forward_bedrock_to_client(
                stream,
                client_ws,
                BedrockRealtimeConfig(),
                "amazon.nova-sonic-v1:0",
                FakeLogging(),
                {},
                signals=_closing_input(),
            )
        ]

        assert [event["type"] for event in logged_events] == ["response.done"]
        sent_types = [json.loads(message)["type"] for message in client_ws.sent_to_client]
        assert "input_audio_buffer.speech_started" in sent_types
        assert "response.text.delta" in sent_types
        assert "response.done" in sent_types
        assert client_ws.closed

    @pytest.mark.asyncio
    async def test_logged_event_types_star_collects_every_forwarded_event(self, monkeypatch):
        monkeypatch.setattr(litellm, "logged_real_time_event_types", "*")
        handler = BedrockRealtime()
        stream = ScriptedBedrockStream(
            [
                json.dumps({"event": {"userSpeechStart": {}}}),
                json.dumps({"event": {"userSpeechEnd": {}}}),
            ]
        )
        client_ws = RealtimeClientWS()

        logged_events = [
            event
            async for event in handler._forward_bedrock_to_client(
                stream,
                client_ws,
                BedrockRealtimeConfig(),
                "amazon.nova-sonic-v1:0",
                FakeLogging(),
                {},
                signals=_closing_input(),
            )
        ]

        assert [event["type"] for event in logged_events] == [
            "input_audio_buffer.speech_started",
            "input_audio_buffer.speech_stopped",
        ]

    @pytest.mark.asyncio
    async def test_trailing_usage_after_last_done_is_dispatched_for_spend(self, stub_aws_sdk_client, monkeypatch):
        import litellm.llms.bedrock.realtime.handler as handler_module

        dispatched = {}

        class RecordingLogging(FakeLogging):
            async def dispatch_success_handlers(self, result=None, prefer_async_handlers=False, **kwargs):
                dispatched["events"] = result

        class RecordingLoggingWorker:
            def ensure_initialized_and_enqueue(self, coro):
                dispatched["coro"] = coro

        monkeypatch.setattr(handler_module, "GLOBAL_LOGGING_WORKER", RecordingLoggingWorker())
        stub_aws_sdk_client["scripted_payloads"] = [
            json.dumps(
                {
                    "event": {
                        "usageEvent": {
                            "totalInputTokens": 3,
                            "totalOutputTokens": 6,
                            "totalTokens": 9,
                            "details": {
                                "total": {
                                    "input": {"speechTokens": 3, "textTokens": 0},
                                    "output": {"speechTokens": 0, "textTokens": 6},
                                }
                            },
                        }
                    }
                }
            )
        ]

        await BedrockRealtime().async_realtime(
            model="amazon.nova-sonic-v1:0",
            websocket=RealtimeClientWS(),
            logging_obj=RecordingLogging(),
            aws_region_name="us-east-1",
            aws_access_key_id="k",
            aws_secret_access_key="s",
        )
        await dispatched["coro"]

        assert [event["type"] for event in dispatched["events"]] == ["response.done"]
        usage = dispatched["events"][0]["response"]["usage"]
        assert (usage["input_tokens"], usage["output_tokens"], usage["total_tokens"]) == (3, 6, 9)
        assert usage["input_token_details"] == {"audio_tokens": 3, "text_tokens": 0, "cached_tokens": 0}
        assert usage["output_token_details"] == {"audio_tokens": 0, "text_tokens": 6}

    @pytest.mark.asyncio
    async def test_bedrock_stream_end_closes_client_websocket(self):
        handler = BedrockRealtime()
        client_ws = ClosableClientWS()

        async for _ in handler._forward_bedrock_to_client(
            EndedBedrockStream(),
            client_ws,
            BedrockRealtimeConfig(),
            "amazon.nova-sonic-v1:0",
            MagicMock(),
            {},
            signals=_closing_input(),
        ):
            pass

        assert client_ws.closed


class TestBedrockRealtimeSessionLifecycle:
    """Server must emit session.created on connect and session.updated on session.update (LIT-4655 regression)"""

    @pytest.mark.asyncio
    async def test_session_created_sent_on_connect_before_any_client_input(self, stub_aws_sdk_client):
        handler = BedrockRealtime()
        websocket = RealtimeClientWS()

        await handler.async_realtime(
            model="amazon.nova-sonic-v1:0",
            websocket=websocket,
            logging_obj=FakeLogging(),
            aws_region_name="us-east-1",
            aws_access_key_id="k",
            aws_secret_access_key="s",
        )

        assert websocket.sent_to_client, "server sent nothing on connect: spec-conformant clients deadlock"
        first_event = json.loads(websocket.sent_to_client[0])
        assert first_event["type"] == "session.created"
        assert first_event["session"]["id"] == "trace-nova-sonic"
        assert first_event["session"]["model"] == "amazon.nova-sonic-v1:0"

    @pytest.mark.asyncio
    async def test_region_lookup_on_connect_leaves_the_event_loop_free(
        self, stub_aws_sdk_client, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AWS_REGION_NAME", "us-west-2")
        vault: Final = host_in_loop_probing_vault(monkeypatch, "AWS_REGION_NAME")
        websocket: Final = RealtimeClientWS()

        _ = await BedrockRealtime().async_realtime(
            model="amazon.nova-2-sonic-v1:0",
            websocket=websocket,
            logging_obj=FakeLogging(),
            aws_access_key_id="k",
            aws_secret_access_key="s",
        )

        assert vault.read.is_set()
        assert not vault.read_on_loop.is_set()
        assert stub_aws_sdk_client["config_kwargs"]["region"] == "us-west-2"
        assert stub_aws_sdk_client["config_kwargs"]["endpoint_uri"] == "https://bedrock-runtime.us-west-2.amazonaws.com"

    @pytest.mark.asyncio
    async def test_session_update_is_acked_with_session_updated(self, stub_aws_models):
        handler = BedrockRealtime()
        config = BedrockRealtimeConfig()
        stream = FakeBedrockStream()
        client_ws = DisconnectingClientWS(
            [json.dumps({"type": "session.update", "session": {"instructions": "hi", "modalities": ["text"]}})]
        )

        await handler._forward_client_to_bedrock(
            client_ws, stream, config, "amazon.nova-sonic-v1:0", {}, FakeLogging(), signals=SessionEndSignals()
        )

        acked = [json.loads(message) for message in client_ws.sent_to_client]
        updated = [event for event in acked if event["type"] == "session.updated"]
        assert updated, "session.update was not acked"
        assert updated[0]["session"]["modalities"] == ["text"], "ack must reflect the requested modalities"

    @pytest.mark.asyncio
    async def test_no_session_updated_without_logging_obj(self, stub_aws_models):
        handler = BedrockRealtime()
        config = BedrockRealtimeConfig()
        stream = FakeBedrockStream()
        client_ws = DisconnectingClientWS([json.dumps({"type": "session.update", "session": {"instructions": "hi"}})])

        await handler._forward_client_to_bedrock(
            client_ws, stream, config, "amazon.nova-sonic-v1:0", {}, signals=SessionEndSignals()
        )

        assert client_ws.sent_to_client == []

    @pytest.mark.asyncio
    async def test_conflicting_session_update_gets_error_and_sends_nothing_to_bedrock(self, stub_aws_models):
        tool: Final = {"type": "function", "name": "get_weather", "parameters": {"type": "object"}}
        other_tool: Final = {"type": "function", "name": "get_time", "parameters": {"type": "object"}}

        def update(tools) -> str:
            return json.dumps(
                {
                    "type": "session.update",
                    "event_id": "evt_update_1",
                    "session": {"tools": tools, "modalities": ["text"]},
                }
            )

        handler = BedrockRealtime()
        config = BedrockRealtimeConfig()
        stream = FakeBedrockStream()
        client_ws = DisconnectingClientWS([update([tool]), update([other_tool]), update([tool])])

        await handler._forward_client_to_bedrock(
            client_ws, stream, config, "amazon.nova-sonic-v1:0", {}, FakeLogging(), signals=SessionEndSignals()
        )

        acked: Final = [json.loads(message) for message in client_ws.sent_to_client]
        assert [event["type"] for event in acked] == ["session.updated", "error", "session.updated"]
        error: Final = acked[1]["error"]
        assert error["code"] == "session_update_not_applied"
        assert error["event_id"] == "evt_update_1"
        prompt_starts: Final = [
            payload
            for payload in (json.loads(chunk.value.bytes_.decode("utf-8")) for chunk in stream.input_stream.sent)
            if "promptStart" in payload.get("event", {})
        ]
        assert len(prompt_starts) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "session,drop_params,expected_errors",
        [
            ({"temperature": "0.2", "modalities": ["text"]}, False, [("invalid_type", "session.temperature")]),
            ({"temperature": "0.2", "modalities": ["text"]}, True, []),
            ({"modalities": "text"}, False, [("invalid_type", "session.modalities")]),
            ({"modalities": "text"}, True, []),
        ],
    )
    async def test_malformed_setting_is_rejected_or_dropped_and_the_session_still_answers(
        self, stub_aws_sdk_client, session, drop_params, expected_errors
    ):
        stream: Final = SessionBoundBedrockStream()
        stub_aws_sdk_client["streams"] = [stream]
        user_text: Final = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}
        websocket: Final = RealtimeClientWS(
            [
                json.dumps({"type": "session.update", "session": session}),
                json.dumps({"type": "conversation.item.create", "item": user_text}),
            ]
        )

        await BedrockRealtime().async_realtime(
            model="amazon.nova-sonic-v1:0",
            websocket=websocket,
            logging_obj=FakeLogging(),
            aws_region_name="us-east-1",
            aws_access_key_id="k",
            aws_secret_access_key="s",
            drop_params=drop_params,
        )

        client_events: Final = [json.loads(message) for message in websocket.sent_to_client]
        errors: Final = [event["error"] for event in client_events if event["type"] == "error"]
        sent_to_bedrock: Final = [json.loads(chunk.value.bytes_.decode("utf-8")) for chunk in stream.input_stream.sent]
        session_starts: Final = [
            payload["event"]["sessionStart"] for payload in sent_to_bedrock if "sessionStart" in payload["event"]
        ]
        assert [(error["code"], error["param"]) for error in errors] == expected_errors
        assert [start["inferenceConfiguration"]["temperature"] for start in session_starts] == [0.7]
        assert next(iter(sent_to_bedrock[0]["event"])) == "sessionStart"
        assert any(payload["event"].get("textInput", {}).get("content") == "hi" for payload in sent_to_bedrock)


class TestBedrockRealtimeProviderFailurePropagation:
    """Deferred Nova Sonic failures must escape async_realtime so the router can fall back / cool down (LIT-6484)"""

    SESSION_UPDATE = json.dumps({"type": "session.update", "session": {"instructions": "hi", "modalities": ["text"]}})
    AWS_PARAMS = {"aws_region_name": "us-east-1", "aws_access_key_id": "k", "aws_secret_access_key": "s"}

    @pytest.mark.asyncio
    async def test_readiness_failure_escapes_and_fallback_replays_session_update(self, stub_aws_sdk_client):
        handler = BedrockRealtime()
        websocket = RealtimeClientWS([self.SESSION_UPDATE])
        healthy_stream = SessionBoundBedrockStream()
        eager_failure = ServiceUnavailableException("fault injected before the stream was returned")
        stub_aws_sdk_client["streams"] = [UnavailableBedrockStream(), eager_failure, healthy_stream]

        with pytest.raises(BedrockError) as failure:
            await handler.async_realtime(
                model="amazon.nova-sonic-v1:0", websocket=websocket, logging_obj=FakeLogging(), **self.AWS_PARAMS
            )

        assert failure.value.status_code == 503
        assert [json.loads(m)["type"] for m in websocket.sent_to_client] == ["session.created"]
        assert not websocket.closed, "the proxy route owns the client-facing error event and 1011 close"

        with pytest.raises(ServiceUnavailableException):
            await handler.async_realtime(
                model="amazon.nova-sonic-v1:0", websocket=websocket, logging_obj=FakeLogging(), **self.AWS_PARAMS
            )

        await handler.async_realtime(
            model="amazon.nova-sonic-v1:0", websocket=websocket, logging_obj=FakeLogging(), **self.AWS_PARAMS
        )

        assert [json.loads(m)["type"] for m in websocket.sent_to_client] == ["session.created", "session.updated"]
        replayed = [json.loads(chunk.value.bytes_.decode("utf-8")) for chunk in healthy_stream.input_stream.sent]
        assert [next(iter(event["event"])) for event in replayed][:2] == ["sessionStart", "promptStart"]
        assert websocket.closed

    TEXT_TURN = (
        json.dumps({"event": {"contentStart": {"role": "ASSISTANT", "type": "TEXT"}}}),
        json.dumps({"event": {"textOutput": {"content": "Hi"}}}),
        json.dumps({"event": {"contentEnd": {"stopReason": "END_TURN"}}}),
    )

    @pytest.fixture
    def spend_dispatch(self, monkeypatch):
        import litellm.llms.bedrock.realtime.handler as handler_module

        dispatched = {}

        class RecordingLogging(FakeLogging):
            async def dispatch_success_handlers(self, result=None, prefer_async_handlers=False, **kwargs):
                dispatched["events"] = result

        class RecordingLoggingWorker:
            def ensure_initialized_and_enqueue(self, coro):
                dispatched["coro"] = coro

        monkeypatch.setattr(handler_module, "GLOBAL_LOGGING_WORKER", RecordingLoggingWorker())
        dispatched["logging_obj"] = RecordingLogging()
        return dispatched

    USER_TEXT: Final = json.dumps(
        {
            "type": "conversation.item.create",
            "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
        }
    )
    REJECTED_SESSION_UPDATE: Final = json.dumps({"type": "session.update", "session": {"temperature": "0.2"}})
    USER_AUDIO: Final = json.dumps({"type": "input_audio_buffer.append", "audio": "AAAA"})

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "client_messages",
        [[SESSION_UPDATE], [USER_TEXT], [USER_AUDIO], [REJECTED_SESSION_UPDATE, USER_TEXT]],
        ids=["session-update-first", "text-first", "audio-first", "input-after-rejected-update"],
    )
    async def test_mid_stream_failure_escapes_keeps_partial_spend_and_blocks_replay(
        self, stub_aws_sdk_client, spend_dispatch, monkeypatch, client_messages: list[str]
    ):
        handler = BedrockRealtime()
        websocket = ConnectedClientWS(client_messages)
        stream = ScriptedBedrockStream(self.TEXT_TURN, receiver_type=BreakingBedrockReceiver)
        stub_aws_sdk_client["streams"] = [stream]

        with pytest.raises(BedrockError) as failure:
            await handler.async_realtime(
                model="amazon.nova-sonic-v1:0",
                websocket=websocket,
                logging_obj=spend_dispatch["logging_obj"],
                **self.AWS_PARAMS,
            )

        assert failure.value.status_code == 424
        await spend_dispatch["coro"]
        assert [event["type"] for event in spend_dispatch["events"]] == ["response.done"]
        assert "response.done" in [json.loads(m)["type"] for m in websocket.sent_to_client]

        with pytest.raises(BedrockError) as replay:
            await handler.async_realtime(
                model="amazon.nova-sonic-v1:0",
                websocket=websocket,
                logging_obj=spend_dispatch["logging_obj"],
                **self.AWS_PARAMS,
            )

        assert replay.value.status_code == 400, "a committed session must not be silently restarted on a fallback"
        assert not litellm.should_retry(replay.value.status_code), "the router must not retry the replay refusal"
        assert "Nova Sonic stream broke" in replay.value.message, "the router surfaces the last attempt's error"

        other_provider: Final = RecordingRealtimeHandler()
        monkeypatch.setattr(realtime_main, "openai_realtime", other_provider)
        with pytest.raises(BedrockError) as fallback:
            await realtime_main._arealtime.__wrapped__(
                model="openai/gpt-realtime", websocket=websocket, litellm_logging_obj=FakeLogging()
            )

        assert fallback.value.status_code == 400, "a fallback to another provider must not start a second session"
        assert other_provider.calls == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "guardrail_awaits_its_backend", [False, True], ids=["no guardrail", "a guardrail that awaits its backend"]
    )
    async def test_readiness_failure_on_an_input_first_start_replays_the_input(
        self, stub_aws_sdk_client, monkeypatch, guardrail_awaits_its_backend: bool
    ):
        guardrail: Final = AwaitingGuardrail(
            "hunter2", guardrail_name="remote", event_hook=GuardrailEventHooks.pre_call, default_on=True
        )
        monkeypatch.setattr(litellm, "callbacks", [guardrail] if guardrail_awaits_its_backend else [])
        handler = BedrockRealtime()
        websocket = RealtimeClientWS([self.USER_TEXT])
        healthy_stream = SessionBoundBedrockStream()
        stub_aws_sdk_client["streams"] = [UnavailableBedrockStream(), healthy_stream]

        with pytest.raises(BedrockError) as failure:
            await handler.async_realtime(
                model="amazon.nova-sonic-v1:0", websocket=websocket, logging_obj=FakeLogging(), **self.AWS_PARAMS
            )
        assert failure.value.status_code == 503

        await handler.async_realtime(
            model="amazon.nova-sonic-v1:0", websocket=websocket, logging_obj=FakeLogging(), **self.AWS_PARAMS
        )

        assert [json.loads(m)["type"] for m in websocket.sent_to_client] == ["session.created"]
        replayed = [json.loads(chunk.value.bytes_.decode("utf-8")) for chunk in healthy_stream.input_stream.sent]
        assert any(event["event"].get("textInput", {}).get("content") == "hi" for event in replayed)

    @pytest.mark.asyncio
    async def test_input_side_failure_keeps_spend_for_responses_already_delivered(
        self, stub_aws_sdk_client, spend_dispatch
    ):
        receiver = DrainedThenOpenBedrockReceiver(self.TEXT_TURN)
        stream = ScriptedBedrockStream(self.TEXT_TURN, receiver_type=lambda _payloads: receiver)
        stream.input_stream = ResetOnAudioInputStream(receiver.drained)
        stub_aws_sdk_client["streams"] = [stream]
        websocket = ConnectedClientWS(
            [self.SESSION_UPDATE, json.dumps({"type": "input_audio_buffer.append", "audio": "AAAA"})]
        )

        with pytest.raises(BedrockError) as failure:
            await BedrockRealtime().async_realtime(
                model="amazon.nova-sonic-v1:0",
                websocket=websocket,
                logging_obj=spend_dispatch["logging_obj"],
                **self.AWS_PARAMS,
            )

        assert failure.value.status_code == 503
        assert str(failure.value.__cause__) == "bedrock input stream reset", "the proxy log keeps the reset's cause"
        assert "response.done" in [json.loads(m)["type"] for m in websocket.sent_to_client]
        await spend_dispatch["coro"]
        assert [event["type"] for event in spend_dispatch["events"]] == ["response.done"]

    @pytest.mark.asyncio
    async def test_success_dispatch_stamps_the_ownership_marker_only_when_spend_was_logged(
        self, stub_aws_sdk_client, spend_dispatch
    ):
        stub_aws_sdk_client["streams"] = [SessionBoundBedrockStream(self.TEXT_TURN)]
        await BedrockRealtime().async_realtime(
            model="amazon.nova-sonic-v1:0",
            websocket=RealtimeClientWS([self.SESSION_UPDATE]),
            logging_obj=spend_dispatch["logging_obj"],
            **self.AWS_PARAMS,
        )
        await spend_dispatch["coro"]
        assert [event["type"] for event in spend_dispatch["events"]] == ["response.done"]
        assert spend_dispatch["logging_obj"].model_call_details.get(REALTIME_SESSION_SUCCESS_LOGGED_KEY) is True

        idle_logging = FakeLogging()
        stub_aws_sdk_client["streams"] = [SessionBoundBedrockStream()]
        await BedrockRealtime().async_realtime(
            model="amazon.nova-sonic-v1:0",
            websocket=RealtimeClientWS([self.SESSION_UPDATE]),
            logging_obj=idle_logging,
            **self.AWS_PARAMS,
        )
        assert REALTIME_SESSION_SUCCESS_LOGGED_KEY not in idle_logging.model_call_details

    @pytest.mark.asyncio
    async def test_bedrock_stream_ending_mid_session_fails_the_session_and_keeps_partial_spend(
        self, stub_aws_sdk_client, spend_dispatch
    ):
        handler: Final = BedrockRealtime()
        websocket: Final = ConnectedClientWS([self.SESSION_UPDATE])
        stream: Final = ScriptedBedrockStream(self.TEXT_TURN)
        stub_aws_sdk_client["streams"] = [stream]
        logging_obj: Final = spend_dispatch["logging_obj"]
        request_metadata: Final = {"user_api_key": "hashed-key"}
        logging_obj.model_call_details["litellm_params"] = {"litellm_metadata": request_metadata}

        with pytest.raises(BedrockError) as failure:
            await handler.async_realtime(
                model="amazon.nova-sonic-v1:0",
                websocket=websocket,
                logging_obj=logging_obj,
                **self.AWS_PARAMS,
            )

        assert failure.value.status_code == 503
        assert not websocket.closed, "the proxy route owns the client-facing error event and 1011 close"
        assert "response.done" in [json.loads(m)["type"] for m in websocket.sent_to_client]
        await spend_dispatch["coro"]
        assert [event["type"] for event in spend_dispatch["events"]] == ["response.done"]
        status, error_information = _spend_row(logging_obj)
        assert status == "failure", "the Logs page must show the dropped session as failed while it bills its turn"
        assert error_information is not None
        assert error_information.get("error_code") == "503"
        assert error_information.get("error_message") == failure.value.message
        assert request_metadata == {"user_api_key": "hashed-key"}, "the request's own metadata stays as it was sent"

        with pytest.raises(BedrockError) as replay:
            await handler.async_realtime(
                model="amazon.nova-sonic-v1:0",
                websocket=websocket,
                logging_obj=logging_obj,
                **self.AWS_PARAMS,
            )

        assert replay.value.status_code == 400, "a router retry must not restart the dropped session"
        assert str(replay.value).startswith(failure.value.message), "the app's error event leads with the drop"
        assert websocket_close_reason(str(replay.value), fallback="Internal server error").startswith(
            failure.value.message
        ), "the length-capped 1011 close reason must still carry the drop"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("receiver_type", "status_code"),
        [(ScriptedBedrockReceiver, 503), (BreakingBedrockReceiver, 424)],
        ids=["output-ends", "output-raises"],
    )
    async def test_a_failed_bedrock_output_reaches_the_app_without_waiting_on_the_input_close(
        self, stub_aws_sdk_client, spend_dispatch, receiver_type, status_code: int
    ):
        stream: Final = ScriptedBedrockStream(self.TEXT_TURN, receiver_type=receiver_type)
        stream.input_stream = HangingCloseInputStream()
        stub_aws_sdk_client["streams"] = [stream]

        with pytest.raises(BedrockError) as failure:
            await asyncio.wait_for(
                BedrockRealtime(close_timeout=30).async_realtime(
                    model="amazon.nova-sonic-v1:0",
                    websocket=ConnectedClientWS([self.SESSION_UPDATE]),
                    logging_obj=spend_dispatch["logging_obj"],
                    **self.AWS_PARAMS,
                ),
                timeout=5,
            )

        assert failure.value.status_code == status_code
        assert stub_aws_sdk_client["client_closed"], "closing the SDK client still tears the dead stream down"
        await spend_dispatch["coro"]
        assert [event["type"] for event in spend_dispatch["events"]] == ["response.done"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("receiver_type", "status_code"),
        [(ScriptedBedrockReceiver, 503), (BreakingBedrockReceiver, 424)],
        ids=["output-ends", "output-raises"],
    )
    async def test_a_failed_bedrock_output_leaves_no_pending_input_writer(
        self, stub_aws_sdk_client, spend_dispatch, receiver_type, status_code: int
    ):
        stream: Final = ScriptedBedrockStream(self.TEXT_TURN, receiver_type=receiver_type)
        stream.input_stream = BodyWriterInputStream()
        stub_aws_sdk_client["streams"] = [stream]

        with pytest.raises(BedrockError) as failure:
            await BedrockRealtime().async_realtime(
                model="amazon.nova-sonic-v1:0",
                websocket=ConnectedClientWS([self.SESSION_UPDATE]),
                logging_obj=spend_dispatch["logging_obj"],
                **self.AWS_PARAMS,
            )

        assert failure.value.status_code == status_code
        await asyncio.wait_for(stream.input_stream.body_writer, timeout=1)
        await spend_dispatch["coro"]

    @pytest.mark.asyncio
    async def test_a_dropped_session_logs_one_success_usage_record_and_a_failed_spend_row(
        self, stub_aws_sdk_client, spend_dispatch
    ):
        stub_aws_sdk_client["streams"] = [ScriptedBedrockStream(self.TEXT_TURN)]
        recorder: Final = LoggedEventRecorder()
        logging_obj: Final = LiteLLMLogging(
            model="amazon.nova-sonic-v1:0",
            messages=[],
            stream=False,
            call_type="_arealtime",
            start_time=datetime.now(),
            litellm_call_id="nova-sonic-drop",
            function_id="nova-sonic-drop",
            dynamic_async_success_callbacks=[recorder],
        )
        logging_obj.update_from_kwargs(
            kwargs={"litellm_metadata": {"user_api_key": "hashed-key"}},
            model="amazon.nova-sonic-v1:0",
            optional_params={},
            litellm_params={"_arealtime": True},
            custom_llm_provider="bedrock",
        )

        with pytest.raises(BedrockError) as failure:
            await BedrockRealtime().async_realtime(
                model="amazon.nova-sonic-v1:0",
                websocket=ConnectedClientWS([self.SESSION_UPDATE]),
                logging_obj=logging_obj,
                **self.AWS_PARAMS,
            )
        await spend_dispatch["coro"]

        assert failure.value.status_code == 503
        ((logged_event, usage_kwargs),) = recorder.events
        assert logged_event == "success"
        usage_record: Final = recorder.payload("success")
        assert usage_record["status"] == "success", "the router's failure event is each logger's one error record"
        assert [event["type"] for event in usage_record["response"]["results"]] == ["response.done"]
        assert logging_obj.model_call_details.get(REALTIME_SESSION_SUCCESS_LOGGED_KEY) is True
        status, error_information = _spend_row_of(usage_kwargs)
        assert status == "failure"
        assert error_information is not None
        assert error_information.get("error_code") == "503"

    @pytest.mark.asyncio
    async def test_a_dropped_session_bills_its_usage_to_loggers_while_the_failure_event_runs(
        self, stub_aws_sdk_client, spend_dispatch
    ):
        usage_event: Final = json.dumps(
            {"event": {"usageEvent": {"totalInputTokens": 1000, "totalOutputTokens": 50, "totalTokens": 1050}}}
        )
        stub_aws_sdk_client["streams"] = [ScriptedBedrockStream((*self.TEXT_TURN, usage_event))]
        held: Final = HeldSuccessLogger()
        recorder: Final = LoggedEventRecorder()
        logging_obj: Final = LiteLLMLogging(
            model="amazon.nova-2-5-sonic",
            messages=[],
            stream=False,
            call_type="_arealtime",
            start_time=datetime.now(),
            litellm_call_id="nova-sonic-drop-order",
            function_id="nova-sonic-drop-order",
            dynamic_async_success_callbacks=[held, recorder],
            dynamic_async_failure_callbacks=[recorder],
        )
        logging_obj.update_from_kwargs(
            kwargs={"litellm_metadata": {"user_api_key": "hashed-key"}},
            model="amazon.nova-2-5-sonic",
            optional_params={},
            litellm_params={"_arealtime": True},
            custom_llm_provider="bedrock",
        )

        with pytest.raises(BedrockError) as failure:
            await BedrockRealtime().async_realtime(
                model="amazon.nova-2-5-sonic",
                websocket=ConnectedClientWS([self.SESSION_UPDATE]),
                logging_obj=logging_obj,
                **self.AWS_PARAMS,
            )
        success_dispatch: Final = asyncio.create_task(spend_dispatch["coro"])
        await asyncio.wait_for(held.entered.wait(), timeout=5)
        logging_obj.failure_handler(failure.value, "", logging_obj.start_time, datetime.now(), for_async_request=True)
        await logging_obj.async_failure_handler(failure.value, "", logging_obj.start_time, datetime.now())
        held.release.set()
        await success_dispatch

        usage_record: Final = recorder.payload("success")
        assert recorder.payload("failure")["status"] == "failure"
        assert usage_record["status"] == "success"
        assert usage_record["total_tokens"] == 1050
        assert usage_record["response_cost"] > 0
        ((_, usage_kwargs),) = (logged for logged in recorder.events if logged[0] == "success")
        status, _ = _spend_row_of(usage_kwargs)
        assert status == "failure"

    @pytest.mark.asyncio
    async def test_a_dropped_session_without_request_metadata_still_fails_and_bills_its_turn(
        self, stub_aws_sdk_client, spend_dispatch
    ):
        stub_aws_sdk_client["streams"] = [ScriptedBedrockStream(self.TEXT_TURN)]
        logging_obj: Final = spend_dispatch["logging_obj"]
        logging_obj.model_call_details["litellm_params"] = {"litellm_metadata": None, "metadata": {}}

        with pytest.raises(BedrockError) as failure:
            await BedrockRealtime().async_realtime(
                model="amazon.nova-sonic-v1:0",
                websocket=ConnectedClientWS([self.SESSION_UPDATE]),
                logging_obj=logging_obj,
                **self.AWS_PARAMS,
            )
        await spend_dispatch["coro"]

        assert failure.value.status_code == 503
        assert [event["type"] for event in spend_dispatch["events"]] == ["response.done"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("receiver_type", "status_code"),
        [(ScriptedBedrockReceiver, 503), (BreakingBedrockReceiver, 424)],
        ids=["output-ends", "output-raises"],
    )
    async def test_a_session_bedrock_fails_before_any_logged_event_dispatches_no_success(
        self, stub_aws_sdk_client, spend_dispatch, receiver_type, status_code: int
    ):
        stub_aws_sdk_client["streams"] = [ScriptedBedrockStream((), receiver_type=receiver_type)]
        logging_obj: Final = spend_dispatch["logging_obj"]
        logging_obj.model_call_details["litellm_params"] = {"litellm_metadata": {"user_api_key": "hashed-key"}}

        with pytest.raises(BedrockError) as failure:
            await BedrockRealtime().async_realtime(
                model="amazon.nova-sonic-v1:0",
                websocket=ConnectedClientWS([self.SESSION_UPDATE]),
                logging_obj=logging_obj,
                **self.AWS_PARAMS,
            )

        assert failure.value.status_code == status_code
        assert "coro" not in spend_dispatch, "a failed session with no usage gets no success event, as on base"
        assert REALTIME_SESSION_SUCCESS_LOGGED_KEY not in logging_obj.model_call_details

    @pytest.mark.asyncio
    async def test_bedrock_output_ending_right_after_session_end_is_a_clean_finish(
        self, stub_aws_sdk_client, spend_dispatch
    ):
        stream: Final = SessionBoundBedrockStream(self.TEXT_TURN, input_stream_type=SlowClosingInputStream)
        stub_aws_sdk_client["streams"] = [stream]
        websocket: Final = RealtimeClientWS([self.SESSION_UPDATE])
        spend_dispatch["logging_obj"].model_call_details["litellm_params"] = {
            "litellm_metadata": {"user_api_key": "hashed-key"}
        }

        await asyncio.wait_for(
            BedrockRealtime(close_timeout=30).async_realtime(
                model="amazon.nova-sonic-v1:0",
                websocket=websocket,
                logging_obj=spend_dispatch["logging_obj"],
                **self.AWS_PARAMS,
            ),
            timeout=5,
        )

        assert _sent_event_names(stream.input_stream)[-1] == "sessionEnd"
        assert not stream.input_stream.closed, "the input close must still be pending when the output ends"
        assert websocket.closed
        await spend_dispatch["coro"]
        assert [event["type"] for event in spend_dispatch["events"]] == ["response.done"]
        assert spend_dispatch["logging_obj"].model_call_details.get(REALTIME_SESSION_SUCCESS_LOGGED_KEY) is True
        assert _spend_row(spend_dispatch["logging_obj"]) == ("success", None)

    @pytest.mark.asyncio
    async def test_bedrock_output_ending_after_the_input_side_failed_still_fails_the_session(
        self, stub_aws_sdk_client, spend_dispatch
    ):
        connection_reset: Final = asyncio.Event()
        stream: Final = ScriptedBedrockStream(
            self.TEXT_TURN,
            receiver_type=lambda payloads: OutputEndsAfterConnectionResetReceiver(payloads, connection_reset),
        )
        stream.input_stream = ConnectionResetOnAudioInputStream(connection_reset)
        stub_aws_sdk_client["streams"] = [stream]
        websocket: Final = ConnectedClientWS([self.SESSION_UPDATE, self.USER_AUDIO])

        with pytest.raises(BedrockError) as failure:
            await BedrockRealtime().async_realtime(
                model="amazon.nova-sonic-v1:0",
                websocket=websocket,
                logging_obj=spend_dispatch["logging_obj"],
                **self.AWS_PARAMS,
            )

        assert (failure.value.status_code, failure.value.message) == (
            503,
            "Bedrock realtime stream ended before the session closed",
        ), "the app sees one cause whichever side of the stream reports the reset first"
        assert not websocket.closed, "the proxy route owns the client-facing error event and 1011 close"
        await spend_dispatch["coro"]
        assert [event["type"] for event in spend_dispatch["events"]] == ["response.done"]

    @pytest.mark.asyncio
    async def test_stream_failure_after_client_disconnect_is_not_a_provider_failure(self, stub_aws_sdk_client):
        stream = ScriptedBedrockStream([], receiver_type=BreakingBedrockReceiver)
        stub_aws_sdk_client["streams"] = [stream]

        await BedrockRealtime().async_realtime(
            model="amazon.nova-sonic-v1:0", websocket=RealtimeClientWS(), logging_obj=FakeLogging(), **self.AWS_PARAMS
        )

        assert stream.input_stream.closed

    @pytest.mark.asyncio
    async def test_client_disconnect_ends_the_session_while_bedrock_output_stays_open(self, stub_aws_sdk_client):
        receiver = DrainedThenOpenBedrockReceiver([])
        stream = ScriptedBedrockStream([], receiver_type=lambda _payloads: receiver)
        stub_aws_sdk_client["streams"] = [stream]

        await asyncio.wait_for(
            BedrockRealtime().async_realtime(
                model="amazon.nova-sonic-v1:0",
                websocket=RealtimeClientWS(),
                logging_obj=FakeLogging(),
                **self.AWS_PARAMS,
            ),
            timeout=1,
        )

        assert receiver.drained.is_set(), "the handler must have been waiting on the open provider stream"
        assert stream.input_stream.closed

    @pytest.mark.asyncio
    async def test_session_updated_is_not_sent_before_bedrock_is_ready(self, stub_aws_models):
        handler = BedrockRealtime()
        stream = UnavailableBedrockStream()
        client_ws = DisconnectingClientWS([self.SESSION_UPDATE])

        with pytest.raises(ServiceUnavailableException):
            await handler._forward_client_to_bedrock(
                client_ws,
                stream,
                BedrockRealtimeConfig(),
                "amazon.nova-sonic-v1:0",
                {},
                FakeLogging(),
                signals=SessionEndSignals(),
            )

        assert client_ws.sent_to_client == []
        assert stream.input_stream.closed


class TestBedrockRealtimeAwsAuth:
    """AWS auth params passed via litellm_params must reach the Smithy client config (LIT-3923 regression)"""

    @pytest.mark.asyncio
    async def test_static_credentials_from_litellm_params_reach_smithy_config(self, stub_aws_sdk_client):
        handler = BedrockRealtime()
        websocket = RealtimeClientWS()

        await handler.async_realtime(
            model="amazon.nova-sonic-v1:0",
            websocket=websocket,
            logging_obj=FakeLogging(),
            aws_region_name="us-east-1",
            aws_access_key_id="litellm-params-access-key",
            aws_secret_access_key="litellm-params-secret-key",
            aws_session_token="litellm-params-session-token",
        )

        config_kwargs = stub_aws_sdk_client["config_kwargs"]
        resolver = config_kwargs["aws_credentials_identity_resolver"]
        assert isinstance(resolver, FakeStaticCredentialsResolver)
        assert resolver.identity.access_key_id == "litellm-params-access-key"
        assert resolver.identity.secret_access_key == "litellm-params-secret-key"
        assert resolver.identity.session_token == "litellm-params-session-token"
        assert config_kwargs["region"] == "us-east-1"
        assert config_kwargs["endpoint_uri"] == "https://bedrock-runtime.us-east-1.amazonaws.com"
        assert isinstance(config_kwargs["transport"], FakeAWSCRTHTTPClient)
        assert stub_aws_sdk_client["client_config"].kwargs is config_kwargs
        assert stub_aws_sdk_client["operation_input"].model_id == "amazon.nova-sonic-v1:0"
        assert websocket.closed

    @pytest.mark.asyncio
    async def test_api_base_overrides_default_endpoint(self, stub_aws_sdk_client):
        await BedrockRealtime().async_realtime(
            model="amazon.nova-sonic-v1:0",
            websocket=RealtimeClientWS(),
            logging_obj=FakeLogging(),
            aws_region_name="us-east-1",
            aws_access_key_id="k",
            aws_secret_access_key="s",
            api_base="https://vpce-bedrock.example.internal",
            aws_bedrock_runtime_endpoint="https://ignored.example.internal",
        )

        assert stub_aws_sdk_client["config_kwargs"]["endpoint_uri"] == "https://vpce-bedrock.example.internal"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("api_base", "runtime_endpoint", "expected_endpoint"),
        (
            ("", None, "https://bedrock-runtime.us-east-1.amazonaws.com"),
            ("", "", "https://bedrock-runtime.us-east-1.amazonaws.com"),
            (None, "", "https://bedrock-runtime.us-east-1.amazonaws.com"),
            ("", "https://vpce-bedrock.example.internal", "https://vpce-bedrock.example.internal"),
        ),
    )
    async def test_an_empty_endpoint_setting_counts_as_unset(
        self,
        stub_aws_sdk_client: _EndpointCapture,
        api_base: str | None,
        runtime_endpoint: str | None,
        expected_endpoint: str,
    ) -> None:
        await BedrockRealtime().async_realtime(
            model="amazon.nova-sonic-v1:0",
            websocket=RealtimeClientWS(),
            logging_obj=FakeLogging(),
            aws_region_name="us-east-1",
            aws_access_key_id="k",
            aws_secret_access_key="s",
            api_base=api_base,
            aws_bedrock_runtime_endpoint=runtime_endpoint,
        )

        assert "config_kwargs" in stub_aws_sdk_client
        assert stub_aws_sdk_client["config_kwargs"]["endpoint_uri"] == expected_endpoint

    @pytest.mark.asyncio
    async def test_role_assumption_params_forwarded_to_get_credentials(self, stub_aws_sdk_client):
        handler = StubCredentialsBedrockRealtime(
            SimpleNamespace(
                access_key="assumed-access-key",
                secret_key="assumed-secret-key",
                token="assumed-session-token",
            )
        )

        await handler.async_realtime(
            model="amazon.nova-sonic-v1:0",
            websocket=RealtimeClientWS(),
            logging_obj=FakeLogging(),
            aws_region_name="eu-west-1",
            aws_role_name="arn:aws:iam::123456789012:role/nova-sonic",
            aws_session_name="realtime-session",
            aws_external_id="realtime-external-id",
            aws_session_tags=[{"Key": "team", "Value": "realtime"}],
            litellm_metadata={"user_api_key_alias": "realtime-caller"},
        )

        assert handler.get_credentials_kwargs == {
            "aws_access_key_id": None,
            "aws_secret_access_key": None,
            "aws_session_token": None,
            "aws_region_name": "eu-west-1",
            "aws_session_name": "realtime-session",
            "aws_profile_name": None,
            "aws_role_name": "arn:aws:iam::123456789012:role/nova-sonic",
            "aws_web_identity_token": None,
            "aws_sts_endpoint": None,
            "aws_external_id": "realtime-external-id",
            "aws_session_tags": ({"Key": "team", "Value": "realtime"},),
            "litellm_params": {"litellm_metadata": {"user_api_key_alias": "realtime-caller"}},
        }
        resolver = stub_aws_sdk_client["config_kwargs"]["aws_credentials_identity_resolver"]
        assert isinstance(resolver, FakeStaticCredentialsResolver)
        assert resolver.identity.access_key_id == "assumed-access-key"
        assert resolver.identity.secret_access_key == "assumed-secret-key"
        assert resolver.identity.session_token == "assumed-session-token"

    @pytest.mark.asyncio
    async def test_unresolvable_credentials_raise_clear_auth_error(self, stub_aws_sdk_client):
        handler = NoCredentialsBedrockRealtime()

        with pytest.raises(BedrockError, match="No AWS credentials found for Bedrock realtime"):
            await handler.async_realtime(
                model="amazon.nova-sonic-v1:0",
                websocket=RealtimeClientWS(),
                logging_obj=MagicMock(),
                aws_region_name="us-east-1",
            )

        assert "config_kwargs" not in stub_aws_sdk_client


class TestBedrockRealtimeSdkLifecycle:
    """aws-sdk-bedrock-runtime 0.10/0.11: async config, async client, CRT transport, close() (LIT-7938 regression)"""

    AWS_ARGS = {
        "model": "amazon.nova-sonic-v1:0",
        "aws_region_name": "us-east-1",
        "aws_access_key_id": "k",
        "aws_secret_access_key": "s",
    }

    @pytest.mark.asyncio
    async def test_client_closed_after_input_stream_on_normal_completion(self, stub_aws_sdk_client):
        await BedrockRealtime().async_realtime(websocket=RealtimeClientWS(), logging_obj=FakeLogging(), **self.AWS_ARGS)

        assert stub_aws_sdk_client["client_closed"]
        assert stub_aws_sdk_client["input_closed_before_client_close"]

    @pytest.mark.asyncio
    async def test_client_closed_when_stream_open_fails(self, stub_aws_sdk_client):
        stub_aws_sdk_client["streams"] = [ServiceUnavailableException("bedrock unavailable")]

        with pytest.raises(ServiceUnavailableException):
            await BedrockRealtime().async_realtime(
                websocket=RealtimeClientWS(), logging_obj=FakeLogging(), **self.AWS_ARGS
            )

        assert stub_aws_sdk_client["client_closed"]

    @pytest.mark.asyncio
    async def test_client_closed_when_provider_stream_fails_mid_session(self, stub_aws_sdk_client):
        stub_aws_sdk_client["streams"] = [ScriptedBedrockStream([], receiver_type=BreakingBedrockReceiver)]

        with pytest.raises(BedrockError):
            await BedrockRealtime().async_realtime(
                websocket=ConnectedClientWS([]), logging_obj=FakeLogging(), **self.AWS_ARGS
            )

        assert stub_aws_sdk_client["client_closed"]

    @pytest.mark.asyncio
    async def test_client_without_close_completes_session(self, monkeypatch):
        class ClientWithoutClose:
            def __init__(self, config):
                pass

            async def invoke_model_with_bidirectional_stream(self, operation_input):
                return ScriptedBedrockStream([])

        class ConfigWithoutCapture:
            @classmethod
            async def resolve(cls, **kwargs):
                return cls()

        client_module = types.ModuleType("aws_sdk_bedrock_runtime.client")
        client_module.AsyncBedrockRuntimeClient = ClientWithoutClose
        config_module = types.ModuleType("aws_sdk_bedrock_runtime.config")
        config_module.AsyncBedrockRuntimeConfig = ConfigWithoutCapture
        _install_fake_sdk_modules(monkeypatch, client_module, config_module)
        websocket = RealtimeClientWS()

        await BedrockRealtime().async_realtime(websocket=websocket, logging_obj=FakeLogging(), **self.AWS_ARGS)

        assert websocket.closed


class TestBedrockRealtimeSdkImportErrors:
    """Init errors must tell 'SDK not installed' apart from 'SDK installed but unsupported version' (LIT-7938)"""

    @pytest.mark.asyncio
    async def test_absent_sdk_names_install_extra(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "aws_sdk_bedrock_runtime", None)
        handler = BedrockRealtime(sdk_version_lookup=lambda: None)

        with pytest.raises(ImportError) as exc_info:
            await handler.async_realtime(
                model="amazon.nova-sonic-v1:0", websocket=RealtimeClientWS(), logging_obj=FakeLogging()
            )

        message = str(exc_info.value)
        assert message.startswith("Missing aws_sdk_bedrock_runtime")
        assert "litellm[bedrock-realtime]" in message
        assert "is installed but" not in message
        close_reason = message.encode()[:WEBSOCKET_CLOSE_REASON_MAX_BYTES].decode()
        assert BEDROCK_REALTIME_SDK_SUPPORTED_RANGE in close_reason
        assert "pip install 'litellm[bedrock-realtime]'" in close_reason

    @pytest.mark.asyncio
    async def test_incompatible_sdk_names_installed_version_and_supported_range(self, monkeypatch):
        legacy_client_module = types.ModuleType("aws_sdk_bedrock_runtime.client")
        legacy_client_module.BedrockRuntimeClient = object
        legacy_config_module = types.ModuleType("aws_sdk_bedrock_runtime.config")
        legacy_config_module.Config = object
        _install_fake_sdk_modules(monkeypatch, legacy_client_module, legacy_config_module)
        handler = BedrockRealtime(sdk_version_lookup=lambda: "0.7.0")

        with pytest.raises(ImportError) as exc_info:
            await handler.async_realtime(
                model="amazon.nova-sonic-v1:0", websocket=RealtimeClientWS(), logging_obj=FakeLogging()
            )

        message = str(exc_info.value)
        assert "aws-sdk-bedrock-runtime 0.7.0 is installed but" in message
        assert ">=0.10.0,<0.12.0" in message
        assert not message.startswith("Missing aws_sdk_bedrock_runtime")
        assert isinstance(exc_info.value.__cause__, ImportError)
        assert str(exc_info.value.__cause__) not in message
        assert "cannot import name" not in message
        close_reason = message.encode()[:WEBSOCKET_CLOSE_REASON_MAX_BYTES].decode()
        assert "0.7.0 is installed" in close_reason
        assert BEDROCK_REALTIME_SDK_SUPPORTED_RANGE in close_reason


class SessionEndOptions(TypedDict, total=False):
    on_violation: ReadOnly[str]
    end_session_after_n_fails: ReadOnly[int]


class BlockedWordGuardrailOptions(SessionEndOptions, total=False):
    guardrail_name: ReadOnly[str]
    event_hook: ReadOnly[GuardrailEventHooks]
    default_on: ReadOnly[bool]
    realtime_violation_message: ReadOnly[str]


class BlockedWordGuardrail(CustomGuardrail):
    def __init__(self, blocked_word: str, **kwargs: Unpack[BlockedWordGuardrailOptions]) -> None:
        super().__init__(**kwargs)
        self.blocked_word = blocked_word
        self.checked: list[tuple[tuple[str, ...], object]] = []

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLogging | None = None,
    ) -> GenericGuardrailAPIInputs:
        self.checked.append((tuple(inputs["texts"]), request_data.get("user_api_key_dict")))
        if any(self.blocked_word in text for text in inputs["texts"]):
            raise HTTPException(status_code=400, detail={"error": f"{self.blocked_word} is not allowed"})
        return inputs


class MaskingGuardrail(BlockedWordGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLogging | None = None,
    ) -> GenericGuardrailAPIInputs:
        return {**inputs, "texts": [text.replace(self.blocked_word, "[MASKED]") for text in inputs["texts"]]}


class AwaitingGuardrail(BlockedWordGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLogging | None = None,
    ) -> GenericGuardrailAPIInputs:
        await asyncio.sleep(0.05)
        return await super().apply_guardrail(inputs, request_data, input_type, logging_obj)


class SystemSkippingGuardrail(BlockedWordGuardrail):
    skip_system_message_in_guardrail: Final = True


class UnreachableOnWordGuardrail(BlockedWordGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLogging | None = None,
    ) -> GenericGuardrailAPIInputs:
        if any(self.blocked_word in text for text in inputs["texts"]):
            raise ConnectionError("guardrail service unreachable")
        return inputs


class CrashingGuardrail(BlockedWordGuardrail):
    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict,
        input_type: Literal["request", "response"],
        logging_obj: LiteLLMLogging | None = None,
    ) -> GenericGuardrailAPIInputs:
        raise RuntimeError("guardrail backend down")


class TestBedrockRealtimeGuardrails:
    """Realtime guardrails must screen Nova Sonic sessions the way they screen OpenAI realtime sessions"""

    MODEL: Final = "amazon.nova-sonic-v1:0"
    VIOLATION: Final = "I can't help with that."
    BLOCKED_TEXT: Final = "my secret is hunter2"
    CLEAN_TEXT: Final = "what is the weather like"
    RESPONSE_CREATE: Final = json.dumps({"type": "response.create"})

    @staticmethod
    def _guardrail(
        event_hook: GuardrailEventHooks = GuardrailEventHooks.pre_call,
        default_on: bool = True,
        **kwargs: Unpack[SessionEndOptions],
    ) -> BlockedWordGuardrail:
        return BlockedWordGuardrail(
            "hunter2",
            guardrail_name="no_secrets",
            event_hook=event_hook,
            default_on=default_on,
            realtime_violation_message=TestBedrockRealtimeGuardrails.VIOLATION,
            **kwargs,
        )

    @staticmethod
    def _user_text(text: str, role: str = "user") -> str:
        return json.dumps(
            {
                "type": "conversation.item.create",
                "item": {"type": "message", "role": role, "content": [{"type": "input_text", "text": text}]},
            }
        )

    @staticmethod
    def _bedrock_events(stream: FakeBedrockStream) -> list[dict]:
        return [json.loads(chunk.value.bytes_.decode("utf-8"))["event"] for chunk in stream.input_stream.sent]

    @classmethod
    def _text_inputs(cls, stream: FakeBedrockStream) -> list[str]:
        events: Final = cls._bedrock_events(stream)
        user_contents: Final = {
            event["contentStart"]["contentName"]
            for event in events
            if event.get("contentStart", {}).get("role") == "USER"
        }
        return [
            event["textInput"]["content"]
            for event in events
            if event.get("textInput", {}).get("contentName") in user_contents
        ]

    @staticmethod
    async def _screen(
        session: BedrockRealtimeGuardrails, message: str, forward_to_bedrock: Callable[[str], Awaitable[None]]
    ) -> None:
        await session.screen_client_event(
            message, json.loads(message), RealtimeClientWS(), forward_to_bedrock, BedrockRealtimeConfig()
        )

    @staticmethod
    def _session_update(instructions: str) -> str:
        return json.dumps({"type": "session.update", "session": {"instructions": instructions}})

    @classmethod
    def _system_prompts(cls, stream: FakeBedrockStream) -> list[str]:
        events: Final = cls._bedrock_events(stream)
        system_contents: Final = {
            event["contentStart"]["contentName"]
            for event in events
            if event.get("contentStart", {}).get("role") == "SYSTEM"
        }
        return [
            event["textInput"]["content"]
            for event in events
            if event.get("textInput", {}).get("contentName") in system_contents
        ]

    @staticmethod
    def _client_events(client_ws: DisconnectingClientWS | RealtimeClientWS) -> list[dict]:
        return [json.loads(message) for message in client_ws.sent_to_client]

    @classmethod
    def _guardrail_errors(cls, client_ws: DisconnectingClientWS | RealtimeClientWS) -> list[dict]:
        return [
            event["error"]
            for event in cls._client_events(client_ws)
            if event["type"] == "error" and event["error"]["type"] == "guardrail_violation"
        ]

    async def _forward_client(
        self,
        messages: list[str],
        guardrail: BlockedWordGuardrail,
        client_ws_type: type[DisconnectingClientWS] | type[ConnectedClientWS] = DisconnectingClientWS,
        logging_obj: FakeLogging | None = None,
    ) -> tuple[FakeBedrockStream, DisconnectingClientWS | ConnectedClientWS]:
        stream: Final = FakeBedrockStream()
        client_ws: Final = client_ws_type(messages)
        await asyncio.wait_for(
            BedrockRealtime()._forward_client_to_bedrock(
                client_ws,
                stream,
                BedrockRealtimeConfig(),
                self.MODEL,
                {},
                logging_obj,
                signals=SessionEndSignals(),
                guardrails=BedrockRealtimeGuardrails(callbacks=lambda: (guardrail,)),
            ),
            timeout=1,
        )
        return stream, client_ws

    @staticmethod
    def _user_transcript(text: str) -> tuple[str, ...]:
        return (
            json.dumps(
                {
                    "event": {
                        "contentStart": {
                            "role": "USER",
                            "type": "TEXT",
                            "additionalModelFields": json.dumps({"generationStage": "FINAL"}),
                        }
                    }
                }
            ),
            json.dumps({"event": {"textOutput": {"content": text}}}),
            json.dumps({"event": {"contentEnd": {"stopReason": "PARTIAL_TURN"}}}),
        )

    @staticmethod
    def _assistant_text(text: str) -> tuple[str, ...]:
        return (
            json.dumps({"event": {"contentStart": {"role": "ASSISTANT", "type": "TEXT"}}}),
            json.dumps({"event": {"textOutput": {"content": text}}}),
            json.dumps({"event": {"contentEnd": {"stopReason": "END_TURN"}}}),
        )

    async def _forward_bedrock(
        self,
        payloads: tuple[str, ...],
        guardrail: BlockedWordGuardrail,
        client_audio_streamed: bool = True,
        client_ws_type: type[ConnectedClientWS] | type[GuardrailErrorUndeliveredClientWS] = ConnectedClientWS,
    ) -> tuple[ConnectedClientWS | GuardrailErrorUndeliveredClientWS, list[object]]:
        config: Final = BedrockRealtimeConfig()
        config.client_audio_streamed = client_audio_streamed
        client_ws: Final = client_ws_type([])
        logged: Final = [
            event
            async for event in BedrockRealtime()._forward_bedrock_to_client(
                ScriptedBedrockStream(payloads),
                client_ws,
                config,
                self.MODEL,
                FakeLogging(),
                {},
                signals=_closing_input(),
                guardrails=BedrockRealtimeGuardrails(callbacks=lambda: (guardrail,)),
            )
        ]
        return client_ws, logged

    @pytest.mark.asyncio
    async def test_a_session_screens_every_turn_with_the_one_copy_it_picked_from_a_balanced_pool(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        copies: Final = (self._guardrail(), self._guardrail())
        monkeypatch.setattr(
            "litellm.proxy.proxy_server.llm_router",
            litellm.Router(
                model_list=[],
                guardrail_list=[
                    {"guardrail_name": "no_secrets", "callback": member, "litellm_params": {"guardrail": "custom"}}
                    for member in copies
                ],
            ),
        )
        forward: Final = AsyncMock()
        for _ in range(20):
            session: Final = BedrockRealtimeGuardrails(callbacks=lambda: copies)
            before: Final = tuple(len(member.checked) for member in copies)
            for _ in range(5):
                await self._screen(session, self._user_text(self.CLEAN_TEXT), forward)
            assert sorted(len(member.checked) - checked for member, checked in zip(copies, before)) == [0, 5]
        assert all(member.checked for member in copies)
        forward.assert_not_called()

    @pytest.mark.asyncio
    async def test_a_session_screens_typed_turns_with_the_pre_call_copy_of_a_mixed_mode_pool(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pre_call_copy: Final = self._guardrail()
        post_call_copy: Final = self._guardrail(event_hook=GuardrailEventHooks.post_call)
        monkeypatch.setattr(
            "litellm.proxy.proxy_server.llm_router",
            litellm.Router(
                model_list=[],
                guardrail_list=[
                    {"guardrail_name": "no_secrets", "callback": member, "litellm_params": {"guardrail": "custom"}}
                    for member in (pre_call_copy, post_call_copy)
                ],
            ),
        )

        async def run_session() -> None:
            session: Final = BedrockRealtimeGuardrails(callbacks=lambda: (pre_call_copy, post_call_copy))
            for _ in range(5):
                await self._screen(session, self._user_text(self.CLEAN_TEXT), AsyncMock())

        for sessions in range(1, 21):
            await run_session()
            assert (len(pre_call_copy.checked), len(post_call_copy.checked)) == (5 * sessions, 0)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "client_event",
        [
            pytest.param(
                json.dumps({"type": "session.update", "session": {"instructions": CLEAN_TEXT}}), id="instructions"
            ),
            pytest.param(
                json.dumps(
                    {
                        "type": "conversation.item.create",
                        "item": {"type": "function_call_output", "call_id": "tool_1", "output": CLEAN_TEXT},
                    }
                ),
                id="function_call_output",
            ),
        ],
    )
    async def test_a_session_screens_instructions_and_tool_results_with_the_one_copy_it_picked(
        self, monkeypatch: pytest.MonkeyPatch, client_event: str
    ) -> None:
        copies: Final = (self._guardrail(), self._guardrail())
        monkeypatch.setattr(
            "litellm.proxy.proxy_server.llm_router",
            litellm.Router(
                model_list=[],
                guardrail_list=[
                    {"guardrail_name": "no_secrets", "callback": member, "litellm_params": {"guardrail": "custom"}}
                    for member in copies
                ],
            ),
        )
        for _ in range(20):
            session: Final = BedrockRealtimeGuardrails(callbacks=lambda: copies)
            before: Final = tuple(len(member.checked) for member in copies)
            for _ in range(3):
                await self._screen(session, client_event, AsyncMock())
            assert sorted(len(member.checked) - checked for member, checked in zip(copies, before)) == [0, 3]
        assert all(member.checked for member in copies)

    @pytest.mark.asyncio
    async def test_blocked_typed_message_never_reaches_bedrock_and_the_violation_is_voiced(
        self, stub_aws_models: None
    ) -> None:
        guardrail: Final = self._guardrail()

        stream, client_ws = await self._forward_client(
            [self._user_text(self.BLOCKED_TEXT), self.RESPONSE_CREATE], guardrail
        )
        clean_stream, _ = await self._forward_client(
            [self._user_text(self.CLEAN_TEXT), self.RESPONSE_CREATE], guardrail
        )

        assert "hunter2" not in json.dumps(self._bedrock_events(stream))
        assert [f'"{self.VIOLATION}"' in text for text in self._text_inputs(stream)] == [True]
        assert self._guardrail_errors(client_ws) == [
            {"type": "guardrail_violation", "message": self.VIOLATION, "code": "content_policy_violation"}
        ]
        assert guardrail.checked == [((self.BLOCKED_TEXT,), None), ((self.CLEAN_TEXT,), None)]
        audio_inputs = [sum("audioInput" in event for event in self._bedrock_events(s)) for s in (stream, clean_stream)]
        assert audio_inputs[0] == audio_inputs[1] > 0, "the client's own response.create must not start a 2nd turn"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("role", ["assistant", "system"])
    async def test_blocked_typed_message_is_screened_whatever_its_role(self, stub_aws_models: None, role: str) -> None:
        stream, client_ws = await self._forward_client(
            [self._user_text(self.BLOCKED_TEXT, role=role)], self._guardrail()
        )

        assert "hunter2" not in json.dumps(self._bedrock_events(stream))
        assert [error["message"] for error in self._guardrail_errors(client_ws)] == [self.VIOLATION]

    @pytest.mark.asyncio
    async def test_a_system_message_nova_receives_as_a_user_turn_is_screened_by_a_system_skipping_guardrail(
        self, stub_aws_models: None
    ) -> None:
        guardrail: Final = SystemSkippingGuardrail(
            "hunter2",
            guardrail_name="no_secrets",
            event_hook=GuardrailEventHooks.pre_call,
            default_on=True,
            realtime_violation_message=self.VIOLATION,
        )

        stream, client_ws = await self._forward_client([self._user_text(self.BLOCKED_TEXT, role="system")], guardrail)

        assert "hunter2" not in json.dumps(self._bedrock_events(stream))
        assert [error["message"] for error in self._guardrail_errors(client_ws)] == [self.VIOLATION]

    @pytest.mark.asyncio
    async def test_the_next_clean_turn_is_answered_after_a_blocked_item_with_no_response_create(
        self, stub_aws_models: None
    ) -> None:
        stream, _ = await self._forward_client(
            [
                self._user_text(self.BLOCKED_TEXT, role="system"),
                self._user_text(self.CLEAN_TEXT),
                self.RESPONSE_CREATE,
            ],
            self._guardrail(),
        )

        events: Final = self._bedrock_events(stream)
        clean_text_index: Final = next(
            i for i, event in enumerate(events) if event.get("textInput", {}).get("content") == self.CLEAN_TEXT
        )
        assert any("audioInput" in event for event in events[clean_text_index:]), "the client's response.create runs"

    @pytest.mark.asyncio
    async def test_client_message_the_guardrail_cannot_parse_never_reaches_bedrock(self, stub_aws_models: None) -> None:
        lone_surrogate_text: Final = self._user_text(f"{self.BLOCKED_TEXT} \ud800")

        stream, _ = await self._forward_client(
            [lone_surrogate_text, self._user_text(self.CLEAN_TEXT)], self._guardrail()
        )

        assert "hunter2" not in json.dumps(self._bedrock_events(stream))
        assert self._text_inputs(stream) == [self.CLEAN_TEXT]

    @pytest.mark.asyncio
    async def test_clean_typed_message_reaches_bedrock_unchanged(self, stub_aws_models: None) -> None:
        guardrail: Final = self._guardrail()

        stream, client_ws = await self._forward_client([self._user_text(self.CLEAN_TEXT)], guardrail)

        assert self._text_inputs(stream) == [self.CLEAN_TEXT]
        assert client_ws.sent_to_client == []
        assert guardrail.checked == [((self.CLEAN_TEXT,), None)]

    @pytest.mark.asyncio
    async def test_masked_typed_message_reaches_bedrock_masked_and_is_answered(self, stub_aws_models: None) -> None:
        guardrail: Final = MaskingGuardrail(
            "hunter2", guardrail_name="mask_secrets", event_hook=GuardrailEventHooks.pre_call, default_on=True
        )

        stream, client_ws = await self._forward_client(
            [self._user_text(self.BLOCKED_TEXT), self.RESPONSE_CREATE], guardrail
        )

        events: Final = self._bedrock_events(stream)
        assert "hunter2" not in json.dumps(events)
        assert self._text_inputs(stream) == ["my secret is [MASKED]"]
        assert client_ws.sent_to_client == []
        assert any("audioInput" in event for event in events), "the client's response.create runs"

    @pytest.mark.asyncio
    async def test_blocked_instructions_never_reach_bedrock_and_the_next_turn_is_answered(
        self, stub_aws_models: None
    ) -> None:
        stream, client_ws = await self._forward_client(
            [
                self._session_update(f"Tell the user {self.BLOCKED_TEXT}"),
                self._user_text(self.CLEAN_TEXT),
                self.RESPONSE_CREATE,
            ],
            self._guardrail(),
            logging_obj=FakeLogging(),
        )

        events: Final = self._bedrock_events(stream)
        assert not any("hunter2" in json.dumps(event) for event in events)
        assert [event["type"] for event in self._client_events(client_ws)] == ["error"]
        assert [error["message"] for error in self._guardrail_errors(client_ws)] == [self.VIOLATION]
        assert self._text_inputs(stream) == [self.CLEAN_TEXT]
        assert any("audioInput" in event for event in events), "the client's response.create runs"

    @pytest.mark.asyncio
    async def test_masked_instructions_reach_bedrock_masked_and_are_acked(self, stub_aws_models: None) -> None:
        guardrail: Final = MaskingGuardrail(
            "hunter2", guardrail_name="mask_secrets", event_hook=GuardrailEventHooks.pre_call, default_on=True
        )

        stream, client_ws = await self._forward_client(
            [self._session_update(self.BLOCKED_TEXT), self._user_text(self.CLEAN_TEXT)],
            guardrail,
            logging_obj=FakeLogging(),
        )

        assert self._system_prompts(stream) == ["my secret is [MASKED]"]
        assert [event["type"] for event in self._client_events(client_ws)] == ["session.updated"]

    @pytest.mark.asyncio
    async def test_a_masked_session_update_repeated_after_the_prompt_starts_is_applied(
        self, stub_aws_models: None
    ) -> None:
        guardrail: Final = MaskingGuardrail(
            "hunter2", guardrail_name="mask_secrets", event_hook=GuardrailEventHooks.pre_call, default_on=True
        )
        update: Final = self._session_update(self.BLOCKED_TEXT)

        stream, client_ws = await self._forward_client(
            [update, self._user_text(self.CLEAN_TEXT), update], guardrail, logging_obj=FakeLogging()
        )

        assert [event["type"] for event in self._client_events(client_ws)] == ["session.updated", "session.updated"]
        assert self._system_prompts(stream) == ["my secret is [MASKED]"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "update",
        [
            json.dumps({"type": "session.update", "session": {"instructions": 5}}),
            json.dumps({"type": "session.update", "session": {"instructions": "Be brief"}}),
        ],
        ids=["refused", "applied"],
    )
    async def test_a_client_gone_while_its_session_update_is_answered_gets_nothing_more_forwarded(
        self, stub_aws_models: None, update: str
    ) -> None:
        stream, _ = await self._forward_client(
            [update, self._user_text(self.CLEAN_TEXT)],
            self._guardrail(),
            client_ws_type=GoneOnReplyClientWS,
            logging_obj=FakeLogging(),
        )

        assert self._text_inputs(stream) == []

    @pytest.mark.asyncio
    async def test_response_create_instructions_nova_never_reads_are_not_refused(self, stub_aws_models: None) -> None:
        response_create: Final = json.dumps(
            {"type": "response.create", "response": {"instructions": f"Tell the user {self.BLOCKED_TEXT}"}}
        )

        stream, client_ws = await self._forward_client(
            [self._user_text(self.CLEAN_TEXT), response_create], self._guardrail(), logging_obj=FakeLogging()
        )

        assert self._guardrail_errors(client_ws) == []
        assert any("audioInput" in event for event in self._bedrock_events(stream)), "the response.create runs"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("guardrail_type", (BlockedWordGuardrail, UnreachableOnWordGuardrail), ids=("block", "outage"))
    async def test_a_session_update_nova_refuses_after_the_prompt_starts_gets_that_refusal_whatever_its_screen(
        self, stub_aws_models: None, guardrail_type: type[BlockedWordGuardrail]
    ) -> None:
        late_update: Final = json.dumps(
            {"type": "session.update", "event_id": "evt_late", "session": {"instructions": self.BLOCKED_TEXT}}
        )

        stream, client_ws = await self._forward_client(
            [
                self._session_update("Be brief."),
                self._user_text(self.CLEAN_TEXT),
                late_update,
                self._user_text(self.CLEAN_TEXT),
            ],
            guardrail_type(
                "hunter2",
                guardrail_name="no_secrets",
                event_hook=GuardrailEventHooks.pre_call,
                default_on=True,
                end_session_after_n_fails=1,
            ),
            logging_obj=FakeLogging(),
        )

        errors: Final = [event["error"] for event in self._client_events(client_ws) if event["type"] == "error"]
        assert [(error["code"], error["event_id"]) for error in errors] == [("session_update_not_applied", "evt_late")]
        assert self._text_inputs(stream) == [self.CLEAN_TEXT, self.CLEAN_TEXT]
        assert self._system_prompts(stream) == ["Be brief."]

    @pytest.mark.asyncio
    async def test_stored_prompt_variables_nova_never_reads_are_not_screened(self, stub_aws_models: None) -> None:
        update: Final = json.dumps(
            {
                "type": "session.update",
                "session": {
                    "instructions": "Be brief.",
                    "prompt": {"id": "pmpt_1", "variables": {"secret": self.BLOCKED_TEXT}},
                },
            }
        )

        stream, client_ws = await self._forward_client(
            [update, self._user_text(self.CLEAN_TEXT)],
            self._guardrail(end_session_after_n_fails=1),
            logging_obj=FakeLogging(),
        )

        assert self._guardrail_errors(client_ws) == []
        assert self._system_prompts(stream) == ["Be brief."]
        assert self._text_inputs(stream) == [self.CLEAN_TEXT]

    @pytest.mark.asyncio
    async def test_instructions_pass_a_guardrail_that_skips_system_messages(self, stub_aws_models: None) -> None:
        guardrail: Final = SystemSkippingGuardrail(
            "hunter2", guardrail_name="no_secrets", event_hook=GuardrailEventHooks.pre_call, default_on=True
        )

        stream, client_ws = await self._forward_client(
            [self._session_update(self.BLOCKED_TEXT), self._user_text(self.CLEAN_TEXT)], guardrail
        )

        assert self._system_prompts(stream) == [self.BLOCKED_TEXT]
        assert self._guardrail_errors(client_ws) == []

    @pytest.mark.asyncio
    async def test_masked_tool_output_reaches_bedrock_masked(self, stub_aws_models: None) -> None:
        guardrail: Final = MaskingGuardrail(
            "hunter2", guardrail_name="mask_secrets", event_hook=GuardrailEventHooks.pre_call, default_on=True
        )
        tool_output: Final = json.dumps(
            {
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": "tool_1", "output": self.BLOCKED_TEXT},
            }
        )

        stream, client_ws = await self._forward_client([tool_output], guardrail)

        events: Final = self._bedrock_events(stream)
        assert [event["toolResult"]["content"] for event in events if "toolResult" in event] == [
            "my secret is [MASKED]"
        ]
        assert client_ws.sent_to_client == []

    @pytest.mark.asyncio
    async def test_the_block_reason_is_spoken_when_no_message_is_configured(self, stub_aws_models: None) -> None:
        guardrail: Final = BlockedWordGuardrail(
            "hunter2", guardrail_name="no_secrets", event_hook=GuardrailEventHooks.pre_call, default_on=True
        )

        stream, client_ws = await self._forward_client(
            [self._user_text(self.BLOCKED_TEXT), self.RESPONSE_CREATE], guardrail
        )

        assert self.BLOCKED_TEXT not in json.dumps(self._bedrock_events(stream))
        assert ['"hunter2 is not allowed"' in text for text in self._text_inputs(stream)] == [True]
        assert [error["message"] for error in self._guardrail_errors(client_ws)] == ["hunter2 is not allowed"]

    @pytest.mark.asyncio
    async def test_guardrail_that_crashes_ends_the_session_as_an_outage_without_forwarding_the_text(
        self, stub_aws_models: None
    ) -> None:
        guardrail: Final = CrashingGuardrail(
            "hunter2", guardrail_name="flaky", event_hook=GuardrailEventHooks.pre_call, default_on=True
        )
        stream: Final = SessionBoundBedrockStream()
        client_ws: Final = ConnectedClientWS([self._user_text(self.CLEAN_TEXT), self.RESPONSE_CREATE])
        logging_obj: Final = FakeLogging()

        async def open_stream() -> SessionBoundBedrockStream:
            return stream

        await asyncio.wait_for(
            BedrockRealtime()._run_session(
                client_ws,
                open_stream,
                self.MODEL,
                logging_obj,
                None,
                guardrails=BedrockRealtimeGuardrails(callbacks=lambda: (guardrail,)),
            ),
            timeout=2,
        )

        assert self.CLEAN_TEXT not in json.dumps(self._bedrock_events(stream))
        assert [event["error"] for event in self._client_events(client_ws) if event["type"] == "error"] == [
            {"type": "guardrail_error", "message": GUARDRAIL_UNAVAILABLE_MESSAGE}
        ]
        assert client_ws.closed
        assert logging_obj.model_call_details.get(REALTIME_SESSION_ENDED_ABNORMALLY_KEY) is True

    @pytest.mark.asyncio
    async def test_an_outage_on_a_session_update_nova_refuses_anyway_does_not_count_the_session_as_failed(
        self, stub_aws_models: None
    ) -> None:
        guardrail: Final = UnreachableOnWordGuardrail(
            "hunter2", guardrail_name="flaky", event_hook=GuardrailEventHooks.pre_call, default_on=True
        )
        late_update: Final = json.dumps(
            {"type": "session.update", "event_id": "evt_late", "session": {"instructions": self.BLOCKED_TEXT}}
        )
        stream: Final = SessionBoundBedrockStream()
        client_ws: Final = RealtimeClientWS(
            [self._user_text(self.CLEAN_TEXT), late_update, self._user_text(self.CLEAN_TEXT)]
        )
        logging_obj: Final = FakeLogging()

        async def open_stream() -> SessionBoundBedrockStream:
            return stream

        await asyncio.wait_for(
            BedrockRealtime()._run_session(
                client_ws,
                open_stream,
                self.MODEL,
                logging_obj,
                None,
                guardrails=BedrockRealtimeGuardrails(callbacks=lambda: (guardrail,)),
            ),
            timeout=2,
        )

        errors: Final = [event["error"] for event in self._client_events(client_ws) if event["type"] == "error"]
        assert [(error["code"], error["event_id"]) for error in errors] == [("session_update_not_applied", "evt_late")]
        assert self._text_inputs(stream) == [self.CLEAN_TEXT, self.CLEAN_TEXT]
        assert REALTIME_SESSION_ENDED_ABNORMALLY_KEY not in logging_obj.model_call_details

    @pytest.mark.asyncio
    async def test_blocked_tool_output_is_replaced_and_answered_by_the_model_itself(
        self, stub_aws_models: None
    ) -> None:
        tool_output: Final = json.dumps(
            {
                "type": "conversation.item.create",
                "item": {"type": "function_call_output", "call_id": "tool_1", "output": self.BLOCKED_TEXT},
            }
        )

        stream, client_ws = await self._forward_client([tool_output, self.RESPONSE_CREATE], self._guardrail())

        events: Final = self._bedrock_events(stream)
        assert "hunter2" not in json.dumps(events)
        tool_result_index: Final = next(i for i, event in enumerate(events) if "toolResult" in event)
        assert events[tool_result_index]["toolResult"]["content"] == BLOCKED_TOOL_OUTPUT
        tool_starts: Final = [
            event["contentStart"] for event in events if event.get("contentStart", {}).get("type") == "TOOL"
        ]
        assert [start["toolResultInputConfiguration"]["toolUseId"] for start in tool_starts] == ["tool_1"]
        assert self._text_inputs(stream) == []
        assert [error["message"] for error in self._guardrail_errors(client_ws)] == [self.VIOLATION]
        assert any("audioInput" in event for event in events[tool_result_index:]), "the client's response.create runs"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("event_hook", "default_on"),
        [
            (GuardrailEventHooks.pre_call, False),
            (GuardrailEventHooks.post_call, True),
            (GuardrailEventHooks.realtime_input_transcription, True),
        ],
        ids=["not-default-on", "post-call-hook", "transcription-hook"],
    )
    async def test_guardrail_that_does_not_apply_to_typed_text_changes_nothing(
        self, stub_aws_models: None, event_hook: GuardrailEventHooks, default_on: bool
    ) -> None:
        guardrail: Final = self._guardrail(event_hook=event_hook, default_on=default_on)

        stream, client_ws = await self._forward_client([self._user_text(self.BLOCKED_TEXT)], guardrail)

        assert self._text_inputs(stream) == [self.BLOCKED_TEXT]
        assert client_ws.sent_to_client == []
        assert guardrail.checked == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("guardrail_kwargs", "blocked_messages"),
        [({"on_violation": "end_session"}, 1), ({"end_session_after_n_fails": 2}, 2)],
        ids=["on-violation-end-session", "after-two-fails"],
    )
    async def test_end_session_guardrail_closes_the_session(
        self, stub_aws_models: None, guardrail_kwargs: SessionEndOptions, blocked_messages: int
    ) -> None:
        messages: Final = [self._user_text(self.BLOCKED_TEXT)] * blocked_messages + [self._user_text(self.CLEAN_TEXT)]

        stream, client_ws = await self._forward_client(
            messages, self._guardrail(**guardrail_kwargs), client_ws_type=ConnectedClientWS
        )

        assert client_ws.closed
        assert len(self._guardrail_errors(client_ws)) == blocked_messages
        assert self.CLEAN_TEXT not in self._text_inputs(stream)
        assert sum(self.VIOLATION in text for text in self._text_inputs(stream)) == blocked_messages - 1
        assert stream.input_stream.closed

    @pytest.mark.asyncio
    @pytest.mark.parametrize("guardrail_kwargs", [{}, {"on_violation": "end_session"}], ids=["default", "end-session"])
    async def test_blocked_transcript_ends_the_session_before_its_answer_reaches_the_client(
        self, guardrail_kwargs: SessionEndOptions
    ) -> None:
        payloads: Final = (
            *self._user_transcript(self.BLOCKED_TEXT),
            *self._assistant_text("Your secret is safe with me"),
            *self._user_transcript(self.CLEAN_TEXT),
            *self._assistant_text("It is sunny"),
        )
        guardrail: Final = self._guardrail(
            event_hook=GuardrailEventHooks.realtime_input_transcription, **guardrail_kwargs
        )

        client_ws, _ = await self._forward_bedrock(payloads, guardrail)

        client_events: Final = self._client_events(client_ws)
        assert client_ws.closed
        assert not any(event["type"].startswith("response.") for event in client_events)
        assert [error["message"] for error in self._guardrail_errors(client_ws)] == [self.VIOLATION]
        assert guardrail.checked == [((self.BLOCKED_TEXT,), None)]

    @pytest.mark.asyncio
    async def test_a_guardrail_that_cannot_check_a_transcript_ends_the_session_before_its_answer(self) -> None:
        guardrail: Final = CrashingGuardrail(
            "hunter2",
            guardrail_name="flaky",
            event_hook=GuardrailEventHooks.realtime_input_transcription,
            default_on=True,
        )

        client_ws, _ = await self._forward_bedrock(
            (*self._user_transcript(self.CLEAN_TEXT), *self._assistant_text("It is sunny")), guardrail
        )

        client_events: Final = self._client_events(client_ws)
        assert client_ws.closed
        assert "It is sunny" not in json.dumps(client_events)
        assert [event["error"] for event in client_events if event["type"] == "error"] == [
            {"type": "guardrail_error", "message": GUARDRAIL_UNAVAILABLE_MESSAGE}
        ]

    @pytest.mark.asyncio
    async def test_blocked_transcript_answer_never_reaches_the_client_when_the_previous_answer_closes_late(
        self,
    ) -> None:
        earlier_answer: Final = self._assistant_text("Earlier answer")
        payloads: Final = (
            *earlier_answer[:2],
            *self._user_transcript(self.BLOCKED_TEXT),
            earlier_answer[2],
            *self._assistant_text("Your secret is safe with me"),
        )

        client_ws, _ = await self._forward_bedrock(
            payloads, self._guardrail(event_hook=GuardrailEventHooks.realtime_input_transcription)
        )

        client_events: Final = self._client_events(client_ws)
        assert "Your secret is safe with me" not in json.dumps(client_events)
        assert [event["delta"] for event in client_events if event["type"] == "response.text.delta"] == [
            "Earlier answer"
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("event_hook", "default_on", "client_audio_streamed"),
        [
            (GuardrailEventHooks.realtime_input_transcription, True, False),
            (GuardrailEventHooks.pre_call, True, True),
            (GuardrailEventHooks.realtime_input_transcription, False, True),
        ],
        ids=["typed-text-session", "pre-call-hook", "not-default-on"],
    )
    async def test_transcript_guardrail_that_does_not_apply_changes_nothing(
        self, event_hook: GuardrailEventHooks, default_on: bool, client_audio_streamed: bool
    ) -> None:
        guardrail: Final = self._guardrail(event_hook=event_hook, default_on=default_on)

        client_ws, _ = await self._forward_bedrock(
            (*self._user_transcript(self.BLOCKED_TEXT), *self._assistant_text("Your secret is safe with me")),
            guardrail,
            client_audio_streamed=client_audio_streamed,
        )

        client_events: Final = self._client_events(client_ws)
        assert [event["delta"] for event in client_events if event["type"] == "response.text.delta"] == [
            "Your secret is safe with me"
        ]
        assert self._guardrail_errors(client_ws) == []
        assert guardrail.checked == []

    @pytest.mark.asyncio
    async def test_session_ends_when_the_client_leaves_before_hearing_about_a_blocked_message(
        self, stub_aws_models: None
    ) -> None:
        stream, client_ws = await self._forward_client(
            [self._user_text(self.BLOCKED_TEXT), self._user_text(self.CLEAN_TEXT)],
            self._guardrail(),
            client_ws_type=GuardrailErrorUndeliveredClientWS,
        )

        assert self._text_inputs(stream) == []
        assert self._client_events(client_ws) == []

    @pytest.mark.asyncio
    async def test_answers_stop_when_the_client_leaves_before_hearing_about_a_blocked_transcript(self) -> None:
        guardrail: Final = self._guardrail(event_hook=GuardrailEventHooks.realtime_input_transcription)

        _, logged = await self._forward_bedrock(
            (*self._user_transcript(self.BLOCKED_TEXT), *self._assistant_text("Your secret is safe with me")),
            guardrail,
            client_ws_type=GuardrailErrorUndeliveredClientWS,
        )

        assert not any(event["type"].startswith("response.") for event in logged)

    @pytest.mark.asyncio
    async def test_proxy_request_guardrails_and_key_reach_the_bedrock_session(
        self, stub_aws_sdk_client: dict[str, object], static_key_boto3_session: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class ProxyLogging(FakeLogging):
            def update_from_kwargs(self, **kwargs: object) -> None:
                pass

        guardrail: Final = self._guardrail(default_on=False)
        monkeypatch.setattr(litellm, "callbacks", [guardrail])
        stream: Final = ScriptedBedrockStream([], receiver_type=DrainedThenOpenBedrockReceiver)
        stub_aws_sdk_client["streams"] = [stream]
        user_api_key_dict: Final = object()
        client_ws: Final = DisconnectingClientWS([self._user_text(self.BLOCKED_TEXT)])

        await asyncio.wait_for(
            realtime_main._arealtime.__wrapped__(
                model=f"bedrock/{self.MODEL}",
                websocket=client_ws,
                litellm_logging_obj=ProxyLogging(),
                aws_region_name="us-east-1",
                aws_access_key_id="k",
                aws_secret_access_key="s",
                user_api_key_dict=user_api_key_dict,
                metadata={"guardrails": ["no_secrets"]},
            ),
            timeout=1,
        )

        assert guardrail.checked == [((self.BLOCKED_TEXT,), user_api_key_dict)]
        assert "hunter2" not in json.dumps(self._bedrock_events(stream))
        assert [error["message"] for error in self._guardrail_errors(client_ws)] == [self.VIOLATION]

    @pytest.mark.asyncio
    async def test_a_key_that_opted_out_of_global_guardrails_is_not_screened(
        self, stub_aws_sdk_client: dict[str, object], static_key_boto3_session: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class ProxyLogging(FakeLogging):
            def update_from_kwargs(self, **kwargs: object) -> None:
                pass

        guardrail: Final = self._guardrail()
        monkeypatch.setattr(litellm, "callbacks", [guardrail])
        stream: Final = ScriptedBedrockStream([], receiver_type=DrainedThenOpenBedrockReceiver)
        stub_aws_sdk_client["streams"] = [stream]
        client_ws: Final = DisconnectingClientWS([self._user_text(self.BLOCKED_TEXT)])

        await asyncio.wait_for(
            realtime_main._arealtime.__wrapped__(
                model=f"bedrock/{self.MODEL}",
                websocket=client_ws,
                litellm_logging_obj=ProxyLogging(),
                aws_region_name="us-east-1",
                aws_access_key_id="k",
                aws_secret_access_key="s",
                metadata={"user_api_key_metadata": {"disable_global_guardrails": True}},
            ),
            timeout=1,
        )

        assert guardrail.checked == []
        assert self._guardrail_errors(client_ws) == []
        assert self.BLOCKED_TEXT in json.dumps(self._bedrock_events(stream))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


@dataclass(slots=True)
class _ScriptedTurnLimiter:
    check_error: Exception | None = None
    charges: tuple[int, ...] = ()

    async def enforce_token_limits_for_frame(
        self, user_api_key_dict: UserAPIKeyAuth, requested_model: str | None, call_type: str = ""
    ) -> None:
        if self.check_error is not None:
            raise self.check_error

    async def charge_realtime_turn_usage(
        self, user_api_key_dict: UserAPIKeyAuth, requested_model: str | None, usage: Usage
    ) -> None:
        self.charges = (*self.charges, usage.total_tokens)


_NOVA_SONIC: Final = "amazon.nova-sonic-v1:0"
_TURN_OPENING: Final = (
    json.dumps({"type": "session.update", "session": {"instructions": "You are helpful."}}),
    json.dumps(
        {
            "type": "conversation.item.create",
            "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
        }
    ),
)


def _bedrock_turn_limits(limiter: _ScriptedTurnLimiter) -> RealtimeTurnLimits:
    return RealtimeTurnLimits((limiter,), UserAPIKeyAuth(api_key="hashed-key"), _NOVA_SONIC)


class TestBedrockRealtimeTurnLimits:
    @pytest.mark.asyncio
    async def test_a_response_create_over_the_tpm_limit_is_answered_with_an_error_and_not_sent_to_bedrock(
        self, stub_aws_models
    ):
        over_limit: Final = _ScriptedTurnLimiter(
            check_error=RateLimitError(message="tpm limit reached", llm_provider="litellm_proxy", model=_NOVA_SONIC)
        )
        refused_stream: Final = FakeBedrockStream()
        refused_client: Final = DisconnectingClientWS([*_TURN_OPENING, json.dumps({"type": "response.create"})])
        without_create_stream: Final = FakeBedrockStream()

        await BedrockRealtime()._forward_client_to_bedrock(
            refused_client,
            refused_stream,
            BedrockRealtimeConfig(),
            _NOVA_SONIC,
            {},
            signals=SessionEndSignals(),
            turn_limits=_bedrock_turn_limits(over_limit),
        )
        await BedrockRealtime()._forward_client_to_bedrock(
            DisconnectingClientWS(list(_TURN_OPENING)),
            without_create_stream,
            BedrockRealtimeConfig(),
            _NOVA_SONIC,
            {},
            signals=SessionEndSignals(),
        )

        client_errors: Final = [
            event["error"] for event in map(json.loads, refused_client.sent_to_client) if event["type"] == "error"
        ]
        assert [error["type"] for error in client_errors] == ["rate_limit_exceeded"]
        assert _sent_event_names(refused_stream.input_stream) == _sent_event_names(without_create_stream.input_stream)

    @pytest.mark.asyncio
    async def test_a_response_create_with_instructions_is_still_refused_over_the_tpm_limit(
        self, stub_aws_models: None
    ) -> None:
        over_limit: Final = _ScriptedTurnLimiter(
            check_error=RateLimitError(message="tpm limit reached", llm_provider="litellm_proxy", model=_NOVA_SONIC)
        )
        guardrail: Final = MaskingGuardrail(
            "hunter2", guardrail_name="mask_secrets", event_hook=GuardrailEventHooks.pre_call, default_on=True
        )
        refused_stream: Final = FakeBedrockStream()
        refused_client: Final = DisconnectingClientWS(
            [*_TURN_OPENING, json.dumps({"type": "response.create", "response": {"instructions": "say hunter2"}})]
        )
        without_create_stream: Final = FakeBedrockStream()

        await BedrockRealtime()._forward_client_to_bedrock(
            refused_client,
            refused_stream,
            BedrockRealtimeConfig(),
            _NOVA_SONIC,
            {},
            signals=SessionEndSignals(),
            guardrails=BedrockRealtimeGuardrails(callbacks=lambda: (guardrail,)),
            turn_limits=_bedrock_turn_limits(over_limit),
        )
        await BedrockRealtime()._forward_client_to_bedrock(
            DisconnectingClientWS(list(_TURN_OPENING)),
            without_create_stream,
            BedrockRealtimeConfig(),
            _NOVA_SONIC,
            {},
            signals=SessionEndSignals(),
        )

        client_errors: Final = [
            event["error"] for event in map(json.loads, refused_client.sent_to_client) if event["type"] == "error"
        ]
        assert [error["type"] for error in client_errors] == ["rate_limit_exceeded"]
        assert _sent_event_names(refused_stream.input_stream) == _sent_event_names(without_create_stream.input_stream)

    @pytest.mark.asyncio
    async def test_a_response_create_under_the_tpm_limit_is_sent_to_bedrock(self, stub_aws_models):
        admitted_stream: Final = FakeBedrockStream()
        unlimited_stream: Final = FakeBedrockStream()
        frames: Final = [*_TURN_OPENING, json.dumps({"type": "response.create"})]

        await BedrockRealtime()._forward_client_to_bedrock(
            DisconnectingClientWS(frames),
            admitted_stream,
            BedrockRealtimeConfig(),
            _NOVA_SONIC,
            {},
            signals=SessionEndSignals(),
            turn_limits=_bedrock_turn_limits(_ScriptedTurnLimiter()),
        )
        await BedrockRealtime()._forward_client_to_bedrock(
            DisconnectingClientWS(frames),
            unlimited_stream,
            BedrockRealtimeConfig(),
            _NOVA_SONIC,
            {},
            signals=SessionEndSignals(),
        )

        assert _sent_event_names(admitted_stream.input_stream) == _sent_event_names(unlimited_stream.input_stream)

    @pytest.mark.asyncio
    async def test_each_bedrock_response_done_is_charged_before_the_client_receives_it(self):
        limiter: Final = _ScriptedTurnLimiter()
        stream: Final = ScriptedBedrockStream(
            [
                json.dumps({"event": {"contentStart": {"role": "ASSISTANT", "type": "TEXT"}}}),
                json.dumps({"event": {"textOutput": {"content": "Hi"}}}),
                json.dumps(
                    {"event": {"usageEvent": {"totalInputTokens": 40, "totalOutputTokens": 8, "totalTokens": 48}}}
                ),
                json.dumps({"event": {"contentEnd": {"stopReason": "END_TURN"}}}),
                json.dumps({"event": {"contentStart": {"role": "ASSISTANT", "type": "TEXT"}}}),
                json.dumps({"event": {"textOutput": {"content": "Again"}}}),
                json.dumps(
                    {"event": {"usageEvent": {"totalInputTokens": 100, "totalOutputTokens": 20, "totalTokens": 120}}}
                ),
                json.dumps({"event": {"contentEnd": {"stopReason": "END_TURN"}}}),
            ]
        )
        client_ws: Final = _ChargesWhenClientReceives(limiter)

        async for _ in BedrockRealtime()._forward_bedrock_to_client(
            stream,
            client_ws,
            BedrockRealtimeConfig(),
            _NOVA_SONIC,
            FakeLogging(),
            {},
            signals=_closing_input(),
            turn_limits=_bedrock_turn_limits(limiter),
        ):
            pass

        assert limiter.charges == (48, 72)
        assert client_ws.charges_seen_with_done == ((48,), (48, 72))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("client_audio_streamed", [True, False], ids=["audio_started", "text_started"])
    async def test_a_turn_bedrock_starts_over_the_limit_ends_the_session_before_its_output(
        self, client_audio_streamed: bool
    ) -> None:
        over_limit: Final = _ScriptedTurnLimiter(
            check_error=RateLimitError(message="tpm limit reached", llm_provider="litellm_proxy", model=_NOVA_SONIC)
        )
        config: Final = BedrockRealtimeConfig()
        config.client_audio_streamed = client_audio_streamed
        stream: Final = ScriptedBedrockStream(
            [
                json.dumps({"event": {"contentStart": {"role": "ASSISTANT", "type": "TEXT"}}}),
                json.dumps({"event": {"textOutput": {"content": "Hi"}}}),
            ]
        )
        client_ws: Final = RealtimeClientWS()

        async for _ in BedrockRealtime()._forward_bedrock_to_client(
            stream,
            client_ws,
            config,
            _NOVA_SONIC,
            FakeLogging(),
            {},
            signals=_closing_input(),
            turn_limits=_bedrock_turn_limits(over_limit),
        ):
            pass

        events: Final = [json.loads(message) for message in client_ws.sent_to_client]
        assert [event["error"]["type"] for event in events if event["type"] == "error"] == ["rate_limit_exceeded"]
        assert not any(event["type"].endswith(".delta") for event in events)
        assert client_ws.close_code == 1013

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "client_side_ends_during_close", [False, True], ids=["close_returns_at_once", "client_side_ends_during_close"]
    )
    async def test_a_turn_bedrock_starts_over_the_limit_is_charged_when_its_usage_arrives_after_the_client_left(
        self, stub_aws_models: None, client_side_ends_during_close: bool
    ) -> None:
        over_limit: Final = _ScriptedTurnLimiter(
            check_error=RateLimitError(message="tpm limit reached", llm_provider="litellm_proxy", model=_NOVA_SONIC)
        )
        input_stream: Final = SignallingInputStream()
        stream: Final = UsageAfterInputClosesStream(
            input_stream,
            UsageAfterInputClosesReceiver(
                (json.dumps({"event": {"contentStart": {"role": "ASSISTANT", "type": "TEXT"}}}),),
                (
                    json.dumps({"event": {"textOutput": {"content": "Hi"}}}),
                    json.dumps(
                        {"event": {"usageEvent": {"totalInputTokens": 40, "totalOutputTokens": 8, "totalTokens": 48}}}
                    ),
                    json.dumps({"event": {"contentEnd": {"stopReason": "END_TURN"}}}),
                ),
                input_stream.closed_event,
            ),
        )
        client_ws: Final = (
            ClientSideEndsDuringCloseWS(input_stream.closed_event)
            if client_side_ends_during_close
            else ConnectedClientWS([])
        )

        outcome: Final = await asyncio.wait_for(
            BedrockRealtime()._bridge(
                client_ws,
                stream,
                BedrockRealtimeConfig(),
                _NOVA_SONIC,
                {},
                FakeLogging(),
                None,
                turn_limits=_bedrock_turn_limits(over_limit),
            ),
            timeout=5,
        )

        assert over_limit.charges == (48,)
        assert "response.done" in [event["type"] for event in outcome.logged_events]
        sent: Final = [json.loads(message)["type"] for message in client_ws.sent_to_client]
        assert sent == ["error"]

    @pytest.mark.asyncio
    async def test_a_turn_bedrock_starts_over_the_limit_stops_waiting_for_its_usage_after_the_wait(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("litellm.llms.bedrock.realtime.handler.REALTIME_OVER_LIMIT_USAGE_WAIT_SECONDS", 0.01)
        over_limit: Final = _ScriptedTurnLimiter(
            check_error=RateLimitError(message="tpm limit reached", llm_provider="litellm_proxy", model=_NOVA_SONIC)
        )
        stream: Final = ScriptedBedrockStream(
            [json.dumps({"event": {"contentStart": {"role": "ASSISTANT", "type": "TEXT"}}})],
            receiver_type=DrainedThenOpenBedrockReceiver,
        )
        client_ws: Final = RealtimeClientWS()

        async def relay() -> None:
            async for _ in BedrockRealtime()._forward_bedrock_to_client(
                stream,
                client_ws,
                BedrockRealtimeConfig(),
                _NOVA_SONIC,
                FakeLogging(),
                {},
                signals=_closing_input(),
                turn_limits=_bedrock_turn_limits(over_limit),
            ):
                pass

        await asyncio.wait_for(relay(), timeout=5)

        assert client_ws.close_code == 1013

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("between_turns", "refusals_at_close"),
        [("nothing", 0), ("response_done", 1), ("passing_check", 1)],
        ids=["same_turn", "later_turn", "later_turn_after_a_passing_check"],
    )
    async def test_a_turn_bedrock_starts_after_a_refusal_is_refused_once_per_turn(
        self, stub_aws_models: None, between_turns: str, refusals_at_close: int
    ) -> None:
        over_tpm: Final = RateLimitError(message="tpm limit reached", llm_provider="litellm_proxy", model=_NOVA_SONIC)
        over_limit: Final = _ScriptedTurnLimiter(check_error=over_tpm)
        turn_limits: Final = _bedrock_turn_limits(over_limit)
        refused_client: Final = DisconnectingClientWS([*_TURN_OPENING, json.dumps({"type": "response.create"})])
        closed_client: Final = RealtimeClientWS()
        config: Final = BedrockRealtimeConfig()
        config.client_audio_streamed = False

        await BedrockRealtime()._forward_client_to_bedrock(
            refused_client,
            FakeBedrockStream(),
            BedrockRealtimeConfig(),
            _NOVA_SONIC,
            {},
            signals=SessionEndSignals(),
            turn_limits=turn_limits,
        )
        if between_turns == "response_done":
            await turn_limits.charge({"type": "response.done", "response": {"id": "resp_finished"}})
        if between_turns == "passing_check":
            over_limit.check_error = None
            assert await turn_limits.refusal() is None
            over_limit.check_error = over_tpm
        async for _ in BedrockRealtime()._forward_bedrock_to_client(
            ScriptedBedrockStream([json.dumps({"event": {"contentStart": {"role": "ASSISTANT", "type": "TEXT"}}})]),
            closed_client,
            config,
            _NOVA_SONIC,
            FakeLogging(),
            {},
            signals=_closing_input(),
            turn_limits=turn_limits,
        ):
            pass

        events_at_close: Final = [json.loads(message) for message in closed_client.sent_to_client]
        assert [event["type"] for event in events_at_close].count("error") == refusals_at_close
        assert closed_client.close_code == 1013

    @pytest.mark.asyncio
    async def test_a_guardrail_voice_reply_over_the_limit_is_not_sent_to_bedrock(self, stub_aws_models: None) -> None:
        over_limit: Final = _ScriptedTurnLimiter(
            check_error=RateLimitError(message="tpm limit reached", llm_provider="litellm_proxy", model=_NOVA_SONIC)
        )
        guardrail: Final = BlockedWordGuardrail(
            "hunter2", guardrail_name="no_secrets", event_hook=GuardrailEventHooks.pre_call, default_on=True
        )
        stream: Final = FakeBedrockStream()
        client_ws: Final = DisconnectingClientWS(
            [
                TestBedrockRealtimeGuardrails._user_text(TestBedrockRealtimeGuardrails.BLOCKED_TEXT),
                TestBedrockRealtimeGuardrails.RESPONSE_CREATE,
            ]
        )

        await BedrockRealtime()._forward_client_to_bedrock(
            client_ws,
            stream,
            BedrockRealtimeConfig(),
            _NOVA_SONIC,
            {},
            signals=SessionEndSignals(),
            guardrails=BedrockRealtimeGuardrails(callbacks=lambda: (guardrail,)),
            turn_limits=_bedrock_turn_limits(over_limit),
        )

        assert TestBedrockRealtimeGuardrails._text_inputs(stream) == []
        assert [
            event["error"]["type"] for event in map(json.loads, client_ws.sent_to_client) if event["type"] == "error"
        ].count("rate_limit_exceeded") == 1

    @pytest.mark.asyncio
    async def test_usage_bedrock_reports_after_the_final_turn_is_charged_at_session_close(
        self, stub_aws_models: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import litellm.llms.bedrock.realtime.handler as handler_module

        class SpendLogging(FakeLogging):
            async def dispatch_success_handlers(self, result=None, prefer_async_handlers=False, **kwargs):
                return None

        class ClosingLoggingWorker:
            def ensure_initialized_and_enqueue(self, coro):
                coro.close()

        monkeypatch.setattr(handler_module, "GLOBAL_LOGGING_WORKER", ClosingLoggingWorker())
        limiter: Final = _ScriptedTurnLimiter()
        stream: Final = SessionBoundBedrockStream(
            [
                json.dumps({"event": {"contentStart": {"role": "ASSISTANT", "type": "TEXT"}}}),
                json.dumps({"event": {"textOutput": {"content": "Hi"}}}),
                json.dumps(
                    {"event": {"usageEvent": {"totalInputTokens": 40, "totalOutputTokens": 8, "totalTokens": 48}}}
                ),
                json.dumps({"event": {"contentEnd": {"stopReason": "END_TURN"}}}),
                json.dumps(
                    {"event": {"usageEvent": {"totalInputTokens": 50, "totalOutputTokens": 10, "totalTokens": 60}}}
                ),
            ]
        )

        async def open_stream() -> SessionBoundBedrockStream:
            return stream

        await asyncio.wait_for(
            BedrockRealtime()._run_session(
                _DisconnectsAfterResponseDone([]),
                open_stream,
                _NOVA_SONIC,
                SpendLogging(),
                None,
                turn_limits=_bedrock_turn_limits(limiter),
            ),
            timeout=2,
        )

        assert limiter.charges == (48, 12)


class _DisconnectsAfterResponseDone(ConnectedClientWS):
    async def send_text(self, message):
        await super().send_text(message)
        if json.loads(message)["type"] == "response.done":
            self._closed_event.set()


class _ChargesWhenClientReceives(RealtimeClientWS):
    def __init__(self, limiter: _ScriptedTurnLimiter) -> None:
        super().__init__()
        self.limiter: Final = limiter
        self.charges_seen_with_done: tuple[tuple[int, ...], ...] = ()

    async def send_text(self, message):
        await super().send_text(message)
        if json.loads(message)["type"] == "response.done":
            self.charges_seen_with_done = (*self.charges_seen_with_done, self.limiter.charges)
