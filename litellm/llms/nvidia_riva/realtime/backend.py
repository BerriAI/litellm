import asyncio
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from types import TracebackType
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeAlias

from google.protobuf.json_format import MessageToDict
from google.protobuf.message import Message
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter
from typing_extensions import ReadOnly, Self, TypedDict

from litellm import verbose_logger
from litellm.llms.base_llm.realtime.transcription_protocol import RealtimeTranscriptionProtocolError
from litellm.llms.nvidia_riva.common_utils import grpc_error_to_litellm_exception

if TYPE_CHECKING:
    import grpc.aio


class NvidiaRivaRealtimeProtocolError(RealtimeTranscriptionProtocolError):
    pass


class RecognitionSettings(TypedDict):
    language_code: ReadOnly[str]
    sample_rate_hertz: ReadOnly[int]
    audio_channel_count: ReadOnly[int]
    enable_automatic_punctuation: ReadOnly[bool]
    profanity_filter: ReadOnly[bool]
    verbatim_transcripts: ReadOnly[bool]
    model: ReadOnly[str]
    endpointing_config: ReadOnly[Mapping[str, JsonValue] | None]


class _Frame(BaseModel):
    model_config = ConfigDict(frozen=True)


class StartFrame(_Frame):
    riva: Literal["start"] = "start"
    config: RecognitionSettings


class CommitFrame(_Frame):
    riva: Literal["commit"] = "commit"


class ClearFrame(_Frame):
    riva: Literal["clear"] = "clear"


class TextFrame(_Frame):
    riva: Literal["interim", "final"]
    text: str


class TurnDoneFrame(_Frame):
    riva: Literal["turn_done"] = "turn_done"
    seconds: float
    discarded: bool = False


class ErrorFrame(_Frame):
    riva: Literal["error"] = "error"
    status: int
    message: str


Frame: TypeAlias = Annotated[
    StartFrame | CommitFrame | ClearFrame | TextFrame | TurnDoneFrame | ErrorFrame,
    Field(discriminator="riva"),
]
_FRAMES: Final[TypeAdapter[Frame]] = TypeAdapter(Frame)


def encode_frame(frame: _Frame) -> str:
    return frame.model_dump_json()


def decode_frame(payload: str | bytes) -> Frame:
    return _FRAMES.validate_json(payload)


class _Alternative(TypedDict, total=False):
    transcript: ReadOnly[str]


class _Result(TypedDict, total=False):
    alternatives: ReadOnly[Sequence[_Alternative]]
    is_final: ReadOnly[bool]


class _Response(TypedDict, total=False):
    results: ReadOnly[Sequence[_Result]]


_RESPONSE: Final[TypeAdapter[_Response]] = TypeAdapter(_Response)


def response_text_frames(response: Message) -> tuple[TextFrame, ...]:
    parsed: Final = _RESPONSE.validate_python(MessageToDict(response, preserving_proto_field_name=True))
    return tuple(
        TextFrame(
            riva="final" if result.get("is_final", False) else "interim",
            text=alternatives[0].get("transcript", "").strip(),
        )
        for result in parsed.get("results", [])
        if (alternatives := result.get("alternatives", []))
    )


def open_aio_channel(target: str, use_ssl: bool) -> "grpc.aio.Channel":
    import grpc

    if use_ssl:
        return grpc.aio.secure_channel(target, grpc.ssl_channel_credentials())
    return grpc.aio.insecure_channel(target)


class _Turn:
    def __init__(self, sample_rate: int) -> None:
        self.audio: Final[asyncio.Queue[bytes | None]] = asyncio.Queue()
        self.sample_rate: Final = sample_rate
        self.samples: int = 0
        self.discarded: bool = False


class NvidiaRivaRealtimeBackend:
    def __init__(
        self,
        target: str,
        *,
        use_ssl: bool,
        metadata: tuple[tuple[str, str], ...],
        open_channel: Callable[[str, bool], "grpc.aio.Channel"] = open_aio_channel,
    ) -> None:
        self._target: Final = target
        self._use_ssl: Final = use_ssl
        self._metadata: Final = metadata
        self._open_channel: Final = open_channel
        self._frames: Final[asyncio.Queue[str]] = asyncio.Queue()
        self._channel: grpc.aio.Channel | None = None
        self._settings: RecognitionSettings | None = None
        self._turn: _Turn | None = None
        self._turn_reader: asyncio.Task[None] | None = None
        self._readers: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: tracks the running per-turn readers

    async def __aenter__(self) -> Self:
        self._channel = self._open_channel(self._target, self._use_ssl)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.close()

    async def send(self, message: str | bytes) -> None:
        if isinstance(message, bytes):
            await self._audio(message)
            return
        frame: Final = decode_frame(message)
        if isinstance(frame, StartFrame):
            self._settings = frame.config
        elif isinstance(frame, CommitFrame):
            self._commit_turn()
        elif isinstance(frame, ClearFrame):
            self._clear_turn()
        else:
            verbose_logger.debug("NVIDIA Riva realtime: ignoring backend-bound frame %s", frame.riva)

    async def recv(self, decode: bool | None = None) -> str:
        return await self._frames.get()

    async def close(self) -> None:
        turn: Final = self._turn
        if turn is not None:
            turn.discarded = True
            turn.audio.put_nowait(None)
        for reader in tuple(self._readers):
            _ = reader.cancel()
        _ = await asyncio.gather(*self._readers, return_exceptions=True)
        channel: Final = self._channel
        self._channel = None
        if channel is not None:
            await channel.close()

    async def _audio(self, pcm: bytes) -> None:
        turn: Final = self._turn or self._start_turn()
        turn.samples += len(pcm) // 2
        await turn.audio.put(pcm)

    def _start_turn(self) -> _Turn:
        settings: Final = self._settings
        if settings is None:
            raise NvidiaRivaRealtimeProtocolError("Riva stream started before its recognition settings")
        turn: Final = _Turn(settings["sample_rate_hertz"])
        reader: Final = asyncio.create_task(self._read(turn, settings))
        self._readers.add(reader)
        reader.add_done_callback(self._readers.discard)
        self._turn, self._turn_reader = turn, reader
        return turn

    def _commit_turn(self) -> None:
        turn: Final = self._turn
        self._turn, self._turn_reader = None, None
        if turn is not None:
            turn.audio.put_nowait(None)

    def _clear_turn(self) -> None:
        turn: Final = self._turn
        reader: Final = self._turn_reader
        self._turn, self._turn_reader = None, None
        if turn is not None:
            turn.discarded = True
            turn.audio.put_nowait(None)
        if reader is not None:
            _ = reader.cancel()
        self._frames.put_nowait(encode_frame(TurnDoneFrame(seconds=0.0, discarded=True)))

    def _abandon(self, turn: _Turn) -> None:
        turn.audio.put_nowait(None)
        if self._turn is turn:
            self._turn, self._turn_reader = None, None

    async def _requests(self, turn: _Turn, settings: RecognitionSettings) -> AsyncIterator[Message]:
        from litellm.llms.nvidia_riva.audio_transcription import riva_asr_schema as schema
        from litellm.llms.nvidia_riva.audio_transcription import riva_grpc

        yield schema.StreamingRecognizeRequest(
            streaming_config=schema.StreamingRecognitionConfig(
                config=riva_grpc.recognition_config(settings), interim_results=True
            )
        )
        while (chunk := await turn.audio.get()) is not None:
            yield schema.StreamingRecognizeRequest(audio_content=chunk)

    async def _read(self, turn: _Turn, settings: RecognitionSettings) -> None:
        from litellm.llms.nvidia_riva.audio_transcription import riva_asr_schema as schema

        channel: Final = self._channel
        if channel is None:
            raise NvidiaRivaRealtimeProtocolError("Riva backend used outside its async context")
        rpc: Final = channel.stream_stream(
            schema.STREAMING_RECOGNIZE_METHOD,
            request_serializer=schema.StreamingRecognizeRequest.SerializeToString,
            response_deserializer=schema.StreamingRecognizeResponse.FromString,
        )
        call: Final = rpc(self._requests(turn, settings), metadata=self._metadata or None)
        try:
            async for response in call:
                for text_frame in response_text_frames(response):
                    await self._frames.put(encode_frame(text_frame))
        except asyncio.CancelledError:
            _ = call.cancel()
            raise
        except Exception as e:  # noqa: BLE001  # surfaced to the client as an error event so recv() never hangs
            self._abandon(turn)
            _ = call.cancel()
            error: Final = grpc_error_to_litellm_exception(e)
            await self._frames.put(encode_frame(ErrorFrame(status=error.status_code, message=str(error.message))))
            return
        if not turn.discarded:
            seconds: Final = round(turn.samples / turn.sample_rate, 3)
            await self._frames.put(encode_frame(TurnDoneFrame(seconds=seconds)))
