from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path

import grpc
import pytest_asyncio

from litellm.llms.nvidia_riva.audio_transcription import riva_asr_schema as schema


@dataclass
class FakeRiva:
    words: tuple[str, ...] = ("hello", "riva", "streaming")
    final_every: int = 0
    silent: bool = False
    fail_with: grpc.StatusCode | None = None
    configs: list[object] = field(default_factory=list)
    audio: list[bytes] = field(default_factory=list)
    metadata: list[tuple[tuple[str, str], ...]] = field(default_factory=list)

    async def streaming_recognize(
        self, requests: AsyncIterator[object], context: grpc.aio.ServicerContext[object, object]
    ) -> AsyncIterator[object]:
        self.metadata.append(tuple((item.key, item.value) for item in context.invocation_metadata() or ()))
        segment: list[str] = []
        heard = 0
        async for request in requests:
            if request.HasField("streaming_config"):
                self.configs.append(request.streaming_config)
                if self.fail_with is not None:
                    await context.abort(self.fail_with, "riva is down")
                continue
            self.audio.append(request.audio_content)
            if self.silent:
                continue
            segment.append(self.words[heard % len(self.words)])
            heard += 1
            if self.final_every and len(segment) == self.final_every:
                yield _result(segment, is_final=True)
                segment = []
            else:
                yield _result(segment, is_final=False)
        if segment:
            yield _result(segment, is_final=True)


def _result(words: list[str], *, is_final: bool) -> object:
    text = " ".join(words)
    transcript = text[:1].upper() + text[1:] + "." if is_final else text
    return schema.StreamingRecognizeResponse(results=[{"alternatives": [{"transcript": transcript}], "is_final": is_final}])


@dataclass
class RivaServer:
    fake: FakeRiva
    target: str


@pytest_asyncio.fixture(loop_scope="function")
async def riva(socket_path: Path) -> AsyncIterator[RivaServer]:
    fake = FakeRiva()
    server = grpc.aio.server()
    server.add_generic_rpc_handlers(
        (
            grpc.method_handlers_generic_handler(
                "nvidia.riva.asr.RivaSpeechRecognition",
                {
                    "StreamingRecognize": grpc.stream_stream_rpc_method_handler(
                        fake.streaming_recognize,
                        request_deserializer=schema.StreamingRecognizeRequest.FromString,
                        response_serializer=schema.StreamingRecognizeResponse.SerializeToString,
                    )
                },
            ),
        )
    )
    target = f"unix:{socket_path}"
    server.add_insecure_port(target)
    await server.start()
    try:
        yield RivaServer(fake=fake, target=target)
    finally:
        await server.stop(None)
