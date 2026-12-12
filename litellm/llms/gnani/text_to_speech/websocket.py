from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError

from litellm.litellm_core_utils.url_utils import ensure_api_route
from litellm.llms.gnani.text_to_speech.transformation import gnani_voice, speed_in_range

GNANI_TTS_WEBSOCKET_ROUTE: Final = "/gnani/api/v1/tts"
MAX_CLIENT_FRAME_BYTES: Final = 32768
MAX_PROVIDER_FRAME_BYTES: Final = 8 * 1024 * 1024
_JSON_OBJECT: Final = TypeAdapter(Mapping[str, JsonValue])


@dataclass(frozen=True, slots=True)
class ProtocolError:
    message: str
    status: int = 400

    def frame(self) -> str:
        return json.dumps({"type": "error", "message": self.message, "status": self.status})


class SynthesisRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    text: str = Field(min_length=1, max_length=2048)
    voice: str = Field(min_length=1)
    model: str | None = None
    language: str | None = None
    speed: float | str | None = None
    audio_config: Mapping[str, JsonValue] | None = None

    def upstream(self, model: str) -> Mapping[str, object]:
        return {
            **self.model_dump(exclude_unset=True, exclude={"model", "voice"}),
            "model": model.removeprefix("gnani/"),
            "voice": gnani_voice(model, self.voice),
        }


def synthesis_request(frame: str, alias: str, model: str) -> SynthesisRequest | ProtocolError:
    if len(frame.encode()) > MAX_CLIENT_FRAME_BYTES:
        return ProtocolError("Synthesis frame is too large")
    try:
        request: Final = SynthesisRequest.model_validate_json(frame)
    except ValidationError:
        return ProtocolError("Expected text (1 to 2048 characters), voice, and optional native synthesis parameters")
    if not request.text.strip() or not request.voice.strip():
        return ProtocolError("Text and voice must not be blank")
    if request.model is not None and request.model not in (alias, model, model.removeprefix("gnani/")):
        return ProtocolError("A WebSocket is bound to its configured model", 403)
    if isinstance(request.speed, float) and not speed_in_range(model, request.speed):
        return ProtocolError("Speed is outside the configured model's supported range")
    return request


def websocket_target(api_base: str | None) -> str | ProtocolError:
    try:
        base: Final = urlsplit(api_base or "https://api.vachana.ai")
    except ValueError:
        return ProtocolError("The configured Gnani API base is invalid", 503)
    if base.scheme not in ("http", "https", "ws", "wss") or not base.hostname:
        return ProtocolError("The configured Gnani API base is not an HTTP or WebSocket URL", 503)
    if any((base.username, base.password, base.query, base.fragment)):
        return ProtocolError("The configured Gnani API base must not contain credentials, a query, or a fragment", 503)
    scheme: Final = "wss" if base.scheme in ("https", "wss") else "ws"
    return ensure_api_route(urlunsplit((scheme, base.netloc, base.path, "", "")), "api/v1/tts")


@dataclass(frozen=True, slots=True)
class ProviderEvent:
    kind: Literal["start", "audio", "complete", "error"]
    frame: str
    index: int | None = None
    audio_bytes: int = 0
    chunk_complete: bool = False


def provider_event(frame: str | bytes, api_key: str) -> ProviderEvent | ProtocolError:
    if not isinstance(frame, str) or len(frame.encode()) > MAX_PROVIDER_FRAME_BYTES:
        return ProtocolError("Invalid Gnani response frame", 502)
    try:
        event: Final = _JSON_OBJECT.validate_json(frame)
    except ValidationError:
        return ProtocolError("Invalid Gnani response JSON", 502)
    kind: Final = event.get("type")
    if kind in ("start", "error"):
        return ProviderEvent(kind, frame.replace(api_key, "<redacted>"))
    data: Final = event.get("data")
    if kind == "complete" and data is None:
        return ProviderEvent("complete", frame.replace(api_key, "<redacted>"))
    if kind not in ("audio", "complete") or not isinstance(data, dict):
        return ProtocolError("Unexpected Gnani response event", 502)
    index: Final = data.get("chunk_index")
    encoded: Final = data.get("audio")
    if not isinstance(index, int) or isinstance(index, bool):
        return ProtocolError("Invalid Gnani audio chunk", 502)
    if index < 0 or not isinstance(encoded, str):
        return ProtocolError("Invalid Gnani audio chunk", 502)
    if kind == "complete":
        if encoded or data.get("is_final") is not True:
            return ProtocolError("Invalid Gnani completion event", 502)
        return ProviderEvent("complete", frame.replace(api_key, "<redacted>"), index=index, chunk_complete=True)
    try:
        decoded: Final = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        return ProtocolError("Invalid Gnani audio encoding", 502)
    if not decoded:
        return ProtocolError("Empty Gnani audio chunk", 502)
    return ProviderEvent("audio", frame.replace(api_key, "<redacted>"), index=index, audio_bytes=len(decoded))


class SynthesisState:
    def __init__(self) -> None:
        self.sent = False
        self.failure: ProtocolError | None = None
        self.started = False
        self.last_index: int | None = None
        self.audio_bytes = 0
        self.chunks = 0
        self.final_chunk: str | None = None
        self.finished = False
        self.refused = False

    def dispatched(self) -> None:
        self.sent = True

    def fail(self, failure: ProtocolError) -> None:
        self.failure = failure

    def receive(self, event: ProviderEvent) -> ProtocolError | None:
        if self.finished:
            return ProtocolError("Gnani sent an event after completion", 502)
        if event.kind == "error":
            self.failure = ProtocolError("Gnani refused synthesis", 400)
            self.finished = True
            self.refused = self.audio_bytes == 0
            return None
        if event.kind == "start":
            if self.started:
                return ProtocolError("Gnani started the synthesis more than once", 502)
            self.started = True
            return None
        if not self.started:
            return ProtocolError("Gnani sent audio or completion before starting synthesis", 502)
        if event.kind == "audio":
            if self.final_chunk is not None or event.index is None:
                return ProtocolError("Gnani sent audio after its final chunk", 502)
            if self.last_index is not None and event.index != self.last_index + 1:
                return ProtocolError("Gnani audio chunks arrived out of order", 502)
            self.last_index = event.index
            self.chunks += 1
            self.audio_bytes += event.audio_bytes
            return None
        if not self.audio_bytes:
            return ProtocolError("Gnani completed synthesis without audio", 502)
        if event.chunk_complete:
            if event.index is None or event.index <= (self.last_index or 0):
                return ProtocolError("Invalid Gnani final chunk index", 502)
            if self.final_chunk is not None and self.final_chunk != event.frame:
                return ProtocolError("Gnani sent conflicting final chunks", 502)
            self.final_chunk = event.frame
            return None
        self.finished = True
        return None
