import json
from collections.abc import Callable
from time import monotonic
from typing import Final

from pydantic import JsonValue, SecretStr, TypeAdapter

from litellm.types.passthrough_endpoints.pass_through_endpoints import WebSocketSessionUsage
from litellm.utils import ModelInfoLookupMiss, lookup_model_info_for_registration

SONIOX_REALTIME_MODEL: Final = "stt-rt-v5"
SONIOX_REALTIME_REGISTRY_KEY: Final = f"soniox/{SONIOX_REALTIME_MODEL}"
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])


def soniox_realtime_second_rate() -> float | None:
    info: Final = lookup_model_info_for_registration(SONIOX_REALTIME_REGISTRY_KEY, "soniox")
    if isinstance(info, ModelInfoLookupMiss) or info["key"] != SONIOX_REALTIME_REGISTRY_KEY:
        return None
    return info.get("input_cost_per_second")


class SonioxPassthroughSession:
    def __init__(
        self,
        config: str,
        api_key: str,
        rate: float,
        *,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        fields: Final = _JSON_OBJECT.validate_json(config)
        if fields.get("model") != SONIOX_REALTIME_MODEL:
            raise ValueError(f"Soniox configuration must use {SONIOX_REALTIME_MODEL}")
        self.initial_message: Final = SecretStr(json.dumps({**fields, "api_key": api_key}))
        self._clock: Final = clock
        self._rate: Final = rate
        self._started: float | None = None
        self._ended: float | None = None
        self._processed_ms: int = 0

    def sent(self, frame: str | bytes) -> None:
        if frame in ("", b""):
            if self._ended is None:
                self._ended = self._clock()
        elif isinstance(frame, bytes) and self._started is None and self._ended is None:
            self._started = self._clock()

    def received(self, frame: str | bytes) -> None:
        if not isinstance(frame, str):
            return
        try:
            message: Final = _JSON_OBJECT.validate_json(frame)
        except (ValueError, RecursionError):
            return
        duration: Final = message.get("total_audio_proc_ms")
        if type(duration) is int:
            self._processed_ms = max(self._processed_ms, duration)

    def usage(self) -> WebSocketSessionUsage:
        end: Final = self._ended if self._ended is not None else self._clock()
        elapsed: Final = 0.0 if self._started is None else end - self._started
        seconds: Final = self._processed_ms / 1000 if self._processed_ms else elapsed
        return WebSocketSessionUsage(
            model=SONIOX_REALTIME_REGISTRY_KEY,
            custom_llm_provider="soniox",
            response_cost=seconds * self._rate,
        )
