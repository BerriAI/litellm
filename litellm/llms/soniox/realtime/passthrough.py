import json
from collections.abc import Callable
from math import isfinite
from time import monotonic
from typing import Final

from pydantic import JsonValue, SecretStr, TypeAdapter
from websockets.exceptions import InvalidURI
from websockets.uri import parse_uri

from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.llms.soniox.realtime.transformation import build_soniox_realtime_url
from litellm.types.passthrough_endpoints.pass_through_endpoints import WebSocketSessionUsage
from litellm.utils import catalog_with_runtime_registrations

SONIOX_REALTIME_MODEL: Final = "stt-rt-v5"
SONIOX_REALTIME_REGISTRY_KEY: Final = f"soniox/{SONIOX_REALTIME_MODEL}"
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])


def soniox_passthrough_url(api_base: str | None) -> str:
    target: Final = build_soniox_realtime_url(api_base)
    try:
        parsed: Final = parse_uri(target)
    except (InvalidURI, ValueError):
        raise ValueError("Soniox passthrough requires a valid TLS or loopback WebSocket URL") from None
    if not parsed.secure and parsed.host not in {"127.0.0.1", "::1"}:
        raise ValueError("Soniox passthrough requires a TLS or loopback WebSocket URL")
    return target


def soniox_realtime_second_rate(model: str, deployment_rate: object = None) -> float | None:
    if not model.startswith("soniox/") or model.endswith("/*"):
        return None
    original: Final = GetModelCostMap.loaded_model_cost_map().get(model, {})
    # Only catalog and operator registrations are shared across deployments.
    registered: Final = catalog_with_runtime_registrations().get(model, original)
    endpoints: Final = original.get("supported_endpoints", registered.get("supported_endpoints"))
    if not isinstance(endpoints, (list, tuple)) or "/v1/realtime" not in endpoints:
        return None
    rate: Final = (
        deployment_rate
        if deployment_rate is not None
        else registered.get("input_cost_per_second", original.get("input_cost_per_second"))
    )
    if not isinstance(rate, (int, float)) or isinstance(rate, bool):
        return None
    return float(rate) if rate > 0 and isfinite(rate) else None


def soniox_realtime_deprecation_date(model: str) -> str:
    entry: Final = GetModelCostMap.loaded_model_cost_map().get(model, {})
    deprecation_date: Final = entry.get("deprecation_date")
    return deprecation_date if isinstance(deprecation_date, str) else ""


class SonioxPassthroughSession:
    def __init__(
        self,
        config: str,
        api_key: str,
        rate: float,
        *,
        model: str = SONIOX_REALTIME_REGISTRY_KEY,
        clock: Callable[[], float] = monotonic,
        max_client_message_bytes: int | None = None,
        deadline: float | None = None,
    ) -> None:
        fields: Final = _JSON_OBJECT.validate_json(config)
        if "type" in fields:
            raise ValueError("The first Soniox frame must be a transcription configuration")
        if fields.get("model") != model.removeprefix("soniox/"):
            raise ValueError("Soniox setup model does not match the authorized deployment")
        if fields.get("context") not in (None, "", {}) or fields.get("translation") is not None:
            raise ValueError("Soniox bills custom context and translation separately from stream time")
        agent_text_input: Final = fields.get("enable_agent_text_input")
        if agent_text_input is not None and agent_text_input is not False:
            raise ValueError("Soniox bills agent text separately from stream time")
        reconnect: Final = fields.get("enable_reconnect")
        if reconnect is not None and reconnect is not False:
            raise ValueError("Soniox stream reconnect is unsupported by this proxy route")
        setup: Final = {
            key: value for key, value in fields.items() if key != "api_key" and (key != "context" or value != "")
        }
        self.initial_message: Final = SecretStr(json.dumps(setup))
        self.upstream_authorization: Final = SecretStr(f"Bearer {api_key}")
        self.max_client_message_bytes: Final = max_client_message_bytes
        self.deadline: Final = deadline
        self._clock: Final = clock
        self._rate: Final = rate
        self._model: Final = model
        self._started: float | None = None
        self._ended: float | None = None
        self._processed_ms: int = 0
        self._provider_error: int | None = None
        self._finished = False

    @property
    def provider_error(self) -> int | None:
        return self._provider_error

    @property
    def finished(self) -> bool:
        return self._finished

    def started(self) -> None:
        # Soniox usage starts at the configuration message, even if audio arrives later.
        self._started = self._clock()

    def stopped(self) -> None:
        if self._ended is None:
            self._ended = self._clock()

    def received(self, frame: str | bytes) -> None:
        if self._finished or self._provider_error is not None or not isinstance(frame, str):
            return
        try:
            message: Final = _JSON_OBJECT.validate_json(frame)
        except (ValueError, RecursionError):
            return
        processed_ms: Final = message.get("total_audio_proc_ms")
        if type(processed_ms) is int and processed_ms > self._processed_ms:
            self._processed_ms = processed_ms
        error_code: Final = message.get("error_code")
        if type(error_code) is int and error_code != 0:
            self._provider_error = error_code if 400 <= error_code < 600 else 502
        # Soniox marks completed streams before it closes the WebSocket transport.
        self._finished = message.get("finished") is True and self._provider_error is None
        if self._finished or self._provider_error is not None:
            self.stopped()

    def usage(self) -> WebSocketSessionUsage:
        started: Final = self._started
        ended: Final = self._ended
        elapsed: Final = 0.0 if started is None else (ended if ended is not None else self._clock()) - started
        seconds: Final = max(elapsed, self._processed_ms / 1000)
        return WebSocketSessionUsage(
            model=self._model,
            custom_llm_provider="soniox",
            response_cost=seconds * self._rate,
        )
