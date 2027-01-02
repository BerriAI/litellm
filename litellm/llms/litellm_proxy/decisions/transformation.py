import asyncio
import hashlib
import json
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, replace
from enum import Enum
from itertools import chain, pairwise, repeat
from types import MappingProxyType
from typing import Final, Protocol, TypeVar

import httpx2 as httpx
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.decisions.transformation import (
    BaseDecisionsConfig,
    input_images,
    kept_image_positions,
    systemone_image,
)
from litellm.llms.bivia.decisions.transformation import BiviaDecisionsConfig
from litellm.llms.custom_httpx.http_handler import HTTPResponseLimitError
from litellm.llms.openai.decisions.transformation import (
    OpenAIDecisionsConfig,
    ir_to_openai_request,
    openai_response_to_ir,
)
from litellm.llms.parallel_ai.decisions.transformation import ParallelAIDecisionsConfig
from litellm.types.decisions import (
    DecisionsAudio,
    DecisionsDocument,
    DecisionsIRMessages,
    DecisionsIRRequest,
    DecisionsIRResponse,
    DecisionsVideo,
    OpenAIDecisionContentPart,
    OpenAIDecisionInputImage,
    OpenAIDecisionResponse,
    UnsupportedDecisionsRequest,
)

_RESPONSE_ADAPTER: Final[TypeAdapter[OpenAIDecisionResponse]] = TypeAdapter(OpenAIDecisionResponse)
_COST_ADAPTER: Final[TypeAdapter[float]] = TypeAdapter(float)
_LIVENESS_ADAPTER: Final[TypeAdapter[str]] = TypeAdapter(str)
_COST_HEADER: Final = "x-litellm-response-cost"
_DROPPED_IMAGE_PART: Final = OpenAIDecisionInputImage(type="input_image", image_url="")
_LIVENESS_PATH: Final = "/health/liveliness"
_LIVENESS_ANSWER: Final = "I'm alive!"
_LIVENESS_MAX_BYTES: Final = 1024
_LIVENESS_DEADLINE_SECONDS: Final = 2.0
_ANSWERED_FRESH_SECONDS: Final = 300
_UNANSWERED_FRESH_SECONDS: Final = 60
_REMEMBERED_SECONDS: Final = 86400
_NO_SUCH_ROUTE_STATUSES: Final = frozenset({404, 405, 410})
_SHARE_OF_CALL_TIMEOUT: Final = 0.25
_DROP_PARAMS: Final = "drop_params"
_PER_REQUEST_HEADERS: Final = frozenset({"traceparent", "tracestate", "baggage", "x-request-id"})
_ERROR_STATUS_FLOOR: Final = 400
_BAD_REQUEST_STATUS: Final = 400
_LITELLM_DROP_PARAMS_HINT: Final = "litellm.drop_params"
_RELAYED_BY_LITELLM: Final = "litellm."
_Slotted = TypeVar("_Slotted")


class _NextHop(Enum):
    LITELLM_PROXY = "litellm_proxy"
    OTHER_SERVER = "other_server"
    UNANSWERED = "unanswered"


@dataclass(frozen=True, slots=True)
class _Remembered:
    next_hop: _NextHop
    fresh_until: float

    def is_litellm_proxy(self) -> bool:
        return self.next_hop is _NextHop.LITELLM_PROXY


@dataclass(frozen=True, slots=True)
class _CheckInFlight:
    future: "Future[bool]"


class _AnswerCache(Protocol):
    def get_cache(self, key: str) -> object: ...

    def set_cache(self, key: str, value: _Remembered, *, ttl: float) -> None: ...


class _CheckCache(Protocol):
    def get_cache(self, key: str) -> object: ...

    def set_cache(self, key: str, value: _CheckInFlight, *, ttl: float) -> None: ...


class _RefusalCache(Protocol):
    def get_cache(self, key: str) -> object: ...

    def set_cache(self, key: str, value: bool, *, ttl: float) -> None: ...


_NEXT_HOPS: Final[_AnswerCache] = InMemoryCache(max_size_in_memory=1000, default_ttl=_REMEMBERED_SECONDS)
_CHECKS_IN_FLIGHT: Final[_CheckCache] = InMemoryCache(max_size_in_memory=1000, default_ttl=_REMEMBERED_SECONDS)
_REFUSALS: Final[_RefusalCache] = InMemoryCache(max_size_in_memory=1000, default_ttl=_ANSWERED_FRESH_SECONDS)
_LIVENESS_CHECKS: Final = ThreadPoolExecutor(max_workers=4, thread_name_prefix="litellm-proxy-liveness")
_STARTING_A_CHECK: Final = threading.Lock()


def _wire_clip(clip: DecisionsAudio | DecisionsVideo | DecisionsDocument) -> str | Mapping[str, str]:
    return clip if isinstance(clip, str) else {"content_type": clip.content_type, "base64": clip.base64}


def _media_fields(request: DecisionsIRRequest) -> Mapping[str, object]:
    return {
        **({"audio": tuple(_wire_clip(clip) for clip in request.audio)} if request.audio else {}),
        **({"videos": tuple(_wire_clip(clip) for clip in request.videos)} if request.videos else {}),
        **({"documents": tuple(_wire_clip(doc) for doc in request.documents)} if request.documents else {}),
    }


def _drop_params_field(request: DecisionsIRRequest) -> Mapping[str, bool]:
    return {"drop_params": True} if request.drop_params else {}


def _keeps_dropped_image_positions(request: DecisionsIRRequest) -> bool:
    return request.drop_params and bool(request.dropped_image_positions) and bool(input_images(request.input))


def _dropped_images_around_each_kept_image(request: DecisionsIRRequest) -> tuple[tuple[int, int], ...]:
    kept: Final = kept_image_positions(request)
    total: Final = len(kept) + len(request.dropped_image_positions)
    before: Final = (later - earlier - 1 for earlier, later in pairwise((0, *kept)))
    after: Final = (*repeat(0, len(kept) - 1), total - kept[-1])
    return tuple(zip(before, after, strict=True))


def _with_dropped_slots(item: _Slotted, dropped_around: tuple[int, int], slot: _Slotted) -> tuple[_Slotted, ...]:
    before, after = dropped_around
    return (*repeat(slot, before), item, *repeat(slot, after))


def _images_keeping_dropped_positions(request: DecisionsIRRequest) -> Mapping[str, object]:
    if not _keeps_dropped_image_positions(request):
        return {}
    images: Final = zip(input_images(request.input), _dropped_images_around_each_kept_image(request), strict=True)
    slotted: Final[Iterator[str | Mapping[str, object] | None]] = chain.from_iterable(
        _with_dropped_slots(systemone_image(image), dropped_around, None) for image, dropped_around in images
    )
    return {"images": tuple(slotted)}


def _parts_keeping_dropped_positions(
    parts: Sequence[OpenAIDecisionContentPart], dropped_around: Iterator[tuple[int, int]]
) -> tuple[OpenAIDecisionContentPart, ...]:
    return tuple(
        chain.from_iterable(
            _with_dropped_slots(part, next(dropped_around), _DROPPED_IMAGE_PART)
            if isinstance(part, OpenAIDecisionInputImage)
            else (part,)
            for part in parts
        )
    )


def _messages_keeping_dropped_positions(request: DecisionsIRRequest) -> DecisionsIRRequest:
    if not isinstance(request.input, DecisionsIRMessages) or not _keeps_dropped_image_positions(request):
        return request
    dropped_around: Final = iter(_dropped_images_around_each_kept_image(request))
    messages: Final = tuple(
        message
        if isinstance(message.content, str)
        else message.model_copy(update={"content": _parts_keeping_dropped_positions(message.content, dropped_around)})
        for message in request.input.messages
    )
    return replace(request, input=DecisionsIRMessages(messages=messages))


def _response_cost(raw_response: httpx.Response) -> float | None:
    if _COST_HEADER not in raw_response.headers:
        return None
    try:
        return _COST_ADAPTER.validate_python(raw_response.headers[_COST_HEADER])
    except ValidationError:
        return None


def _says_alive(response: httpx.Response) -> bool:
    try:
        return _LIVENESS_ADAPTER.validate_json(response.content) == _LIVENESS_ANSWER
    except ValidationError:
        return False


def _liveness_next_hop(response: httpx.Response) -> _NextHop:
    if response.status_code in _NO_SUCH_ROUTE_STATUSES:
        return _NextHop.OTHER_SERVER
    if response.status_code != 200:
        return _NextHop.UNANSWERED
    return _NextHop.LITELLM_PROXY if _says_alive(response) else _NextHop.OTHER_SERVER


def _liveness_url(api_root: str) -> str:
    return join_api_base(api_root, _LIVENESS_PATH)


def _deadline(timeout: float | httpx.Timeout | None) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, int | float):
        return _LIVENESS_DEADLINE_SECONDS
    return min(_LIVENESS_DEADLINE_SECONDS, float(timeout) * _SHARE_OF_CALL_TIMEOUT)


def _probed_next_hop(api_root: str) -> _NextHop:
    try:
        response: Final = litellm.module_level_client.get(
            _liveness_url(api_root),
            follow_redirects=False,
            timeout=_LIVENESS_DEADLINE_SECONDS,
            max_response_bytes=_LIVENESS_MAX_BYTES,
        )
    except HTTPResponseLimitError:
        return _NextHop.OTHER_SERVER
    except (httpx.HTTPError, ValueError):
        return _NextHop.UNANSWERED
    return _liveness_next_hop(response)


def _api_root(api_base: str) -> str:
    return api_base.rstrip("/").removesuffix("/v1")


def _server_refusal_key(api_base: str, model: str, api_key: str | None, headers: Mapping[str, str]) -> str:
    lasting: Final = sorted(
        (name.lower(), value) for name, value in headers.items() if name.lower() not in _PER_REQUEST_HEADERS
    )
    caller: Final = json.dumps(("server", _api_root(api_base), model, api_key, lasting))
    return hashlib.sha256(caller.encode()).hexdigest()


def _global_refusal_key(api_base: str, model: str, api_key: str | None) -> str:
    caller: Final = json.dumps(("global", _api_root(api_base), model, api_key))
    return hashlib.sha256(caller.encode()).hexdigest()


def _is_refused(key: str, refusals: _RefusalCache = _REFUSALS) -> bool:
    return refusals.get_cache(key) is True


def _remember_refusal(key: str, refusals: _RefusalCache = _REFUSALS) -> None:
    refusals.set_cache(key, True, ttl=_ANSWERED_FRESH_SECONDS)


def _remembered(cache: _AnswerCache, api_root: str) -> _Remembered | None:
    value: Final = cache.get_cache(api_root)
    return value if isinstance(value, _Remembered) else None


def _kept_next_hop(previous: _Remembered | None, checked: _NextHop) -> _NextHop:
    if checked is _NextHop.UNANSWERED and previous is not None:
        return previous.next_hop
    return checked


def _remember(cache: _AnswerCache, api_root: str, checked: _NextHop, now: float) -> _Remembered:
    fresh_for: Final = _UNANSWERED_FRESH_SECONDS if checked is _NextHop.UNANSWERED else _ANSWERED_FRESH_SECONDS
    remembered: Final = _Remembered(
        next_hop=_kept_next_hop(_remembered(cache, api_root), checked), fresh_until=now + fresh_for
    )
    cache.set_cache(api_root, remembered, ttl=_REMEMBERED_SECONDS)
    return remembered


def _checked(cache: _AnswerCache, api_root: str, clock: Callable[[], float]) -> bool:
    remembered: Final = _remember(cache, api_root, _probed_next_hop(api_root), clock())
    if not remembered.is_litellm_proxy():
        verbose_logger.info(
            "litellm_proxy: %s did not answer %s as a LiteLLM proxy, so a global drop_params stays local. "
            "Set drop_params on the deployment to send it anyway",
            api_root,
            _LIVENESS_PATH,
        )
    return remembered.is_litellm_proxy()


def _gave_up_waiting(cache: _AnswerCache, api_base: str, clock: Callable[[], float]) -> bool:
    _remember(cache, _api_root(api_base), _NextHop.UNANSWERED, clock())
    return False


def _check(
    checks: _CheckCache, cache: _AnswerCache, api_root: str, clock: Callable[[], float], executor: ThreadPoolExecutor
) -> "Future[bool]":
    with _STARTING_A_CHECK:
        in_flight: Final = checks.get_cache(api_root)
        if isinstance(in_flight, _CheckInFlight) and not in_flight.future.done():
            return in_flight.future
        future: Final = executor.submit(_checked, cache, api_root, clock)
        checks.set_cache(api_root, _CheckInFlight(future=future), ttl=_REMEMBERED_SECONDS)
        return future


def _known_or_check(
    api_base: str,
    checks: _CheckCache,
    cache: _AnswerCache,
    clock: Callable[[], float],
    executor: ThreadPoolExecutor,
) -> "bool | Future[bool]":
    api_root: Final = _api_root(api_base)
    known: Final = _remembered(cache, api_root)
    if known is None:
        return _check(checks, cache, api_root, clock, executor)
    if known.fresh_until <= clock():
        _check(checks, cache, api_root, clock, executor)
    return known.is_litellm_proxy()


def _is_litellm_proxy(
    api_base: str,
    timeout: float | httpx.Timeout | None,
    cache: _AnswerCache = _NEXT_HOPS,
    checks: _CheckCache = _CHECKS_IN_FLIGHT,
    clock: Callable[[], float] = time.monotonic,
    executor: ThreadPoolExecutor = _LIVENESS_CHECKS,
) -> bool:
    answer: Final = _known_or_check(api_base, checks, cache, clock, executor)
    if isinstance(answer, bool):
        return answer
    try:
        return answer.result(timeout=_deadline(timeout))
    except FutureTimeoutError:
        return _gave_up_waiting(cache, api_base, clock)


async def _ais_litellm_proxy(
    api_base: str,
    timeout: float | httpx.Timeout | None,
    cache: _AnswerCache = _NEXT_HOPS,
    checks: _CheckCache = _CHECKS_IN_FLIGHT,
    clock: Callable[[], float] = time.monotonic,
    executor: ThreadPoolExecutor = _LIVENESS_CHECKS,
) -> bool:
    answer: Final = _known_or_check(api_base, checks, cache, clock, executor)
    if isinstance(answer, bool):
        return answer
    try:
        return await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(answer)), timeout=_deadline(timeout))
    except asyncio.TimeoutError:
        return _gave_up_waiting(cache, api_base, clock)


class _LiteLLMProxyHop(BaseDecisionsConfig):
    confidence_optional = True
    asks_next_hop_about_drop_params = True
    safety_identifier_max_length = OpenAIDecisionsConfig.safety_identifier_max_length
    api_base_env = ("LITELLM_PROXY_API_BASE",)
    api_key_env = ("LITELLM_PROXY_API_KEY",)
    api_key_required = False
    provider_request_fields = BiviaDecisionsConfig.provider_request_fields

    def get_default_api_base(self) -> str | None:
        return None

    def missing_api_base_message(self, custom_llm_provider: str) -> str:
        return "api_base is required for the LiteLLM proxy, set api_base or LITELLM_PROXY_API_BASE"

    def resolve_api_base(self, api_base: str | None) -> str | None:
        return BaseDecisionsConfig.resolve_api_base(self, api_base)

    def resolve_api_key(self, api_key: str | None) -> str | None:
        return BaseDecisionsConfig.resolve_api_key(self, api_key)

    def resolve_credential(
        self, api_key: str | None, api_base: str, litellm_params: Mapping[str, object]
    ) -> str | None:
        return api_key

    def forwards_global_drop_params(self, api_base: str, timeout: float | httpx.Timeout | None) -> bool:
        return _is_litellm_proxy(api_base, timeout)

    async def aforwards_global_drop_params(self, api_base: str, timeout: float | httpx.Timeout | None) -> bool:
        return await _ais_litellm_proxy(api_base, timeout)

    def server_refuses_drop_params(
        self, api_base: str, model: str, api_key: str | None, headers: Mapping[str, str]
    ) -> bool:
        return _is_refused(_server_refusal_key(api_base, model, api_key, headers))

    def refuses_global_drop_params(self, api_base: str, model: str, api_key: str | None) -> bool:
        return _is_refused(_global_refusal_key(api_base, model, api_key))

    def remember_server_drop_params_refusal(
        self, api_base: str, model: str, api_key: str | None, headers: Mapping[str, str], error: Exception
    ) -> None:
        if isinstance(error, BaseLLMException) and _RELAYED_BY_LITELLM not in error.message:
            _remember_refusal(_server_refusal_key(api_base, model, api_key, headers))

    def remember_global_drop_params_refusal(self, api_base: str, model: str, api_key: str | None) -> None:
        _remember_refusal(_global_refusal_key(api_base, model, api_key))

    def refused_drop_params(self, error: Exception) -> bool:
        return (
            isinstance(error, BaseLLMException)
            and error.status_code >= _ERROR_STATUS_FLOOR
            and _DROP_PARAMS in error.message
            and _LITELLM_DROP_PARAMS_HINT not in error.message
        )

    def asks_for_drop_params(self, error: Exception) -> bool:
        return getattr(error, "status_code", None) == _BAD_REQUEST_STATUS and _LITELLM_DROP_PARAMS_HINT in str(error)

    def supports_box_questions(
        self, model: str, custom_llm_provider: str, headers: Mapping[str, str], deployment_flag: bool | None
    ) -> bool:
        return deployment_flag is not False

    def supports_audio_input(self, model: str, custom_llm_provider: str, deployment_flag: bool | None) -> bool:
        return deployment_flag is not False

    def supports_video_input(self, model: str, custom_llm_provider: str, deployment_flag: bool | None) -> bool:
        return deployment_flag is not False

    def supports_pdf_input(self, model: str, custom_llm_provider: str, deployment_flag: bool | None) -> bool:
        return deployment_flag is not False

    def transform_decisions_response(
        self,
        model: str,
        custom_llm_provider: str,
        raw_response: httpx.Response,
        request: DecisionsIRRequest,
    ) -> DecisionsIRResponse:
        response: Final = super().transform_decisions_response(model, custom_llm_provider, raw_response, request)
        return replace(response, reported_cost=_response_cost(raw_response))

    def provider_reported_cost(self, response: DecisionsIRResponse) -> float | None:
        return response.reported_cost


class LiteLLMProxySystemOneConfig(_LiteLLMProxyHop):
    supports_images = True
    supports_safety_identifier = True

    def supports_assets(self, headers: Mapping[str, str]) -> bool:
        return True

    def transform_decisions_request(
        self,
        model: str,
        request: DecisionsIRRequest,
        custom_llm_provider: str,
    ) -> Mapping[str, object] | UnsupportedDecisionsRequest:
        body: Final = super().transform_decisions_request(model, request, custom_llm_provider)
        if isinstance(body, UnsupportedDecisionsRequest):
            return body
        return {
            **body,
            **_images_keeping_dropped_positions(request),
            **({"safety_identifier": request.safety_identifier} if request.safety_identifier is not None else {}),
            **request.provider_fields,
            **_drop_params_field(request),
        }


class LiteLLMProxyDecisionsConfig(_LiteLLMProxyHop, OpenAIDecisionsConfig):
    openai_evidence_fields = ParallelAIDecisionsConfig.openai_evidence_fields

    def systemone_config(self) -> BaseDecisionsConfig:
        return LiteLLMProxySystemOneConfig()

    def transform_decisions_request(
        self,
        model: str,
        request: DecisionsIRRequest,
        custom_llm_provider: str,
    ) -> Mapping[str, object] | UnsupportedDecisionsRequest:
        body: Final = ir_to_openai_request(
            self.request_model(model),
            _messages_keeping_dropped_positions(replace(request, audio=(), videos=(), documents=())),
        )
        if isinstance(body, UnsupportedDecisionsRequest):
            return body
        return {**body, **_media_fields(request), **request.provider_fields, **_drop_params_field(request)}

    def parse_response(self, payload: object, request: DecisionsIRRequest) -> DecisionsIRResponse:
        response: Final = _RESPONSE_ADAPTER.validate_python(payload)
        return replace(openai_response_to_ir(response, request), extra=MappingProxyType(response.model_extra or {}))
