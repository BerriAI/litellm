from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_logger
from litellm.constants import HIGGSFIELD_API_BASE
from litellm.litellm_core_utils.url_utils import encode_url_path_segment, encode_url_path_segments
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.secret_managers.main import get_secret_str

_JSON_OBJECT: Final = TypeAdapter(Mapping[str, object])
_JSON_OBJECTS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_LOCATION: Final = TypeAdapter(tuple[object, ...])
_ITEMS: Final = TypeAdapter(tuple[object, ...])
_ASPECT_RATIOS: Final = (
    (1, 1),
    (16, 9),
    (9, 16),
    (4, 3),
    (3, 4),
    (3, 2),
    (2, 3),
    (4, 5),
    (5, 4),
    (21, 9),
    (9, 21),
    (1, 2),
    (2, 1),
)
_ASPECT_RATIO_TOLERANCE: Final = 0.02
_ESTIMATE_TIMEOUT_SECONDS: Final = 10.0
_ESTIMATE_ATTEMPTS: Final = 2
_RATE_FIELDS: Final = (
    "output_cost_per_second",
    "output_cost_per_video_per_second",
    "output_cost_per_video",
    "output_cost_per_image",
    "input_cost_per_image",
)
_CREDENTIAL_HEADERS: Final = frozenset({"authorization", "hf-api-key", "hf-secret", "content-type"})
_API_ROOTS: Final = frozenset({"requests", "files", "estimate"})

# https://docs.higgsfield.ai, request statuses (2026-12-25)
DEFAULT_DURATION_SECONDS: Final = 5.0
FAILED_STATUSES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "failed": "Generation failed",
        "nsfw": "The generation was rejected by the content policy",
        "canceled": "The generation was canceled",
    }
)


class HiggsfieldError(BaseLLMException):
    pass


class HiggsfieldMedia(BaseModel):
    model_config = ConfigDict(frozen=True)

    url: str


class HiggsfieldRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    request_id: str
    status: str = "queued"
    error: object = None
    video: HiggsfieldMedia | None = None

    @property
    def failure(self) -> str | None:
        default: Final = FAILED_STATUSES.get(self.status)
        if default is None:
            return None
        return self.error if isinstance(self.error, str) and self.error else default


class _Estimate(BaseModel):
    model_config = ConfigDict(frozen=True)

    usd: float | None = None


class PaidOption(BaseModel):
    """A request field that changes the price, for the endpoints Higgsfield prices only in words."""

    model_config = ConfigDict(frozen=True)

    field: str
    included: str | None = None
    output_cost_per_second: Mapping[str, float] = Field(default_factory=dict)
    input_cost_per_second: Mapping[str, float] = Field(default_factory=dict)
    input_seconds: float = 0
    included_items: int = 0
    cost_per_item: float = 0

    def applies(self, body: Mapping[str, object]) -> bool:
        value: Final = body.get(self.field)
        return bool(value) and value != self.included

    def items_cost(self, body: Mapping[str, object]) -> float:
        try:
            items: Final = len(_ITEMS.validate_python(body.get(self.field)))
        except ValidationError:
            return 0
        return self.cost_per_item * max(0, items - self.included_items)


class HiggsfieldEndpoint(BaseModel):
    """What the cost map row of a model says about its request body, in provider_specific_entry.higgsfield_request."""

    model_config = ConfigDict(frozen=True)

    image_field: str | None = None
    default_duration_seconds: float = DEFAULT_DURATION_SECONDS
    resolutions: tuple[str, ...] = ()
    quality_modes: tuple[str, ...] = ()
    aspect_ratios: tuple[str, ...] | None = None
    accepts_duration: bool = True
    accepts_draft: bool = False
    paid_options: tuple[PaidOption, ...] = ()


def endpoint_of(model: str) -> HiggsfieldEndpoint | None:
    try:
        row: Final = litellm.get_model_info(model=model, custom_llm_provider=litellm.LlmProviders.HIGGSFIELD.value)
    except Exception:  # noqa: BLE001  # get_model_info raises plain Exception for an unmapped model
        return None
    entry: Final = json_object(row.get("provider_specific_entry")).get("higgsfield_request")
    return HiggsfieldEndpoint.model_validate(entry) if entry is not None else None


def has_rate(model: str, litellm_params: Mapping[str, object]) -> bool:
    try:
        row: Final = json_object(
            litellm.get_model_info(model=model, custom_llm_provider=litellm.LlmProviders.HIGGSFIELD.value)
        )
    except Exception:  # noqa: BLE001  # get_model_info raises plain Exception for an unmapped model
        return _has_price(litellm_params)
    return _has_price(row) or _has_price(litellm_params)


def _has_price(prices: Mapping[str, object]) -> bool:
    return any(prices.get(name) for name in _RATE_FIELDS)


def resolve_api_base(api_base: str | None) -> str:
    return (api_base or get_secret_str("HIGGSFIELD_API_BASE") or HIGGSFIELD_API_BASE).rstrip("/")


def auth_headers(headers: Mapping[str, object], api_key: str | None) -> dict[str, object]:  # mutable-ok: HTTP headers
    key: Final = api_key or get_secret_str("HIGGSFIELD_API_KEY")
    if not key:
        raise HiggsfieldError(
            status_code=401, message="Missing Higgsfield credentials. Set api_key or HIGGSFIELD_API_KEY to id:secret"
        )
    caller_headers: Final = {k: v for k, v in headers.items() if k.lower() not in _CREDENTIAL_HEADERS}
    return {**caller_headers, "Authorization": f"Key {key}", "Content-Type": "application/json"}


def text_headers(headers: Mapping[str, object]) -> dict[str, str]:  # mutable-ok: HTTP headers
    return {name: str(value) for name, value in headers.items()}


def _model_path(model: str) -> str:
    if model.lstrip("/").partition("/")[0].lower() in _API_ROOTS:
        raise HiggsfieldError(status_code=400, message=f"{model} is not a Higgsfield model")
    return encode_url_path_segments(model, field_name="model")


def submit_url(api_base: str, model: str) -> str:
    return f"{api_base}/{_model_path(model)}"


def status_url(api_base: str, request_id: str) -> str:
    return f"{api_base}/requests/{encode_url_path_segment(request_id, field_name='request_id')}/status"


def json_object(value: object) -> Mapping[str, object]:
    return _JSON_OBJECT.validate_python(value) if isinstance(value, Mapping) else MappingProxyType({})


def _detail_message(item: Mapping[str, object]) -> str | None:
    message: Final = item.get("msg") or item.get("message")
    location: Final = item.get("loc")
    if not isinstance(message, str):
        return None
    if location is None:
        return message
    return f"{'.'.join(map(str, _LOCATION.validate_python(location)))}: {message}"


def readable_error(text: str) -> str:
    try:
        detail: Final = _JSON_OBJECT.validate_json(text).get("detail")
    except ValidationError:
        return text
    if isinstance(detail, str):
        return detail
    try:
        items: Final = _JSON_OBJECTS.validate_python(detail if isinstance(detail, list) else (detail,))
    except ValidationError:
        return text
    return "; ".join(message for item in items if (message := _detail_message(item)) is not None) or text


def raise_for_error(response: httpx.Response) -> httpx.Response:
    if response.is_error:
        raise HiggsfieldError(
            status_code=response.status_code, message=readable_error(response.text), headers=response.headers
        )
    return response


def read_request(response: httpx.Response) -> HiggsfieldRequest:
    return HiggsfieldRequest.model_validate_json(response.content)


def aspect_ratio(size: tuple[int, int]) -> str | None:
    width, height = size
    distance, ratio_width, ratio_height = min(
        (abs(width * ratio[1] / (height * ratio[0]) - 1), *ratio) for ratio in _ASPECT_RATIOS
    )
    return f"{ratio_width}:{ratio_height}" if distance <= _ASPECT_RATIO_TOLERANCE else None


def parse_size(size: object) -> tuple[int, int] | None:
    if not isinstance(size, str):
        return None
    width, _, height = size.lower().partition("x")
    if not (width.isdecimal() and height.isdecimal()):
        return None
    return (int(width), int(height)) if int(width) and int(height) else None


def requested_ratio(size: object, model: str, drop_params: bool, endpoint: HiggsfieldEndpoint | None) -> str | None:
    """OpenAI's WIDTHxHEIGHT, or a W:H ratio as is. A ratio the endpoint does not list is refused, not guessed."""
    if not size or size == "auto":
        return None
    listed: Final = endpoint.aspect_ratios if endpoint is not None else None
    literal: Final = isinstance(size, str) and size.count(":") == 1 and all(p.isdecimal() for p in size.split(":"))
    pixels: Final = parse_size(size)
    nearest: Final = aspect_ratio(pixels) if pixels is not None else None
    ratio: Final = str(size) if literal else nearest
    if ratio is not None and (listed is None or ratio in listed):
        return ratio
    if drop_params:
        return None
    raise unsupported(f"size={size} matches no aspect ratio {model} supports", model)


def unsupported(reason: str, model: str) -> litellm.UnsupportedParamsError:
    return litellm.UnsupportedParamsError(
        message=f"{reason}. To drop it from the call, set `litellm.drop_params = True`.",
        model=model,
        llm_provider=litellm.LlmProviders.HIGGSFIELD.value,
    )


def _estimate_timeout(timeout: float | httpx.Timeout | None) -> float:
    seconds: Final = timeout.read if isinstance(timeout, httpx.Timeout) else timeout
    return min(seconds, _ESTIMATE_TIMEOUT_SECONDS) if seconds else _ESTIMATE_TIMEOUT_SECONDS


def _estimate_url(api_base: str, model: str) -> str:
    return f"{api_base}/estimate/{_model_path(model)}"


def _quoted_usd(response: httpx.Response) -> float | None:
    try:
        usd: Final = _Estimate.model_validate_json(response.content).usd
    except ValidationError:
        return None
    return usd if usd is not None and math.isfinite(usd) and usd >= 0 else None


def _no_quote(model: str, error: Exception, has_other_price: bool) -> None:
    """Without a quote or a rate the generation would be paid and recorded at $0, so it is not started."""
    if not has_other_price:
        status: Final = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else 503
        reason: Final = readable_error(error.response.text) if isinstance(error, httpx.HTTPStatusError) else str(error)
        raise HiggsfieldError(
            status_code=status if status < 500 else 503,
            message=f"Higgsfield gave no price for {model}, so nothing was generated: {reason}",
        ) from error
    verbose_logger.warning("Higgsfield gave no price for %s: %s. Using its rate", model, type(error).__name__)


def _worth_asking_again(error: Exception) -> bool:
    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code == 429 or error.response.status_code >= 500
    return True


def estimate_cost(
    client: HTTPHandler,
    api_base: str,
    model: str,
    body: Mapping[str, object],
    headers: Mapping[str, object],
    timeout: float | httpx.Timeout | None,
    has_other_price: bool,
    attempts: int = _ESTIMATE_ATTEMPTS,
) -> float | None:
    """The USD price Higgsfield quotes for this exact body, None when it only describes its rates in words."""
    try:
        response: Final = client.post(  # pyright: ignore[reportUnknownMemberType]  # untyped post
            _estimate_url(api_base, model),
            json=dict(body),
            headers=text_headers(headers),
            timeout=_estimate_timeout(timeout),
        )
    except (httpx.HTTPError, litellm.Timeout) as error:
        if attempts > 1 and _worth_asking_again(error):
            return estimate_cost(client, api_base, model, body, headers, timeout, has_other_price, attempts - 1)
        return _no_quote(model, error, has_other_price)
    return _quoted_usd(response)


async def async_estimate_cost(
    client: AsyncHTTPHandler,
    api_base: str,
    model: str,
    body: Mapping[str, object],
    headers: Mapping[str, object],
    timeout: float | httpx.Timeout | None,
    has_other_price: bool,
    attempts: int = _ESTIMATE_ATTEMPTS,
) -> float | None:
    try:
        response: Final = await client.post(
            _estimate_url(api_base, model),
            json=dict(body),
            headers=text_headers(headers),
            timeout=_estimate_timeout(timeout),
        )
    except (httpx.HTTPError, litellm.Timeout) as error:
        if attempts > 1 and _worth_asking_again(error):
            return await async_estimate_cost(
                client, api_base, model, body, headers, timeout, has_other_price, attempts - 1
            )
        return _no_quote(model, error, has_other_price)
    return _quoted_usd(response)
