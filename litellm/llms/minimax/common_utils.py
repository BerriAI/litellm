import re
from collections.abc import Mapping
from typing import Final
from urllib.parse import urlsplit, urlunsplit

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm.exceptions import (
    AuthenticationError,
    BadRequestError,
    ContentPolicyViolationError,
    InternalServerError,
    PaymentRequiredError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
    UnsupportedParamsError,
    error_response_without_credentials,
)
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.types.utils import ImageObject, ImageResponse

_STREAM_FLAG: Final = TypeAdapter(bool)
_SAFETY_CHECK_CODE: Final = re.compile(r"\((?:1026|1027)\)")
_MINIMAX_MESSAGE: Final = re.compile(r"[\x00-\x1f\x7f]")
_API_SURFACE_SUFFIX: Final = re.compile(r"/(?:anthropic(?:/v1(?:/messages)?)?|v[12])$")

# MiniMax reports failures in the body of a 200 response, as
# base_resp.status_code / base_resp.status_msg, and the numeric code is
# the only thing that says WHICH failure it was.
_MINIMAX_ERROR_STATUS: Final[Mapping[int, int]] = {
    1000: 500,
    1001: 408,
    1002: 429,
    1004: 401,
    1008: 402,
    1013: 429,
    1024: 500,
    1026: 400,
    1027: 400,
    1033: 500,
    1039: 400,
    2013: 400,
}


class _MinimaxBaseResp(BaseModel):
    model_config = ConfigDict(frozen=True)

    status_code: int | None = None
    status_msg: str | None = None


class _MinimaxEnvelope(BaseModel):
    model_config = ConfigDict(frozen=True)

    base_resp: _MinimaxBaseResp | None = None


_MINIMAX_ENVELOPE: Final = TypeAdapter(_MinimaxEnvelope)


def minimax_error_from_body(body: bytes) -> tuple[int, str] | None:
    """Return (status_code, message) when the body carries a MiniMax failure."""
    try:
        envelope: Final[_MinimaxEnvelope] = _MINIMAX_ENVELOPE.validate_json(body)
    except ValidationError:
        return None
    base_resp: Final = envelope.base_resp
    if base_resp is None or base_resp.status_code is None or base_resp.status_code == 0:
        return None
    code: Final = base_resp.status_code
    message: Final = _MINIMAX_MESSAGE.sub(" ", base_resp.status_msg or f"MiniMax error {code}")[:500]
    return _MINIMAX_ERROR_STATUS.get(code, 500), f"{message} ({code})"


def raise_minimax_error(status_code: int, message: str, model: str, response: httpx.Response) -> None:
    # The upstream response carries HTTP 200 (the failure is in the body), and
    # litellm's exception classes read status_code off the response, so hand
    # them a response that reports the real status. The upstream request is
    # dropped, since it still carries the caller's credentials.
    failure_response: Final = error_response_without_credentials(status_code, response, "https://api.minimax.io/")
    if status_code == 401:
        raise AuthenticationError(message=message, model=model, llm_provider="minimax", response=failure_response)
    if status_code == 402:
        raise PaymentRequiredError(message=message, model=model, llm_provider="minimax", response=failure_response)
    if status_code == 408:
        raise Timeout(message=message, model=model, llm_provider="minimax", response=failure_response)
    if status_code == 429:
        raise RateLimitError(message=message, model=model, llm_provider="minimax", response=failure_response)
    if status_code == 400:
        raise BadRequestError(message=message, model=model, llm_provider="minimax", response=failure_response)
    if status_code == 500:
        raise InternalServerError(message=message, model=model, llm_provider="minimax", response=failure_response)
    raise ServiceUnavailableError(message=message, model=model, llm_provider="minimax", response=failure_response)


class MinimaxImageError(BaseLLMException):
    pass


class _MinimaxImage(BaseModel):
    model_config = ConfigDict(frozen=True)

    url: str | None = None
    b64_json: str | None = None
    revised_prompt: str | None = None
    size: str | None = None
    error: Mapping[str, object] | None = None


class _MinimaxImages(BaseModel):
    model_config = ConfigDict(frozen=True)

    data: tuple[_MinimaxImage, ...] | None = None


def _asks_to_stream(value: object) -> bool:
    if value is None:
        return False
    try:
        return _STREAM_FLAG.validate_python(value)
    except ValidationError:
        return True


def _drops_params(drop_params: object) -> bool:
    return litellm.drop_params is True or drop_params is True


def minimax_images_url(api_base: str, endpoint: str) -> str:
    base_url: Final = api_base.rstrip("/")
    if base_url.endswith(f"/{endpoint}"):
        return base_url
    parts: Final = urlsplit(base_url)
    root: Final = urlunsplit(parts._replace(path=_API_SURFACE_SUFFIX.sub("", parts.path)))
    return join_api_base(root, f"v1/{endpoint}")


def minimax_messages_url(api_base: str) -> str:
    # One deployment serves both surfaces: a chat-shaped base (.../v1) must
    # still reach MiniMax's anthropic route.
    base_url: Final = api_base.rstrip("/")
    parts: Final = urlsplit(base_url)
    root: Final = urlunsplit(parts._replace(path=_API_SURFACE_SUFFIX.sub("", parts.path), query="", fragment=""))
    return join_api_base(root, "anthropic/v1/messages")


def image_params_without_stream(params: Mapping[str, object], drop_params: object) -> Mapping[str, object]:
    if _asks_to_stream(params.get("stream")) and not _drops_params(drop_params):
        raise UnsupportedParamsError(
            status_code=400,
            message=(
                "LiteLLM does not support streaming MiniMax image responses. "
                "To drop `stream` from the call, set `drop_params: true`."
            ),
        )
    return {key: value for key, value in params.items() if key != "stream"}


def edit_params_without_json_images(params: Mapping[str, object], drop_params: object) -> Mapping[str, object]:
    if params.get("images") is not None and not _drops_params(drop_params):
        raise UnsupportedParamsError(
            status_code=400,
            message=(
                "LiteLLM does not support JSON `images` on MiniMax image edits. Upload each image as an `image` "
                "file instead. To drop `images` from the call, set `drop_params: true`."
            ),
        )
    return {key: value for key, value in params.items() if key != "images"}


def _image_object(image: _MinimaxImage) -> ImageObject:
    return ImageObject(
        url=image.url,
        b64_json=image.b64_json,
        revised_prompt=image.revised_prompt,
        provider_specific_fields=None if image.error is None else {"error": dict(image.error)},
    )


def with_minimax_images(image_response: ImageResponse, raw_response: httpx.Response) -> ImageResponse:
    images: Final = _MinimaxImages.model_validate_json(raw_response.content).data or ()
    return image_response.model_copy(
        update={
            "data": [_image_object(image) for image in images],
            "size": next((image.size for image in images if image.size is not None), None),
            "quality": None,
        }
    )


def minimax_safety_error(model: object, message: str, original_exception: object) -> ContentPolicyViolationError | None:
    if not isinstance(original_exception, MinimaxImageError) or _SAFETY_CHECK_CODE.search(message) is None:
        return None
    return ContentPolicyViolationError(message=message, model=str(model), llm_provider="minimax")


def minimax_envelope_failure(response: httpx.Response) -> tuple[int, str] | None:
    """Extract error from a 200 response body if it carries a MiniMax failure."""
    return minimax_error_from_body(response.content)
