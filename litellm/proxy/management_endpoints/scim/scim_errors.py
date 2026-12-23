from collections.abc import Callable, Coroutine, Mapping
from http import HTTPStatus
from types import MappingProxyType
from typing import Final, TypeAlias

from fastapi import Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect
from typing_extensions import assert_never

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.bug_report import strip_bug_report_notice
from litellm.proxy._types import ProxyException
from litellm.proxy.common_utils.openai_error_payload import error_status_code
from litellm.proxy.common_utils.validation_error_body import ValidationErrorDetail, public_validation_errors
from litellm.proxy.litellm_pre_call_utils import sanitize_for_log
from litellm.proxy.middleware.request_size_limit_middleware import RequestEntityTooLarge
from litellm.proxy.utils import handle_exception_on_proxy
from litellm.types.proxy.management_endpoints.scim_v2 import SCIMError, ScimErrorDetail, ScimType

SCIM_CONTENT_TYPE: Final = "application/scim+json"

_DETAIL_ADAPTER: Final[TypeAdapter[str | ScimErrorDetail]] = TypeAdapter(str | ScimErrorDetail)
_STATUS_PHRASES: Final = MappingProxyType({status.value: status.phrase for status in HTTPStatus})

_ScimRouteFailure: TypeAlias = HTTPException | ProxyException | RequestValidationError


def _scim_type(status_code: int) -> ScimType | None:
    return "uniqueness" if status_code == HTTPStatus.CONFLICT else None


class ScimError(Exception):
    def __init__(
        self,
        status_code: int,
        detail: str,
        headers: Mapping[str, str] | None = None,
        traced_as: Exception | None = None,
        scim_type: ScimType | None = None,
    ) -> None:
        self.status_code: Final = status_code
        self.headers: Final = MappingProxyType(dict(headers or {}))
        self.traced_as: Final = traced_as
        resolved_scim_type: Final = _scim_type(status_code) if scim_type is None else scim_type
        self.error: Final = SCIMError(status=str(status_code), detail=detail, scimType=resolved_scim_type)
        super().__init__(detail)


def _readable_detail(detail: object) -> str:
    try:
        parsed: Final = _DETAIL_ADAPTER.validate_python(detail)
    except ValidationError:
        return str(detail)
    return parsed if isinstance(parsed, str) else parsed["error"]


def _status_phrase(status_code: int) -> str:
    return _STATUS_PHRASES.get(status_code, str(status_code))


def _carries_text_of_an_exception_raised_without_a_status(origin: BaseException | None, detail: str) -> bool:
    if origin is None or error_status_code(origin, 0) != 0:
        return False
    origin_text: Final = strip_bug_report_notice(str(origin))
    return origin_text != "" and origin_text in detail


def _public_detail(status_code: int, detail: str, origin: BaseException | None) -> str:
    if status_code >= HTTPStatus.INTERNAL_SERVER_ERROR and _carries_text_of_an_exception_raised_without_a_status(
        origin, detail
    ):
        return _status_phrase(status_code)
    return detail or _status_phrase(status_code)


def _proxy_exception_detail(exc: ProxyException) -> tuple[object, BaseException | None]:
    origin: Final = exc.__context__
    if isinstance(origin, HTTPException) and str(origin.detail) == exc.message:
        return origin.detail, origin.__context__
    return exc.message, origin


def _proxy_exception_status_code(exc: ProxyException) -> int:
    return int(exc.code) if exc.code.isdecimal() else HTTPStatus.INTERNAL_SERVER_ERROR.value


def _validation_detail(errors: tuple[ValidationErrorDetail, ...]) -> str:
    return "; ".join(f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in errors)


def _scim_error(
    status_code: int,
    detail: object,
    headers: Mapping[str, str] | None,
    traced_as: Exception,
    origin: BaseException | None,
) -> ScimError:
    return ScimError(status_code, _public_detail(status_code, _readable_detail(detail), origin), headers, traced_as)


def _scim_error_from_proxy_exception(exc: ProxyException) -> ScimError:
    detail, origin = _proxy_exception_detail(exc)
    return _scim_error(_proxy_exception_status_code(exc), detail, exc.headers, exc, origin)


def _scim_validation_error(exc: RequestValidationError) -> ScimError:
    public_errors: Final = public_validation_errors(exc.errors())
    return ScimError(
        HTTPStatus.UNPROCESSABLE_ENTITY.value,
        _validation_detail(public_errors),
        traced_as=RequestValidationError(public_errors),
    )


def scim_error_from(exc: _ScimRouteFailure) -> ScimError:
    match exc:
        case HTTPException():
            return _scim_error(exc.status_code, exc.detail, exc.headers, exc, exc.__context__)
        case ProxyException():
            return _scim_error_from_proxy_exception(exc)
        case RequestValidationError():
            return _scim_validation_error(exc)
        case _:
            assert_never(exc)


def _unexpected_scim_error(exc: Exception) -> ScimError:
    status_code: Final = _proxy_exception_status_code(handle_exception_on_proxy(exc))
    return ScimError(status_code, _status_phrase(status_code), traced_as=exc)


def scim_detail_of(exc: Exception) -> str:
    match exc:
        case ScimError():
            return exc.error.detail
        case HTTPException() | ProxyException() | RequestValidationError():
            return scim_error_from(exc).error.detail
        case _:
            return _status_phrase(HTTPStatus.INTERNAL_SERVER_ERROR)


def _scim_error_for(exc: Exception) -> ScimError:
    match exc:
        case ScimError():
            return exc
        case HTTPException() | ProxyException() | RequestValidationError():
            return scim_error_from(exc)
        case _:
            return _unexpected_scim_error(exc)


class _ScimUserName(BaseModel):
    model_config = ConfigDict(frozen=True)

    user_name: str = Field(alias="userName")


async def _user_name_in_body(request: Request) -> str | None:
    try:
        body: Final = await request.body()
    except (ClientDisconnect, RequestEntityTooLarge):
        return None
    try:
        return _ScimUserName.model_validate_json(body).user_name
    except ValidationError:
        return None


async def _log_refused_create(request: Request, answered: ScimError) -> None:
    user_name: Final = (
        None if answered.status_code == HTTPStatus.REQUEST_ENTITY_TOO_LARGE else await _user_name_in_body(request)
    )
    verbose_proxy_logger.warning(
        "SCIM create user %s failed with %s: %s",
        "with no readable userName" if user_name is None else sanitize_for_log(user_name),
        answered.status_code,
        sanitize_for_log(answered.error.detail),
    )


def scim_error_response(exc: ScimError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=exc.error.model_dump(mode="json", exclude_none=True),
        headers=dict(exc.headers),
        media_type=SCIM_CONTENT_TYPE,
    )


class ScimRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[object, object, Response]]:
        handler: Final = super().get_route_handler()
        is_user_create: Final = "POST" in self.methods and self.path.endswith("/Users")

        async def answer_errors_as_scim(request: Request) -> Response:
            try:
                response: Final = await handler(request)
            except Exception as exc:
                answered: Final = _scim_error_for(exc)
                if is_user_create:
                    await _log_refused_create(request, answered)
                raise answered from exc
            response.headers["content-type"] = SCIM_CONTENT_TYPE
            return response

        return answer_errors_as_scim
