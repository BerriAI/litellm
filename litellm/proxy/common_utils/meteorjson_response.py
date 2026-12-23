import inspect
from collections.abc import Awaitable, Callable
from functools import wraps
from typing import Final, ParamSpec

import meteorjson
from fastapi import Response
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing_extensions import override


class MeteorJSONResponse(JSONResponse):
    @override
    def render(self, content: object) -> bytes:
        return meteorjson.dumps(content, option=meteorjson.OPT_NON_STR_KEYS | meteorjson.OPT_SERIALIZE_NUMPY)


class _EncodedLikeFastAPIResponse(JSONResponse):
    @override
    def render(self, content: object) -> bytes:
        return meteorjson.dumps(
            content,
            default=jsonable_encoder,
            option=meteorjson.OPT_NON_STR_KEYS
            | meteorjson.OPT_PASSTHROUGH_DATETIME
            | meteorjson.OPT_PASSTHROUGH_DATACLASS
            | meteorjson.OPT_PASSTHROUGH_SUBCLASS,
        )


def rendered_model_response(result: object, fastapi_response: Response) -> object:
    """The response FastAPI builds for a returned pydantic model or dict, skipping its Python walk of the dumped body."""
    if isinstance(result, BaseModel):
        return _rendered(
            result.model_dump(
                mode="json",
                include=None,
                exclude=None,
                by_alias=True,
                exclude_unset=False,
                exclude_none=False,
                exclude_defaults=False,
            ),
            fastapi_response,
        )
    if isinstance(result, dict):
        return _rendered(result, fastapi_response)  # pyright: ignore[reportUnknownArgumentType]  # any dict a route returns
    return result


def _rendered(body: object, fastapi_response: Response) -> Response:
    rendered: Final = _EncodedLikeFastAPIResponse(body, status_code=fastapi_response.status_code or 200)
    rendered.headers.raw.extend(fastapi_response.headers.raw)
    return rendered


_Params = ParamSpec("_Params")


def rendered_route(endpoint: Callable[_Params, Awaitable[object]]) -> Callable[_Params, Awaitable[object]]:
    """The endpoint as FastAPI registers it. `plain_endpoint` above the route decorators keeps the name unrendered."""

    @wraps(endpoint)
    async def route(
        *args: _Params.args,
        **kwargs: _Params.kwargs,  # kwargs-ok: forwards whatever parameters the wrapped endpoint declares
    ) -> object:
        result: Final = await endpoint(*args, **kwargs)
        fastapi_response: Final = kwargs.get("fastapi_response")
        return rendered_model_response(result, fastapi_response) if isinstance(fastapi_response, Response) else result

    return route


def plain_endpoint(route: Callable[_Params, Awaitable[object]]) -> Callable[_Params, Awaitable[object]]:
    return inspect.unwrap(route)
