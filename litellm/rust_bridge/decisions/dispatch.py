"""Route selection shared by the OpenAI and System One entries of the Decisions route."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Final

from litellm.decisions.call import DecisionsTarget, resolve_target
from litellm.exceptions import BadRequestError
from litellm.rust_bridge import detectors
from litellm.rust_bridge.catalog import Feature, Route, RouteContext
from litellm.rust_bridge.decisions.detectors import features
from litellm.rust_bridge.dispatch import PublicDispatch
from litellm.rust_bridge.public_call import NativeCall, bind, native_call, optional_str


def decisions_target(request: Mapping[str, object]) -> DecisionsTarget:
    return resolve_target(
        model=str(request["model"]),
        api_key=optional_str(request.get("api_key")),
        api_base=optional_str(request.get("api_base")),
        custom_llm_provider=optional_str(request.get("custom_llm_provider")),
        kwargs=request,
    )


def _public_request(
    legacy: inspect.Signature, args: tuple[object, ...], kwargs: Mapping[str, object]
) -> NativeCall | None:
    fields: Final = bind(legacy, args, kwargs)
    if fields is None or not isinstance(fields.get("model"), str):
        return None
    return native_call(legacy, args, kwargs)


def _context(request: NativeCall) -> RouteContext:
    model: Final = str(request.resolved["model"])
    try:
        target: Final = decisions_target(request.resolved)
    except BadRequestError:
        return RouteContext(Route.DECISIONS, model=model, features=frozenset({Feature.PROVIDER_RESOLUTION}))
    return RouteContext(
        Route.DECISIONS,
        provider=target.custom_llm_provider,
        model=model,
        features=detectors.detected(features(target), request),
    )


def decisions_dispatch(legacy: inspect.Signature) -> PublicDispatch[NativeCall]:
    return PublicDispatch(
        route=Route.DECISIONS,
        request=lambda args, kwargs: _public_request(legacy, args, kwargs),
        context=_context,
    )
