from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import chain
from typing import Final

import httpx
from pydantic import ValidationError
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm.decisions import main as decisions_main
from litellm.decisions.call import (
    DecisionsTarget,
    DeploymentCapabilities,
    decisions_outbound_headers,
    get_decisions_provider_config,
    log_caller_request,
    map_upstream_exception,
    reject_images_next_to_input,
    reject_other_format,
    response_hidden_params,
)
from litellm.decisions.native_body import is_system_one, native_body
from litellm.exceptions import with_provider_reply
from litellm.litellm_core_utils.core_helpers import normalize_drop_params
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.decisions.transformation import DecisionsResponseValidationError
from litellm.llms.custom_httpx.http_handler import default_cached_client_timeout
from litellm.llms.strands_decider.decisions.transformation import agentcore_headers
from litellm.rust_bridge import _rust, failures
from litellm.rust_bridge.decisions import detectors
from litellm.rust_bridge.decisions.dispatch import decisions_target
from litellm.rust_bridge.host.google_login import google_login_failure
from litellm.rust_bridge.host.timeouts import timeout_failure, timeout_to_seconds
from litellm.rust_bridge.public_call import NativeCall, signature
from litellm.systemone import main as systemone_main
from litellm.types.decisions import DecisionsResponse, OpenAIDecisionResponse

_SYSTEM_ONE_FIELDS: Final = ("state", "questions", "images", "assets", "audio", "videos", "documents")
_OPENAI_FIELDS: Final = (
    "input",
    "questions",
    "audio",
    "videos",
    "documents",
    "prompt_cache_key",
    "prompt_cache_options",
)
_LEGACY_FORMAT_FIELDS: Final = ("state", "images", "assets")
_NAMED_PARAMS: Final = frozenset(
    chain(
        signature(decisions_main.decisions).parameters,  # noqa: TID251  # reads the signature the call was bound to
        signature(systemone_main.systemone).parameters,  # noqa: TID251  # reads the signature the call was bound to
    )
)
_VERTEX_PARAMS: Final = (
    "vertex_credentials",
    "vertex_ai_credentials",
    "vertex_project",
    "vertex_ai_project",
    "vertex_location",
    "vertex_ai_location",
)
_AUTH_HEADERS: Final = frozenset({"authorization", "api-key"})


class NativeReply(TypedDict):
    systemone: ReadOnly[Mapping[str, object] | None]
    openai: ReadOnly[Mapping[str, object] | None]
    custom_llm_provider: ReadOnly[str]
    model: ReadOnly[str]
    response_model: ReadOnly[str | None]
    provider_cost: ReadOnly[float | None]


def native_call(system_one: bool, request: Mapping[str, object]) -> Mapping[str, object]:
    _log_and_reject(system_one, request)
    target: Final = decisions_target(request)
    _decline_what_a_hook_made_python_only(target, request)
    caller_drops_params: Final = normalize_drop_params(request.get("drop_params")) is True
    api_base, api_key = connection_defaults(target)
    try:
        headers: Final = decisions_outbound_headers(request.get("extra_headers"), target.custom_llm_provider, request)
    except ValidationError as error:
        raise _rust.RustBridgeDeclined("decisions headers python refuses") from error
    return {
        "format": "system_one" if is_system_one(request) else "openai",
        "body": native_body(request),
        "model": request["model"],
        "custom_llm_provider": request.get("custom_llm_provider"),
        "api_base": api_base,
        "api_key": api_key,
        "extra_headers": tuple(headers.items()),
        "timeout_seconds": _timeout_seconds(request),
        "caller_drop_params": caller_drops_params,
        "drop_params": caller_drops_params or litellm.drop_params is True,
        "model_info": _deployment(target, request).model_dump(),
        "vertex": _vertex_params(request),
    }


def _log_and_reject(system_one: bool, request: Mapping[str, object]) -> None:
    model: Final = str(request["model"])
    if system_one:
        log_caller_request(request, {name: request.get(name) for name in _SYSTEM_ONE_FIELDS})
        reject_other_format(model=model, kwargs=request, field_name="input", other_function="decisions")
        return
    log_caller_request(
        request,
        {
            **{name: request.get(name) for name in _OPENAI_FIELDS},
            **{name: request[name] for name in _LEGACY_FORMAT_FIELDS if name in request},
        },
    )
    if not is_system_one(request):
        reject_images_next_to_input(model=model, kwargs=request)


def _decline_what_a_hook_made_python_only(target: DecisionsTarget, request: Mapping[str, object]) -> None:
    """A deployment hook runs after the route was chosen and may have given the call another provider, base or timeout."""
    call: Final = NativeCall(args=(), kwargs=request, base={})
    if (
        detectors.provider_resolution(target, call)
        or detectors.unsendable_api_base(target, call)
        or detectors.timeout_variants(call)
    ):
        raise _rust.RustBridgeDeclined("decisions call a hook moved off the rust route")


def connection_defaults(target: DecisionsTarget) -> tuple[str | None, str | None]:
    match target.custom_llm_provider:
        case "openai":
            return target.api_base or litellm.api_base, target.api_key or litellm.api_key or litellm.openai_key
        case "azure":
            return target.api_base or litellm.api_base, target.api_key
        case _:
            return target.api_base, target.api_key


def _deployment(target: DecisionsTarget, request: Mapping[str, object]) -> DeploymentCapabilities:
    config: Final = get_decisions_provider_config(target.model, target.custom_llm_provider)
    try:
        canonical_model: Final = config.canonical_model(target.model)
    except ValueError as error:
        raise _rust.RustBridgeDeclined("decisions model python refuses") from error
    return DeploymentCapabilities.model_validate(request.get("model_info") or {}).as_decisions_deployment(
        canonical_model, target.custom_llm_provider
    )


def _timeout_seconds(request: Mapping[str, object]) -> float | None:
    timeout: Final = request.get("timeout")
    return timeout_to_seconds(
        timeout if isinstance(timeout, int | float | httpx.Timeout) else default_cached_client_timeout()
    )


def _vertex_params(request: Mapping[str, object]) -> Mapping[str, object]:
    given: Final = {name: request[name] for name in _VERTEX_PARAMS if request.get(name)}
    return {
        **given,
        **({} if "vertex_ai_project" in given else {"vertex_ai_project": litellm.vertex_project}),
        **({} if "vertex_ai_location" in given else {"vertex_ai_location": litellm.vertex_location}),
    }


def response(value: NativeReply) -> DecisionsResponse | OpenAIDecisionResponse:
    formatted: Final = (
        OpenAIDecisionResponse.model_validate(value["openai"])
        if value["systemone"] is None
        else DecisionsResponse.model_validate(value["systemone"])
    )
    formatted.set_hidden_params(
        response_hidden_params(
            custom_llm_provider=value["custom_llm_provider"],
            model=value["model"],
            response_model=value["response_model"],
            provider_cost=value["provider_cost"],
        )
    )
    return formatted


def map_failure(error: Exception, request: Mapping[str, object]) -> Exception:
    target: Final = decisions_target(request)
    provider: Final = target.custom_llm_provider
    model: Final = str(request["model"])
    match getattr(error, "decisions_failure", None):
        case "unsupported_params":
            return litellm.UnsupportedParamsError(message=str(error), model=model, llm_provider=provider)
        case "bad_request":
            return litellm.BadRequestError(message=str(error), model=model, llm_provider=provider)
        case "image_fetch":
            return litellm.ImageFetchError(str(error))
        case "missing_credential" if google_login_failure(error) is None:
            message: Final = get_decisions_provider_config(target.model, provider).missing_api_key_message(provider)
            return litellm.AuthenticationError(message=message, model=model, llm_provider=provider)
        case failure:
            return _public_upstream_failure(_provider_failure(error, failure, request), target)


def _public_upstream_failure(error: Exception, target: DecisionsTarget) -> Exception:
    upstream_model: Final = get_decisions_provider_config(target.model, target.custom_llm_provider).canonical_model(
        target.model
    )
    try:
        return map_upstream_exception(error, target.custom_llm_provider, upstream_model)
    except Exception as public_error:  # noqa: BLE001  # exception_type raises the public error it maps to
        return public_error


def _provider_failure(error: Exception, failure: object, request: Mapping[str, object]) -> Exception:
    """The exception Python's HTTP handler raises for the same failure."""
    login_failure: Final = google_login_failure(error)
    if login_failure is not None:
        return login_failure
    upstream: Final = failures.upstream_failure(error, None)
    if isinstance(upstream, failures.UpstreamFailure):
        reply: Final = upstream.response
        raised: Final = BaseLLMException(status_code=reply.status_code, message=reply.text, headers=dict(reply.headers))
        _ = with_provider_reply(raised, reply)
        return raised
    match failure:
        case "invalid_response":
            return DecisionsResponseValidationError(status_code=500, message=str(error))
        case "connect_timeout":
            return timeout_failure("Connection", request)
        case "read_timeout":
            return timeout_failure("Read", request)
        case _:
            return BaseLLMException(status_code=500, message=str(error), status_code_is_synthesized=True)


def _litellm_params(request: Mapping[str, object]) -> Mapping[str, object]:
    return {name: value for name, value in request.items() if name not in _NAMED_PARAMS}


def mint_api_key(provider: str, api_base: str, request: Mapping[str, object]) -> str | None:
    return get_decisions_provider_config("", provider).resolve_credential(None, api_base, _litellm_params(request))


def mint_auth_headers(provider: str, request: Mapping[str, object]) -> Sequence[tuple[str, str]]:
    target: Final = decisions_target(request)
    config: Final = get_decisions_provider_config(target.model, provider)
    try:
        headers: Final = config.validate_environment(
            headers={}, model=target.model, api_key=None, litellm_params=_litellm_params(request)
        )
    except Exception as error:
        raise _public_upstream_failure(error, target) from error
    return tuple((name, value) for name, value in headers.items() if name.lower() in _AUTH_HEADERS)


def sign_agentcore_request(
    api_base: str,
    url: str,
    headers: Sequence[tuple[str, str]],
    body: bytes,
    has_api_key: bool,
    request: Mapping[str, object],
) -> Sequence[tuple[str, str]]:
    try:
        signed: Final = agentcore_headers(
            api_base=api_base,
            url=url,
            headers=dict(headers),
            body=body.decode(),
            has_api_key=has_api_key,
            litellm_params=_litellm_params(request),
        )
    except Exception as error:
        raise _public_upstream_failure(error, decisions_target(request)) from error
    return tuple(signed.items())
