import functools
import inspect
from collections.abc import Awaitable, Callable, Generator, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, ParamSpec, TypeAlias, TypeVar

from pydantic import TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_logger
from litellm._uuid import uuid
from litellm.constants import INTERNAL_KWARG_PREFIX
from litellm.litellm_core_utils.add_retry_fallback_headers import (
    add_fallback_headers_to_response,
)
from litellm.litellm_core_utils.asyncify import run_async_function
from litellm.litellm_core_utils.clientside_credential_handler import UPSTREAM_BOUND_PARAMS
from litellm.litellm_core_utils.core_helpers import (
    filter_internal_params,
    prompt_management_callback_names,
    safe_deep_copy,
)
from litellm.types.litellm_params import PROMPT_MANAGEMENT_APPLIED_FIELD
from litellm.types.utils import CallTypes, CustomPricingLiteLLMParams

FALLBACK_ATTEMPT_KWARG: Final = f"{INTERNAL_KWARG_PREFIX}fallback_attempt"
PINNED_MODEL_KWARG: Final = f"{INTERNAL_KWARG_PREFIX}fallback_replaces_the_pinned_model"

FallbackChain: TypeAlias = tuple[str | dict[str, object], ...]
_FALLBACK_CHAIN: Final = TypeAdapter(FallbackChain)
_REQUEST_KWARGS: Final = TypeAdapter(dict[str, object])
_NO_OVERRIDES: Final[Mapping[str, object]] = MappingProxyType({})
_RUNNER_PARAMS: Final = frozenset({"kwargs", "fallbacks", "acompletion", "model", "litellm_logging_obj"})
_PROVIDER_BOUND_PARAMS: Final = UPSTREAM_BOUND_PARAMS | {
    "custom_llm_provider",
    "client",
    "headers",
    "litellm_credential_name",
}
_MODEL_BOUND_PARAMS: Final = frozenset(CustomPricingLiteLLMParams.model_fields) | {"base_model"}
_TEMPLATE_PARAMS_TIED_TO_ITS_MODEL: Final = _MODEL_BOUND_PARAMS | _PROVIDER_BOUND_PARAMS
_GLOBAL_FALLBACKS_OFF: Final[ContextVar[bool]] = ContextVar("litellm_global_model_fallbacks_off", default=False)
_P = ParamSpec("_P")
_R = TypeVar("_R")
_Messages = TypeVar("_Messages")


@contextmanager
def without_global_fallbacks() -> Generator[None]:
    token: Final = _GLOBAL_FALLBACKS_OFF.set(True)
    try:
        yield
    finally:
        _GLOBAL_FALLBACKS_OFF.reset(token)


async def _awaited(pending: Awaitable[object]) -> object:
    return await pending


def without_global_fallbacks_around(endpoint: Callable[_P, _R]) -> Callable[_P, _R]:
    if not inspect.iscoroutinefunction(endpoint):

        @functools.wraps(endpoint)
        def call(*args: _P.args, **kwargs: _P.kwargs) -> _R:  # kwargs-ok: endpoint payload
            with without_global_fallbacks():
                return endpoint(*args, **kwargs)

        return call

    @functools.wraps(endpoint)
    async def acall(*args: _P.args, **kwargs: _P.kwargs) -> object:  # kwargs-ok: endpoint payload
        with without_global_fallbacks():
            result: Final = endpoint(*args, **kwargs)
            return await _awaited(result) if inspect.isawaitable(result) else result

    return acall  # pyright: ignore[reportReturnType]  # a coroutine endpoint's _R is the coroutine acall returns


def _configured_fallbacks(request_kwargs: Mapping[str, object]) -> object:
    if request_kwargs.get(FALLBACK_ATTEMPT_KWARG) is True:
        return None
    per_call: Final = request_kwargs.get("fallbacks")
    if per_call is not None:
        return per_call
    return None if _GLOBAL_FALLBACKS_OFF.get() else litellm.model_fallbacks


def uses_fallbacks(request_kwargs: Mapping[str, object]) -> bool:
    return bool(_configured_fallbacks(request_kwargs))


def resolve_fallbacks(request_kwargs: Mapping[str, object]) -> FallbackChain | None:
    configured: Final = _configured_fallbacks(request_kwargs)
    return _FALLBACK_CHAIN.validate_python(configured) if configured else None


@dataclass(frozen=True, slots=True)
class _FallbackAttempt:
    model: str
    kwargs: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class _FallbackPlan:
    original_model: str
    base_kwargs: Mapping[str, object]
    nested_fallbacks: FallbackChain | None
    top_level_fallbacks: object
    logging_obj: object


def routes_through_a_prompt_manager(model: str | None) -> bool:
    return model is not None and model.split("/", 1)[0] in prompt_management_callback_names(
        litellm._known_custom_logger_compatible_callbacks  # pyright: ignore[reportPrivateUsage]  # the prompt manager lookup reads this same list
    )


def _resolved(model: str, custom_llm_provider: object) -> tuple[str, str] | None:
    from litellm.integrations.litellm_agent.litellm_agent_model_resolver import LITELLM_AGENT_PREFIX
    from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata

    try:
        return resolve_model_and_provider_for_metadata(
            model.removeprefix(LITELLM_AGENT_PREFIX),
            custom_llm_provider if isinstance(custom_llm_provider, str) else None,
        )
    except litellm.exceptions.BadRequestError:
        return None


def _same_model(model: str, other_model: str, custom_llm_provider: object) -> bool:
    if model == other_model:
        return True
    resolved: Final = _resolved(model, custom_llm_provider)
    return resolved is not None and resolved == _resolved(other_model, custom_llm_provider)


def _provider_of(model: str, custom_llm_provider: object) -> str | None:
    resolved: Final = _resolved(model, custom_llm_provider)
    return None if resolved is None else resolved[1]


def _params_left_behind(
    base_kwargs: Mapping[str, object], original_model: str, model: str, overrides: Mapping[str, object]
) -> frozenset[str]:
    requested_provider: Final = base_kwargs.get("custom_llm_provider")
    original_provider: Final = _provider_of(original_model, requested_provider)
    provider: Final = _provider_of(model, overrides.get("custom_llm_provider")) or _provider_of(
        model, requested_provider
    )
    its_own_template_picks_the_provider: Final = "prompt_id" in overrides and routes_through_a_prompt_manager(model)
    switches_provider: Final = (
        its_own_template_picks_the_provider or original_provider is None or original_provider != provider
    )
    model_bound: Final = (
        _MODEL_BOUND_PARAMS | {"custom_llm_provider"} if routes_through_a_prompt_manager(model) else _MODEL_BOUND_PARAMS
    )
    return (model_bound | _PROVIDER_BOUND_PARAMS) if switches_provider else model_bound


def _inherited_kwargs(
    base_kwargs: Mapping[str, object], original_model: str, model: str, overrides: Mapping[str, object]
) -> Mapping[str, object]:
    if model == original_model:
        return base_kwargs
    dropped: Final = _params_left_behind(base_kwargs, original_model, model, overrides)
    return {key: value for key, value in base_kwargs.items() if key not in dropped}


def _inherits_the_requests_prompt(model: str, overrides: Mapping[str, object]) -> bool:
    return "prompt_id" not in overrides and not routes_through_a_prompt_manager(model)


def _without_the_applied_prompt_when_the_fallback_renders_its_own(
    inherited: Mapping[str, object], model: str, overrides: Mapping[str, object]
) -> Mapping[str, object]:
    if _inherits_the_requests_prompt(model, overrides):
        return inherited
    return {key: value for key, value in inherited.items() if key != PROMPT_MANAGEMENT_APPLIED_FIELD}


def _fallback_attempt(plan: _FallbackPlan, fallback: str | Mapping[str, object]) -> _FallbackAttempt:
    overrides: Final = _NO_OVERRIDES if isinstance(fallback, str) else fallback
    model: Final = fallback if isinstance(fallback, str) else str(overrides.get("model", plan.original_model))
    inherited: Final = _without_the_applied_prompt_when_the_fallback_renders_its_own(
        _inherited_kwargs(plan.base_kwargs, plan.original_model, model, overrides),
        model,
        overrides,
    )
    request: Final = filter_internal_params(safe_deep_copy({**inherited, **overrides}))
    return _FallbackAttempt(
        model=model,
        kwargs={**request, "model": model, "litellm_logging_obj": plan.logging_obj, FALLBACK_ATTEMPT_KWARG: True},
    )


def _fallback_plan(runner_kwargs: Mapping[str, object]) -> _FallbackPlan:
    nested_kwargs: Final = _REQUEST_KWARGS.validate_python(runner_kwargs.get("kwargs") or {})
    merged: Final = {**runner_kwargs, **nested_kwargs}
    nested_fallbacks: Final = nested_kwargs.get("fallbacks")
    return _FallbackPlan(
        original_model=str(runner_kwargs["model"]),
        base_kwargs={
            **{key: value for key, value in merged.items() if key not in _RUNNER_PARAMS},
            "litellm_call_id": merged.get("litellm_call_id") or str(uuid.uuid4()),
        },
        nested_fallbacks=None if nested_fallbacks is None else _FALLBACK_CHAIN.validate_python(nested_fallbacks or ()),
        top_level_fallbacks=runner_kwargs.get("fallbacks"),
        logging_obj=merged.get("litellm_logging_obj"),
    )


def _all_attempts_failed(last_error: Exception) -> Exception:
    return Exception(
        f"{last_error}. All fallback attempts failed. Enable verbose logging with `litellm.set_verbose=True` for details."
    )


def _top_level_fallbacks(plan: _FallbackPlan) -> FallbackChain:
    try:
        return _FALLBACK_CHAIN.validate_python(plan.top_level_fallbacks or ())
    except ValidationError as malformed_fallbacks:
        verbose_logger.warning(
            "Ignoring malformed top-level fallbacks: %s",
            malformed_fallbacks.errors(include_input=False, include_url=False, include_context=False),
        )
        return ()


def _named_for_a_registered_prompt_manager(model: str) -> bool:
    from litellm.integrations.custom_prompt_management import CustomPromptManagement

    return any(
        isinstance(manager, CustomPromptManagement) and model.startswith(f"{manager.integration_name}/")
        for manager in litellm.logging_callback_manager.get_custom_loggers_for_type(CustomPromptManagement)
    )


def _names_the_requests_model(plan: _FallbackPlan, model: str, overrides: Mapping[str, object]) -> bool:
    if model == plan.original_model:
        return True
    requested_provider: Final = plan.base_kwargs.get("custom_llm_provider")
    resolved: Final = _resolved(model, overrides.get("custom_llm_provider") or requested_provider)
    return resolved is not None and resolved == _resolved(plan.original_model, requested_provider)


def _keeps_its_model(plan: _FallbackPlan, model: str, overrides: Mapping[str, object]) -> bool:
    return (
        not _names_the_requests_model(plan, model, overrides)
        and _inherits_the_requests_prompt(model, overrides)
        and not _named_for_a_registered_prompt_manager(model)
    )


def _listed_fallback_attempt(
    plan: _FallbackPlan, fallback: str | Mapping[str, object], pinned_model: str | None
) -> _FallbackAttempt:
    attempt: Final = _fallback_attempt(plan, fallback)
    overrides: Final = _NO_OVERRIDES if isinstance(fallback, str) else fallback
    if pinned_model is None or not _keeps_its_model(plan, attempt.model, overrides):
        return attempt
    return _FallbackAttempt(model=attempt.model, kwargs={**attempt.kwargs, PINNED_MODEL_KWARG: pinned_model})


def _model_the_first_attempts_prompt_picked(logging_obj: object) -> str | None:
    from litellm.litellm_core_utils.litellm_logging import Logging

    return logging_obj.prompt_rendered_model if isinstance(logging_obj, Logging) else None


def _fallback_attempts(plan: _FallbackPlan) -> Iterator[_FallbackAttempt]:
    fallbacks: Final = _top_level_fallbacks(plan) if plan.nested_fallbacks is None else plan.nested_fallbacks
    pinned_model: Final = _model_the_first_attempts_prompt_picked(plan.logging_obj)
    return (_listed_fallback_attempt(plan, fallback, pinned_model) for fallback in fallbacks)


def with_the_attempts_own_model(
    request_kwargs: Mapping[str, object],
    requested_model: str,
    prompt: tuple[str, _Messages, Mapping[str, object]],
) -> tuple[str, _Messages, Mapping[str, object]]:
    rendered_model, messages, params = prompt
    if rendered_model != request_kwargs.get(PINNED_MODEL_KWARG) or _same_model(
        rendered_model, requested_model, request_kwargs.get("custom_llm_provider")
    ):
        return prompt
    return (
        requested_model,
        messages,
        {key: value for key, value in params.items() if key not in _TEMPLATE_PARAMS_TIED_TO_ITS_MODEL},
    )


async def _fallback_response(plan: _FallbackPlan, attempt: _FallbackAttempt) -> object:
    from litellm.litellm_core_utils.litellm_logging import Logging

    logging_obj: Final = plan.logging_obj
    if not isinstance(logging_obj, Logging):
        return await litellm.acompletion(**attempt.kwargs)
    if attempt.model == plan.original_model:
        logging_obj.resume_billing_as_a2a_agent()
        return await litellm.acompletion(**attempt.kwargs)
    logging_obj.stop_billing_as_a2a_agent()
    response: Final = await litellm.acompletion(**attempt.kwargs)
    logging_obj.stop_attributing_to_a2a_agent()
    return response


async def async_completion_with_fallbacks(**kwargs: object) -> object:
    plan: Final = _fallback_plan(kwargs)
    primary: Final = _fallback_attempt(plan, plan.original_model)
    try:
        return add_fallback_headers_to_response(
            response=await litellm.acompletion(**primary.kwargs), attempted_fallbacks=0
        )
    except Exception as primary_error:  # noqa: BLE001  # every failed attempt moves on to the next fallback
        verbose_logger.exception("Fallback attempt failed for model %s: %s", primary.model, primary_error)
        last_error: Exception = primary_error  # rebind-ok: the newest failure names the final error
        for attempted_fallbacks, attempt in enumerate(_fallback_attempts(plan), start=1):
            try:
                return add_fallback_headers_to_response(
                    response=await _fallback_response(plan, attempt), attempted_fallbacks=attempted_fallbacks
                )
            except Exception as fallback_error:  # noqa: BLE001  # any failed attempt moves on to the next fallback
                verbose_logger.exception("Fallback attempt failed for model %s: %s", attempt.model, fallback_error)
                last_error = fallback_error
        raise _all_attempts_failed(last_error) from last_error


def _is_fallback_attempt(request_kwargs: Mapping[str, object], call_type: str) -> bool:
    return call_type == CallTypes.completion.value and request_kwargs.get(FALLBACK_ATTEMPT_KWARG) is True


def open_fallback_attempt_stream(request_kwargs: Mapping[str, object], response: object) -> None:
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

    if request_kwargs.get(FALLBACK_ATTEMPT_KWARG) is True and isinstance(response, CustomStreamWrapper):
        response.fetch_sync_stream()  # pyright: ignore[reportUnknownMemberType]  # untyped method


async def aopen_fallback_attempt_stream(request_kwargs: Mapping[str, object], response: object) -> None:
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

    if request_kwargs.get(FALLBACK_ATTEMPT_KWARG) is True and isinstance(response, CustomStreamWrapper):
        await response.fetch_stream()  # pyright: ignore[reportUnknownMemberType]  # untyped method


def checked_fallback_attempt(request_kwargs: Mapping[str, object], call_type: str, response: object) -> object:
    if not _is_fallback_attempt(request_kwargs, call_type):
        return response
    from litellm.utils import async_post_call_success_deployment_hook

    return run_async_function(
        async_post_call_success_deployment_hook, request_kwargs, response, CallTypes.completion, include_v2=True
    )


def report_failed_sync_fallback_attempt(request_kwargs: Mapping[str, object], call_type: str, error: Exception) -> None:
    if not _is_fallback_attempt(request_kwargs, call_type) or request_kwargs.get("acompletion") is True:
        return
    from litellm.utils import async_post_call_failure_deployment_hook

    run_async_function(async_post_call_failure_deployment_hook, request_kwargs, error, call_type, include_v2=True)


def _completion_with_pre_call_hooks(request_kwargs: Mapping[str, object]) -> object:
    from litellm.utils import async_pre_call_deployment_hook

    request: Final = _REQUEST_KWARGS.validate_python(
        run_async_function(async_pre_call_deployment_hook, request_kwargs, CallTypes.completion.value, include_v2=True)
    )
    return litellm.completion(**request)


def completion_with_fallbacks(**kwargs: object) -> object:
    plan: Final = _fallback_plan(kwargs)
    primary: Final = _fallback_attempt(plan, plan.original_model)
    try:
        return add_fallback_headers_to_response(
            response=_completion_with_pre_call_hooks(primary.kwargs), attempted_fallbacks=0
        )
    except Exception as primary_error:  # noqa: BLE001  # every failed attempt moves on to the next fallback
        verbose_logger.exception("Fallback attempt failed for model %s: %s", primary.model, primary_error)
        last_error: Exception = primary_error  # rebind-ok: the newest failure names the final error
        for attempted_fallbacks, attempt in enumerate(_fallback_attempts(plan), start=1):
            try:
                return add_fallback_headers_to_response(
                    response=_completion_with_pre_call_hooks(attempt.kwargs), attempted_fallbacks=attempted_fallbacks
                )
            except Exception as fallback_error:  # noqa: BLE001  # any failed attempt moves on to the next fallback
                verbose_logger.exception("Fallback attempt failed for model %s: %s", attempt.model, fallback_error)
                last_error = fallback_error
        raise _all_attempts_failed(last_error) from last_error
