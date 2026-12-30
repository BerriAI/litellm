import functools
import inspect
from collections.abc import Awaitable, Callable, Generator, Iterator, Mapping, Sequence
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
    without,
)
from litellm.types.litellm_params import (
    PROMPT_MANAGEMENT_APPLIED_FIELD,
    PromptTemplateRendered,
    params_the_prompt_hook_changed,
)
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import CallTypes, CustomPricingLiteLLMParams

FALLBACK_ATTEMPT_KWARG: Final = f"{INTERNAL_KWARG_PREFIX}fallback_attempt"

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
_PROMPT_SELECTORS: Final = ("prompt_id", "prompt_variables", "prompt_version", "prompt_label")
_PromptVariables: TypeAlias = Mapping[str, object] | None
_OptionalStr: TypeAlias = str | None
_OptionalInt: TypeAlias = int | None
_PROMPT_VARIABLES: Final = TypeAdapter[_PromptVariables](_PromptVariables)
_OPTIONAL_STR: Final = TypeAdapter[_OptionalStr](_OptionalStr)
_OPTIONAL_INT: Final = TypeAdapter[_OptionalInt](_OptionalInt)
_GLOBAL_FALLBACKS_OFF: Final[ContextVar[bool]] = ContextVar("litellm_global_model_fallbacks_off", default=False)
_P = ParamSpec("_P")
_R = TypeVar("_R")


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
class AppliedPromptTemplate:
    rendered_by: str
    caller_messages: tuple[AllMessageValues, ...]
    settings: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class _FallbackAttempt:
    model: str
    kwargs: Mapping[str, object]
    renders_through: str | None = None
    template_settings_left_behind: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class _OwnRendering:
    model: str
    messages: tuple[AllMessageValues, ...]
    hook_saw: Mapping[str, object]
    prompt_id: str | None
    prompt_variables: Mapping[str, object] | None
    prompt_label: str | None
    prompt_version: int | None


@dataclass(frozen=True, slots=True)
class _FallbackPlan:
    original_model: str
    base_kwargs: Mapping[str, object]
    nested_fallbacks: FallbackChain | None
    top_level_fallbacks: object
    logging_obj: object
    applied_prompt_template: AppliedPromptTemplate | None


def routes_through_a_prompt_manager(model: str | None) -> bool:
    return model is not None and model.split("/", 1)[0] in prompt_management_callback_names(
        litellm._known_custom_logger_compatible_callbacks  # pyright: ignore[reportPrivateUsage]  # the prompt manager lookup reads this same list
    )


def _provider_of(model: str, custom_llm_provider: object) -> str | None:
    from litellm.integrations.litellm_agent.litellm_agent_model_resolver import LITELLM_AGENT_PREFIX
    from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata

    try:
        return resolve_model_and_provider_for_metadata(
            model.removeprefix(LITELLM_AGENT_PREFIX),
            custom_llm_provider if isinstance(custom_llm_provider, str) else None,
        )[1]
    except litellm.exceptions.BadRequestError:
        return None


def _params_left_behind(
    base_kwargs: Mapping[str, object], original_model: str, model: str, overrides: Mapping[str, object]
) -> frozenset[str]:
    if model == original_model:
        return frozenset()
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


def _picks_another_prompt(plan: _FallbackPlan, overrides: Mapping[str, object]) -> bool:
    return any(key in overrides and overrides[key] != plan.base_kwargs.get(key) for key in _PROMPT_SELECTORS)


def _renders_its_own_prompt(plan: _FallbackPlan, model: str, overrides: Mapping[str, object]) -> bool:
    return _picks_another_prompt(plan, overrides) or routes_through_a_prompt_manager(model)


def _first_integration_rendering_its_selectors(
    plan: _FallbackPlan, model: str, overrides: Mapping[str, object]
) -> str | None:
    applied: Final = plan.applied_prompt_template
    if applied is None or routes_through_a_prompt_manager(model) or not _picks_another_prompt(plan, overrides):
        return None
    first_prompt_id: Final = plan.base_kwargs.get("prompt_id")
    keeps_the_first_prompt: Final = overrides.get("prompt_id", first_prompt_id) == first_prompt_id
    is_a_prompt_prefix: Final = routes_through_a_prompt_manager(f"{applied.rendered_by}/{model}")
    return applied.rendered_by if keeps_the_first_prompt and is_a_prompt_prefix else None


def _attempt_request(
    plan: _FallbackPlan,
    model: str,
    overrides: Mapping[str, object],
    left_behind: frozenset[str],
    template_settings_left_behind: frozenset[str],
) -> Mapping[str, object]:
    inherited: Final = without(plan.base_kwargs, *left_behind)
    applied: Final = plan.applied_prompt_template
    if not _renders_its_own_prompt(plan, model, overrides):
        reused: Final = (
            _NO_OVERRIDES
            if applied is None
            else {
                **without(applied.settings, *template_settings_left_behind),
                PROMPT_MANAGEMENT_APPLIED_FIELD: PromptTemplateRendered(applied.rendered_by),
            }
        )
        return {**inherited, **overrides, **reused}
    unrendered: Final = _NO_OVERRIDES if applied is None else {"messages": list(applied.caller_messages)}
    return {**without(inherited, PROMPT_MANAGEMENT_APPLIED_FIELD), **unrendered, **overrides}


def _fallback_attempt(plan: _FallbackPlan, fallback: str | Mapping[str, object]) -> _FallbackAttempt:
    overrides: Final = _NO_OVERRIDES if isinstance(fallback, str) else fallback
    model: Final = fallback if isinstance(fallback, str) else str(overrides.get("model", plan.original_model))
    left_behind: Final = _params_left_behind(plan.base_kwargs, plan.original_model, model, overrides)
    template_settings_left_behind: Final = left_behind | frozenset(overrides.keys() & _PROVIDER_BOUND_PARAMS)
    request: Final = filter_internal_params(
        safe_deep_copy(_attempt_request(plan, model, overrides, left_behind, template_settings_left_behind))
    )
    return _FallbackAttempt(
        model=model,
        kwargs={**request, "model": model, "litellm_logging_obj": plan.logging_obj, FALLBACK_ATTEMPT_KWARG: True},
        renders_through=_first_integration_rendering_its_selectors(plan, model, overrides),
        template_settings_left_behind=template_settings_left_behind,
    )


def _own_rendering(attempt: _FallbackAttempt, integration: str, applied: AppliedPromptTemplate) -> _OwnRendering:
    kwargs: Final = attempt.kwargs
    return _OwnRendering(
        model=f"{integration}/{attempt.model}",
        messages=applied.caller_messages,
        hook_saw=without(kwargs, "model", "messages", "litellm_logging_obj"),
        prompt_id=_OPTIONAL_STR.validate_python(kwargs.get("prompt_id")),
        prompt_variables=_PROMPT_VARIABLES.validate_python(kwargs.get("prompt_variables")),
        prompt_label=_OPTIONAL_STR.validate_python(kwargs.get("prompt_label")),
        prompt_version=_OPTIONAL_INT.validate_python(kwargs.get("prompt_version")),
    )


def _with_its_own_rendering(
    attempt: _FallbackAttempt,
    integration: str,
    rendering: _OwnRendering,
    rendered: tuple[str, Sequence[AllMessageValues], Mapping[str, object]],
    applies_template_settings: bool,
) -> Mapping[str, object]:
    _, messages, params = rendered
    settings: Final = (
        without(params_the_prompt_hook_changed(rendering.hook_saw, params), *attempt.template_settings_left_behind)
        if applies_template_settings
        else _NO_OVERRIDES
    )
    return {
        **attempt.kwargs,
        **settings,
        "messages": messages,
        PROMPT_MANAGEMENT_APPLIED_FIELD: PromptTemplateRendered(integration),
    }


def _attempt_kwargs(plan: _FallbackPlan, attempt: _FallbackAttempt) -> Mapping[str, object]:
    from litellm.litellm_core_utils.litellm_logging import Logging

    integration: Final = attempt.renders_through
    applied: Final = plan.applied_prompt_template
    logging_obj: Final = plan.logging_obj
    if integration is None or applied is None or not isinstance(logging_obj, Logging):
        return attempt.kwargs
    rendering: Final = _own_rendering(attempt, integration, applied)
    rendered: Final = logging_obj.get_chat_completion_prompt(
        model=rendering.model,
        messages=list(rendering.messages),
        non_default_params=dict(rendering.hook_saw),
        prompt_variables=None if rendering.prompt_variables is None else dict(rendering.prompt_variables),
        prompt_id=rendering.prompt_id,
        prompt_label=rendering.prompt_label,
        prompt_version=rendering.prompt_version,
    )
    return _with_its_own_rendering(attempt, integration, rendering, rendered, applies_template_settings=False)


async def _async_attempt_kwargs(plan: _FallbackPlan, attempt: _FallbackAttempt) -> Mapping[str, object]:
    from litellm.litellm_core_utils.litellm_logging import Logging

    integration: Final = attempt.renders_through
    applied: Final = plan.applied_prompt_template
    logging_obj: Final = plan.logging_obj
    if integration is None or applied is None or not isinstance(logging_obj, Logging):
        return attempt.kwargs
    rendering: Final = _own_rendering(attempt, integration, applied)
    rendered: Final = await logging_obj.async_get_chat_completion_prompt(
        model=rendering.model,
        messages=list(rendering.messages),
        non_default_params=dict(rendering.hook_saw),
        prompt_variables=None if rendering.prompt_variables is None else dict(rendering.prompt_variables),
        prompt_id=rendering.prompt_id,
        prompt_label=rendering.prompt_label,
        prompt_version=rendering.prompt_version,
    )
    return _with_its_own_rendering(attempt, integration, rendering, rendered, applies_template_settings=True)


def _fallback_plan(
    runner_kwargs: Mapping[str, object], applied_prompt_template: AppliedPromptTemplate | None
) -> _FallbackPlan:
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
        applied_prompt_template=applied_prompt_template,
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


def _fallback_attempts(plan: _FallbackPlan) -> Iterator[_FallbackAttempt]:
    fallbacks: Final = _top_level_fallbacks(plan) if plan.nested_fallbacks is None else plan.nested_fallbacks
    return (_fallback_attempt(plan, fallback) for fallback in fallbacks)


async def _fallback_response(plan: _FallbackPlan, attempt: _FallbackAttempt) -> object:
    from litellm.litellm_core_utils.litellm_logging import Logging

    logging_obj: Final = plan.logging_obj
    kwargs: Final = await _async_attempt_kwargs(plan, attempt)
    if not isinstance(logging_obj, Logging):
        return await litellm.acompletion(**kwargs)
    if attempt.model == plan.original_model:
        logging_obj.resume_billing_as_a2a_agent()
        return await litellm.acompletion(**kwargs)
    logging_obj.stop_billing_as_a2a_agent()
    response: Final = await litellm.acompletion(**kwargs)
    logging_obj.stop_attributing_to_a2a_agent()
    return response


async def async_completion_with_fallbacks(
    *, applied_prompt_template: AppliedPromptTemplate | None = None, **kwargs: object
) -> object:
    plan: Final = _fallback_plan(kwargs, applied_prompt_template)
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


def completion_with_fallbacks(
    *, applied_prompt_template: AppliedPromptTemplate | None = None, **kwargs: object
) -> object:
    plan: Final = _fallback_plan(kwargs, applied_prompt_template)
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
                    response=_completion_with_pre_call_hooks(_attempt_kwargs(plan, attempt)),
                    attempted_fallbacks=attempted_fallbacks,
                )
            except Exception as fallback_error:  # noqa: BLE001  # any failed attempt moves on to the next fallback
                verbose_logger.exception("Fallback attempt failed for model %s: %s", attempt.model, fallback_error)
                last_error = fallback_error
        raise _all_attempts_failed(last_error) from last_error
