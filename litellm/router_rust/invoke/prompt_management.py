"""
Prompt-management groups on the Rust router core (``_is_prompt_management_model`` and
``_prompt_management_factory``): a group of exactly one deployment whose model names a prompt
management integration (``langfuse/...``) or ``litellm_agent/...``. The request is not routed with
retries and fallbacks: the deployment is picked, its prompt rendered by the request's logging
object, and the rendered model called directly, or routed when it names a group.
"""

from collections.abc import Mapping
from typing import Final

from litellm.litellm_core_utils.core_helpers import prompt_management_callback_names, without
from litellm.router_rust.invoke.cache_controls import report_ignored_cache_controls, with_model_cache_controls
from litellm.router_rust.invoke.endpoints import PLANS, EndpointCore
from litellm.router_rust.invoke.shaping import (
    DEPLOYMENT_HOP_ONLY_DEFAULTS,
    as_dict,
    configured_databricks_auth_a_caller_overrides,
    update_kwargs_with_deployment,
    without_caller_aws_fields_the_target_does_not_opt_in,
)

_PROMPT_MANAGEMENT_PARAMS: Final = frozenset(
    {"bitbucket_config", "dotprompt_config", "prompt_id", "prompt_variables", "prompt_label", "prompt_version"}
)


def is_prompt_management_model(core: EndpointCore, model: str) -> bool:
    """`_is_prompt_management_model`: one deployment, whose model's provider prefix is a known
    custom-logger-compatible callback."""
    members: Final = core.group_members(model)
    if members is None or len(members) != 1:
        return False
    litellm_model: Final = members[0][1]
    if not isinstance(litellm_model, str) or "/" not in litellm_model:
        return False
    known: Final = core.host.dynamic().known_custom_logger_compatible_callbacks
    return litellm_model.split("/", 1)[0] in prompt_management_callback_names(known)


def _logging_and_kwargs(
    kwargs: dict[str, object],  # mutable-ok: the request kwargs the Python router mutates in place
) -> tuple[object, dict[str, object]]:  # mutable-ok: same
    """The request's logging object, else the one `function_setup` builds (with the kwargs it returns)."""
    from litellm.utils import Rules, function_setup, get_utc_datetime

    logging_obj: Final = kwargs.get("litellm_logging_obj")
    if logging_obj is not None:
        return logging_obj, kwargs
    return function_setup(  # pyright: ignore[reportUnknownVariableType]  # litellm's untyped helpers
        **{  # pyright: ignore[reportArgumentType]  # the request's keyword payload
            "original_function": "acompletion",
            "rules_obj": Rules(),
            "start_time": get_utc_datetime(),
            **kwargs,
        }
    )


async def prompt_management_acompletion(
    core: EndpointCore,
    model: str,
    messages: object,
    request: Mapping[str, object],
) -> object:
    """`_prompt_management_factory`, on the request as `acompletion` prepared it."""
    from litellm.utils import get_non_default_completion_params

    # `acompletion` hands the routing function along; function_setup consumes it.
    logging_obj, kwargs = _logging_and_kwargs({**request, "original_function": core.router.acompletion})
    caller_timeout: Final = kwargs.get("timeout") or kwargs.get("request_timeout")
    caller_stream_timeout: Final = kwargs.get("stream_timeout")
    specific_deployment: Final = kwargs.pop("specific_deployment", None)
    picked: Final = await core.select(
        model,
        kwargs,  # pyright: ignore[reportUnknownArgumentType]  # the request kwargs
        kind="pick",
        specific_deployment=bool(specific_deployment),
        messages=messages,
    )
    deployment: Final = as_dict(picked)
    update_kwargs_with_deployment(
        core.shaping,
        deployment,
        kwargs,  # pyright: ignore[reportUnknownArgumentType]  # the request kwargs
        usage=core.router_usage,
        splits_stream_timeout=True,
        caller_only_keys=DEPLOYMENT_HOP_ONLY_DEFAULTS,
    )
    params: Final = as_dict(deployment.get("litellm_params"))
    data: Final = dict(params)
    litellm_model: Final = data.get("model")
    is_litellm_agent_model: Final = isinstance(litellm_model, str) and litellm_model.startswith("litellm_agent/")
    prompt_id: Final = kwargs.get("prompt_id") or params.get("prompt_id")
    prompt_variables: Final = kwargs.get("prompt_variables") or params.get("prompt_variables")
    prompt_label: Final = kwargs.get("prompt_label") or params.get("prompt_label")
    if not is_litellm_agent_model and (prompt_id is None or not isinstance(prompt_id, str)):
        raise ValueError(f"Prompt ID is not set or not a string. Got={prompt_id}, type={type(prompt_id)}")
    if prompt_variables is not None and not isinstance(prompt_variables, dict):
        raise ValueError(
            f"Prompt variables is set but not a dictionary. Got={prompt_variables}, type={type(prompt_variables)}"
        )
    guarded: Final[dict[str, object]] = {  # mutable-ok: the prompt managers take the request kwargs as a dict
        **without_caller_aws_fields_the_target_does_not_opt_in(kwargs, params)  # pyright: ignore[reportUnknownArgumentType]  # the request kwargs
    }
    rendered_model, rendered_messages, optional_params = logging_obj.get_chat_completion_prompt(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportAttributeAccessIssue, reportOptionalMemberAccess]  # the request's Logging object
        model=litellm_model,  # pyright: ignore[reportArgumentType]  # a request value, passed as the Python router passes it
        messages=messages,  # pyright: ignore[reportArgumentType]  # a request value, passed as the Python router passes it
        non_default_params=get_non_default_completion_params(kwargs=guarded),
        prompt_id=prompt_id,  # pyright: ignore[reportArgumentType]  # a request value, passed as the Python router passes it
        prompt_variables=prompt_variables,
        prompt_label=prompt_label,  # pyright: ignore[reportArgumentType]  # a request value, passed as the Python router passes it
        request_kwargs=guarded,
        injected_for_every_deployment=True,
    )
    cache_params, cache_kwargs, ignored = with_model_cache_controls(data, guarded)
    filtered_data: Final = without(cache_params, *_PROMPT_MANAGEMENT_PARAMS)
    target_list: Final = core.group_deployments(model_name=str(rendered_model))  # pyright: ignore[reportUnknownArgumentType]  # the core's host registry
    calls_directly: Final = target_list is None or len(target_list) == 0
    target_params: Final = {**params, "model": rendered_model if isinstance(rendered_model, str) else None}
    caller_kwargs: Final = (
        without_caller_aws_fields_the_target_does_not_opt_in(cache_kwargs, target_params)
        if calls_directly
        else cache_kwargs
    )
    dropped: Final = frozenset(cache_kwargs) - frozenset(caller_kwargs)
    final: Final[dict[str, object]] = {**filtered_data, **caller_kwargs, **without(optional_params, *dropped)}  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]  # mutable-ok: the call's kwargs
    final["model"] = rendered_model
    final["messages"] = rendered_messages
    final["litellm_logging_obj"] = logging_obj
    final["prompt_id"] = prompt_id
    final["prompt_variables"] = prompt_variables
    final["prompt_label"] = prompt_label
    if calls_directly:
        _ = final.pop("original_function")
        defaults: Final = core.shaping.default_litellm_params
        final.update(
            {
                **{
                    key: defaults[key]
                    for key in DEPLOYMENT_HOP_ONLY_DEFAULTS
                    if defaults.get(key) is not None and key not in caller_kwargs
                },
                **configured_databricks_auth_a_caller_overrides(target_params, defaults, caller_kwargs),
            }
        )
        response: Final = await core.host.invoke("acompletion")(**final)  # pyright: ignore[reportUnknownMemberType]  # the core's host
        report_ignored_cache_controls(response, ignored)
        return response
    timeouts: Final = {
        key: value
        for key, value in (
            ("timeout", caller_timeout if caller_timeout is not None else filtered_data.get("timeout")),
            (
                "stream_timeout",
                caller_stream_timeout if caller_stream_timeout is not None else filtered_data.get("stream_timeout"),
            ),
        )
        if value is not None
    }
    routed: Final = without(final, "timeout", "stream_timeout")
    routed_response: Final = await core.drive(PLANS["acompletion"], {**routed, **timeouts}, prepared_already=True)
    report_ignored_cache_controls(routed_response, ignored)
    return routed_response
