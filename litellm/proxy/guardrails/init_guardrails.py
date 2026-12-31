from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, cast

import litellm
from litellm import Router
from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.proxy.common_utils.callback_utils import initialize_callbacks_on_proxy
from litellm.router_api import ChangeSet

# v2 implementation
from litellm.types.guardrails import Guardrail, GuardrailItem, GuardrailItemSpec, coerce_stream_scope, is_blank

all_guardrails: list[GuardrailItem] = []

"""
Map guardrail_name: <pre_call>, <post_call>, during_call

"""


class GuardrailInitializationError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class _GuardrailInitFailure:
    guardrail_name: object
    error: Exception


@dataclass(frozen=True, slots=True)
class DeferredGuardrail:
    guardrail: Mapping[str, object]
    config_file_path: str | None
    strict: bool


def _names_an_unloaded_credential(error: BaseException | None) -> bool:
    from litellm.exceptions import UnloadedCredentialError

    if error is None:
        return False
    return isinstance(error, UnloadedCredentialError) or _names_an_unloaded_credential(
        error.__cause__ or error.__context__
    )


def _initialize_config_guardrail(
    guardrail: Mapping[str, object],
    config_file_path: str | None,
    llm_router: Router | None,
    fail_on_invalid_guardrail: bool,
    defer_unloaded_credentials: bool = False,
    capture_failures: bool = False,
) -> Guardrail | _GuardrailInitFailure | DeferredGuardrail | None:
    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER

    try:
        if fail_on_invalid_guardrail:
            _reject_invalid_stream_scope(guardrail)
        return IN_MEMORY_GUARDRAIL_HANDLER.initialize_guardrail(
            guardrail=cast(Guardrail, guardrail),
            config_file_path=config_file_path,
            llm_router=llm_router,
            source="config",
            reject_invalid_logging_only_scope=fail_on_invalid_guardrail,
        )
    except Exception as init_error:
        if defer_unloaded_credentials and _names_an_unloaded_credential(init_error):
            verbose_proxy_logger.info(
                "Guardrail '%s' starts once stored credentials load: %s", guardrail.get("guardrail_name"), init_error
            )
            return DeferredGuardrail(guardrail, config_file_path, fail_on_invalid_guardrail)
        if fail_on_invalid_guardrail or capture_failures:
            return _GuardrailInitFailure(guardrail.get("guardrail_name"), init_error)
        if not isinstance(init_error, (ValueError, TypeError)):
            raise
        verbose_proxy_logger.error(
            "Skipping guardrail '%s': invalid configuration, proxy is starting WITHOUT this guardrail: %s",
            guardrail.get("guardrail_name"),
            init_error,
        )
        return None


def _reject_invalid_stream_scope(guardrail: Mapping[str, object]) -> None:
    litellm_params: Final = as_str_mapping(guardrail.get("litellm_params"))
    stream_scope: Final = None if litellm_params is None else litellm_params.get("stream_scope")
    if not is_blank(stream_scope):
        coerce_stream_scope(stream_scope)


def init_guardrails_v2(
    all_guardrails: Sequence[Mapping[str, object]],
    config_file_path: str | None = None,
    llm_router: Router | None = None,
    *,
    fail_on_invalid_guardrail: bool = False,
    defer_unloaded_credentials: bool = False,
) -> tuple[DeferredGuardrail, ...]:
    outcomes: Final = tuple(
        _initialize_config_guardrail(
            guardrail, config_file_path, llm_router, fail_on_invalid_guardrail, defer_unloaded_credentials
        )
        for guardrail in all_guardrails
    )
    failures: Final = tuple(outcome for outcome in outcomes if isinstance(outcome, _GuardrailInitFailure))
    if failures:
        first, *others = failures
        reasons: Final = (
            str(first.error),
            *(f"Guardrail '{other.guardrail_name}' also failed to initialize: {other.error}" for other in others),
        )
        raise GuardrailInitializationError(
            f"Guardrail '{first.guardrail_name}' failed to initialize and "
            "general_settings.fail_startup_on_invalid_guardrail is true, so the proxy will not start: "
            + " ".join(reason if reason.endswith(".") else f"{reason}." for reason in reasons)
        ) from first.error

    _populate_router_guardrail_list(
        guardrail_list=[
            outcome
            for outcome in outcomes
            if outcome is not None and not isinstance(outcome, (_GuardrailInitFailure, DeferredGuardrail))
        ]
    )
    return tuple(outcome for outcome in outcomes if isinstance(outcome, DeferredGuardrail))


def init_deferred_guardrails(deferred: Sequence[DeferredGuardrail], llm_router: Router | None) -> None:
    started: Final = [
        outcome
        for outcome in (_start_deferred_guardrail(waiting, llm_router) for waiting in deferred)
        if outcome is not None
    ]
    if started:
        _populate_router_guardrail_list(guardrail_list=started, keep_existing=True)


def _start_deferred_guardrail(waiting: DeferredGuardrail, llm_router: Router | None) -> Guardrail | None:
    outcome: Final = _initialize_config_guardrail(
        waiting.guardrail, waiting.config_file_path, llm_router, waiting.strict, capture_failures=True
    )
    match outcome:
        case _GuardrailInitFailure(guardrail_name, error):
            verbose_proxy_logger.error(
                "Skipping guardrail '%s': it still failed after stored credentials loaded, so the proxy runs "
                "WITHOUT it: %s",
                guardrail_name,
                error,
            )
            return None
        case DeferredGuardrail() | None:
            return None
        case _:
            return outcome


def _populate_router_guardrail_list(guardrail_list: list[Guardrail], *, keep_existing: bool = False) -> None:
    """
    Populate the router's guardrail_list from initialized guardrails.

    This enables load balancing across multiple guardrail deployments
    with the same guardrail_name.
    """
    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER
    from litellm.proxy.proxy_server import llm_router
    from litellm.types.router import GuardrailTypedDict

    if llm_router is None:
        verbose_proxy_logger.debug("Router not initialized yet, skipping guardrail_list population")
        return

    router_guardrail_list: Final[list[GuardrailTypedDict]] = []

    for guardrail in guardrail_list:
        guardrail_id = guardrail.get("guardrail_id")
        guardrail_name = guardrail.get("guardrail_name")
        litellm_params: object = guardrail.get("litellm_params", {})

        # Get the callback instance from the registry
        callback = None
        if guardrail_id:
            callback = IN_MEMORY_GUARDRAIL_HANDLER.guardrail_id_to_custom_guardrail.get(guardrail_id)

        # Build litellm_params dict for the router
        params_dict = litellm_params.model_dump() if hasattr(litellm_params, "model_dump") else dict(litellm_params)

        router_guardrail: GuardrailTypedDict = GuardrailTypedDict(
            guardrail_name=guardrail_name or "",
            litellm_params={
                "guardrail": params_dict.get("guardrail", ""),
                "mode": params_dict.get("mode", ""),
                "api_key": params_dict.get("api_key"),
                "api_base": params_dict.get("api_base"),
            },
            callback=callback,
            id=guardrail_id,
        )

        router_guardrail_list.append(router_guardrail)

    existing: Final = list(llm_router.settings().guardrail_list or []) if keep_existing else []
    llm_router.apply(ChangeSet(assign={"guardrail_list": [*existing, *router_guardrail_list]}))
    verbose_proxy_logger.debug("Populated router guardrail_list with %s guardrails", len(router_guardrail_list))


### LEGACY IMPLEMENTATION ###
def initialize_guardrails(
    guardrails_config: list[dict[str, GuardrailItemSpec]],
    premium_user: bool,
    config_file_path: str,
    litellm_settings: dict[str, object],
) -> dict[str, GuardrailItem]:
    try:
        verbose_proxy_logger.debug("validating  guardrails passed %s", guardrails_config)
        global all_guardrails
        for item in guardrails_config:
            """
            one item looks like this:

            {'prompt_injection': {'callbacks': ['lakera_prompt_injection', 'prompt_injection_api_2'], 'default_on': True, 'enabled_roles': ['user']}}
            """
            for k, v in item.items():
                guardrail_item = GuardrailItem(**v, guardrail_name=k)
                all_guardrails.append(guardrail_item)
                litellm.guardrail_name_config_map[k] = guardrail_item

        # set appropriate callbacks if they are default on
        default_on_callbacks: Final = set[str]()
        callback_specific_params: Final = {}
        for guardrail in all_guardrails:
            verbose_proxy_logger.debug(guardrail.guardrail_name)
            verbose_proxy_logger.debug(guardrail.default_on)

            callback_specific_params.update(guardrail.callback_args)

            if guardrail.default_on is True:
                # add these to litellm callbacks if they don't exist
                for callback in guardrail.callbacks:
                    if callback not in litellm.callbacks:
                        default_on_callbacks.add(callback)

                    if guardrail.logging_only is True:
                        if callback == "presidio":
                            callback_specific_params["presidio"] = {"logging_only": True}

        default_on_callbacks_list: Final = list(default_on_callbacks)
        if len(default_on_callbacks_list) > 0:
            initialize_callbacks_on_proxy(
                value=default_on_callbacks_list,
                premium_user=premium_user,
                config_file_path=config_file_path,
                litellm_settings=litellm_settings,
                callback_specific_params=callback_specific_params,
            )

        return litellm.guardrail_name_config_map
    except Exception as e:
        verbose_proxy_logger.exception("error initializing guardrails %s", e)
        raise e
