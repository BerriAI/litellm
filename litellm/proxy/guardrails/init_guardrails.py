from collections.abc import Mapping, Sequence
from typing import Final, cast

import litellm
from litellm import Router
from litellm._logging import verbose_proxy_logger
from litellm.proxy.common_utils.callback_utils import initialize_callbacks_on_proxy
from litellm.router_api import ChangeSet

# v2 implementation
from litellm.types.guardrails import Guardrail, GuardrailItem, GuardrailItemSpec

all_guardrails: list[GuardrailItem] = []

"""
Map guardrail_name: <pre_call>, <post_call>, during_call

"""


def init_guardrails_v2(
    all_guardrails: Sequence[Mapping[str, object]],
    config_file_path: str | None = None,
    llm_router: Router | None = None,
):
    from litellm.proxy.guardrails.guardrail_registry import IN_MEMORY_GUARDRAIL_HANDLER

    guardrail_list: Final[list[Guardrail]] = []

    for guardrail in all_guardrails:
        try:
            initialized_guardrail = IN_MEMORY_GUARDRAIL_HANDLER.initialize_guardrail(
                guardrail=cast(Guardrail, guardrail),
                config_file_path=config_file_path,
                llm_router=llm_router,
                source="config",
            )
        except (ValueError, TypeError) as init_error:
            entry = cast("Mapping[str, object]", guardrail)  # cast-ok: config entries are str-keyed mappings
            _raise_if_default_on(entry, init_error)
            verbose_proxy_logger.error(
                "Skipping guardrail '%s': invalid configuration, proxy is starting WITHOUT this guardrail: %s",
                guardrail.get("guardrail_name"),
                init_error,
            )
            continue
        if initialized_guardrail:
            guardrail_list.append(initialized_guardrail)

    # verbose_proxy_logger.debug(f"\nGuardrail List:{guardrail_list}\n")

    # Populate router's guardrail_list for load balancing support
    _populate_router_guardrail_list(guardrail_list=guardrail_list)


_TRUE_WORDS: Final = frozenset({"true", "1", "yes", "on", "t", "y"})


def _raise_if_default_on(guardrail: Mapping[str, object], init_error: Exception) -> None:
    if _is_default_on(guardrail):
        raise ValueError(
            f"Guardrail '{guardrail.get('guardrail_name')}' is default_on and could not be "
            f"initialized, so the proxy will not start without it: {init_error}"
        ) from init_error


def _config_value(entry: object, key: str) -> object:
    if isinstance(entry, Mapping):
        return cast("Mapping[str, object]", entry).get(key)  # cast-ok: config mappings are str-keyed
    return getattr(entry, key, None)


def _is_default_on(guardrail: Mapping[str, object]) -> bool:
    """Whether a config entry asks to run on every request (`litellm_params.default_on`).

    Read from the raw config, before `LitellmParams` has parsed it, so the same values
    pydantic would accept as true (`true`, `"true"`, `1`, `"yes"`) count as true here.
    """
    value: Final = _config_value(guardrail.get("litellm_params"), "default_on")
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value == 1
    if isinstance(value, str):
        return value.strip().lower() in _TRUE_WORDS
    return False


def _populate_router_guardrail_list(guardrail_list: list[Guardrail]) -> None:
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

    llm_router.apply(ChangeSet(assign={"guardrail_list": router_guardrail_list}))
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
