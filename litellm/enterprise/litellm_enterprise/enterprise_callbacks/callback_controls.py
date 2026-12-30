from types import MappingProxyType
from typing import Final, List, Optional

import litellm
from litellm._logging import verbose_logger
from litellm.constants import X_LITELLM_DISABLE_CALLBACKS
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_logger_v2.logger import CustomLoggerV2
from litellm.litellm_core_utils.llm_request_utils import (
    get_proxy_server_request_headers,
)
from litellm.types.utils import StandardCallbackDynamicParams

_DISABLE_ALIASES: Final = MappingProxyType(
    {
        "s3_v2": frozenset({"s3"}),
        "aws_sqs": frozenset({"sqs"}),
        "generic_api": frozenset({"custom_callback_api"}),
    }
)


def _is_listed(callback_name: str, disabled_callbacks: List[str]) -> bool:
    return any(name in disabled_callbacks for name in {callback_name, *_DISABLE_ALIASES.get(callback_name, ())})


def _is_another_callback_on_the_generic_api_class(callback: CustomLogger | CustomLoggerV2) -> bool:
    """Whether ``callback`` is a ``GenericAPILogger`` built for sumologic, rubrik or a ``callback_settings`` entry
    rather than for the ``generic_api`` callback, which the UI calls ``custom_callback_api``."""
    from litellm.integrations.generic_api.generic_api_callback import GenericAPILogger
    from litellm.litellm_core_utils.logging_callback_manager import _generic_api_logger_cache

    if not isinstance(callback, GenericAPILogger):
        return False
    built_for: Final = callback.callback_name or next(
        (name for name, logger in tuple(_generic_api_logger_cache.items()) if logger is callback), "generic_api"
    )
    return built_for not in ("generic_api", "custom_callback_api")


def _names_answered_to(callback: CustomLogger | CustomLoggerV2) -> frozenset[str]:
    from litellm.integrations.opentelemetry import OpenTelemetry
    from litellm.litellm_core_utils.custom_logger_registry import CustomLoggerRegistry

    registered: Final = CustomLoggerRegistry.get_callback_str_from_class_type(type(callback))
    unnamed: Final = "otel" if type(callback) is OpenTelemetry else None
    configured: Final = (callback.callback_name or unnamed) if isinstance(callback, OpenTelemetry) else None
    aliases: Final = (
        frozenset[str]()
        if _is_another_callback_on_the_generic_api_class(callback)
        else _DISABLE_ALIASES.get(registered or "", frozenset[str]())
    )
    return frozenset(name.lower() for name in (registered, configured, *aliases) if name)


class EnterpriseCallbackControls:
    @staticmethod
    def is_callback_disabled_dynamically(
            callback: litellm.CALLBACK_TYPES, 
            litellm_params: dict,
            standard_callback_dynamic_params: StandardCallbackDynamicParams
        ) -> bool:
            """
            Check if a callback is disabled via the x-litellm-disable-callbacks header or via `litellm_disabled_callbacks` in standard_callback_dynamic_params.
            
            Args:
                callback: The callback to check (can be string, CustomLogger instance, or callable)
                litellm_params: Parameters containing proxy server request info
                
            Returns:
                bool: True if the callback should be disabled, False otherwise
            """
            try:
                disabled_callbacks = EnterpriseCallbackControls.get_disabled_callbacks(litellm_params, standard_callback_dynamic_params)
                if disabled_callbacks is not None:
                    verbose_logger.debug(f"Checking if {callback} is in dynamically disabled callbacks: {disabled_callbacks}")
                    #########################################################
                    # premium user check
                    #########################################################
                    if not EnterpriseCallbackControls._should_allow_dynamic_callback_disabling():
                        return False
                    #########################################################
                    if isinstance(callback, str):
                        if _is_listed(callback.lower(), disabled_callbacks):
                            verbose_logger.debug(f"Not logging to {callback} because it is disabled via {X_LITELLM_DISABLE_CALLBACKS}")
                            return True
                    elif isinstance(callback, CustomLogger | CustomLoggerV2):
                        names: Final = _names_answered_to(callback)
                        if not names.isdisjoint(disabled_callbacks):
                            verbose_logger.debug(f"Not logging to {sorted(names)} because it is disabled via {X_LITELLM_DISABLE_CALLBACKS}")
                            return True
                return False
            except Exception as e:
                verbose_logger.debug(
                    f"Error checking disabled callbacks header: {str(e)}"
                )
                return False
    @staticmethod
    def get_disabled_callbacks(litellm_params: dict, standard_callback_dynamic_params: StandardCallbackDynamicParams) -> Optional[List[str]]:
        """
        Get the disabled callbacks from the standard callback dynamic params.
        """

        header: Final = get_proxy_server_request_headers(litellm_params).get(X_LITELLM_DISABLE_CALLBACKS, None)
        stored: Final = standard_callback_dynamic_params.get("litellm_disabled_callbacks", None)
        if header is None and stored is None:
            return None
        from_header: Final = [cb.strip().lower() for cb in header.split(",")] if header is not None else []
        from_key: Final = [name.strip().lower() for name in stored or () if isinstance(name, str)]
        return list(dict.fromkeys([*from_header, *from_key]))

    @staticmethod
    def _should_allow_dynamic_callback_disabling():
        import litellm
        from litellm.proxy._types import CommonProxyErrors
        from litellm.proxy.proxy_server import premium_user

        # Check if admin has disabled this feature
        if litellm.allow_dynamic_callback_disabling is not True:
            verbose_logger.debug("Dynamic callback disabling is disabled by admin via litellm.allow_dynamic_callback_disabling")
            return False
        
        if premium_user:
            return True
        verbose_logger.warning(f"Disabling callbacks using request headers is an enterprise feature. {CommonProxyErrors.not_premium_user.value}")
        return False