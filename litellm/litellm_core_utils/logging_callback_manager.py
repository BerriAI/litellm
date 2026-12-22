import threading
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from types import MethodType
from typing import TYPE_CHECKING, Final

import litellm
from litellm._logging import verbose_logger
from litellm.constants import MAX_CALLBACKS
from litellm.integrations.additional_logging_utils import AdditionalLoggingUtils
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_logger_v2.logger import CustomLoggerV2
from litellm.integrations.generic_api.generic_api_callback import GenericAPILogger
from litellm.types.utils import CallbacksByType

if TYPE_CHECKING:
    from litellm import _custom_logger_compatible_callbacks_literal
else:
    _custom_logger_compatible_callbacks_literal = str

_generic_api_logger_cache: Final[dict[str, GenericAPILogger]] = {}
_callback_lists_lock: Final = threading.RLock()


def _v2_companion(callback: object) -> CustomLoggerV2 | None:
    companion: Final[object] = getattr(callback, "v2_companion", None)
    return companion if isinstance(companion, CustomLoggerV2) else None


def _with_v2_companions(callbacks: Iterable[object]) -> tuple[object, ...]:
    listed: Final = tuple(callbacks)
    return (*listed, *(companion for callback in listed if (companion := _v2_companion(callback)) is not None))


_CONFIG_PATH_ATTRIBUTE: Final = "_litellm_config_path"


def remember_config_path(loaded: object, config_path: str) -> object:
    """Two settings that name one logger file load two instances, and only the path in the config tells they are one"""
    if isinstance(loaded, CustomLogger | CustomLoggerV2):
        setattr(loaded, _CONFIG_PATH_ATTRIBUTE, config_path)
    return loaded


def _config_path(logger: object) -> object:
    return _instance_attributes(logger).get(_CONFIG_PATH_ATTRIBUTE)


def _instance_attributes(target: object) -> Mapping[str, object]:
    return getattr(target, "__dict__", {})


class LoggingCallbackManager:
    """
    A centralized class that allows easy add / remove callbacks for litellm.

    Goals of this class:
    - Prevent adding duplicate callbacks / success_callback / failure_callback
    - Keep a reasonable MAX_CALLBACKS limit (this ensures callbacks don't exponentially grow and consume CPU Resources)
    """

    # healthy maximum number of callbacks - unlikely someone needs more than 20
    MAX_CALLBACKS = 30

    def _is_async_callable(self, callback: object) -> bool:
        """Check if a callback is async. Used to auto-route callbacks to the correct list."""
        try:
            from litellm.litellm_core_utils.coroutine_checker import coroutine_checker

            return coroutine_checker.is_async_callable(callback)
        except Exception:
            return False

    def add_litellm_input_callback(self, callback: CustomLogger | str | Callable[..., object]):
        """
        Add a input callback to litellm.input_callback.
        Auto-routes async callbacks to litellm._async_input_callback.
        """
        with _callback_lists_lock:
            if not isinstance(callback, str) and self._is_async_callable(callback):
                self._safe_add_callback_to_list(callback=callback, parent_list=litellm._async_input_callback)
            else:
                self._safe_add_callback_to_list(callback=callback, parent_list=litellm.input_callback)

    def add_litellm_callback(self, callback: CustomLogger | str | Callable[..., object]):
        """
        Add a callback to litellm.callbacks

        Ensures no duplicates are added.
        """
        with _callback_lists_lock:
            self._safe_add_callback_to_list(
                callback=callback,
                parent_list=litellm.callbacks,
            )

    def add_litellm_success_callback(self, callback: object):
        """
        Add a success callback to `litellm.success_callback`.
        Auto-routes async callbacks to litellm._async_success_callback.
        Special-cases 'dynamodb' and 'openmeter' as async callbacks.
        """
        with _callback_lists_lock:
            if (
                isinstance(callback, str)
                and callback in ("dynamodb", "openmeter")
                or not isinstance(callback, str)
                and self._is_async_callable(callback)
            ):
                self._safe_add_callback_to_list(callback=callback, parent_list=litellm._async_success_callback)
            else:
                self._safe_add_callback_to_list(callback=callback, parent_list=litellm.success_callback)

    def add_litellm_failure_callback(self, callback: object):
        """
        Add a failure callback to `litellm.failure_callback`.
        Auto-routes async callbacks to litellm._async_failure_callback.
        """
        with _callback_lists_lock:
            if not isinstance(callback, str) and self._is_async_callable(callback):
                self._safe_add_callback_to_list(callback=callback, parent_list=litellm._async_failure_callback)
            else:
                self._safe_add_callback_to_list(callback=callback, parent_list=litellm.failure_callback)

    def add_litellm_async_success_callback(self, callback: CustomLogger | Callable[..., object] | str | CustomLoggerV2):
        """
        Add a success callback to litellm._async_success_callback
        """
        with _callback_lists_lock:
            self._safe_add_callback_to_list(callback=callback, parent_list=litellm._async_success_callback)

    def add_litellm_async_failure_callback(self, callback: CustomLogger | Callable[..., object] | str | CustomLoggerV2):
        """
        Add a failure callback to litellm._async_failure_callback
        """
        with _callback_lists_lock:
            self._safe_add_callback_to_list(callback=callback, parent_list=litellm._async_failure_callback)

    def remove_callback_from_list_by_object(
        self, callback_list: object, obj: object, require_self: bool = True
    ) -> None:
        """
        Remove callbacks that are methods of a particular object (e.g., router cleanup)
        """
        if not isinstance(callback_list, list):  # Not list -> do nothing
            return

        with _callback_lists_lock:
            if require_self:
                remove_list = [c for c in callback_list if hasattr(c, "__self__") and c.__self__ == obj]
            else:
                remove_list = [c for c in callback_list if c == obj]

            for c in remove_list:
                callback_list.remove(c)

    def remove_callbacks_by_type(self, callback_list: object, callback_type: type[object]) -> None:
        """
        Remove all callbacks of a specific type from a callback list.

        Args:
            callback_list: The list to remove callbacks from (e.g., litellm.callbacks)
            callback_type: The class type to match (e.g., SemanticToolFilterHook)

        Example:
            litellm.logging_callback_manager.remove_callbacks_by_type(
                litellm.callbacks, SemanticToolFilterHook
            )
        """
        if not isinstance(callback_list, list):
            return

        with _callback_lists_lock:
            remove_list: Final = [c for c in callback_list if isinstance(c, callback_type)]

            for c in remove_list:
                callback_list.remove(c)

    def _add_string_callback_to_list(
        self, callback: str, parent_list: list[CustomLogger | Callable[..., object] | str]
    ):
        """
        Add a string callback to a list, if the callback is already in the list, do not add it again.
        """
        if callback not in parent_list:
            parent_list.append(callback)
        else:
            verbose_logger.debug("Callback %s already exists in %s, not adding again..", callback, parent_list)

    def _check_callback_list_size(self, parent_list: list[CustomLogger | Callable[..., object] | str]) -> bool:
        """
        Check if adding another callback would exceed MAX_CALLBACKS
        Returns True if safe to add, False if would exceed limit
        """
        if len(parent_list) >= MAX_CALLBACKS:
            verbose_logger.warning(
                "Cannot add callback - would exceed MAX_CALLBACKS limit of %s. Current callbacks: %s",
                MAX_CALLBACKS,
                len(parent_list),
            )
            return False
        return True

    @staticmethod
    def add_custom_callback_generic_api_str(
        callback: str,
    ) -> GenericAPILogger | str:
        """
        litellm_settings:
            success_callback: ["custom_callback_name"]

        callback_settings:
            custom_callback_name:
                callback_type: generic_api
                endpoint: https://webhook-test.com/30343bc33591bc5e6dc44217ceae3e0a
                headers:
                Authorization: Bearer $LITELLM_MASTER_KEY
        """
        callback_config: Final = litellm.callback_settings.get(callback)

        # Check if callback is in callback_settings with callback_type: generic_api
        if isinstance(callback_config, dict) and callback_config.get("callback_type") == "generic_api":
            endpoint: Final = callback_config.get("endpoint")
            headers: Final = callback_config.get("headers")
            event_types: Final = callback_config.get("event_types")
            log_format: Final = callback_config.get("log_format")
            max_retries: Final = max(0, int(callback_config.get("max_retries", 0) or 0))
            retry_delay_value: Final = callback_config.get("retry_delay")
            retry_delay: Final = max(
                0.0,
                float(0.0 if retry_delay_value is None else retry_delay_value),
            )
            timeout: Final = callback_config.get("timeout")

            if endpoint is None or headers is None:
                verbose_logger.warning(
                    "generic_api callback '%s' is missing endpoint or headers, skipping.",
                    callback,
                )
                return callback

            with _callback_lists_lock:
                cached_logger = _generic_api_logger_cache.get(callback)
                if (
                    isinstance(cached_logger, GenericAPILogger)
                    and cached_logger.endpoint == GenericAPILogger.resolve_endpoint(endpoint)
                    and cached_logger.headers == GenericAPILogger.resolve_headers(headers)
                    and cached_logger.event_types == event_types
                    and cached_logger.log_format == (log_format if log_format is not None else "json_array")
                    and cached_logger.max_retries == max_retries
                    and cached_logger.retry_delay == retry_delay
                    and cached_logger.timeout == timeout
                ):
                    return cached_logger

                new_logger = GenericAPILogger(
                    endpoint=endpoint,
                    headers=headers,
                    event_types=event_types,
                    log_format=log_format,
                    max_retries=max_retries,
                    retry_delay=retry_delay,
                    timeout=timeout,
                )
                if isinstance(cached_logger, GenericAPILogger):
                    for callbacks in (
                        litellm.callbacks,
                        litellm.input_callback,
                        litellm._async_input_callback,  # pyright: ignore[reportPrivateUsage]  # Manager owns callback lists.
                        litellm.success_callback,
                        litellm.failure_callback,
                        litellm._async_success_callback,  # pyright: ignore[reportPrivateUsage]  # Manager owns callback lists.
                        litellm._async_failure_callback,  # pyright: ignore[reportPrivateUsage]  # Manager owns callback lists.
                        litellm.service_callback,
                    ):
                        callbacks[:] = [new_logger if entry is cached_logger else entry for entry in callbacks]
                    cached_logger.shutdown(replacement=new_logger)
                _generic_api_logger_cache[callback] = new_logger
                return new_logger

        # Check if callback is in generic_api_compatible_callbacks.json
        from litellm.integrations.generic_api.generic_api_callback import (
            is_callback_compatible,
        )

        if is_callback_compatible(callback):
            # Check if we already have a cached logger for this callback
            cached_logger = _generic_api_logger_cache.get(callback)
            if isinstance(cached_logger, GenericAPILogger):
                return cached_logger

            # Create new GenericAPILogger with callback_name parameter
            # This will load config from generic_api_compatible_callbacks.json
            new_logger = GenericAPILogger(callback_name=callback)
            _generic_api_logger_cache[callback] = new_logger
            return new_logger

        return callback

    _add_custom_callback_generic_api_str = add_custom_callback_generic_api_str

    def _safe_add_callback_to_list(
        self,
        callback: object,
        parent_list: list[CustomLogger | Callable[..., object] | str],
    ):
        """
        Safe add a callback to a list, if the callback is already in the list, do not add it again.

        Ensures no duplicates are added for `str`, `Callable`, and `CustomLogger` callbacks.
        """
        # Check max callbacks limit first
        if not self._check_callback_list_size(parent_list):
            return

        # Check if the callback is a custom callback

        if isinstance(callback, str):
            callback = LoggingCallbackManager.add_custom_callback_generic_api_str(callback)

        if isinstance(callback, str):
            self._add_string_callback_to_list(callback=callback, parent_list=parent_list)
        elif isinstance(callback, CustomLogger):
            self._add_custom_logger_to_list(
                custom_logger=callback,
                parent_list=parent_list,
            )
        elif isinstance(callback, CustomLoggerV2):
            listed: Final = self._listed_v2(callback, parent_list)
            if listed is None:
                self._append_v2(callback, parent_list)
            self._place_v2_companion(callback if listed is None else listed, parent_list)

        elif callable(callback):
            self._add_callback_function_to_list(callback=callback, parent_list=parent_list)

    def _append_v2(
        self, callback: CustomLoggerV2, parent_list: list[CustomLogger | Callable[..., object] | str]
    ) -> None:
        parent_list.append(callback)  # pyright: ignore[reportArgumentType]  # the event lists also hold V2 callbacks

    def _listed_v2(self, callback: CustomLoggerV2, parent_list: Iterable[object]) -> CustomLoggerV2 | None:
        v2_key: Final = self._get_custom_logger_key(callback)
        return next(
            (
                existing
                for existing in parent_list
                if isinstance(existing, CustomLoggerV2) and self._get_custom_logger_key(existing) == v2_key
            ),
            None,
        )

    def _place_v2_companion(
        self, callback: CustomLoggerV2, parent_list: list[CustomLogger | Callable[..., object] | str]
    ) -> None:
        companion: Final = _v2_companion(callback)
        if companion is None or self._listed_v2(companion, parent_list) is not None:
            return
        if not self._check_callback_list_size(parent_list):
            return
        self._append_v2(companion, parent_list)
        position: Final = next(index for index, existing in enumerate(parent_list) if existing is callback)
        parent_list.insert(position, parent_list.pop())

    def place_v2_companions(self, parent_list: list[CustomLogger | Callable[..., object] | str]) -> None:
        with _callback_lists_lock:
            for callback in tuple(parent_list):
                if isinstance(callback, CustomLoggerV2):
                    self._place_v2_companion(callback, parent_list)

    def _add_callback_function_to_list(
        self,
        callback: Callable[..., object],
        parent_list: list[CustomLogger | Callable[..., object] | str],
    ):
        """
        Add a callback function to a list, if the callback is already in the list, do not add it again.
        """
        # Check if the function already exists in the list by comparing function objects
        if callback not in parent_list:
            parent_list.append(callback)
        else:
            verbose_logger.debug(
                "Callback function %s already exists in %s, not adding again..",
                getattr(callback, "__name__", type(callback).__name__),
                parent_list,
            )

    def _add_custom_logger_to_list(
        self,
        custom_logger: CustomLogger,
        parent_list: list[CustomLogger | Callable[..., object] | str],
    ):
        """
        Add a custom logger to a list, if another instance of the same custom logger exists in the list, do not add it again.
        """
        # Check if an instance of the same class already exists in the list
        custom_logger_key: Final = self._get_custom_logger_key(custom_logger)
        custom_logger_type_name: Final = type(custom_logger).__name__
        for existing_logger in parent_list:
            if (
                isinstance(existing_logger, CustomLogger)
                and self._get_custom_logger_key(existing_logger) == custom_logger_key
            ):
                verbose_logger.debug(
                    "Custom logger of type %s, key: %s already exists in %s, not adding again..",
                    custom_logger_type_name,
                    custom_logger_key,
                    parent_list,
                )
                return
        parent_list.append(custom_logger)

    def _get_custom_logger_key(self, custom_logger: CustomLogger | CustomLoggerV2):
        """
        Get a unique key for a custom logger that considers only fundamental instance variables

        Returns:
            str: A unique key combining the class name and fundamental instance variables (str, bool, int)
        """
        key_parts: Final = [type(custom_logger).__name__]

        # Add only fundamental type instance variables to the key
        for attr_name, attr_value in _instance_attributes(custom_logger).items():
            if not attr_name.startswith("_"):  # Skip private attributes
                if isinstance(attr_value, (str, bool, int)):
                    key_parts.append(f"{attr_name}={attr_value}")

        return "-".join(key_parts)

    get_custom_logger_key = _get_custom_logger_key
    callback_lists_lock: Final = _callback_lists_lock

    def drop_callbacks(self, callbacks: Iterable[object], method_owners: Iterable[object] = ()) -> frozenset[str]:
        dropped_ids: Final = frozenset(map(id, _with_v2_companions(callbacks)))
        owner_ids: Final = frozenset(map(id, method_owners))

        def keep(callback: object) -> bool:
            if id(callback) in dropped_ids:
                return False
            return not (isinstance(callback, MethodType) and id(callback.__self__) in owner_ids)

        with _callback_lists_lock:
            vacated_keys: Final = frozenset(
                self._get_custom_logger_key(callback)
                for callback in litellm.callbacks
                if isinstance(callback, CustomLogger) and id(callback) in dropped_ids
            )
            litellm.callbacks = [callback for callback in litellm.callbacks if keep(callback)]
            litellm.input_callback = [callback for callback in litellm.input_callback if keep(callback)]
            litellm.success_callback = [callback for callback in litellm.success_callback if keep(callback)]
            litellm.failure_callback = [callback for callback in litellm.failure_callback if keep(callback)]
            litellm.service_callback = [callback for callback in litellm.service_callback if keep(callback)]
            litellm._async_success_callback = [
                callback for callback in litellm._async_success_callback if keep(callback)
            ]
            litellm._async_failure_callback = [
                callback for callback in litellm._async_failure_callback if keep(callback)
            ]
        return vacated_keys

    def with_custom_logger_keys(
        self, candidates: Iterable[CustomLogger], keys: frozenset[str]
    ) -> tuple[CustomLogger, ...]:
        if not keys:
            return ()
        class_names: Final = frozenset(key.split("-", 1)[0] for key in keys)
        same_class: Final = (candidate for candidate in candidates if type(candidate).__name__ in class_names)
        return tuple(candidate for candidate in same_class if self._get_custom_logger_key(candidate) in keys)

    def without_custom_logger_keys(
        self, callbacks: Iterable[str | Callable[..., object] | CustomLogger], keys: frozenset[str]
    ) -> Iterator[str | Callable[..., object] | CustomLogger]:
        return (
            callback
            for callback in callbacks
            if not (isinstance(callback, CustomLogger) and self._get_custom_logger_key(callback) in keys)
        )

    def unlisted_loggers(
        self, candidates: Iterable[object], listed: Collection[object]
    ) -> tuple[CustomLogger | CustomLoggerV2, ...]:
        """
        The loggers in `candidates` that `listed` holds neither as the same object nor as another instance of the same
        custom logger, which is one loaded from the same config path or with an equal logger key
        """
        missing: Final = tuple(
            callback
            for callback in dict.fromkeys(candidates)
            if isinstance(callback, CustomLogger | CustomLoggerV2) and callback not in listed
        )
        if not missing:
            return ()
        keys: Final = frozenset(
            self._get_custom_logger_key(callback)
            for callback in listed
            if isinstance(callback, CustomLogger | CustomLoggerV2)
        )
        paths: Final = frozenset(map(_config_path, listed)) - {None}
        return tuple(
            callback
            for callback in missing
            if _config_path(callback) not in paths and self._get_custom_logger_key(callback) not in keys
        )

    def _reset_all_callbacks(self):
        """
        Reset all callbacks to an empty list

        Note: this is an internal function and should be used sparingly.
        """
        litellm.input_callback = []
        litellm.success_callback = []
        litellm.failure_callback = []
        litellm._async_success_callback = []
        litellm._async_failure_callback = []
        litellm.callbacks = []

    def get_all_callbacks(self) -> list[CustomLogger | Callable[..., object] | str]:
        """
        Get all callbacks from litellm.callbacks, litellm.success_callback, litellm.failure_callback, litellm._async_success_callback, litellm._async_failure_callback
        """
        return (
            litellm.callbacks
            + litellm.success_callback
            + litellm.failure_callback
            + litellm._async_success_callback
            + litellm._async_failure_callback
        )

    _get_all_callbacks = get_all_callbacks

    def get_failure_callbacks(self) -> tuple[CustomLogger | Callable[..., object] | str, ...]:
        return (*litellm.failure_callback, *litellm._async_failure_callback)

    def remove_callback_from_all_lists(self, obj: object, require_self: bool = False) -> None:
        """
        Remove a callback object from every callback list it may have been
        promoted into, so a re-initialized callback leaves no stale instance behind.
        """
        companion: Final = None if require_self else _v2_companion(obj)
        with _callback_lists_lock:
            for callback_list in (
                litellm.callbacks,
                litellm.input_callback,
                litellm.success_callback,
                litellm.failure_callback,
                litellm._async_success_callback,
                litellm._async_failure_callback,
            ):
                self.remove_callback_from_list_by_object(callback_list, obj, require_self=require_self)
                if companion is not None:
                    callback_list[:] = [callback for callback in callback_list if callback is not companion]

    def get_active_additional_logging_utils_from_custom_logger(
        self,
    ) -> set[AdditionalLoggingUtils]:
        """
        Get all custom loggers that are instances of the given class type

        Args:
            class_type: The class type to match against (e.g., AdditionalLoggingUtils)

        Returns:
            Set[CustomLogger]: Set of custom loggers that are instances of the given class type
        """
        all_callbacks: Final = self.get_all_callbacks()
        matched_callbacks: Final[set[AdditionalLoggingUtils]] = set()
        for callback in all_callbacks:
            if isinstance(callback, CustomLogger) and isinstance(callback, AdditionalLoggingUtils):
                matched_callbacks.add(callback)
        return matched_callbacks

    def get_custom_loggers_for_type(self, callback_type: type[CustomLogger]) -> list[CustomLogger]:
        """
        Get all custom loggers that are instances of the given class type
        """
        # ensure we don't have duplicate instances
        all_callbacks: Final[list[CustomLogger]] = []
        for callback in self.get_all_callbacks():
            if isinstance(callback, callback_type) and callback not in all_callbacks:
                all_callbacks.append(callback)
        return all_callbacks

    def callback_is_active(self, callback_type: type[CustomLogger]) -> bool:
        """
        Returns True if any of the active callbacks are of the given type
        """
        return any(isinstance(callback, callback_type) for callback in self.get_all_callbacks())

    def get_callbacks_by_type(self) -> CallbacksByType:
        """
        Get all active callbacks categorized by their type (success, failure, success_and_failure).

        Returns:
            CallbacksByType: Dict with keys 'success', 'failure', 'success_and_failure' containing lists of callback strings
        """
        # Get callback lists
        success_callbacks: Final = set(litellm.success_callback + litellm._async_success_callback)
        failure_callbacks: Final = set(self.get_failure_callbacks())
        general_callbacks: Final = set(litellm.callbacks)

        # Get all unique callbacks
        all_callbacks: Final = success_callbacks | failure_callbacks | general_callbacks

        result: Final[CallbacksByType] = CallbacksByType(success=[], failure=[], success_and_failure=[])

        for callback in all_callbacks:
            callback_str = self._get_callback_string(callback)

            is_in_success = callback in success_callbacks
            is_in_failure = callback in failure_callbacks
            is_in_general = callback in general_callbacks

            if is_in_general or (is_in_success and is_in_failure):
                result["success_and_failure"].append(callback_str)
            elif is_in_success:
                result["success"].append(callback_str)
            elif is_in_failure:
                result["failure"].append(callback_str)

        # final de-duplication
        result["success"] = list(set(result["success"]))
        result["failure"] = list(set(result["failure"]))
        result["success_and_failure"] = list(set(result["success_and_failure"]))

        return result

    def get_callback_objects(self) -> tuple[tuple[str, CustomLogger | Callable[..., object]], ...]:
        return tuple(
            (self._get_callback_string(callback), callback)
            for callback in self.get_all_callbacks()
            if not isinstance(callback, str)
        )

    def _get_callback_string(self, callback: CustomLogger | CustomLoggerV2 | Callable[..., object] | str) -> str:
        from litellm.integrations.opentelemetry import OpenTelemetry
        from litellm.litellm_core_utils.custom_logger_registry import (
            CustomLoggerRegistry,
        )

        """Convert a callback to its string representation"""
        if isinstance(callback, str):
            return callback
        elif isinstance(callback, OpenTelemetry) and callback.callback_name is not None:
            return callback.callback_name
        elif isinstance(callback, CustomLogger | CustomLoggerV2):
            # Try to get the string representation from the registry
            callback_str: Final = CustomLoggerRegistry.get_callback_str_from_class_type(type(callback))
            return callback_str if callback_str is not None else type(callback).__name__
        elif callable(callback):
            return getattr(callback, "__name__", str(callback))
        return str(callback)

    def get_active_custom_logger_for_callback_name(
        self,
        callback_name: _custom_logger_compatible_callbacks_literal,
    ) -> CustomLogger | None:
        """
        Get the active custom logger for a given callback name
        """
        from litellm.litellm_core_utils.custom_logger_registry import (
            CustomLoggerRegistry,
        )

        # get the custom logger class type
        custom_logger_class_type: Final = CustomLoggerRegistry.get_class_type_for_custom_logger_name(callback_name)

        # get the active custom logger
        custom_logger: Final = self.get_custom_loggers_for_type(custom_logger_class_type)

        if len(custom_logger) == 0:
            raise ValueError(f"No active custom logger found for callback name: {callback_name}")

        return custom_logger[0]
