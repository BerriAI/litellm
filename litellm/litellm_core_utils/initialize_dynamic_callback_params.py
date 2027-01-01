import functools
import re
from collections.abc import Callable, Generator, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from types import MappingProxyType
from typing import Final

from pydantic import TypeAdapter
from typing_extensions import Unpack

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.types.utils import (
    ARIZE_OTLP_PROTOCOLS,
    BAGGAGE_METADATA_KEYS_VAR,
    CAPTURE_MESSAGE_CONTENT_VALUES,
    CAPTURE_MESSAGE_CONTENT_VAR,
    EXCLUDED_SERVICES_VAR,
    OTEL_SPAN_SCOPES,
    TRUSTED_CALLBACK_VARS_FIELD,
    StandardCallbackDynamicParams,
)

CLIENT_CALLBACK_METADATA_PATHS: Final[tuple[tuple[str, str], Unpack[tuple[tuple[str], ...]]]] = (
    ("litellm_params", "metadata"),
    ("litellm_metadata",),
    ("metadata",),
)
(_NESTED_SLOT_PARENT, _NESTED_SLOT), *_TOP_LEVEL_SLOT_PATHS = CLIENT_CALLBACK_METADATA_PATHS
_NESTED_SLOT_LABEL: Final = f"{_NESTED_SLOT_PARENT}.{_NESTED_SLOT}"
_TOP_LEVEL_SLOTS: Final = tuple(slot for (slot,) in _TOP_LEVEL_SLOT_PATHS)
_CALLBACK_NAMES: Final = TypeAdapter(tuple[object, ...])
_inherited_message_logging_disabled: Final[ContextVar[bool]] = ContextVar(
    "inherited_message_logging_disabled", default=False
)


@contextmanager
def inherit_message_logging_privacy(disabled: bool) -> Generator[None]:
    token: Final = _inherited_message_logging_disabled.set(_inherited_message_logging_disabled.get() or disabled)
    try:
        yield
    finally:
        _inherited_message_logging_disabled.reset(token)


def _dict_object(value: object) -> Mapping[str, object] | None:
    mapping: Final = as_str_mapping(value)
    return mapping if isinstance(mapping, dict) else None


def _dict_entry(value: object, key: str) -> object:
    entries: Final = _dict_object(value)
    return None if entries is None else entries.get(key)


def dict_at_path(fields: Mapping[str, object], path: tuple[str, ...]) -> Mapping[str, object] | None:
    return _dict_object(functools.reduce(_dict_entry, path[1:], fields.get(path[0])))


def iter_client_callback_metadata_dicts(
    kwargs: Mapping[str, object],
) -> Iterator[tuple[str, dict[str, object]]]:
    parent: Final = kwargs.get(_NESTED_SLOT_PARENT)
    if isinstance(parent, dict):
        nested: Final = parent.get(_NESTED_SLOT)
        if isinstance(nested, dict):
            yield _NESTED_SLOT_LABEL, nested
    for slot in _TOP_LEVEL_SLOTS:
        if isinstance(candidate := kwargs.get(slot), dict):
            yield slot, candidate


def is_callback_env_reference(value: object) -> bool:
    return isinstance(value, str) and "os.environ/" in value


def _raise_env_reference_error(param: str, *, source: str) -> None:
    raise ValueError(
        f"Callback param '{param}' (from {source}) contains an 'os.environ/' "
        "reference. Environment references in request-supplied parameters are "
        "no longer resolved server-side for security reasons.\n"
        "To resolve:\n"
        "  1. Remove the 'os.environ/' reference from your request body / "
        "metadata.\n"
        "  2. Either (a) configure this callback value in your proxy "
        "config.yaml under 'litellm_settings' / 'general_settings', or "
        "(b) pass the resolved secret value directly in the request.\n"
        "See https://docs.litellm.ai/docs/proxy/logging for server-side "
        "callback configuration."
    )


def validate_no_callback_env_reference(param: str, value: object, *, source: str) -> None:
    if is_callback_env_reference(value):
        _raise_env_reference_error(param, source=source)


# Langfuse rejects events whose environment does not match this pattern
# (lowercase alphanumerics, hyphens, underscores; no "langfuse" prefix).
# Validating here fails fast at config/init time instead of silently
# dropping every trace server-side.
LANGFUSE_ENVIRONMENT_PATTERN: Final = r"^(?!langfuse)[a-z0-9-_]+$"


def validate_langfuse_environment_value(value: str) -> None:
    if not re.match(LANGFUSE_ENVIRONMENT_PATTERN, value):
        raise ValueError(
            f"Invalid langfuse_environment {value!r}: must be lowercase "
            "alphanumerics/hyphens/underscores and must not start with "
            f"'langfuse' (pattern {LANGFUSE_ENVIRONMENT_PATTERN})"
        )


def validate_langfuse_span_scope_value(value: str) -> None:
    if value not in OTEL_SPAN_SCOPES:
        raise ValueError(f"Invalid langfuse_span_scope {value!r}: must be one of {sorted(OTEL_SPAN_SCOPES)}")


def validate_arize_otlp_protocol_value(value: str) -> None:
    if value not in ARIZE_OTLP_PROTOCOLS:
        raise ValueError(f"Invalid arize_otlp_protocol {value!r}: must be one of {sorted(ARIZE_OTLP_PROTOCOLS)}")


def validate_capture_message_content_value(value: str) -> None:
    if value not in CAPTURE_MESSAGE_CONTENT_VALUES:
        raise ValueError(
            f"Invalid capture_message_content {value!r}: must be one of {sorted(CAPTURE_MESSAGE_CONTENT_VALUES)}"
        )


def validate_baggage_metadata_keys_value(value: str) -> None:
    from litellm.integrations.otel.model.baggage import destination_metadata_keys_error

    error: Final = destination_metadata_keys_error(value)
    if error is not None:
        raise ValueError(error)


def validate_excluded_services_value(value: str) -> None:
    from litellm.integrations.otel.model.config import invalid_excluded_service_names

    names: Final = tuple(name.strip().lower() for name in value.split(","))
    invalid_names: Final = invalid_excluded_service_names(value)
    allowed: Final = "redis, postgres, postgresql, batch_write_to_db, redis_-prefixed service names, or none"
    if invalid_names or ("none" in names and len(names) != 1):
        raise ValueError(
            f"Invalid excluded_services {value!r}: use {allowed}; 'none' must be used alone and names cannot be empty"
        )


OTEL_DESTINATION_VALIDATORS: Final[Mapping[str, Callable[[str], None]]] = MappingProxyType(
    {
        CAPTURE_MESSAGE_CONTENT_VAR: validate_capture_message_content_value,
        EXCLUDED_SERVICES_VAR: validate_excluded_services_value,
        BAGGAGE_METADATA_KEYS_VAR: validate_baggage_metadata_keys_value,
    }
)


# Hardcoded list of supported callback params to avoid runtime inspection issues with TypedDict
_supported_callback_params: Final[tuple[str, ...]] = (
    "langfuse_public_key",
    "langfuse_secret",
    "langfuse_secret_key",
    "langfuse_host",
    "langfuse_environment",
    "langfuse_prompt_version",
    "langsmith_api_key",
    "langsmith_project",
    "langsmith_base_url",
    "langsmith_sampling_rate",
    "langsmith_tenant_id",
    "humanloop_api_key",
    "arize_api_key",
    "arize_space_key",
    "arize_space_id",
    "arize_success_sampling_rate",
    "arize_error_sampling_rate",
    "posthog_api_key",
    "posthog_host",
    "braintrust_api_key",
    "braintrust_project",
    "braintrust_host",
    "slack_webhook_url",
    "lunary_public_key",
    "dd_api_key",
    "dd_site",
    "dd_agent_host",
    "dd_agent_port",
    "newrelic_api_key",
    "newrelic_region",
    "signoz_ingestion_endpoint",
    "signoz_ingestion_key",
    "mixpanel_project_token",
    "mixpanel_region",
    "turn_off_message_logging",
)

_request_blocked_callback_params: Final = frozenset(
    {
        "gcs_bucket_name",
        "gcs_path_service_account",
        "dd_api_key",
        "dd_site",
        "dd_agent_host",
        "dd_agent_port",
        "newrelic_api_key",
        "newrelic_region",
        "signoz_ingestion_endpoint",
        "signoz_ingestion_key",
        "mixpanel_project_token",
        "mixpanel_region",
    }
)

REQUEST_READABLE_CALLBACK_PARAMS: Final = frozenset(_supported_callback_params) - _request_blocked_callback_params

# Request-blocked params that must still reach ``standard_callback_dynamic_params``
# when the proxy itself stamped them from admin-configured team/key callback
# settings (the trusted-vars channel). The OTel per-tenant tracer routing reads
# ``standard_callback_dynamic_params``, so without this overlay a blocked param
# could never drive routing at all.
_trusted_overlay_callback_params: Final = frozenset(
    {
        "newrelic_api_key",
        "newrelic_region",
        "signoz_ingestion_endpoint",
        "signoz_ingestion_key",
        "mixpanel_project_token",
        "mixpanel_region",
    }
)


def get_trusted_callback_params(kwargs: Mapping[str, object] | None) -> tuple[tuple[str, str], ...]:
    """
    Read callback params the proxy itself stamped from admin-configured team/key callback settings.

    Request-body values never reach this field: the proxy strips it from client input before
    setting it, so callbacks can consume credentials and destinations here without re-validating.

    Returned as pairs rather than a mapping because the caller keeps this on the Logging object,
    which the proxy deep-copies; a mappingproxy is not copyable and a dict would be mutable.
    """
    trusted_vars: Final = kwargs.get(TRUSTED_CALLBACK_VARS_FIELD) if kwargs else None
    if not isinstance(trusted_vars, Mapping):
        return ()
    return tuple((key, str(value)) for key, value in trusted_vars.items() if isinstance(key, str))


def initialize_standard_callback_dynamic_params(
    kwargs: dict[str, object] | None = None,
) -> StandardCallbackDynamicParams:
    """
    Initialize the standard callback dynamic params from the kwargs

    checks supported request callback params in kwargs and sets the corresponding attributes in StandardCallbackDynamicParams
    """

    standard_callback_dynamic_params: Final = StandardCallbackDynamicParams()
    if kwargs:
        # 1. Check top-level kwargs
        for param in _supported_callback_params:
            if param in _request_blocked_callback_params:
                continue
            if param in kwargs:
                _param_value = kwargs.get(param)
                validate_no_callback_env_reference(param, _param_value, source="request body")
                standard_callback_dynamic_params[param] = (  # pyright: ignore[reportGeneralTypeIssues]  # several supported params predate their StandardCallbackDynamicParams fields
                    _param_value
                )

        for slot_label, metadata in iter_client_callback_metadata_dicts(kwargs):
            for param in _supported_callback_params:
                if param in _request_blocked_callback_params:
                    continue
                if param not in standard_callback_dynamic_params and param in metadata:
                    _param_value = metadata.get(param)
                    validate_no_callback_env_reference(param, _param_value, source=slot_label)
                    standard_callback_dynamic_params[param] = (  # pyright: ignore[reportGeneralTypeIssues]  # several supported params predate their StandardCallbackDynamicParams fields
                        _param_value
                    )

        disabled_callbacks: Final = kwargs.get("litellm_disabled_callbacks")
        if isinstance(disabled_callbacks, list):
            standard_callback_dynamic_params["litellm_disabled_callbacks"] = [
                name.strip().lower()
                for name in _CALLBACK_NAMES.validate_python(disabled_callbacks)
                if isinstance(name, str)
            ]

        for param, trusted_value in get_trusted_callback_params(kwargs):
            if param in _trusted_overlay_callback_params:
                standard_callback_dynamic_params[param] = trusted_value

    if _inherited_message_logging_disabled.get():
        private_params: Final[StandardCallbackDynamicParams] = {
            **standard_callback_dynamic_params,
            "turn_off_message_logging": True,
        }
        return private_params
    return standard_callback_dynamic_params
