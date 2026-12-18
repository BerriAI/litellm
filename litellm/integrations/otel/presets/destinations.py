"""Map a key's or team's callback vars to the OTLP destination its traces export to.

Header building is delegated to each preset's existing ``*_dynamic_headers`` builder,
so a destination authenticates exactly the way the per-request tracer route already
did; only the endpoint and transport need a per-backend rule.
"""

import os
from collections.abc import Callable, Mapping
from functools import lru_cache
from types import MappingProxyType
from typing import Final
from urllib.parse import urlparse

from pydantic import TypeAdapter, ValidationError

import litellm
from litellm._logging import verbose_logger
from litellm.integrations.otel.model.config import OTEL_V2_ENV, is_otel_v2_enabled
from litellm.integrations.otel.model.destination import OtelDestination
from litellm.litellm_core_utils.url_utils import is_url_destination_allowed_by_host
from litellm.types.utils import OtelSpanScope, StandardCallbackDynamicParams

#: An endpoint plus the OTLP transport to reach it with, or ``None`` when the backend
#: names no destination. The transport is ``None`` where the backend has only one.
_Destination = tuple[str, str | None]


@lru_cache(maxsize=128)
def _warn_host_not_allowlisted(host: str) -> None:
    """Cached so one misconfigured team logs once rather than once per request."""
    verbose_logger.warning(
        "OTel V2: not exporting to key/team Langfuse host '%s'. Add it to "
        "litellm_settings.provider_url_destination_allowed_hosts to permit it",
        host,
    )


def _langfuse_destination(params: StandardCallbackDynamicParams) -> "_Destination | None":
    """The tenant's own Langfuse host, else the operator's, else Langfuse US cloud.

    A host the tenant named has to be allowlisted by the operator, the same way a
    URL-valued ``model`` is: anyone who can mint a key can write it, and it becomes an
    endpoint the proxy posts the request's whole trace to, carrying the tenant's own
    credentials. The operator's own ``LANGFUSE_HOST`` is not checked, since an internal
    collector there is a deployment choice.
    """
    from litellm.integrations.langfuse.langfuse_otel import (
        LANGFUSE_CLOUD_US_ENDPOINT,
        LangfuseOtelLogger,
    )

    tenant_host: Final = params.get("langfuse_host") or None
    host: Final = tenant_host or LangfuseOtelLogger._get_langfuse_otel_host()  # pyright: ignore[reportPrivateUsage]  # reuse the backend's own env host resolver rather than duplicating it
    if not host:
        return (LANGFUSE_CLOUD_US_ENDPOINT, None)
    endpoint: Final = langfuse_otel_endpoint(host)
    if tenant_host is None:
        return (endpoint, None)
    if not _tenant_url_is_allowlisted(endpoint):
        _warn_host_not_allowlisted(host)
        return None
    return (endpoint, None)


def _allowlist_entry_parses(entry: str) -> bool:
    stripped: Final = entry.strip()
    try:
        urlparse(stripped if "://" in stripped else f"//{stripped}")
    except ValueError:
        return False
    return True


@lru_cache(maxsize=256)
def _allowlist_allows(url: str, entries: tuple[str, ...]) -> bool:
    try:
        urlparse(url)
    except ValueError:
        return False
    return is_url_destination_allowed_by_host(url, [entry for entry in entries if _allowlist_entry_parses(entry)])


def _str_entries(entries: tuple[object, ...]) -> tuple[str, ...]:
    return tuple(entry for entry in entries if isinstance(entry, str))


def _tenant_url_is_allowlisted(url: str) -> bool:
    configured: Final = litellm.provider_url_destination_allowed_hosts
    entries: Final = (configured,) if isinstance(configured, str) else tuple(configured or ())
    return _allowlist_allows(url, _str_entries(entries))


_FLAG_VALUE: Final = TypeAdapter(bool)


@lru_cache(maxsize=8)
def _otel_v2_flag_value_parses(raw_flag: str | None) -> bool:
    if raw_flag is None:
        return True
    try:
        _FLAG_VALUE.validate_python(raw_flag)
    except ValidationError:
        return False
    return True


def _otel_v2_enabled_or_off() -> bool:
    if not _otel_v2_flag_value_parses(os.environ.get(OTEL_V2_ENV)):
        return False
    try:
        return is_otel_v2_enabled()
    except ValidationError:
        return False


def _tenant_host_refused_by_otel_v2(tenant_host: object, url_called: Callable[[str], str]) -> bool:
    if not tenant_host or not _otel_v2_enabled_or_off() or _tenant_url_is_allowlisted(url_called(str(tenant_host))):
        return False
    _warn_host_not_allowlisted(str(tenant_host))
    return True


_LANGFUSE_OTEL_PATH: Final = "/api/public/otel"


def langfuse_otel_endpoint(host: str) -> str:
    normalized: Final = host if host.startswith("http") else f"https://{host}"
    base: Final = (
        normalized.rstrip("/").removesuffix(f"{_LANGFUSE_OTEL_PATH}/v1/traces").removesuffix(_LANGFUSE_OTEL_PATH)
    )
    return f"{base.rstrip('/')}{_LANGFUSE_OTEL_PATH}"


def langfuse_tenant_host_refused_by_otel_v2(params: StandardCallbackDynamicParams) -> bool:
    return _tenant_host_refused_by_otel_v2(params.get("langfuse_host"), langfuse_otel_endpoint)


def langfuse_sdk_tenant_host_refused_by_otel_v2(params: StandardCallbackDynamicParams) -> bool:
    from litellm.integrations.langfuse.langfuse import resolve_langfuse_host

    return _tenant_host_refused_by_otel_v2(params.get("langfuse_host"), resolve_langfuse_host)


def _arize_destination(params: StandardCallbackDynamicParams) -> "_Destination | None":
    from litellm.integrations.arize.arize import ArizeLogger

    config: Final = ArizeLogger.get_arize_config(params.get("arize_otlp_protocol"))
    return (config.endpoint, config.protocol)


def _weave_destination(params: StandardCallbackDynamicParams) -> "_Destination | None":
    from litellm.integrations.weave.weave_otel import weave_otel_endpoint

    return (weave_otel_endpoint(os.environ.get("WANDB_HOST")), None)


def _newrelic_destination(params: StandardCallbackDynamicParams) -> "_Destination | None":
    from litellm.integrations.otel.presets.newrelic import newrelic_dynamic_endpoint

    endpoint: Final = newrelic_dynamic_endpoint(params)
    return (endpoint, None) if endpoint else None


def _mixpanel_destination(params: StandardCallbackDynamicParams) -> "_Destination | None":
    from litellm.integrations.otel.presets.mixpanel import mixpanel_dynamic_endpoint

    endpoint: Final = mixpanel_dynamic_endpoint(params)
    return (endpoint, None) if endpoint else None


#: Callback name -> destination resolver. A backend is destination-capable exactly
#: when it appears here AND in ``DYNAMIC_HEADERS_BY_CALLBACK``: without a header
#: builder the destination would carry no tenant credentials, and the exporter
#: would post the tenant's traffic to the operator's account.
_DESTINATION_BY_CALLBACK: Final[Mapping[str, Callable[[StandardCallbackDynamicParams], "_Destination | None"]]] = (
    MappingProxyType(
        {
            "langfuse_otel": _langfuse_destination,
            "arize": _arize_destination,
            "weave_otel": _weave_destination,
            "newrelic": _newrelic_destination,
            "mixpanel": _mixpanel_destination,
        }
    )
)

#: Headers a destination must carry to authenticate. Several dynamic-header builders
#: gate each credential independently, so a half-configured backend yields a non-empty
#: but unusable header set; accepting it would suppress the operator's own exporter and
#: send the request's whole trace where it cannot be stored.
_REQUIRED_HEADERS_BY_CALLBACK: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {
        "langfuse_otel": frozenset({"Authorization"}),
        "arize": frozenset({"arize-space-id", "api_key"}),
        "weave_otel": frozenset({"Authorization", "project_id"}),
        "newrelic": frozenset({"api-key"}),
        "mixpanel": frozenset({"Authorization"}),
    }
)

_NO_ATTRS: Final[Mapping[str, str]] = MappingProxyType({})


def _arize_project(_params: StandardCallbackDynamicParams) -> Mapping[str, str]:
    from litellm.integrations.arize.arize import ArizeLogger

    project: Final = ArizeLogger.get_arize_config().project_name
    return MappingProxyType({"model_id": project} if project else {})


def _arize_default_project() -> Mapping[str, str]:
    from litellm.integrations.otel.presets.arize import ARIZE_DEFAULT_PROJECT

    return MappingProxyType({"model_id": ARIZE_DEFAULT_PROJECT})


def _langfuse_environment(params: StandardCallbackDynamicParams) -> Mapping[str, str]:
    """The key's or team's ``langfuse_environment``, else ``LANGFUSE_TRACING_ENVIRONMENT``."""
    from litellm.integrations.otel.presets.langfuse import langfuse_environment_attributes

    return MappingProxyType(langfuse_environment_attributes(params.get("langfuse_environment")))


#: Resource attributes a backend gets on every export the team receives, over the
#: span's own resource: ``ARIZE_PROJECT_NAME`` for Arize, the Langfuse environment.
_RESOURCE_ATTRIBUTES_BY_CALLBACK: Final[Mapping[str, Callable[[StandardCallbackDynamicParams], Mapping[str, str]]]] = (
    MappingProxyType({"arize": _arize_project, "langfuse_otel": _langfuse_environment})
)

#: Resource attributes a backend needs on every export to accept it, filled only where
#: the span's own resource names none. Arize rejects a span that names no project.
_RESOURCE_DEFAULTS_BY_CALLBACK: Final[Mapping[str, Callable[[], Mapping[str, str]]]] = MappingProxyType(
    {"arize": _arize_default_project}
)


def _resource_attributes(
    callback_name: str, service_name: str | None, params: StandardCallbackDynamicParams
) -> Mapping[str, str]:
    backend: Final = _RESOURCE_ATTRIBUTES_BY_CALLBACK.get(callback_name)
    return MappingProxyType(
        {
            **({"service.name": service_name} if service_name else {}),
            **(backend(params) if backend is not None else {}),
        }
    )


def _resource_defaults(callback_name: str) -> Mapping[str, str]:
    backend: Final = _RESOURCE_DEFAULTS_BY_CALLBACK.get(callback_name)
    return backend() if backend is not None else _NO_ATTRS


def _span_scope(
    callback_name: str, params: StandardCallbackDynamicParams, langfuse_destination_span_scope: OtelSpanScope
) -> OtelSpanScope:
    if callback_name != "langfuse_otel":
        return "full"
    return params.get("langfuse_span_scope") or langfuse_destination_span_scope


def destination_capable_backends() -> frozenset[str]:
    """Backends a key or team can point at its own account."""
    from litellm.integrations.otel.presets import DYNAMIC_HEADERS_BY_CALLBACK

    return frozenset(_DESTINATION_BY_CALLBACK) & frozenset(DYNAMIC_HEADERS_BY_CALLBACK)


_SAMPLING_RATE_VARS_BY_CALLBACK: Final[Mapping[str, tuple[str, str]]] = MappingProxyType(
    {"arize": ("arize_success_sampling_rate", "arize_error_sampling_rate")}
)


def _sampling_rates(callback_name: str, params: StandardCallbackDynamicParams) -> tuple[float | None, float | None]:
    from litellm.integrations.arize.arize import parse_sampling_rate

    rate_vars: Final = _SAMPLING_RATE_VARS_BY_CALLBACK.get(callback_name)
    if rate_vars is None:
        return (None, None)
    success_var, error_var = rate_vars
    return (
        parse_sampling_rate(params.get(success_var), success_var),
        parse_sampling_rate(params.get(error_var), error_var),
    )


def destination_for(
    callback_name: str,
    params: StandardCallbackDynamicParams,
    service_name: str | None = None,
    capture_message_content: str | None = None,
    excluded_db_systems: frozenset[str] | None = None,
    metadata_keys: tuple[str, ...] | None = None,
    langfuse_destination_span_scope: OtelSpanScope = "full",
) -> OtelDestination | None:
    """The destination ``params`` names for ``callback_name``, or ``None``.

    ``None`` means the caller configured nothing usable for this backend, so the
    request keeps the operator's global exporters. ``service_name`` is the key's or
    team's ``otel_service_name``, which the per-request tracer route applies when the
    backend is not overridden and the destination has to apply once it is.
    """
    from litellm.integrations.otel.presets import DYNAMIC_HEADERS_BY_CALLBACK

    header_builder: Final = DYNAMIC_HEADERS_BY_CALLBACK.get(callback_name)
    destination_builder: Final = _DESTINATION_BY_CALLBACK.get(callback_name)
    if header_builder is None or destination_builder is None:
        return None
    headers: Final = header_builder(params)
    if not headers or not _REQUIRED_HEADERS_BY_CALLBACK[callback_name] <= frozenset(headers):
        return None
    resolved: Final = destination_builder(params)
    if resolved is None:
        return None
    endpoint, protocol = resolved
    success_sampling_rate, error_sampling_rate = _sampling_rates(callback_name, params)
    return OtelDestination(
        endpoint=endpoint,
        headers=MappingProxyType(dict(headers)),
        resource_attributes=_resource_attributes(callback_name, service_name, params),
        resource_defaults=_resource_defaults(callback_name),
        callback_name=callback_name,
        protocol=protocol,
        span_scope=_span_scope(callback_name, params, langfuse_destination_span_scope),
        capture_message_content=capture_message_content,
        excluded_db_systems=excluded_db_systems,
        metadata_keys=metadata_keys or (),
        success_sampling_rate=success_sampling_rate,
        error_sampling_rate=error_sampling_rate,
    )
