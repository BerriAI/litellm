import asyncio
import copy
import json
import logging
import os
import secrets
import time
import traceback
from collections.abc import Container, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import chain, groupby
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, TypeAlias, TypedDict

import fastapi
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, ConfigDict, TypeAdapter
from typing_extensions import ReadOnly

import litellm
from litellm._logging import verbose_db_logger, verbose_logger, verbose_proxy_logger
from litellm.constants import HEALTH_CHECK_TIMEOUT_SECONDS, PROXY_DB_LOOKUP_STALL_WINDOW_SECONDS
from litellm.integrations.SlackAlerting.ms_teams import (
    MS_TEAMS_ALERT_HEADERS,
    build_ms_teams_payload,
    get_ms_teams_webhook_url,
)
from litellm.litellm_core_utils.clientside_credential_handler import (
    _ADMIN_CONFIG_FIELDS_TO_CLEAR_ON_BASE_OVERRIDE,  # pyright: ignore[reportPrivateUsage]  # one canonical list, shared with the router path
    blank_request_credentials_over_configured,
    clientside_credential_keys,
    is_blank_configurable_credential,
    is_blank_credential,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping, prompt_management_callback_names
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.litellm_core_utils.custom_logger_registry import CustomLoggerRegistry
from litellm.litellm_core_utils.get_litellm_params import DATABRICKS_OAUTH_KWARGS_KEYS
from litellm.litellm_core_utils.get_llm_provider_logic import inferred_provider
from litellm.litellm_core_utils.routing_common_utils import resolve_model_group_alias
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.databricks.common_utils import may_call_databricks, surely_calls_databricks
from litellm.proxy._types import (
    AlertType,
    CallInfo,
    EnterpriseLicenseData,
    Litellm_EntityType,
    LiteLLM_UserTable,
    LitellmUserRoles,
    ModelAccessDeniedProxyException,
    ProxyException,
    SpecialModelNames,
    UserAPIKeyAuth,
    WebhookEvent,
)
from litellm.proxy.auth.auth_checks import (
    _resolve_key_models_for_auth_check,  # pyright: ignore[reportPrivateUsage]  # the auth layer's sentinel resolution, reused so /health scopes exactly like a request
    agent_model_grants,
    can_agent_call_model,
    can_key_call_resolved_model,
    can_user_call_model,
    get_user_object,
    key_model_aliases_for_auth_check,
    model_matches_any_wildcard_pattern_in_list,
    team_model_aliases_for_auth_check,
    teamless_caller_auth,
)
from litellm.proxy.auth.auth_exception_handler import (
    _as_proxy_exception,  # pyright: ignore[reportPrivateUsage]  # one auth-failure mapping, shared with user_api_key_auth
)
from litellm.proxy.auth.auth_utils import (
    _BANNED_REQUEST_BODY_PARAMS,  # pyright: ignore[reportPrivateUsage]  # one canonical list, shared with the request-body check
    AWS_CREDENTIAL_AND_REGION_PARAMS,
    STORED_CREDENTIAL_PARAM,
    VERTEX_TARGET_PARAMS,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils import http_parsing_utils
from litellm.proxy.common_utils.model_listing_utils import (
    CallerAliases,
    dispatched_model,
    requestable_alias_names,
)
from litellm.proxy.common_utils.openai_error_payload import proxy_exception_for
from litellm.proxy.db.db_lookup_gate import db_lookup_stall_tracker
from litellm.proxy.db.exception_handler import PrismaDBExceptionHandler
from litellm.proxy.db.health_check_latest import (
    LatestHealthCheckRow,
    query_latest_health_checks,
)
from litellm.proxy.db.proxy_worker_heartbeat import count_live_proxy_workers
from litellm.proxy.deps.database import DatabaseDep
from litellm.proxy.health_check import (  # noqa: F401  # legacy module exports
    ADMIN_ONLY_HEALTH_DISPLAY_PARAMS,
    _clean_endpoint_data,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _update_litellm_params_for_health_check,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    clean_endpoint_data,
    deployments_targeted_by_name,
    health_check_filter_kwargs_from_general_settings,
    perform_health_check,
    resolve_health_check_mode,
    run_with_timeout,
    update_litellm_params_for_health_check,
)
from litellm.proxy.middleware.admission_control_middleware import (
    get_admission_control_stats,
)
from litellm.proxy.middleware.in_flight_requests_middleware import (
    get_in_flight_requests,
)
from litellm.proxy.route_metadata import RouteCategory, route_category
from litellm.proxy.shutdown.graceful_shutdown_manager import GracefulShutdownManager
from litellm.repositories.database import Database
from litellm.router import Router
from litellm.router_api import deployment_usable_by_team
from litellm.secret_managers.main import get_secret_bool
from litellm.types.proxy.litellm_pre_call_utils import RedactedDict, SecretFields
from litellm.types.router import reject_server_owned_wif_fields
from litellm.types.utils import AdminApiKeySecretReference, CustomPricingLiteLLMParams, admin_api_key_secret_reference

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy.utils import PrismaClient

#### Health ENDPOINTS ####


class _HealthBacklogResponse(TypedDict):
    in_flight_requests: ReadOnly[int]
    admitted_requests: ReadOnly[int]
    queued_requests: ReadOnly[int]
    rejected_requests: ReadOnly[int]


def _reject_os_environ_references(params: object) -> None:
    """
    Validate that the provided params do not contain any ``os.environ/``
    references. Values with that prefix are expected to come only from
    server-side configuration (already resolved before reaching here). If a
    request-supplied value still carries the prefix, raise ``HTTPException``.
    """
    if not isinstance(params, dict):
        return

    stack: Final[list[object]] = [params]
    seen: Final[set[int]] = {id(params)}

    while stack:
        src = stack.pop()
        if isinstance(src, dict):
            values: Iterable[object] = src.values()
        elif isinstance(src, list):
            values = src
        else:
            continue

        for value in values:
            if isinstance(value, str) and value.startswith("os.environ/"):
                raise HTTPException(
                    status_code=400,
                    detail={"error": "Environment variable references are not permitted in request parameters."},
                )
            if isinstance(value, (dict, list)) and id(value) not in seen:
                seen.add(id(value))
                stack.append(value)


_CONFIG_CONNECTION_FIELDS: Final[frozenset[str]] = frozenset(
    (
        *_ADMIN_CONFIG_FIELDS_TO_CLEAR_ON_BASE_OVERRIDE,
        *clientside_credential_keys,
        "litellm_credential_name",
    )
)


_BANNED_CONNECTION_PARAMS: Final[tuple[str, ...]] = tuple(
    param
    for param in _BANNED_REQUEST_BODY_PARAMS
    if param not in VERTEX_TARGET_PARAMS
    and param not in AWS_CREDENTIAL_AND_REGION_PARAMS
    and param not in CustomPricingLiteLLMParams.model_fields
    and param != STORED_CREDENTIAL_PARAM
)


def _request_inherits_config_credentials(
    config_params: Mapping[str, object],
    request_params: Mapping[str, object],
    allow_client_side_credentials: bool,
    *,
    selected_by_id: bool,
) -> bool:
    """Whether the configuration's credentials are this request's to be probed with.

    The configuration reached here by matching the request's model string, which
    also matches wildcard routes and unrelated deployments that merely serve the
    same model, so a request naming a stored credential of its own has already
    said where its credentials come from and does not borrow that one's. A request
    bringing its own ``api_key`` describes its own connection when matched only by
    model name. A blank name or key is no name or key: ``load_credentials_from_list``
    resolves nothing from it, so it must not cost the request the credentials it
    would otherwise be probed with.
    """
    requested_credential: Final = request_params.get("litellm_credential_name")
    if requested_credential and requested_credential != config_params.get("litellm_credential_name"):
        return False
    if not selected_by_id and not is_blank_credential(request_params.get("api_key")):
        return False
    if allow_client_side_credentials:
        return True
    set_params: Final = frozenset(
        key for key, value in request_params.items() if not is_blank_configurable_credential(key, value)
    )
    return not any(param in set_params for param in _BANNED_CONNECTION_PARAMS)


def _admin_api_key_from_request(
    request_litellm_params: Mapping[str, object], call_params: Mapping[str, object]
) -> Mapping[str, object]:
    """Only reached once the model auth check passed, which refuses an ``oidc/`` api_key from anyone but a proxy
    admin."""
    marked: Final = admin_api_key_secret_reference({**call_params, "api_key": request_litellm_params.get("api_key")})
    api_key: Final = marked.get("api_key")
    return MappingProxyType({"api_key": api_key} if isinstance(api_key, AdminApiKeySecretReference) else {})


def _config_base_for_health_check(
    config_params: Mapping[str, object],
    request_params: Mapping[str, object],
    allow_client_side_credentials: bool = False,
    *,
    selected_by_id: bool,
) -> dict[str, object]:
    """Return the configured parameters to merge under a connection-test request.

    A request that sets its own connection fields, brings an ``api_key`` when
    matched only by model name, or names its own stored credential describes a
    connection of its own, so the configuration's credentials are not carried
    into it. Anything the request does not set still comes from the configuration,
    which is what lets a request name a configured model and test it as configured.

    ``litellm_credential_name`` is dropped alongside the literal credential
    fields: it names a stored credential that ``load_credentials_from_list``
    resolves into the same secrets further down the call, so leaving it in place
    would reintroduce them by reference.
    """
    if _request_inherits_config_credentials(
        config_params,
        request_params,
        allow_client_side_credentials,
        selected_by_id=selected_by_id,
    ):
        return dict(config_params)
    return {key: value for key, value in config_params.items() if key not in _CONFIG_CONNECTION_FIELDS}


_DATABRICKS_CONFIGURED_AUTH_FIELDS: Final = frozenset(
    {*DATABRICKS_OAUTH_KWARGS_KEYS, "api_key", "litellm_credential_name"}
)


def _without_configured_databricks_auth(
    config_base: Mapping[str, object], request_params: Mapping[str, object], retarget: Mapping[str, object]
) -> dict[str, object]:  # mutable-ok: the merge base the probe params are built on
    """A probe that sends any part of its own Databricks pair is authenticated by that pair alone, as a routed request
    is, so the configured key, pair and stored credential stay out while the stored credential's other values stay.
    A probe that chose its own endpoint gets no configured pair, from the deployment or a stored credential."""
    sends_pair: Final = any(not is_blank_credential(request_params.get(key)) for key in DATABRICKS_OAUTH_KWARGS_KEYS)
    chose_endpoint: Final = any(not is_blank_credential(request_params.get(key)) for key in ("api_base", "base_url"))
    if not _may_probe_databricks(config_base, request_params, retarget) or not (sends_pair or chose_endpoint):
        return dict(config_base)
    name: Final = config_base.get("litellm_credential_name")
    stored: Final = CredentialAccessor.get_credential_values(name) if isinstance(name, str) and name else {}
    configured: Final = {**config_base, **stored}
    if not sends_pair and not any(configured.get(key) for key in DATABRICKS_OAUTH_KWARGS_KEYS):
        return dict(config_base)
    dropped: Final = _configured_auth_a_probe_replaces(config_base, request_params, retarget)
    if not sends_pair:
        return {key: value for key, value in config_base.items() if key not in dropped}
    return {key: value for key, value in configured.items() if key not in dropped}


def _configured_auth_a_probe_replaces(*params: Mapping[str, object]) -> frozenset[str]:
    """The configured pair and stored credential, plus the configured key when the probe surely calls Databricks, since
    a probe that may render to another provider keeps that provider's key."""
    called_with: Final = dict(chain.from_iterable(each.items() for each in params))
    surely: Final = surely_calls_databricks(_declared_provider(called_with), *params)
    return _DATABRICKS_CONFIGURED_AUTH_FIELDS if surely else _DATABRICKS_CONFIGURED_AUTH_FIELDS - {"api_key"}


def _without_a_stored_databricks_pair_at_a_probe_endpoint(
    probe_params: Mapping[str, object],
    request_params: Mapping[str, object],
    config_base: Mapping[str, object],
    retarget: Mapping[str, object],
) -> dict[str, object]:  # mutable-ok: the probe params the health check is built from
    """A probe that chose its own endpoint or sends any part of its own pair never loads a stored credential holding a
    Databricks pair, whoever named it, since the stored pair would go to that endpoint's token URL or complete the
    probe's half. The credential's other values stay while the probe keeps the configured endpoint."""
    chose_endpoint: Final = any(not is_blank_credential(request_params.get(key)) for key in ("api_base", "base_url"))
    sends_pair: Final = any(not is_blank_credential(request_params.get(key)) for key in DATABRICKS_OAUTH_KWARGS_KEYS)
    name: Final = probe_params.get("litellm_credential_name")
    if not (chose_endpoint or sends_pair) or not isinstance(name, str):
        return dict(probe_params)
    if not _may_probe_databricks(config_base, probe_params, retarget):
        return dict(probe_params)
    stored: Final = CredentialAccessor.get_credential_values(name) if name else {}
    dropped: Final = _configured_auth_a_probe_replaces(config_base, probe_params, retarget)
    held: Final = (dropped - {"litellm_credential_name"}) if sends_pair else DATABRICKS_OAUTH_KWARGS_KEYS
    if not any(stored.get(key) for key in held):
        return dict(probe_params)
    kept: Final = {} if chose_endpoint else {key: value for key, value in stored.items() if key not in dropped}
    return {**kept, **{key: value for key, value in probe_params.items() if key != "litellm_credential_name"}}


def _health_check_retarget(model_info: Mapping[str, object]) -> Mapping[str, object]:
    """The params ``update_litellm_params_for_health_check`` lays over the probe, which can change its provider."""
    params: Final = as_str_mapping(model_info.get("health_check_params")) or {}
    model: Final = model_info.get("health_check_model")
    return {**params, **({} if model is None else {"model": model})}


def _may_probe_databricks(*params: Mapping[str, object]) -> bool:
    integrations: Final = frozenset(
        prompt_management_callback_names(
            litellm._known_custom_logger_compatible_callbacks  # pyright: ignore[reportPrivateUsage]  # the prompt manager lookup reads this same list
        )
    )
    return any(may_call_databricks(_declared_provider(each), each, integrations) for each in params)


def _declared_provider(params: Mapping[str, object]) -> str | None:
    provider: Final = params.get("custom_llm_provider")
    if isinstance(provider, str):
        return provider
    model: Final = params.get("model")
    return inferred_provider(model if isinstance(model, str) else None)


def _model_info_for_mode_resolution(
    model_info: Mapping[str, object], stored_params: Mapping[str, object], request_params: Mapping[str, object]
) -> Mapping[str, object]:
    stored_model: Final = stored_params.get("model")
    if stored_model is None or request_params.get("model") in (None, stored_model):
        return model_info
    return {key: value for key, value in model_info.items() if key != "mode"}


def _string_mode_or_bad_request(params_mode: object) -> str | None:
    if params_mode is None or isinstance(params_mode, str):
        return params_mode
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail={"error": f"litellm_params.mode must be a string, got {type(params_mode).__name__}"},
    )


def get_callback_identifier(callback):
    """
    Get the callback identifier string, handling both strings and objects.

    This function extracts a string identifier from a callback, which can be:
    - A string (returned as-is)
    - An object with a callback_name attribute
    - An object registered in CustomLoggerRegistry
    - Falls back to callback_name() helper function

    Args:
        callback: The callback to identify (can be str or object)

    Returns:
        str: The callback identifier string
    """
    if isinstance(callback, str):
        return callback
    if hasattr(callback, "callback_name") and callback.callback_name:
        return callback.callback_name
    if hasattr(callback, "__class__"):
        callback_strs: Final = CustomLoggerRegistry.get_all_callback_strs_from_class_type(callback.__class__)
        if hasattr(callback, "callback_name") and callback.callback_name in callback_strs:
            return callback.callback_name
        if callback_strs:
            return callback_strs[0]
    return callback_name(callback)


router: Final = APIRouter()
_OBJECT_MAPPING: Final = TypeAdapter(Mapping[str, object])
_OBJECTS: Final = TypeAdapter(tuple[object, ...])
_DEPLOYMENTS: Final = TypeAdapter(tuple[Mapping[str, object], ...])


class _ModelGrants(BaseModel):
    model_config = ConfigDict(frozen=True, from_attributes=True)

    models: tuple[object, ...] = ()


class _ModelInfoAccessGroups(BaseModel):
    model_config = ConfigDict(frozen=True)

    access_groups: tuple[object, ...]


class _DeploymentAccessGroups(BaseModel):
    model_config = ConfigDict(frozen=True)

    model_info: _ModelInfoAccessGroups


services = (
    Literal[
        "slack_budget_alerts",
        "langfuse",
        "langfuse_otel",
        "slack",
        "ms_teams",
        "openmeter",
        "webhook",
        "email",
        "braintrust",
        "datadog",
        "datadog_llm_observability",
        "generic_api",
        "arize",
        "galileo",
        "newrelic",
        "pointfive",
        "signoz",
        "sqs",
    ]
    | str
)


_SERVICES_WITH_DEDICATED_CHECK: Final = frozenset(
    (
        "slack_budget_alerts",
        "email",
        "langfuse",
        "slack",
        "ms_teams",
        "webhook",
        "datadog",
        "datadog_metrics",
        "arize",
        "galileo",
        "newrelic",
        "pointfive",
        "sqs",
        "aws_sqs",
    )
)
_SERVICES_TESTABLE_ONLY_VIA_SUCCESS_CALLBACK: Final = frozenset(("custom_callback_api",))


def _testable_services() -> frozenset[str]:
    return (
        _SERVICES_WITH_DEDICATED_CHECK
        | _SERVICES_TESTABLE_ONLY_VIA_SUCCESS_CALLBACK
        | frozenset(
            litellm._known_custom_logger_compatible_callbacks  # pyright: ignore[reportPrivateUsage]  # no public alias for the callback Literal's args
        )
    )


def _is_testable_service(service: str) -> bool:
    return service in _testable_services()


def _callback_matches(service: str, cb: object) -> bool:
    callback_name: Final = getattr(cb, "callback_name", None)
    if service in (cb, callback_name, get_callback_identifier(cb)):
        return True
    return (
        not callback_name
        and service not in _SERVICES_WITH_DEDICATED_CHECK
        and service in _unnamed_callback_aliases(type(cb))
    )


def _unnamed_callback_aliases(callback_type: type) -> frozenset[str]:
    """A logger built from a bare config string carries no name, so its class aliases and its package name stand in."""
    return frozenset(CustomLoggerRegistry.get_all_callback_strs_from_class_type(callback_type)) | frozenset(
        callback_type.__module__.split(".")
    )


def _service_configured_in(service: str, callbacks: Sequence[object]) -> bool:
    return any(_callback_matches(service, cb) for cb in callbacks)


class _ServiceTestErrorDetail(TypedDict):
    error: ReadOnly[str]


class _ServiceTestSuccessResponse(TypedDict):
    status: ReadOnly[str]
    message: ReadOnly[str]


@router.get(
    "/test",
    tags=["health"],
    dependencies=[Depends(user_api_key_auth)],
)
async def test_endpoint(request: Request):
    """
    [DEPRECATED] use `/health/liveliness` instead.

    A test endpoint that pings the proxy server to check if it's healthy.

    Parameters:
        request (Request): The incoming request.

    Returns:
        dict: A dictionary containing the route of the request URL.
    """
    # ping the proxy server to check if its healthy
    # Inline import — auth_utils participates in a proxy import cycle.
    from litellm.proxy.auth.auth_utils import get_request_route  # noqa: PLC0415

    return {"route": get_request_route(request)}


@router.get(
    "/health/services",
    tags=["health"],
    dependencies=[Depends(user_api_key_auth)],
)
async def health_services_endpoint(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    service: services = fastapi.Query(description="Specify the service being hit."),
):
    """
    Use this admin-only endpoint to check if the service is healthy.

    Example:
    ```
    curl -L -X GET 'http://0.0.0.0:4000/health/services?service=datadog' \
    -H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    """
    try:
        from litellm.proxy.proxy_server import (
            general_settings,
            prisma_client,
            proxy_logging_obj,
        )

        if service is None:
            raise HTTPException(status_code=400, detail={"error": "Service must be specified."})

        if not _is_testable_service(service):
            raise HTTPException(
                status_code=400,
                detail={"error": f"Service must be in list. Service={service} not in {sorted(_testable_services())}"},
            )

        service_in_success_callbacks: Final = _service_configured_in(service, litellm.success_callback)
        logger_without_dedicated_check_configured: Final = (
            service not in _SERVICES_WITH_DEDICATED_CHECK
            and _service_configured_in(service, litellm.logging_callback_manager.get_all_callbacks())
        )

        if (
            service == "openmeter"
            or service == "braintrust"
            or service == "generic_api"
            or (service_in_success_callbacks and service not in ("langfuse", "pointfive", "sqs", "aws_sqs"))
            or logger_without_dedicated_check_configured
        ):
            _ = await litellm.acompletion(
                model="openai/litellm-mock-response-model",
                messages=[{"role": "user", "content": "Hey, how's it going?"}],
                user="litellm:/health/services",
                mock_response="This is a mock response",
            )
            return {
                "status": "success",
                "message": f"Mock LLM request made - check {service}.",
            }
        elif service == "datadog":
            from litellm.integrations.datadog.datadog import DataDogLogger

            datadog_logger: Final = DataDogLogger()
            response = await datadog_logger.async_health_check()
            return {
                "status": response["status"],
                "message": (response["error_message"] if response["status"] == "unhealthy" else "Datadog is healthy"),
            }
        elif service == "datadog_metrics":
            from litellm.integrations.datadog.datadog_metrics import (
                DatadogMetricsLogger,
            )
            from litellm.litellm_core_utils.litellm_logging import (
                get_custom_logger_compatible_class,
            )

            datadog_metrics_logger = get_custom_logger_compatible_class("datadog_metrics")
            if datadog_metrics_logger is None:
                datadog_metrics_logger = DatadogMetricsLogger(start_periodic_flush=False)
            assert isinstance(datadog_metrics_logger, DatadogMetricsLogger)
            response = await datadog_metrics_logger.async_health_check()
            return {
                "status": response["status"],
                "message": (
                    response["error_message"] if response["status"] == "unhealthy" else "Datadog Metrics is healthy"
                ),
            }
        elif service == "arize":
            from litellm.integrations.arize.arize import ArizeLogger

            arize_logger: Final = ArizeLogger()
            response = await arize_logger.async_health_check()
            return {
                "status": response["status"],
                "message": (response["error_message"] if response["status"] == "unhealthy" else "Arize is healthy"),
            }
        elif service == "galileo":
            from litellm.integrations.galileo import GalileoObserve

            galileo_logger: Final = GalileoObserve()
            response = await galileo_logger.async_health_check()
            return {
                "status": response["status"],
                "message": (response["error_message"] if response["status"] == "unhealthy" else "Galileo is healthy"),
            }
        elif service == "langfuse":
            from litellm.integrations.langfuse.langfuse import LangFuseLogger

            langfuse_logger: Final = LangFuseLogger()
            auth_failure: Final = langfuse_logger.api_client.auth_check()
            if auth_failure is not None:
                raise ValueError(f"langfuse auth_check failed: {auth_failure.reason}")
            _ = litellm.completion(
                model="openai/litellm-mock-response-model",
                messages=[{"role": "user", "content": "Hey, how's it going?"}],
                user="litellm:/health/services",
                mock_response="This is a mock response",
            )
            return {
                "status": "success",
                "message": "Mock LLM request made - check langfuse.",
            }
        elif service == "newrelic":
            if not _is_proxy_admin(user_api_key_dict):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail={"error": "Only proxy admins can trigger the New Relic test event."},
                )
            from litellm.integrations.newrelic.newrelic import NewRelicLogger

            newrelic_logger: Final = NewRelicLogger()
            response = await newrelic_logger.async_health_check()
            return {
                "status": response["status"],
                "message": (
                    response["error_message"]
                    if response["status"] == "unhealthy"
                    else "New Relic is healthy — test event sent"
                ),
            }

        elif service == "pointfive":
            if not _is_proxy_admin(user_api_key_dict):
                non_admin_detail: Final[_ServiceTestErrorDetail] = {
                    "error": "Only proxy admins can trigger the PointFive liveness ping."
                }
                raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=non_admin_detail)
            from litellm.integrations.pointfive import PointFiveLogger

            try:
                pointfive_logger: Final = PointFiveLogger(start_periodic_flush=False)
            except ValueError as missing_key:
                # No key configured is the answer the operator asked for, not a server error.
                no_key: Final[_ServiceTestSuccessResponse] = {"status": "unhealthy", "message": str(missing_key)}
                return no_key
            response = await pointfive_logger.async_health_check()
            pointfive_health: Final[_ServiceTestSuccessResponse] = {
                "status": response["status"],
                "message": (response["error_message"] if response["status"] == "unhealthy" else "PointFive is healthy")
                or "PointFive is healthy",
            }
            return pointfive_health
        if service == "webhook":
            if not _is_proxy_admin(user_api_key_dict):
                webhook_non_admin_detail: Final[_ServiceTestErrorDetail] = {
                    "error": "Only proxy admins can trigger the webhook test alert."
                }
                raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=webhook_non_admin_detail)
            user_info: Final = CallInfo(
                token=user_api_key_dict.token or "",
                spend=1,
                max_budget=0,
                user_id=user_api_key_dict.user_id,
                key_alias=user_api_key_dict.key_alias,
                team_id=user_api_key_dict.team_id,
                event_group=Litellm_EntityType.KEY,
            )
            await proxy_logging_obj.budget_alerts(
                type="user_budget",
                user_info=user_info,
            )
            return {
                "status": "success",
                "message": "Mock Webhook Alert sent, verify Webhook Alert Received",
            }
        elif service in ("sqs", "aws_sqs"):
            from litellm.integrations.sqs import SQSLogger

            sqs_logger: Final = SQSLogger()
            response = await sqs_logger.async_health_check()
            return {
                "status": response["status"],
                "message": response["error_message"],
            }

        if service == "slack" or service == "slack_budget_alerts":
            if "slack" in general_settings.get("alerting", []):
                slack_alerting: Final = proxy_logging_obj.slack_alerting_instance
                tested_alert_types: Final = (
                    tuple(
                        alert_type
                        for alert_type in slack_alerting.alert_to_webhook_url
                        if alert_type in slack_alerting.alert_types
                    )
                    if slack_alerting.alert_to_webhook_url is not None
                    else (AlertType.budget_alerts,)
                )
                without_webhook: Final = tuple(
                    alert_type for alert_type in tested_alert_types if not slack_alerting.has_slack_webhook(alert_type)
                )
                if without_webhook:
                    missing_slack_webhook_detail: Final[_ServiceTestErrorDetail] = {
                        "error": "Missing SLACK_WEBHOOK_URL / ALERTING_WEBHOOK_URL from environment, needed for "
                        f"{', '.join(without_webhook)}. Unable to test this."
                    }
                    raise HTTPException(status_code=422, detail=missing_slack_webhook_detail)
                # test_message = f"""\n🚨 `ProjectedLimitExceededError` 💸\n\n`Key Alias:` litellm-ui-test-alert \n`Expected Day of Error`: 28th March \n`Current Spend`: $100.00 \n`Projected Spend at end of month`: $1000.00 \n`Soft Limit`: $700"""
                # check if user has opted into unique_alert_webhooks
                if proxy_logging_obj.slack_alerting_instance.alert_to_webhook_url is not None:
                    for alert_type in proxy_logging_obj.slack_alerting_instance.alert_to_webhook_url:
                        # only test alert if it's in active alert types
                        if (
                            proxy_logging_obj.slack_alerting_instance.alert_types is not None
                            and alert_type not in proxy_logging_obj.slack_alerting_instance.alert_types
                        ):
                            continue

                        test_message = "default test message"
                        if alert_type == AlertType.llm_exceptions:
                            test_message = "LLM Exception test alert"
                        elif alert_type == AlertType.llm_too_slow:
                            test_message = "LLM Too Slow test alert"
                        elif alert_type == AlertType.llm_requests_hanging:
                            test_message = "LLM Requests Hanging test alert"
                        elif alert_type == AlertType.budget_alerts:
                            test_message = "Budget Alert test alert"
                        elif alert_type == AlertType.db_exceptions:
                            test_message = "DB Exception test alert"
                        elif alert_type == AlertType.outage_alerts:
                            test_message = "Outage Alert Exception test alert"
                        elif alert_type == AlertType.daily_reports:
                            test_message = "Daily Reports test alert"
                        else:
                            test_message = "Budget Alert test alert"

                        await proxy_logging_obj.alerting_handler(
                            message=test_message, level="Low", alert_type=alert_type
                        )
                else:
                    await proxy_logging_obj.alerting_handler(
                        message="This is a test slack alert message",
                        level="Low",
                        alert_type=AlertType.budget_alerts,
                    )

                if prisma_client is not None:
                    asyncio.create_task(proxy_logging_obj.slack_alerting_instance.send_monthly_spend_report())
                    asyncio.create_task(proxy_logging_obj.slack_alerting_instance.send_weekly_spend_report())

                alert_types = proxy_logging_obj.slack_alerting_instance.alert_types or []
                alert_types = list(alert_types)
                return {
                    "status": "success",
                    "alert_types": alert_types,
                    "message": "Mock Slack Alert sent, verify Slack Alert Received on your channel",
                }
            else:
                raise HTTPException(
                    status_code=422,
                    detail={"error": f'"{service}" not in proxy config: general_settings. Unable to test this.'},
                )
        if service == "ms_teams":
            if "ms_teams" not in general_settings.get("alerting", ()):
                not_configured_detail: Final[_ServiceTestErrorDetail] = {
                    "error": f'"{service}" not in proxy config: general_settings. Unable to test this.'
                }
                raise HTTPException(status_code=422, detail=not_configured_detail)
            ms_teams_webhook_url: Final = get_ms_teams_webhook_url()
            if ms_teams_webhook_url is None:
                missing_webhook_detail: Final[_ServiceTestErrorDetail] = {
                    "error": "MS_TEAMS_WEBHOOK_URL not set. Unable to test this."
                }
                raise HTTPException(status_code=422, detail=missing_webhook_detail)
            ms_teams_test_message: Final = (
                f"Alert type: `{AlertType.budget_alerts.value}`\nLevel: `Low`\n"
                f"Timestamp: `{datetime.now().strftime('%H:%M:%S')}`\n\n"
                "Message: This is a test MS Teams alert message"
            )
            ms_teams_response: Final = await proxy_logging_obj.slack_alerting_instance.async_http_handler.post(
                url=ms_teams_webhook_url,
                headers=dict(MS_TEAMS_ALERT_HEADERS),
                data=json.dumps(build_ms_teams_payload(ms_teams_test_message)),
            )
            if ms_teams_response.status_code >= 400:
                delivery_failed_detail: Final[_ServiceTestErrorDetail] = {
                    "error": f"MS Teams webhook returned status {ms_teams_response.status_code}: {ms_teams_response.text}"
                }
                raise HTTPException(status_code=500, detail=delivery_failed_detail)
            ms_teams_success: Final[_ServiceTestSuccessResponse] = {
                "status": "success",
                "message": "Mock MS Teams Alert sent, verify MS Teams Alert Received in your channel",
            }
            return ms_teams_success
        if service == "email":
            webhook_event: Final = WebhookEvent(
                event="key_created",
                event_group=Litellm_EntityType.KEY,
                event_message="Test Email Alert",
                token=user_api_key_dict.token or "",
                key_alias="Email Test key (This is only a test alert key. DO NOT USE THIS IN PRODUCTION.)",
                spend=0,
                max_budget=0,
                user_id=user_api_key_dict.user_id,
                user_email=os.getenv("TEST_EMAIL_ADDRESS"),
                team_id=user_api_key_dict.team_id,
            )

            # use create task - this can take 10 seconds. don't keep ui users waiting for notification to check their email
            await proxy_logging_obj.slack_alerting_instance.send_key_created_or_user_invited_email(
                webhook_event=webhook_event
            )

            return {
                "status": "success",
                "message": "Mock Email Alert sent, verify Email Alert Received",
            }

        raise HTTPException(
            status_code=400,
            detail={
                "error": f"Service={service} is not configured as a callback, add it to litellm_settings.callbacks."
            },
        )

    except Exception as e:
        verbose_proxy_logger.error("litellm.proxy.proxy_server.health_services_endpoint(): Exception occured - %s", e)
        verbose_proxy_logger.debug(traceback.format_exc())
        if isinstance(e, ProxyException):
            raise
        raise proxy_exception_for(e, default_status_code=status.HTTP_500_INTERNAL_SERVER_ERROR) from e


def convert_health_check_to_dict(
    check: "prisma_models.LiteLLM_HealthCheckTable | LatestHealthCheckRow",
) -> dict[str, object]:
    """Convert health check database record to dictionary format"""
    return {
        "health_check_id": check.health_check_id,
        "model_name": check.model_name,
        "model_id": check.model_id,
        "status": check.status,
        "healthy_count": check.healthy_count,
        "unhealthy_count": check.unhealthy_count,
        "error_message": check.error_message,
        "response_time_ms": check.response_time_ms,
        "details": check.details,
        "checked_by": check.checked_by,
        "checked_at": check.checked_at.isoformat() if check.checked_at else None,
        "created_at": check.created_at.isoformat() if check.created_at else None,
    }


_convert_health_check_to_dict: Final = convert_health_check_to_dict


def _check_prisma_client():
    """Helper to check if prisma_client is available and raise appropriate error"""
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "Database not initialized"},
        )
    return prisma_client


async def _save_health_check_to_db(
    prisma_client: "PrismaClient",
    model_name: str,
    healthy_endpoints: Sequence[Mapping[str, object]],
    unhealthy_endpoints: Sequence[Mapping[str, object]],
    start_time: float,
    user_id: str | None,
    model_id: str | None = None,
):
    """Helper function to save health check results to database"""
    try:
        # Extract error message from first unhealthy endpoint if available
        error_message: Final = (
            str(unhealthy_endpoints[0]["error"])[:500]
            if unhealthy_endpoints and unhealthy_endpoints[0].get("error")
            else None
        )

        await prisma_client.save_health_check_result(
            model_name=model_name,
            model_id=model_id,
            status="healthy" if healthy_endpoints else "unhealthy",
            healthy_count=len(healthy_endpoints),
            unhealthy_count=len(unhealthy_endpoints),
            error_message=error_message,
            response_time_ms=(time.time() - start_time) * 1000,
            details=None,  # Skip details for now to avoid JSON serialization issues
            checked_by=user_id,
        )
    except Exception as db_error:
        verbose_proxy_logger.warning("Failed to save health check to database for model %s: %s", model_name, db_error)
        # Continue execution - don't let database save failure break health checks


def _build_model_param_to_info_mapping(model_list: list) -> dict:
    """
    Build a mapping from model parameter to model info (model_name, model_id).

    Multiple models might share the same model parameter, so we use a list.

    Args:
        model_list: List of model configurations

    Returns:
        Dictionary mapping model parameter to list of model info dicts
    """
    model_param_to_info: Final[dict] = {}
    for model in model_list:
        model_info = model.get("model_info", {})
        model_name = model.get("model_name")
        model_id = model_info.get("id")
        litellm_params = model.get("litellm_params", {})
        model_param = litellm_params.get("model")

        if model_param and model_name:
            if model_param not in model_param_to_info:
                model_param_to_info[model_param] = []
            model_param_to_info[model_param].append(
                {
                    "model_name": model_name,
                    "model_id": model_id,
                }
            )
    return model_param_to_info


_ModelInfos: TypeAlias = tuple[Mapping[str, object], ...]
_MODEL_INFOS_BY_PARAM: Final = TypeAdapter(Mapping[str, _ModelInfos])


def _info_model_id(info: Mapping[str, object]) -> str:
    model_id: Final = info.get("model_id")
    return str(model_id) if model_id else ""


def _model_infos_by_id(model_infos_by_param: Mapping[str, _ModelInfos]) -> Mapping[str, _ModelInfos]:
    with_ids: Final = sorted(
        (info for info in chain.from_iterable(model_infos_by_param.values()) if info.get("model_id")),
        key=_info_model_id,
    )
    return MappingProxyType({model_id: tuple(infos) for model_id, infos in groupby(with_ids, key=_info_model_id)})


def _model_infos_for_endpoint(
    model_infos_by_param: Mapping[str, _ModelInfos],
    model_infos_by_id: Mapping[str, _ModelInfos],
    endpoint: Mapping[str, object],
) -> _ModelInfos:
    """By ``model_id`` when the endpoint has one, else by model string.

    The check rewrites ``litellm_params.model`` in place (it strips ``bedrock/``), so a result read back from the
    shared cache can carry a model string the local deployment list never had.
    """
    endpoint_model_id: Final = endpoint.get("model_id")
    if endpoint_model_id:
        return model_infos_by_id.get(str(endpoint_model_id), ())
    model_param: Final = endpoint.get("model")
    return model_infos_by_param.get(model_param, ()) if isinstance(model_param, str) else ()


def _aggregate_health_check_results(
    model_param_to_info: Mapping[str, object],
    healthy_endpoints: Sequence[Mapping[str, object]],
    unhealthy_endpoints: Sequence[Mapping[str, object]],
) -> dict:
    """
    Aggregate health check results per unique model.

    Uses (model_id, model_name) as key, or (None, model_name) if model_id is None.

    Args:
        model_param_to_info: Mapping from model parameter to model info
        healthy_endpoints: List of healthy endpoint results
        unhealthy_endpoints: List of unhealthy endpoint results

    Returns:
        Dictionary mapping (model_id, model_name) to aggregated health check results
    """
    model_results: Final = {}
    infos_by_param: Final = _MODEL_INFOS_BY_PARAM.validate_python(model_param_to_info)
    infos_by_id: Final = _model_infos_by_id(infos_by_param)

    # Process healthy endpoints
    for endpoint in healthy_endpoints:
        for model_info in _model_infos_for_endpoint(infos_by_param, infos_by_id, endpoint):
            key = (model_info["model_id"], model_info["model_name"])
            if key not in model_results:
                model_results[key] = {
                    "model_name": model_info["model_name"],
                    "model_id": model_info["model_id"],
                    "healthy_count": 0,
                    "unhealthy_count": 0,
                    "error_message": None,
                }
            model_results[key]["healthy_count"] += 1

    # Process unhealthy endpoints
    for endpoint in unhealthy_endpoints:
        error_message = endpoint.get("error")
        for model_info in _model_infos_for_endpoint(infos_by_param, infos_by_id, endpoint):
            key = (model_info["model_id"], model_info["model_name"])
            if key not in model_results:
                model_results[key] = {
                    "model_name": model_info["model_name"],
                    "model_id": model_info["model_id"],
                    "healthy_count": 0,
                    "unhealthy_count": 0,
                    "error_message": None,
                }
            model_results[key]["unhealthy_count"] += 1
            # Use the first error message encountered
            if not model_results[key]["error_message"] and error_message:
                model_results[key]["error_message"] = str(error_message)[:500]

    return model_results


class _AggregatedHealthResult(TypedDict):
    """One entry of ``_aggregate_health_check_results``: a model's counts for this cycle."""

    model_name: ReadOnly[str]
    model_id: ReadOnly[str | None]
    healthy_count: ReadOnly[int]
    unhealthy_count: ReadOnly[int]
    error_message: ReadOnly[str | None]


def _new_health_status(result: _AggregatedHealthResult) -> str:
    return "healthy" if result["healthy_count"] > 0 else "unhealthy"


_LatestCheckKey: TypeAlias = tuple[str, str] | str


def _latest_check_key(model_id: str | None, model_name: str) -> _LatestCheckKey:
    """A row is the previous check only for its own model id and name, so names sharing an id never skip each other."""
    return (model_id, model_name) if model_id else model_name


def _should_persist_health_check_result(
    result: _AggregatedHealthResult, latest_checks_map: Mapping[_LatestCheckKey, LatestHealthCheckRow]
) -> bool:
    """
    True when this result has to be written: no previous row, the status changed, or the
    previous row is older than one hour (periodic refresh while the status is stable).
    """
    lookup_key: Final = _latest_check_key(result["model_id"], result["model_name"])
    last_check: Final = latest_checks_map.get(lookup_key)
    if last_check is None or last_check.status != _new_health_status(result):
        return True
    time_since_last_check: Final = (datetime.now(timezone.utc) - last_check.checked_at).total_seconds()
    return time_since_last_check >= 3600  # 1 hour threshold


async def _save_health_check_results_if_changed(
    prisma_client: "PrismaClient",
    model_results: Mapping[object, _AggregatedHealthResult],
    latest_checks_map: Mapping[_LatestCheckKey, LatestHealthCheckRow],
    start_time: float,
    checked_by: str | None = None,
) -> bool:
    """
    Save health check results to database, but only if status changed or >1 hour since last save.

    OPTIMIZATION: Only saves to database if the status has changed from the last saved check.
    This dramatically reduces database writes when health status remains stable.

    - Stable systems: ~1 write/hour per model (instead of 12 writes/hour with 5-min intervals)
    - Status changes: Immediate write (no delay)
    - Result: ~92% reduction in DB writes for stable systems, while maintaining real-time updates on changes

    The writes are awaited rather than detached so the caller learns whether this cycle's
    persistence completed.

    Args:
        prisma_client: Database client
        model_results: Dictionary of aggregated health check results per model
        latest_checks_map: Latest health check per (model_id, model_name), or per model_name for rows without an id
        start_time: Start time of health check for calculating response time
        checked_by: Identifier for who/what performed the check

    Returns:
        True when every row that needed writing was written (including when nothing needed
        writing); False when any write failed.
    """
    to_write: Final = tuple(
        result for result in model_results.values() if _should_persist_health_check_result(result, latest_checks_map)
    )
    writes: Final = tuple(
        prisma_client.save_health_check_result(
            model_name=result["model_name"],
            model_id=result["model_id"],
            status=_new_health_status(result),
            healthy_count=result["healthy_count"],
            unhealthy_count=result["unhealthy_count"],
            error_message=result["error_message"],
            response_time_ms=(time.time() - start_time) * 1000,
            details=None,
            checked_by=checked_by,
        )
        for result in to_write
    )
    rows: Final = await asyncio.gather(*writes)
    return all(row is not None for row in rows)


async def save_background_health_checks_to_db(
    prisma_client: "PrismaClient | None",
    model_list: list,
    healthy_endpoints: Sequence[Mapping[str, object]],
    unhealthy_endpoints: Sequence[Mapping[str, object]],
    start_time: float,
    checked_by: str | None = None,
) -> bool:
    """
    Save background health check results to database for each model.

    Maps health check endpoints back to their original models to get model_name and model_id.
    Aggregates results per unique model (by model_id if available, otherwise model_name).

    OPTIMIZATION: Only saves to database if the status has changed from the last saved check.
    This dramatically reduces database writes when health status remains stable.

    Returns:
        True when this cycle's persistence completed; False when it was skipped or any step
        failed. Never raises: a database failure must not break the health check loop.
    """
    if prisma_client is None:
        return False

    try:
        # Step 1: Build mapping from model parameter to model info
        model_param_to_info: Final = _build_model_param_to_info_mapping(model_list)

        # Step 2: Aggregate health check results per unique model
        model_results: Final = _aggregate_health_check_results(
            model_param_to_info,
            healthy_endpoints,
            unhealthy_endpoints,
        )

        # Step 3: Get latest health checks for all models in one query to compare status
        latest_checks: Final = await query_latest_health_checks(prisma_client)
        latest_checks_map: Final[dict[_LatestCheckKey, LatestHealthCheckRow]] = {}
        for check in latest_checks:
            key = _latest_check_key(check.model_id, check.model_name)
            if key not in latest_checks_map:
                latest_checks_map[key] = check

        # Step 4: Save aggregated results, but only if status changed
        return await _save_health_check_results_if_changed(
            prisma_client,
            model_results,
            latest_checks_map,
            start_time,
            checked_by,
        )
    except Exception as db_error:
        verbose_proxy_logger.warning("Failed to save background health checks to database: %s", db_error)
        # Continue execution - don't let database save failure break health checks
        return False


_save_background_health_checks_to_db: Final = save_background_health_checks_to_db


_PROXY_ADMIN_ROLES: Final = frozenset(
    {
        LitellmUserRoles.PROXY_ADMIN.value,
        # View-only admins are operators (oncall, support); they need the
        # routing fields (api_base, api_version) to diagnose health and tell
        # which provider region a check is hitting. They cannot mutate config
        # so granting them the read-only view is safe.
        LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value,
    }
)


def _is_proxy_admin(user_api_key_dict: UserAPIKeyAuth) -> bool:
    """
    Return True if the caller has a proxy-admin role (full or view-only).

    user_role on UserAPIKeyAuth can be either a LitellmUserRoles enum or its
    string value depending on how the auth path constructed the object, so we
    compare against the raw value rather than the enum identity.
    """
    role: Final = user_api_key_dict.user_role
    if role is None:
        return False
    role_value: Final = role.value if hasattr(role, "value") else role
    return role_value in _PROXY_ADMIN_ROLES


def _strip_admin_only_fields_from_health_result(result: Mapping[str, object]) -> dict[str, object]:
    """
    Return a copy of the /health response with the admin-only fields (provider routing plus
    server-owned federation or OAuth token-exchange params) removed from each healthy/unhealthy
    endpoint entry. Used to hide those fields from non-admin callers while still showing them which
    deployments they own and whether each one is healthy. Proxy admins receive the unmodified result.
    """
    out: Final = dict(result)
    drop: Final = set(ADMIN_ONLY_HEALTH_DISPLAY_PARAMS)
    for key in ("healthy_endpoints", "unhealthy_endpoints"):
        eps = out.get(key)
        if isinstance(eps, list):
            out[key] = [({k: v for k, v in ep.items() if k not in drop} if isinstance(ep, dict) else ep) for ep in eps]
    return out


def _key_models_unrestricted(user_api_key_dict: UserAPIKeyAuth) -> bool:
    granted_models: Final = _resolve_key_models_for_auth_check(user_api_key_dict)
    return not granted_models or SpecialModelNames.all_proxy_models.value in granted_models


def _own_team_names(deployment: object, team_id: str | None) -> tuple[str, str] | None:
    match deployment:
        case {
            "model_name": str(internal_name),
            "model_info": {"team_id": str(owner_team_id), "team_public_model_name": str(public_name)},
        } if owner_team_id == team_id:
            return (internal_name, public_name)
        case _:
            return None


def _names_caller_may_request(deployment: object, team_id: str | None) -> frozenset[str]:
    team_names: Final = _own_team_names(deployment, team_id)
    if team_names is not None:
        return frozenset(team_names)
    match deployment:
        case {"model_name": str(name)}:
            return frozenset((name,))
        case _:
            return frozenset()


def _public_names_by_internal_name(llm_model_list: Sequence[object], team_id: str | None) -> Mapping[str, str]:
    team_names: Final = (_own_team_names(deployment, team_id) for deployment in llm_model_list)
    return MappingProxyType(dict(names for names in team_names if names is not None))


async def _key_owner(user_api_key_dict: UserAPIKeyAuth) -> LiteLLM_UserTable | None:
    if user_api_key_dict.team_id is not None or user_api_key_dict.user_id is None:
        return None
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    try:
        return await get_user_object(
            user_id=user_api_key_dict.user_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            user_id_upsert=False,
            parent_otel_span=user_api_key_dict.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
        )
    except Exception:  # noqa: BLE001  # auth reads an unloadable user as no user limit, so /health does too
        return None


async def _key_may_call_model(
    model_name: str,
    user_api_key_dict: UserAPIKeyAuth,
    owner: LiteLLM_UserTable | None,
    llm_router: Router | None,
) -> bool:
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    await asyncio.sleep(0)
    try:
        await can_key_call_resolved_model(
            model=model_name, llm_model_list=None, valid_token=user_api_key_dict, llm_router=llm_router
        )
        await can_agent_call_model(
            model=model_name,
            valid_token=user_api_key_dict,
            llm_router=llm_router,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
        await can_user_call_model(
            model=model_name,
            llm_router=llm_router,
            user_object=owner,
            key_model_aliases=key_model_aliases_for_auth_check(user_api_key_dict),
            teamless_caller=teamless_caller_auth(user_api_key_dict),
        )
    except ModelAccessDeniedProxyException:
        return False
    except ProxyException:
        raise
    except Exception as failure:
        if isinstance(failure, HTTPException) and failure.status_code == status.HTTP_403_FORBIDDEN:
            return False
        raise _as_proxy_exception(failure) from failure
    return True


async def _caller_aliases(user_api_key_dict: UserAPIKeyAuth) -> CallerAliases:
    from litellm.proxy.proxy_server import prisma_client, proxy_config, proxy_logging_obj

    router_settings: Final = await proxy_config.get_hierarchical_router_settings(
        user_api_key_dict, prisma_client, proxy_logging_obj
    )
    return CallerAliases(
        team_model_aliases_for_auth_check(user_api_key_dict),
        key_model_aliases_for_auth_check(user_api_key_dict),
        router_settings.get("model_group_alias") if router_settings is not None else None,
    )


def _model_auth_checks(model_name: str, aliases: CallerAliases) -> str:
    return resolve_model_group_alias(aliases.router, model_name) or model_name


def _deployment_id(deployment: object) -> str | None:
    match deployment:
        case {"model_info": {"id": str(model_id)}}:
            return model_id
        case _:
            return None


def _granted_names(user_api_key_dict: UserAPIKeyAuth) -> frozenset[str]:
    grants: Final = (
        *_ModelGrants.model_validate(user_api_key_dict).models,
        *_OBJECTS.validate_python(user_api_key_dict.team_models),
    )
    return frozenset(name for name in grants if isinstance(name, str))


async def _names_any_limit_grants(user_api_key_dict: UserAPIKeyAuth, owner: LiteLLM_UserTable | None) -> frozenset[str]:
    owner_grants: Final = _ModelGrants.model_validate(owner).models if owner is not None else ()
    return (
        _granted_names(user_api_key_dict)
        | frozenset(name for name in owner_grants if isinstance(name, str))
        | await agent_model_grants(user_api_key_dict)
    )


def _alias_names_caller_may_request(aliases: CallerAliases, llm_router: Router | None) -> frozenset[str]:
    router_aliases: Final = frozenset(llm_router.registry().aliases()) if llm_router is not None else frozenset[str]()
    return requestable_alias_names(aliases) | router_aliases


def _served_group(model_name: str, aliases: CallerAliases, llm_router: Router | None) -> str:
    dispatched: Final = dispatched_model(model_name, aliases)
    return llm_router.registry().resolve(dispatched) if llm_router is not None else dispatched


def _name_id_pairs(deployment: object, team_id: str | None) -> tuple[tuple[str, str], ...]:
    model_id: Final = _deployment_id(deployment)
    if model_id is None:
        return ()
    return tuple((name, model_id) for name in _names_caller_may_request(deployment, team_id) | {model_id})


def _ids_by_requested_name(llm_model_list: Sequence[object], team_id: str | None) -> Mapping[str, frozenset[str]]:
    pairs: Final = sorted(chain.from_iterable(_name_id_pairs(deployment, team_id) for deployment in llm_model_list))
    return MappingProxyType(
        {name: frozenset(model_id for _, model_id in group) for name, group in groupby(pairs, key=lambda pair: pair[0])}
    )


def _ids_of(deployments: Iterable[object]) -> frozenset[str]:
    return frozenset(model_id for model_id in map(_deployment_id, deployments) if model_id is not None)


def _access_groups_of(deployment: object) -> frozenset[str]:
    match deployment:
        case {"model_info": {"access_groups": list()}}:
            access_groups: Final = _DeploymentAccessGroups.model_validate(deployment).model_info.access_groups
            return frozenset(access_group for access_group in access_groups if isinstance(access_group, str))
        case _:
            return frozenset()


@dataclass(frozen=True, slots=True)
class _AccessGroupGrants:
    granted_names: frozenset[str]
    ids_in_granted_groups: frozenset[str]

    def requested_name(self, name: str, public_names: Mapping[str, str], admitted_names: frozenset[str]) -> str:
        public_name: Final = public_names.get(name)
        if public_name is None or public_name not in admitted_names or self._grants(name):
            return name
        return public_name

    def _grants(self, name: str) -> bool:
        return name in self.granted_names or model_matches_any_wildcard_pattern_in_list(name, tuple(self.granted_names))

    def narrow(self, serving_ids: frozenset[str], served_names: frozenset[str]) -> frozenset[str]:
        in_granted_groups: Final = serving_ids & self.ids_in_granted_groups
        granted_directly: Final = not self.granted_names.isdisjoint(served_names)
        return serving_ids if granted_directly or not in_granted_groups else in_granted_groups


def _access_group_grants(llm_model_list: Sequence[object], user_api_key_dict: UserAPIKeyAuth) -> _AccessGroupGrants:
    granted: Final = _granted_names(user_api_key_dict)
    in_granted_groups: Final = (
        deployment for deployment in llm_model_list if not granted.isdisjoint(_access_groups_of(deployment))
    )
    return _AccessGroupGrants(granted, _ids_of(in_granted_groups))


def _ids_serving_group(
    group: str,
    ids_by_name: Mapping[str, frozenset[str]],
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: Router | None,
    access_group_grants: _AccessGroupGrants,
) -> frozenset[str]:
    named: Final = ids_by_name.get(group)
    if named is not None:
        return access_group_grants.narrow(named, frozenset((group,)))
    if llm_router is None:
        return frozenset()
    team_id: Final = user_api_key_dict.team_id
    wildcard_served: Final = llm_router.registry().deployments(group, source="wildcard", team_id=team_id)
    served_names: Final = frozenset((group,)).union(
        *(_names_caller_may_request(deployment, team_id) for deployment in wildcard_served)
    )
    return access_group_grants.narrow(_ids_of(wildcard_served), served_names)


async def _names_key_may_request(
    names: Iterable[str],
    aliases: CallerAliases,
    user_api_key_dict: UserAPIKeyAuth,
    owner: LiteLLM_UserTable | None,
    llm_router: Router | None,
) -> frozenset[str]:
    return frozenset(
        [
            name
            for name in names
            if await _key_may_call_model(_model_auth_checks(name, aliases), user_api_key_dict, owner, llm_router)
        ]
    )


def _ids_serving(
    groups: Iterable[str],
    ids_by_name: Mapping[str, frozenset[str]],
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: Router | None,
    access_group_grants: _AccessGroupGrants,
) -> frozenset[str]:
    return frozenset[str]().union(
        *(
            _ids_serving_group(group, ids_by_name, user_api_key_dict, llm_router, access_group_grants)
            for group in groups
        )
    )


def _shadowed_ids(
    llm_model_list: Sequence[object], admitted_names: frozenset[str], reached_ids: frozenset[str], team_id: str | None
) -> frozenset[str]:
    ids_of_admitted_names: Final = (
        _deployment_id(deployment)
        for deployment in llm_model_list
        if not admitted_names.isdisjoint(_names_caller_may_request(deployment, team_id))
    )
    return frozenset(model_id for model_id in ids_of_admitted_names if model_id is not None) - reached_ids


@dataclass(frozen=True, slots=True)
class _ReachableDeployments:
    model_ids: frozenset[str]
    groups: frozenset[str]

    def include(self, deployment: object, team_id: str | None) -> bool:
        model_id: Final = _deployment_id(deployment)
        if model_id is None:
            return not self.groups.isdisjoint(_names_caller_may_request(deployment, team_id))
        return model_id in self.model_ids


_NOTHING_REACHABLE: Final = _ReachableDeployments(frozenset(), frozenset())


async def _deployments_key_may_reach(
    llm_model_list: Sequence[object],
    aliases: CallerAliases,
    user_api_key_dict: UserAPIKeyAuth,
    owner: LiteLLM_UserTable | None,
    llm_router: Router | None,
) -> _ReachableDeployments:
    candidate_names: Final = (await _names_any_limit_grants(user_api_key_dict, owner)).union(
        _alias_names_caller_may_request(aliases, llm_router),
        *(_names_caller_may_request(deployment, user_api_key_dict.team_id) for deployment in llm_model_list),
    )
    admitted_names: Final = await _names_key_may_request(candidate_names, aliases, user_api_key_dict, owner, llm_router)
    access_group_grants: Final = _access_group_grants(llm_model_list, user_api_key_dict)
    public_names: Final = _public_names_by_internal_name(llm_model_list, user_api_key_dict.team_id)
    groups: Final = frozenset(
        _served_group(access_group_grants.requested_name(name, public_names, admitted_names), aliases, llm_router)
        for name in admitted_names
    )
    ids_by_name: Final = _ids_by_requested_name(llm_model_list, user_api_key_dict.team_id)
    reached_ids: Final = _ids_serving(groups, ids_by_name, user_api_key_dict, llm_router, access_group_grants)
    admitted_ids: Final = await _names_key_may_request(
        _shadowed_ids(llm_model_list, admitted_names, reached_ids, user_api_key_dict.team_id),
        aliases,
        user_api_key_dict,
        owner,
        llm_router,
    )
    id_groups: Final = frozenset(_served_group(model_id, aliases, llm_router) for model_id in admitted_ids)
    return _ReachableDeployments(
        reached_ids | _ids_serving(id_groups, ids_by_name, user_api_key_dict, llm_router, access_group_grants), groups
    )


def _model_param_target(
    model: str,
    aliases: CallerAliases,
    llm_model_list: Sequence[Mapping[str, object]],
    team_id: str | None,
    llm_router: Router | None,
) -> str:
    group: Final = _served_group(model, aliases, llm_router)
    if llm_router is None or deployments_targeted_by_name(llm_model_list, group, team_id):
        return group
    patterns: Final = frozenset(
        deployment.get("model_name")
        for deployment in llm_router.registry().deployments(group, source="wildcard", team_id=team_id)
    )
    match tuple(patterns):
        case (str(pattern),):
            return pattern
        case _:
            return group


def _caller_may_probe_deployment(
    deployment: Mapping[str, object], reachable: _ReachableDeployments, team_id: str | None, caller_is_admin: bool
) -> bool:
    """Same deployment visibility rule as routing: another team's deployment is never in scope, team-less callers included."""
    if not caller_is_admin and not deployment_usable_by_team(deployment, team_id):
        return False
    return reachable.include(deployment, team_id)


def _resolve_targeted_model_ids(
    model_list: list, model: str | None, model_id: str | None, team_id: str | None
) -> set | None:
    """
    Resolve a ``/health`` ``model`` / ``model_id`` query param to the set of
    deployment IDs the response should be scoped to, mirroring the live-path
    narrowing in ``perform_health_check()``: ``model_id`` wins when given and
    matches ``model_info.id`` only; ``model`` targets the deployments a request
    for that name from the caller would route to, else those whose
    ``litellm_params.model`` provider string is that value (``deployments_targeted_by_name``).

    Callers pass an already-scoped list, so a ``model_id`` outside the
    caller's scope resolves to an empty set and never to the unvalidated id.
    Returns ``None`` when no targeting is requested.
    """
    if model_id:
        return {i for m in model_list if (i := (m.get("model_info") or {}).get("id")) == model_id}
    if not model:
        return None
    return {
        i
        for m in deployments_targeted_by_name(model_list, model, team_id)
        if (i := (m.get("model_info") or {}).get("id"))
    }


def _filter_health_check_results_by_model_ids(results: dict, allowed_model_ids: Container[object]) -> dict[str, object]:
    """
    Restrict a cached background health-check result dict to endpoints whose
    model_id is in ``allowed_model_ids``.

    Endpoints without a model_id (e.g. CLI-model entries that predate the
    model_id wiring) are dropped conservatively — we cannot prove they belong
    to the caller, so they are excluded rather than leaked.

    Each retained endpoint is shallow-copied before being returned, so any
    downstream transform (e.g. _strip_admin_only_fields_from_health_result)
    cannot accidentally mutate the shared ``health_check_results`` cache.
    """
    healthy = [dict(ep) for ep in (results.get("healthy_endpoints") or []) if ep.get("model_id") in allowed_model_ids]
    unhealthy: Final = [
        dict(ep) for ep in (results.get("unhealthy_endpoints") or []) if ep.get("model_id") in allowed_model_ids
    ]
    return {
        "healthy_endpoints": healthy,
        "unhealthy_endpoints": unhealthy,
        "healthy_count": len(healthy),
        "unhealthy_count": len(unhealthy),
    }


async def _perform_health_check_and_save(
    model_list: list[object],
    target_model: str | None,
    recorded_model_name: str | None,
    cli_model: str | None,
    details: bool | None,
    prisma_client: "PrismaClient | None",
    start_time: float,
    user_id: str | None,
    model_id: str | None = None,
    max_concurrency: int | None = None,
    **perform_health_check_extra,
):
    """Helper function to perform health check and save results to database"""
    healthy_endpoints, unhealthy_endpoints, _ = await perform_health_check(
        model_list=model_list,
        cli_model=cli_model,
        model=target_model,
        details=details,
        max_concurrency=max_concurrency,
        model_id=model_id,
        **perform_health_check_extra,
    )

    # Optionally save health check result to database (non-blocking)
    if prisma_client is not None:
        model_name_for_db: Final = cli_model if cli_model is not None else recorded_model_name
        if model_name_for_db is not None:
            asyncio.create_task(
                _save_health_check_to_db(
                    prisma_client,
                    model_name_for_db,
                    healthy_endpoints,
                    unhealthy_endpoints,
                    start_time,
                    user_id,
                    model_id=model_id,
                )
            )

    return {
        "healthy_endpoints": healthy_endpoints,
        "unhealthy_endpoints": unhealthy_endpoints,
        "healthy_count": len(healthy_endpoints),
        "unhealthy_count": len(unhealthy_endpoints),
    }


def _health_endpoint_resolve_target_model_name(
    model: str | None,
    model_id: str | None,
    llm_router: Router | None,
) -> str | None:
    """Map ``model_id`` to its deployment's ``model_name`` for live health checks.

    ``model_id`` wins over ``model``, so an id no deployment carries is a 404 even
    when it is paired with a known name.
    """
    if not model_id:
        return model
    if llm_router is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": f"Model with ID {model_id} not found"},
        )
    try:
        deployment: Final = llm_router.registry().deployment(model_id)
    except Exception as e:
        verbose_proxy_logger.error("Error getting deployment for model_id %s: %s", model_id, e)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": f"Model with ID {model_id} not found"},
        ) from e
    if deployment is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": f"Model with ID {model_id} not found"},
        )
    return deployment.model_name


@router.get("/health", tags=["health"], dependencies=[Depends(user_api_key_auth)])
async def health_endpoint(
    response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    model: str | None = fastapi.Query(None, description="Specify the model name (optional)"),
    model_id: str | None = fastapi.Query(None, description="Specify the model ID (optional)"),
):
    """
    🚨 USE `/health/liveliness` to health check the proxy 🚨

    See more 👉 https://docs.litellm.ai/docs/proxy/health


    Check the health of all the endpoints in config.yaml

    To run health checks in the background, add this to config.yaml:
    ```
    general_settings:
        # ... other settings
        background_health_checks: True
    ```
    else, the health checks will be run on models when /health is called.

    To skip deployments that set ``model_info.disable_background_health_check: true``
    on ``GET /health`` as well as in the background loop, set
    ``general_settings.health_check_skip_disabled_background_models: true``.
    """
    import time

    from litellm.proxy.proxy_server import (
        general_settings,
        health_check_concurrency,
        health_check_details,
        health_check_results,
        llm_model_list,
        llm_router,
        prisma_client,
        use_background_health_checks,
        user_model,
    )

    _hc_filter: Final = health_check_filter_kwargs_from_general_settings(general_settings)
    start_time: Final = time.time()

    target_model: Final = _health_endpoint_resolve_target_model_name(model, model_id, llm_router)

    is_admin: Final = _is_proxy_admin(user_api_key_dict)
    model_specific_request: Final = bool(model or model_id)

    def _post_process(result: Mapping[str, object]) -> Mapping[str, object]:
        # api_base / api_version reveal which provider/region/internal host the
        # deployment talks to; only proxy admins receive them. Non-admin keys
        # still see model/model_id and the healthy/unhealthy status. We also
        # set a header so non-admin clients that previously parsed those
        # fields can detect the change programmatically.
        # When a caller asked about a specific model/model_id and zero
        # endpoints came back healthy, surface that as a 503 so monitoring
        # systems can rely on the HTTP status instead of having to parse the
        # body. The body shape is unchanged.
        if model_specific_request and result.get("healthy_count", 0) == 0:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        if is_admin:
            return result
        response.headers["Litellm-Health-Field-Notice"] = (
            f"{', '.join(ADMIN_ONLY_HEALTH_DISPLAY_PARAMS)} are admin-only on this endpoint"
        )
        return _strip_admin_only_fields_from_health_result(result)

    try:
        if llm_model_list is None:
            # if no router set, check if user set a model using litellm --model ollama/llama2
            if user_model is not None:
                cli_result: Final = await _perform_health_check_and_save(
                    model_list=[],
                    target_model=None,
                    recorded_model_name=None,
                    cli_model=user_model,
                    details=health_check_details,
                    prisma_client=prisma_client,
                    start_time=start_time,
                    user_id=user_api_key_dict.user_id,
                    model_id=None,  # CLI model doesn't have model_id
                    max_concurrency=health_check_concurrency,
                    **_hc_filter,
                )
                return _post_process(cli_result)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"error": "Model list not initialized"},
            )
        restrict_to_allowed_models: Final = not is_admin or not _key_models_unrestricted(user_api_key_dict)
        aliases: Final = await _caller_aliases(user_api_key_dict) if restrict_to_allowed_models else None
        reachable: Final = (
            await _deployments_key_may_reach(
                _OBJECTS.validate_python(llm_model_list),
                aliases,
                user_api_key_dict,
                await _key_owner(user_api_key_dict),
                llm_router,
            )
            if aliases is not None
            else _NOTHING_REACHABLE
        )
        requested_model: Final = (
            _model_param_target(
                model,
                aliases,
                _DEPLOYMENTS.validate_python(llm_model_list),
                user_api_key_dict.team_id,
                llm_router,
            )
            if model is not None and aliases is not None
            else model
        )
        _llm_model_list: Final = [
            m
            for m in copy.deepcopy(llm_model_list)
            if not restrict_to_allowed_models
            or _caller_may_probe_deployment(m, reachable, user_api_key_dict.team_id, is_admin)
        ]
        targeted_ids: Final = _resolve_targeted_model_ids(
            _llm_model_list, requested_model, model_id, user_api_key_dict.team_id
        )
        if restrict_to_allowed_models and targeted_ids is not None and not targeted_ids:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "error": f"key not allowed to health-check model_id {model_id}"
                    if model_id
                    else f"key not allowed to health-check model {model}"
                },
            )
        if use_background_health_checks:
            # The cached background result covers every model. When the
            # caller targets a specific model/model_id we have to narrow the
            # cache to that deployment before _post_process evaluates
            # healthy_count, otherwise an unhealthy "foo" combined with any
            # other healthy model would still report healthy_count > 0 and
            # the targeted-503 path would never fire.
            if restrict_to_allowed_models:
                allowed_model_ids: Final = {
                    (m.get("model_info") or {}).get("id")
                    for m in _llm_model_list
                    if (m.get("model_info") or {}).get("id")
                }
                # _llm_model_list is already scoped to the caller's allowed
                # model_names above, so targeted_ids is implicitly the
                # intersection of "targeted" and "allowed."
                filter_ids: Final = targeted_ids if targeted_ids is not None else allowed_model_ids
                filtered: Final = _filter_health_check_results_by_model_ids(health_check_results, filter_ids)
                if targeted_ids is None and _llm_model_list and not allowed_model_ids:
                    # Caller has accessible model_names but none of the
                    # matching deployments expose a model_info.id, so the
                    # cache filter (which keys on model_id) drops every
                    # entry. Surface this both as a warning log and a
                    # structured "warnings" field on the response so the
                    # caller can distinguish "no deployments found" from
                    # "deployments excluded due to missing model_info.id".
                    verbose_proxy_logger.warning(
                        "health_endpoint: scoped key %s has accessible models %s "
                        "but none of the matching deployments carry a model_info.id; "
                        "background health-check cache will return an empty result.",
                        user_api_key_dict.user_id,
                        list(user_api_key_dict.models),
                    )
                    filtered["warnings"] = [
                        "Some accessible deployments are missing model_info.id "
                        "and were excluded from this response. Ask a proxy admin "
                        "to populate model_info.id for these models."
                    ]
                return _post_process(filtered)
            if targeted_ids is not None:
                # Admin caller targeting a specific model: filter the cache
                # so the response (and the targeted-503 check) reflects only
                # that deployment, not the global aggregate.
                return _post_process(_filter_health_check_results_by_model_ids(health_check_results, targeted_ids))
            return _post_process(health_check_results)
        else:
            router_result: Final = await _perform_health_check_and_save(
                model_list=_llm_model_list,
                target_model=target_model if model_id else requested_model,
                recorded_model_name=target_model,
                cli_model=None,
                details=health_check_details,
                prisma_client=prisma_client,
                start_time=start_time,
                user_id=user_api_key_dict.user_id,
                model_id=model_id,
                max_concurrency=health_check_concurrency,
                router=llm_router,
                team_id=user_api_key_dict.team_id,
                **_hc_filter,
            )
            return _post_process(router_result)
    except Exception as e:
        verbose_proxy_logger.error("litellm.proxy.proxy_server.py::health_endpoint(): Exception occured - %s", e)
        verbose_proxy_logger.debug(traceback.format_exc())
        raise e


@router.get("/health/history", tags=["health"], dependencies=[Depends(user_api_key_auth)])
async def health_check_history_endpoint(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    model: str | None = fastapi.Query(None, description="Filter by specific model name"),
    status_filter: str | None = fastapi.Query(None, description="Filter by status (healthy/unhealthy)"),
    limit: int = fastapi.Query(100, description="Number of records to return", ge=1, le=1000),
    offset: int = fastapi.Query(0, description="Number of records to skip", ge=0),
):
    """
    Get health check history for models

    Returns historical health check data with optional filtering.
    """
    prisma_client: Final = _check_prisma_client()

    try:
        history: Final = await prisma_client.get_health_check_history(
            model_name=model,
            limit=limit,
            offset=offset,
            status_filter=status_filter,
        )

        # Convert to dict format for JSON response using helper function
        history_data: Final = [convert_health_check_to_dict(check) for check in history]

        return {
            "health_checks": history_data,
            "total_records": len(history_data),
            "limit": limit,
            "offset": offset,
        }
    except Exception as e:
        verbose_proxy_logger.error("Error getting health check history: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": f"Failed to retrieve health check history: {e}"},
        )


@router.get(
    "/health/latest",
    openapi_extra=route_category(RouteCategory.MANAGEMENT),
    tags=["health"],
    dependencies=[Depends(user_api_key_auth)],
)
async def latest_health_checks_endpoint(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get the latest health check status for all models

    Returns the most recent health check result for each model.
    """
    prisma_client: Final = _check_prisma_client()

    try:
        latest_checks: Final = await prisma_client.get_all_latest_health_checks()

        # Convert to dict format for JSON response using helper function
        checks_data: Final = {
            (check.model_id if check.model_id else check.model_name): convert_health_check_to_dict(check)
            for check in latest_checks
        }

        return {
            "latest_health_checks": checks_data,
            "total_models": len(checks_data),
        }
    except Exception as e:
        verbose_proxy_logger.error("Error getting latest health checks: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": f"Failed to retrieve latest health checks: {e}"},
        )


@router.get("/health/shared-status", tags=["health"], dependencies=[Depends(user_api_key_auth)])
async def shared_health_check_status_endpoint(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get the status of shared health check coordination across pods.

    Returns information about Redis connectivity, lock status, and cache status.
    """
    from litellm.proxy.proxy_server import redis_usage_cache, use_shared_health_check

    if not use_shared_health_check:
        return {
            "shared_health_check_enabled": False,
            "message": "Shared health check is not enabled",
        }

    if redis_usage_cache is None:
        return {
            "shared_health_check_enabled": True,
            "redis_available": False,
            "message": "Redis is not configured",
        }

    try:
        from litellm.proxy.health_check_utils.shared_health_check_manager import (
            SharedHealthCheckManager,
        )

        shared_health_manager: Final = SharedHealthCheckManager(
            redis_cache=redis_usage_cache,
        )

        health_status: Final = await shared_health_manager.get_health_check_status()
        return {"shared_health_check_enabled": True, "status": health_status}
    except Exception as e:
        verbose_proxy_logger.error("Error getting shared health check status: %s", e)
        raise HTTPException(
            status_code=fastapi.status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": f"Failed to retrieve shared health check status: {e}"},
        )


def read_license_data() -> EnterpriseLicenseData | None:
    from litellm.proxy.proxy_server import _license_check, premium_user_data

    license_data: EnterpriseLicenseData | None = premium_user_data or _license_check.airgapped_license_data

    if (
        license_data is None
        and getattr(_license_check, "license_str", None)
        and getattr(_license_check, "public_key", None)
    ):
        try:
            verification_result: Final = _license_check.verify_license_without_api_request(
                public_key=_license_check.public_key,
                license_key=_license_check.license_str,
            )
            if verification_result is True:
                license_data = _license_check.airgapped_license_data
        except Exception:
            pass

    if license_data is None:
        return None
    return license_data


def _read_allowed_features(license_data: Mapping[str, object]) -> list[object]:
    raw_allowed_features: Final = license_data.get("allowed_features")
    if isinstance(raw_allowed_features, list):
        return list(raw_allowed_features)
    if raw_allowed_features is None:
        return []
    return [raw_allowed_features]


@router.get(
    "/health/license",
    tags=["health"],
    dependencies=[Depends(user_api_key_auth)],
)
async def health_license_endpoint(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """Return metadata about the configured LiteLLM license without exposing the key."""
    from litellm.proxy.proxy_server import _license_check, premium_user

    license_data: Final = read_license_data()
    has_license: Final = bool(getattr(_license_check, "license_str", None))
    license_type: Final = "enterprise" if premium_user else "community"

    if license_data is None:
        return {
            "has_license": has_license,
            "license_type": license_type,
            "expiration_date": None,
            "allowed_features": [],
            "limits": {
                "max_users": None,
                "max_teams": None,
            },
        }

    expiration_date: Final = license_data.get("expiration_date")
    max_users: Final = license_data.get("max_users")
    max_teams: Final = license_data.get("max_teams")

    return {
        "has_license": has_license,
        "license_type": license_type,
        "expiration_date": expiration_date,
        "allowed_features": _read_allowed_features(license_data),
        "limits": {
            "max_users": max_users,
            "max_teams": max_teams,
        },
    }


class DBHealthCache(TypedDict):
    status: str
    last_updated: datetime


db_health_cache: DBHealthCache = {"status": "unknown", "last_updated": datetime.now()}
_db_health_probe: asyncio.Task[DBHealthCache] | None = None  # rebind-ok: each worker tracks its latest probe
_DB_READY_TTL: Final = timedelta(seconds=15)
_DB_NOT_READY_TTL: Final = timedelta(seconds=2)

# Bounds each DB round-trip on the probe path so a hung connection during a
# failover cannot make the probe fail by timeout (k8s default timeoutSeconds: 5).
DB_READINESS_CHECK_TIMEOUT_SECONDS: Final = 2.0
# One deadline for the whole probe-path DB check (initial check + reconnect +
# re-check, including reconnect lock waits), kept under timeoutSeconds: 5.
DB_READINESS_PROBE_DEADLINE_SECONDS: Final = 4.0


async def _db_health_readiness_check(database: Database) -> DBHealthCache:
    global _db_health_probe

    cached: Final = db_health_cache
    age: Final = datetime.now() - cached["last_updated"]
    if cached["status"] == "connected" and timedelta(0) <= age < _DB_READY_TTL:
        return cached
    if cached["status"] == "disconnected" and timedelta(0) <= age < _DB_NOT_READY_TTL:
        return cached

    if _db_health_probe is None or _db_health_probe.done():
        _db_health_probe = asyncio.create_task(_refresh_db_health_cache(database))  # rebind-ok: start a fresh probe
    return await asyncio.shield(_db_health_probe)


async def _refresh_db_health_cache(database: Database) -> DBHealthCache:
    global db_health_cache

    db_health_cache = {  # rebind-ok: each worker keeps its latest readiness result
        "status": await _database_status_within_probe_deadline(database),
        "last_updated": datetime.now(),
    }
    return db_health_cache


async def _database_status_within_probe_deadline(database: Database) -> Literal["connected", "disconnected"]:
    try:
        return await asyncio.wait_for(_database_status(database), timeout=DB_READINESS_PROBE_DEADLINE_SECONDS)
    except asyncio.TimeoutError:
        return "disconnected"


async def _database_status(database: Database) -> Literal["connected", "disconnected"]:
    unreachable: Final = await database.unreachable_pools(DB_READINESS_CHECK_TIMEOUT_SECONDS)
    for failure in unreachable:
        verbose_db_logger.warning(
            "_db_health_readiness_check: the %s database pool is unreachable: %s", failure.pool, failure.cause
        )
    return "disconnected" if unreachable else "connected"


@router.get(
    "/settings",
    openapi_extra=route_category(RouteCategory.MANAGEMENT),
    tags=["health"],
    dependencies=[Depends(user_api_key_auth)],
)
@router.get(
    "/active/callbacks",
    openapi_extra=route_category(RouteCategory.MANAGEMENT),
    tags=["health"],
    dependencies=[Depends(user_api_key_auth)],
)
async def active_callbacks():
    """
    Returns a list of litellm level settings

    This is useful for debugging and ensuring the proxy server is configured correctly.

    Response schema:
    ```
    {
        "alerting": _alerting,
        "litellm.callbacks": litellm_callbacks,
        "litellm.input_callback": litellm_input_callbacks,
        "litellm.failure_callback": litellm_failure_callbacks,
        "litellm.success_callback": litellm_success_callbacks,
        "litellm._async_success_callback": litellm_async_success_callbacks,
        "litellm._async_failure_callback": litellm_async_failure_callbacks,
        "litellm._async_input_callback": litellm_async_input_callbacks,
        "all_litellm_callbacks": all_litellm_callbacks,
        "num_callbacks": len(all_litellm_callbacks),
        "num_alerting": _num_alerting,
        "litellm.request_timeout": litellm.request_timeout,
    }
    ```
    """

    from litellm.proxy.proxy_server import general_settings, proxy_logging_obj

    _alerting: Final = str(general_settings.get("alerting"))
    # get success callbacks

    litellm_callbacks: Final = [str(x) for x in litellm.callbacks]
    litellm_input_callbacks: Final = [str(x) for x in litellm.input_callback]
    litellm_failure_callbacks: Final = [str(x) for x in litellm.failure_callback]
    litellm_success_callbacks: Final = [str(x) for x in litellm.success_callback]
    litellm_async_success_callbacks: Final = [str(x) for x in litellm._async_success_callback]
    litellm_async_failure_callbacks: Final = [str(x) for x in litellm._async_failure_callback]
    litellm_async_input_callbacks: Final = [str(x) for x in litellm._async_input_callback]

    all_litellm_callbacks: Final = (
        litellm_callbacks
        + litellm_input_callbacks
        + litellm_failure_callbacks
        + litellm_success_callbacks
        + litellm_async_success_callbacks
        + litellm_async_failure_callbacks
        + litellm_async_input_callbacks
    )

    alerting: Final = proxy_logging_obj.alerting
    _num_alerting = 0
    if alerting and isinstance(alerting, list):
        _num_alerting = len(alerting)

    return {
        "alerting": _alerting,
        "litellm.callbacks": litellm_callbacks,
        "litellm.input_callback": litellm_input_callbacks,
        "litellm.failure_callback": litellm_failure_callbacks,
        "litellm.success_callback": litellm_success_callbacks,
        "litellm._async_success_callback": litellm_async_success_callbacks,
        "litellm._async_failure_callback": litellm_async_failure_callbacks,
        "litellm._async_input_callback": litellm_async_input_callbacks,
        "all_litellm_callbacks": all_litellm_callbacks,
        "num_callbacks": len(all_litellm_callbacks),
        "num_alerting": _num_alerting,
        "litellm.request_timeout": litellm.request_timeout,
    }


def callback_name(callback):
    if isinstance(callback, str):
        return callback

    try:
        return callback.__name__
    except AttributeError:
        try:
            return callback.__class__.__name__
        except AttributeError:
            return str(callback)


DISABLE_NO_REDIS_WARNING_ENV_VAR: Final = "LITELLM_DISABLE_NO_REDIS_WARNING"


async def no_redis_on_multiple_workers() -> bool:
    """
    Whether this proxy runs without Redis on more than one worker.

    Redis is what makes rate limits, budgets, router state, and cache
    invalidation consistent across workers, so a proxy running without it is
    only safe as a single worker. Both places a Redis can land count: the
    coordination cache (from a Redis response cache, general_settings.
    coordination_redis, or the REDIS_* env fallback) and the router's own
    Redis (router_settings.redis_host), which backs cooldowns and usage-based
    routing on its own. A deployment whose worker-heartbeat census proves it
    is exactly one worker needs no cross-worker coordination, so it never
    warns; when the census is unavailable or shows more than one worker, the
    warning stands.
    """
    from litellm.proxy.proxy_server import prisma_client

    if _redis_configured():
        return False
    if prisma_client is None:
        return True
    return await count_live_proxy_workers(prisma_client) != 1


def _redis_configured() -> bool:
    from litellm.proxy.proxy_server import llm_router, redis_usage_cache

    return redis_usage_cache is not None or (
        llm_router is not None and llm_router.health().store.redis_cache is not None
    )


def no_redis_warning_disabled_by_env() -> bool:
    return get_secret_bool(DISABLE_NO_REDIS_WARNING_ENV_VAR, False) is True


async def _show_no_redis_warning() -> bool:
    if _redis_configured() or no_redis_warning_disabled_by_env():
        return False
    return await no_redis_on_multiple_workers()


def _proxy_general_settings() -> Mapping[str, object]:
    from litellm.proxy.proxy_server import general_settings

    return general_settings  # pyright: ignore[reportUnknownVariableType]  # proxy_server.general_settings is untyped dict


def env_credential_login_enabled() -> bool:
    from litellm.proxy.auth.login_utils import is_env_credential_login_enabled

    return is_env_credential_login_enabled(_proxy_general_settings(), allow_secret_manager=False)


async def async_env_credential_login_enabled() -> bool:
    from litellm.proxy.auth.login_utils import async_is_env_credential_login_enabled

    return await async_is_env_credential_login_enabled(_proxy_general_settings())


async def _get_health_readiness_details(
    database: Database | None,
    response: Response | None = None,
    *,
    allow_secret_manager: bool = True,
) -> dict[str, object]:
    """
    Detailed health payload for authenticated diagnostics.
    """
    from litellm.proxy.proxy_server import version

    try:
        # get success callback
        success_callback_names = []

        try:
            # this was returning a JSON of the values in some of the callbacks
            # all we need is the callback name, hence we do str(callback)
            success_callback_names = [callback_name(x) for x in litellm.success_callback]
        except AttributeError:
            # don't let this block the /health/readiness response, if we can't convert to str -> return litellm.success_callback
            success_callback_names = litellm.success_callback

        # check Cache
        cache_type: object = None
        if litellm.cache is not None:
            from litellm.caching.caching import RedisSemanticCache

            cache_type = litellm.cache.type

            if isinstance(litellm.cache.cache, RedisSemanticCache):
                # ping the cache
                # TODO: @ishaan-jaff - we should probably not ping the cache on every /health/readiness check
                index_info: object
                try:
                    index_info = await litellm.cache.cache._index_info()
                except Exception as e:
                    index_info = "index does not exist - error: " + str(e)
                cache_type = {"type": cache_type, "index_info": index_info}

        # check log level
        log_level_name: Final = logging.getLevelName(verbose_logger.getEffectiveLevel())
        is_detailed_debug: Final = verbose_logger.isEnabledFor(logging.DEBUG)
        show_no_redis_warning: Final = await _show_no_redis_warning()
        # The public probe keeps its environment-based warning so a remote
        # Microsoft secret lookup cannot delay its readiness response.
        show_env_credential_login_warning: Final = (
            await async_env_credential_login_enabled() if allow_secret_manager else env_credential_login_enabled()
        )

        # check DB
        if database is not None:
            db_status: Final = _readiness_db_status(await _db_health_readiness_check(database))
            # A configured DB that is not reachable means the worker cannot
            # serve requests that depend on persisted state (keys, budgets,
            # spend logs). Return 503 so orchestrators take this pod out of
            # rotation; "Not connected" (no DB configured at all) stays 200.
            # With allow_requests_on_db_unavailable the proxy keeps serving
            # during a DB outage, so the pod must stay in rotation (200) and
            # report the DB state through the body instead.
            if (
                response is not None
                and db_status != "connected"
                and not PrismaDBExceptionHandler.should_allow_request_on_db_unavailable()
            ):
                response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return {
                "status": "healthy",
                "db": db_status,
                "cache": cache_type,
                "litellm_version": version,
                "success_callbacks": success_callback_names,
                "use_aiohttp_transport": AsyncHTTPHandler.should_use_aiohttp_transport(),
                "log_level": log_level_name,
                "is_detailed_debug": is_detailed_debug,
                "show_no_redis_warning": show_no_redis_warning,
                "show_env_credential_login_warning": show_env_credential_login_warning,
            }
        else:
            return {
                "status": "healthy",
                "db": "Not connected",
                "cache": cache_type,
                "litellm_version": version,
                "success_callbacks": success_callback_names,
                "use_aiohttp_transport": AsyncHTTPHandler.should_use_aiohttp_transport(),
                "log_level": log_level_name,
                "is_detailed_debug": is_detailed_debug,
                "show_no_redis_warning": show_no_redis_warning,
                "show_env_credential_login_warning": show_env_credential_login_warning,
            }
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Service Unhealthy ({e})")


def _allow_public_health_readiness_details() -> bool:
    from litellm.proxy.proxy_server import general_settings

    return general_settings.get("allow_public_health_readiness_details") is True


def _drain_endpoint_enabled() -> bool:
    from litellm.proxy.proxy_server import general_settings

    return general_settings.get("enable_drain_endpoint") is True


def _drain_endpoint_token() -> str | None:
    """
    Shared secret required on the X-Drain-Token header to call /health/drain.

    Falls back to the ``DRAIN_ENDPOINT_TOKEN`` env var when unset in
    general_settings so the kubelet preStop hook can supply it via
    ``valueFrom.secretKeyRef`` without a config reload.
    """
    from litellm.proxy.proxy_server import general_settings

    token: Final = general_settings.get("drain_endpoint_token")
    if isinstance(token, str) and token:
        return token
    env_token: Final = os.getenv("DRAIN_ENDPOINT_TOKEN")
    if env_token:
        return env_token
    return None


def _authorize_drain_request(request: Request) -> None:
    """
    Reject /health/drain calls that don't carry the configured X-Drain-Token.

    When no token is configured the endpoint is treated as already opted-in
    (the ``enable_drain_endpoint`` flag is the only gate). Comparison uses
    ``secrets.compare_digest`` to avoid timing leaks.
    """
    expected: Final = _drain_endpoint_token()
    if expected is None:
        return
    supplied: Final = request.headers.get("x-drain-token") or ""
    if not secrets.compare_digest(supplied, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Drain-Token",
        )


def _readiness_db_status(db_health_status: DBHealthCache) -> str:
    """A pod whose pre-request lookups hit their deadline inside the stall window
    reports "stalled" even though the ping succeeds: the ping is a fresh
    connection, the stalled lookups are the ones requests actually wait on."""
    if db_health_status["status"] != "connected":
        return db_health_status["status"]
    if db_lookup_stall_tracker.stalled_within(PROXY_DB_LOOKUP_STALL_WINDOW_SECONDS):
        return "stalled"
    return "connected"


async def _resolve_public_readiness_db(database: Database | None, response: Response) -> str:
    """
    Return the db status string for the public probe and flip the response to
    503 when a configured DB is unreachable or stalled. Mirrors the legacy values:
    "Not connected" (no DB configured), "connected", "disconnected", plus "stalled".
    """
    if database is None:
        return "Not connected"

    db_status: Final = _readiness_db_status(await _db_health_readiness_check(database))
    if db_status != "connected" and not PrismaDBExceptionHandler.should_allow_request_on_db_unavailable():
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return db_status


@router.get(
    "/health/readiness",
    openapi_extra=route_category(RouteCategory.MANAGEMENT),
    tags=["health"],
)
async def health_readiness(response: Response, database: DatabaseDep):
    """
    Public readiness probe. Returns a low-detail payload safe to expose to
    unauthenticated load balancers — `status` plus `db` so orchestrators and
    external probes can distinguish "healthy" from "DB unreachable" without a
    credential. Admins can opt into the legacy detailed payload with
    general_settings.allow_public_health_readiness_details.
    """
    if GracefulShutdownManager.is_shutting_down():
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "shutting_down"}

    if _allow_public_health_readiness_details():
        return await _get_health_readiness_details(database, response=response, allow_secret_manager=False)

    db_status: Final = await _resolve_public_readiness_db(database, response=response)
    return {"status": "healthy", "db": db_status}


@router.get(
    "/health/readiness/details",
    tags=["health"],
    dependencies=[Depends(user_api_key_auth)],
)
async def health_readiness_details(response: Response, database: DatabaseDep):
    """
    Authenticated readiness diagnostics with DB/cache/callback metadata.
    """
    return await _get_health_readiness_details(database, response=response)


@router.get(
    "/health/backlog",
    tags=["health"],
    dependencies=[Depends(user_api_key_auth)],
)
async def health_backlog():
    """
    Returns the number of HTTP requests currently in-flight on this uvicorn worker.

    Use this to measure per-pod queue depth. A high value means the worker is
    processing many concurrent requests — requests arriving now will have to wait
    for the event loop to get to them, adding latency before LiteLLM even starts
    its own timer.
    """
    stats: Final = get_admission_control_stats()
    response: Final[_HealthBacklogResponse] = {
        "in_flight_requests": get_in_flight_requests(),
        "admitted_requests": stats.admitted,
        "queued_requests": stats.queued,
        "rejected_requests": stats.rejected_total,
    }
    return response


@router.get(
    "/health/drain",
    openapi_extra=route_category(RouteCategory.DATAPLANE_LOCAL),
    tags=["health"],
)
async def health_drain(request: Request):
    """
    Graceful-drain probe for Kubernetes ``preStop`` hooks.

    Disabled by default and returns 404 unless ``general_settings`` sets
    ``enable_drain_endpoint: true``. Calling it flips a process-wide
    shutting-down flag, so a successful call permanently takes the worker out
    of rotation until the pod restarts.

    Because the kubelet calls preStop hooks without proxy credentials, the
    endpoint does not require ``user_api_key_auth``. To prevent any
    pod-reachable caller from triggering shutdown, set
    ``general_settings.drain_endpoint_token`` (or the ``DRAIN_ENDPOINT_TOKEN``
    env var) and supply the same value on the ``X-Drain-Token`` header from
    the preStop hook. Calls without the header (or with a wrong value) get a
    401 and have no side effect.

    When enabled, it marks the worker as shutting down (so /health/readiness
    and /health/liveliness immediately start returning 503, removing the pod
    from service) and blocks until the in-flight request counter drains to
    zero or ``GRACEFUL_SHUTDOWN_TIMEOUT`` elapses. Unlike a fixed ``sleep``,
    this returns as soon as real in-flight work is done.

    Wire it up as:

    ```yaml
    lifecycle:
      preStop:
        httpGet:
          path: /health/drain
          port: 4000
          httpHeaders:
            - name: X-Drain-Token
              value: <same value as drain_endpoint_token>
    ```
    """
    if not _drain_endpoint_enabled():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not Found")
    _authorize_drain_request(request)
    GracefulShutdownManager.start_shutdown()
    drained: Final = await GracefulShutdownManager.wait_for_drain(exclude_self=True)
    return {"status": "drained", "drained_requests": drained}


@router.get(
    "/health/liveliness",
    openapi_extra=route_category(
        RouteCategory.MANAGEMENT
    ),  # Historical LiteLLM name; doesn't match k8s terminology but kept for backwards compatibility
    tags=["health"],
)
@router.get(
    "/health/liveness",
    openapi_extra=route_category(
        RouteCategory.MANAGEMENT
    ),  # Kubernetes has "liveness" probes (https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/#define-a-liveness-command)
    tags=["health"],
)
async def health_liveliness(response: Response):
    """
    Unprotected endpoint for checking if worker is alive.

    Returns 503 once graceful shutdown has begun so Kubernetes stops counting
    the draining pod as live and terminates it on schedule.
    """
    if GracefulShutdownManager.is_shutting_down():
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "shutting_down"}
    return "I'm alive!"


@router.options(
    "/health/readiness",
    openapi_extra=route_category(RouteCategory.MANAGEMENT),
    tags=["health"],
)
async def health_readiness_options():
    """
    Options endpoint for health/readiness check.
    """
    response_headers: Final = {
        "Allow": "GET, OPTIONS",
        "Access-Control-Allow-Methods": "GET, OPTIONS",
        "Access-Control-Allow-Headers": "*",
    }
    return Response(headers=response_headers, status_code=200)


@router.options(
    "/health/liveliness",
    openapi_extra=route_category(RouteCategory.MANAGEMENT),
    tags=["health"],
)
@router.options(
    "/health/liveness",
    openapi_extra=route_category(
        RouteCategory.MANAGEMENT
    ),  # Kubernetes has "liveness" probes (https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/#define-a-liveness-command)
    tags=["health"],
)
async def health_liveliness_options():
    """
    Options endpoint for health/liveliness check.
    """
    response_headers: Final = {
        "Allow": "GET, OPTIONS",
        "Access-Control-Allow-Methods": "GET, OPTIONS",
        "Access-Control-Allow-Headers": "*",
    }
    return Response(headers=response_headers, status_code=200)


@router.post(
    "/health/test_connection",
    openapi_extra=route_category(RouteCategory.CONNECTION_TEST),
    tags=["health"],
    dependencies=[Depends(user_api_key_auth)],
)
async def test_model_connection(
    request: Request,
    mode: Literal[
        "chat",
        "completion",
        "embedding",
        "audio_speech",
        "audio_transcription",
        "image_generation",
        "image_edit",
        "video_generation",
        "batch",
        "rerank",
        "realtime",
        "responses",
        "interactions",
        "anthropic_messages",
        "ocr",
        "evaluation",
        "decisions",
        "extraction",
    ]
    | None = fastapi.Body(
        None,
        description=(
            "The mode to test the model with. If not provided, resolved the way /health does: the deployment's "
            "model_info.mode (only while the request tests the deployment's own model), then the mode the "
            "provider requires for that model, then the model cost map."
        ),
    ),
    litellm_params: dict = fastapi.Body(
        None,
        description="Parameters for litellm.completion, litellm.embedding for the health check",
    ),
    model_info: dict = fastapi.Body(
        None,
        description="Model info for the health check",
    ),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Test a direct connection to a specific model.
    
    This endpoint allows you to verify if your proxy can successfully connect to a specific model.
    It's useful for troubleshooting model connectivity issues without going through the full proxy routing.
    
    Example:
    ```bash
    # If model is configured in proxy_config.yaml, you only need to specify the model name:
    curl -X POST 'http://localhost:4000/health/test_connection' \\
      -H "Authorization: Bearer $LITELLM_MASTER_KEY" \\
      -H 'Content-Type: application/json' \\
      -d '{
        "litellm_params": {
            "model": "gpt-4o"
        },
        "mode": "chat"
      }'
    
    # The endpoint will automatically use api_key, api_base, etc. from proxy_config.yaml
    
    # You can also override specific params or test with custom credentials:
    curl -X POST 'http://localhost:4000/health/test_connection' \\
      -H "Authorization: Bearer $LITELLM_MASTER_KEY" \\
      -H 'Content-Type: application/json' \\
      -d '{
        "litellm_params": {
            "model": "azure/gpt-4o",
            "api_key": "os.environ/AZURE_OPENAI_API_KEY",
            "api_base": "os.environ/AZURE_OPENAI_ENDPOINT",
            "api_version": "2024-10-21"
        },
        "mode": "chat"
      }'
    ```
    
    Note: 
    - If the model is configured in proxy_config.yaml, credentials (api_key, api_base, etc.) 
      will be automatically loaded from the config (with resolved environment variables).
    - A request naming a stored credential (`litellm_credential_name`) that the configuration
      does not name is probed with that credential instead, and inherits no credentials
      from the configuration its model string happened to match.
    - You can override specific params by including them in the request.
    - You can use `os.environ/VARIABLE_NAME` syntax to reference environment variables,
      which will be resolved automatically (same as in proxy_config.yaml).
    
    Returns:
        dict: A dictionary containing the health check result with either success information or error details.
    """
    from litellm.proxy._types import CommonProxyErrors
    from litellm.proxy.management_endpoints.model_management_endpoints import (
        ModelManagementAuthChecks,
    )
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        premium_user,
        prisma_client,
    )
    from litellm.types.router import Deployment, LiteLLM_Params

    try:
        if prisma_client is None:
            raise HTTPException(
                status_code=500,
                detail={"error": CommonProxyErrors.db_not_connected_error.value},
            )

        # Get model name from litellm_params
        request_litellm_params: Final = litellm_params or {}
        # Reject request-supplied os.environ/ references. Config values are
        # already resolved before reaching this endpoint; any remaining
        # reference must have come from the request body.
        _reject_os_environ_references(request_litellm_params)
        if model_info:
            _reject_os_environ_references(model_info)
        model_name: Final = request_litellm_params.get("model")

        # Look up model configuration from router if model name is provided
        # This gets the litellm_params from proxy config (with resolved env vars)
        config_litellm_params: dict[str, object] = {}
        loaded_model_info: dict[str, object] | None = None
        deployment_by_id: Deployment | None = None
        if llm_router is not None:
            # Prefer disambiguation by deployment id (`model_info.id`) when
            # the caller supplies it. This is required when multiple
            # deployments share a `model_name` (e.g. wildcard `openai/*`
            # with multiple `api_base` values for failover): the UI's
            # "Test Connection" button targets a specific row, and that
            # row's id is the only thing that uniquely identifies which
            # deployment to probe. Without this, all duplicates collapse
            # onto `deployments[0]`.
            request_model_info: Final = model_info or {}
            request_model_id: Final = request_model_info.get("id")
            try:
                if request_model_id:
                    deployment_by_id = llm_router.registry().deployment(request_model_id)

                if deployment_by_id is not None:
                    config_litellm_params = deployment_by_id.litellm_params.model_dump(exclude_none=True)
                    loaded_model_info = deployment_by_id.model_info.model_dump(exclude_none=True)
                elif model_name:
                    # Fall back to model_name lookup for callers (e.g. the
                    # "Add Model" wizard, or curl) that don't supply an id.
                    # First try to find by proxy model_name (e.g., "gpt-4o")
                    deployments = llm_router.registry().deployments(model_name)

                    # If not found, try to find by litellm model name
                    # (e.g., "azure/gpt-4o")
                    if not deployments or len(deployments) == 0:
                        all_deployments: Final = llm_router.registry().deployments(None)
                        if all_deployments:
                            for deployment in all_deployments:
                                if deployment.get("litellm_params", {}).get("model") == model_name:
                                    deployments = [deployment]
                                    break

                    if deployments and len(deployments) > 0:
                        # Use the first deployment's litellm_params as base
                        # config. These already have resolved environment
                        # variables from proxy config.
                        config_litellm_params = dict(deployments[0].get("litellm_params", {}))
                        loaded_model_info = dict(deployments[0].get("model_info") or {})
            except Exception as e:
                verbose_proxy_logger.debug(
                    "Could not find model %s in router: %s. Proceeding with request params only.", model_name, e
                )

        selected_by_id: Final = deployment_by_id is not None
        reject_server_owned_wif_fields(
            MappingProxyType(
                {
                    key: value
                    for key, value in _OBJECT_MAPPING.validate_python(request_litellm_params).items()
                    if key != "chatgpt_auth_file"
                }
            )
        )
        resolved_model_info: Final = loaded_model_info if loaded_model_info is not None else model_info
        retarget: Final = _health_check_retarget(_OBJECT_MAPPING.validate_python(resolved_model_info or {}))
        # Merge: config params (from proxy config) as base, request params override
        config_base: Final = _without_configured_databricks_auth(
            _config_base_for_health_check(
                config_litellm_params,
                request_litellm_params,
                allow_client_side_credentials=general_settings.get("allow_client_side_credentials") is True,
                selected_by_id=selected_by_id,
            ),
            _OBJECT_MAPPING.validate_python(request_litellm_params),
            retarget,
        )
        request_params: Final = _OBJECT_MAPPING.validate_python(
            CustomPricingLiteLLMParams.strip_custom_pricing_fields(
                dict(_OBJECT_MAPPING.validate_python(request_litellm_params))
            )
        )
        blank_credentials: Final = blank_request_credentials_over_configured(request_params, config_base) | frozenset(
            key
            for key in DATABRICKS_OAUTH_KWARGS_KEYS
            if key in request_params and is_blank_credential(request_params[key])
        )
        litellm_params = _without_a_stored_databricks_pair_at_a_probe_endpoint(
            {
                **config_base,
                **{key: value for key, value in request_params.items() if key not in blank_credentials},
            },
            request_params,
            config_base,
            retarget,
        )

        probe_model_info: Final = _model_info_for_mode_resolution(
            _OBJECT_MAPPING.validate_python(resolved_model_info or {}),
            stored_params=_OBJECT_MAPPING.validate_python(config_litellm_params),
            request_params=_OBJECT_MAPPING.validate_python(request_litellm_params),
        )
        stored_model: Final = _OBJECT_MAPPING.validate_python(config_litellm_params).get("model")
        litellm_params = update_litellm_params_for_health_check(
            model_info=dict(probe_model_info),
            litellm_params={
                **litellm_params,
                "model_info": _OBJECT_MAPPING.validate_python(resolved_model_info or {}),
            },
            deployment_model=stored_model if isinstance(stored_model, str) else None,
        )

        ## Auth check, on the final probe params so health_check_params cannot retarget it afterwards
        await ModelManagementAuthChecks.can_user_make_model_call(
            model_params=Deployment(
                model_name="test_model",
                litellm_params=LiteLLM_Params.model_validate(litellm_params),
                model_info=resolved_model_info,
            ),
            user_api_key_dict=user_api_key_dict,
            prisma_client=prisma_client,
            premium_user=premium_user,
            # The probe is a write of the caller's own params onto the stored deployment, so the
            # caller's params are the incoming side: a probe that redirects a federated
            # deployment's api_base is an admin's action, an unmodified probe of it is not.
            incoming_params=request_litellm_params,
        )
        raw_params_mode: Final[object] = litellm_params.pop("mode", None)
        probe_mode: Final = (
            mode
            or _string_mode_or_bad_request(raw_params_mode)
            or resolve_health_check_mode(probe_model_info, _OBJECT_MAPPING.validate_python(litellm_params))
        )

        raw_headers: Final[dict[str, str]] = TypeAdapter(dict[str, str]).validate_python(
            http_parsing_utils.safe_get_request_headers(request)
        )
        health_check_params: Final = {
            **_OBJECT_MAPPING.validate_python(litellm_params),
            **_admin_api_key_from_request(
                _OBJECT_MAPPING.validate_python(request_litellm_params),
                _OBJECT_MAPPING.validate_python(litellm_params),
            ),
            "secret_fields": SecretFields(raw_headers=RedactedDict(raw_headers)),
        }

        result: Final = await run_with_timeout(
            litellm.ahealth_check(
                model_params=health_check_params,
                mode=probe_mode,
                prompt="test from litellm",
                input=["test from litellm"],
            ),
            HEALTH_CHECK_TIMEOUT_SECONDS,
        )

        # Clean the result for display
        cleaned_result: Final = clean_endpoint_data({**health_check_params, **result}, details=True)

        return {
            "status": "error" if "error" in result else "success",
            "result": cleaned_result,
        }

    except (HTTPException, ProxyException) as e:
        raise e
    except Exception as e:
        verbose_proxy_logger.debug("litellm.proxy.health_endpoints.test_model_connection(): Exception occurred - %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": f"Failed to test connection: {e}"},
        )
