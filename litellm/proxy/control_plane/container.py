"""Long-lived objects built once per process and handed to the app. Tests build their own."""

from __future__ import annotations

import os
import time
from collections.abc import Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, replace
from datetime import timedelta
from importlib.metadata import PackageNotFoundError, version
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

import httpx2 as httpx
from pydantic import TypeAdapter

from litellm.caching.dual_cache import DualCache
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # params is an untyped dict upstream
)
from litellm.proxy.control_plane.audit.log import AuditLog, build_audit_log
from litellm.proxy.control_plane.audit.ocsf import Product
from litellm.proxy.control_plane.audit.pipeline import AuditPipeline, AuditSink, build_pipeline
from litellm.proxy.control_plane.audit.s3 import (
    HttpxObjectStore,
    S3ObjectLockSink,
    SigV4Signer,
    audit_session_policy,
)
from litellm.proxy.control_plane.audit.sentinel import ClientCredentials, SentinelSink
from litellm.proxy.control_plane.audit.sinks import LogSink, OtlpLogSink
from litellm.proxy.control_plane.audit.splunk import SplunkHecSink
from litellm.proxy.control_plane.audit.transport import HttpxPoster
from litellm.proxy.control_plane.auth.jwt import JwksKeyLookup, SessionTokenCodec, TokenVerifier, build_token_verifier
from litellm.proxy.control_plane.auth.login import LoginService, LoginThrottle
from litellm.proxy.control_plane.auth.rbac import (
    Policy,
    RoleDefinition,
    RolePolicy,
    RolePolicyError,
    UnknownParent,
    UnknownScope,
    build_policy,
    parse_role_definition,
)
from litellm.proxy.control_plane.common.fanout import Fanout
from litellm.proxy.control_plane.common.tracing import Telemetry, build_log_exporter, build_resource, build_telemetry
from litellm.proxy.control_plane.dataplanes.client import DataplaneClient, HttpTransport, RetryPolicy
from litellm.proxy.control_plane.dataplanes.credentials import TokenExchanger, http_token_exchanger
from litellm.proxy.control_plane.dataplanes.registry import DataplaneRegistry
from litellm.proxy.control_plane.settings import ControlPlaneSettings
from litellm.proxy.control_plane.store.crypto import SecretCodec
from litellm.proxy.control_plane.store.postgres import ConfigStore, PostgresStore
from litellm.proxy.control_plane.store.runtime import RuntimeConfig
from litellm.proxy.control_plane.store.state import LivePolicy, LiveRegistry, LiveState
from litellm.proxy.control_plane.store.stream import ConfigStream, RedisStream
from litellm.types.llms.custom_http import httpxSpecialProvider

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider


@dataclass(frozen=True, slots=True)
class Container:
    settings: ControlPlaneSettings
    policy: Policy
    token_verifier: TokenVerifier
    login_service: LoginService
    registry: DataplaneRegistry
    dataplane_client: DataplaneClient
    fanout: Fanout
    audit_log: AuditLog
    telemetry: Telemetry
    runtime_config: RuntimeConfig


class InvalidRolePolicy(ValueError):
    def __init__(self, error: RolePolicyError) -> None:
        match error:
            case UnknownScope(role=role, scope=scope):
                super().__init__(f"role {role!r} grants unknown scope {scope!r}")
            case UnknownParent(role=role, parent=parent):
                super().__init__(f"role {role!r} inherits unknown role {parent!r}")


def _parse_roles(settings: ControlPlaneSettings) -> Mapping[str, RoleDefinition]:
    definitions: Final = MappingProxyType(
        {name: parse_role_definition(name, spec.scopes, spec.inherits) for name, spec in settings.roles.items()}
    )
    for error in definitions.values():
        if isinstance(error, UnknownScope):
            raise InvalidRolePolicy(error)
    return MappingProxyType(
        {name: definition for name, definition in definitions.items() if isinstance(definition, RoleDefinition)}
    )


def build_role_policy(settings: ControlPlaneSettings) -> RolePolicy:
    policy: Final = build_policy(_parse_roles(settings), include_defaults=settings.include_default_roles)
    if isinstance(policy, RolePolicy):
        return policy
    raise InvalidRolePolicy(policy)


def _shared_http_handler(settings: ControlPlaneSettings) -> AsyncHTTPHandler:
    return get_async_httpx_client(
        llm_provider=httpxSpecialProvider.ControlPlane,
        params={"timeout": settings.dataplane_timeout_seconds, "follow_redirects": False},
    )


@dataclass(frozen=True, slots=True)
class HandlerTransport:
    """Plain httpx requests over the shared handler's pool, re-read per call because the handler cache closes and
    recreates the pool on eviction. No handler retries, only httpx errors."""

    handler: AsyncHTTPHandler

    def stream(
        self,
        method: str,
        url: str,
        *,
        params: Sequence[tuple[str, str]] | None = None,
        json: dict[str, object] | None = None,  # mutable-ok: httpx takes dict
        headers: dict[str, str] | None = None,  # mutable-ok: httpx takes dict
        timeout: float,
    ) -> AbstractAsyncContextManager[httpx.Response]:
        httpx_params: Final = tuple(params) if params is not None else None
        return self.handler.client.stream(
            method, url, params=httpx_params, json=json, headers=headers, timeout=timeout, follow_redirects=False
        )


def _shared_http_client(settings: ControlPlaneSettings) -> HttpTransport:
    return HandlerTransport(_shared_http_handler(settings))


_REGION: Final = TypeAdapter(str)
_OPTIONAL_REGION: Final[TypeAdapter[str | None]] = TypeAdapter(str | None)


def _s3_sink(settings: ControlPlaneSettings) -> AuditSink:
    s3: Final = settings.audit_s3
    if s3 is None:
        raise ValueError("CONTROL_PLANE_AUDIT_SINKS names s3 but CONTROL_PLANE_AUDIT_S3_BUCKET is not set.")
    region: Final = s3.region or _environment_region(BaseAWSLLM())
    aws: Final = BaseAWSLLM(web_identity_session_policy=audit_session_policy(s3, region), credential_cache=DualCache())
    return S3ObjectLockSink(
        replace(s3, region=region), HttpxObjectStore(_shared_http_handler(settings)), SigV4Signer(region, aws)
    )


def _environment_region(aws: BaseAWSLLM) -> str:
    """The AWS SDK order: ``AWS_REGION``, then botocore's chain (``AWS_DEFAULT_REGION``, profile, config), then
    litellm's resolver (``AWS_REGION_NAME`` and its default)."""
    from botocore.session import Session

    explicit: Final = os.environ.get("AWS_REGION")
    configured: Final = explicit or _OPTIONAL_REGION.validate_python(Session().get_config_variable("region"))
    return configured or _REGION.validate_python(aws.get_aws_region_name_for_non_llm_api_calls())


def _splunk_sink(settings: ControlPlaneSettings) -> AuditSink:
    splunk: Final = settings.audit_splunk
    if splunk is None:
        raise ValueError("CONTROL_PLANE_AUDIT_SINKS names splunk_hec but its url and token are not both set.")
    return SplunkHecSink(splunk, HttpxPoster(_shared_http_handler(settings)))


def _sentinel_sink(settings: ControlPlaneSettings) -> AuditSink:
    sentinel: Final = settings.audit_sentinel
    if sentinel is None:
        raise ValueError(
            "CONTROL_PLANE_AUDIT_SINKS names sentinel but its endpoint, rule, tenant and app are not all set."
        )
    poster: Final = HttpxPoster(_shared_http_handler(settings))
    return SentinelSink(sentinel, poster, ClientCredentials(sentinel, poster))


def _sink(kind: str, settings: ControlPlaneSettings) -> AuditSink:
    match kind:
        case "otlp":
            from opentelemetry.sdk._logs.export import ConsoleLogRecordExporter, InMemoryLogRecordExporter

            exporter: Final = build_log_exporter(settings)
            if isinstance(exporter, (ConsoleLogRecordExporter, InMemoryLogRecordExporter)):
                exporter.shutdown()
                raise TypeError(
                    "CONTROL_PLANE_AUDIT_SINKS names otlp but requires an OTLP HTTP or gRPC log exporter. "
                    "Set OTEL_EXPORTER=otlp_http or configure OTEL_EXPORTER_OTLP_ENDPOINT."
                )
            return OtlpLogSink(exporter, build_resource(settings))
        case "s3":
            return _s3_sink(settings)
        case "splunk_hec":
            return _splunk_sink(settings)
        case "sentinel":
            return _sentinel_sink(settings)
        case _:
            return LogSink()


def build_audit_pipeline(settings: ControlPlaneSettings, sinks: tuple[AuditSink, ...] | None = None) -> AuditPipeline:
    chosen: Final = sinks if sinks is not None else tuple(_sink(kind, settings) for kind in settings.audit_sinks)
    return build_pipeline(
        chosen,
        settings.audit_queue_size,
        settings.audit_batch_size,
        settings.audit_strict,
        drain_seconds=settings.audit_drain_seconds,
    )


def litellm_product() -> Product:
    try:
        return Product(version=version("litellm"))
    except PackageNotFoundError:
        return Product(version="unknown")


def build_container(
    settings: ControlPlaneSettings,
    jwks: JwksKeyLookup | None = None,
    transport: HttpTransport | None = None,
    exchanger: TokenExchanger | None = None,
    tracer_provider: TracerProvider | None = None,
    audit_sinks: tuple[AuditSink, ...] | None = None,
    config_store: ConfigStore | None = None,
    config_stream: ConfigStream | None = None,
) -> Container:
    master_key: Final = settings.master_key.get_secret_value()
    initial_policy: Final = build_role_policy(settings)
    http: Final = transport if transport is not None else _shared_http_client(settings)
    exchange: Final = (
        exchanger
        if exchanger is not None
        else http_token_exchanger(_shared_http_handler(settings), settings.dataplane_timeout_seconds)
    )
    codec: Final = SecretCodec(settings.salt_key) if settings.salt_key is not None else None
    state: Final = LiveState(settings, exchange, initial_policy, codec)
    policy: Final = LivePolicy(state)
    registry: Final = LiveRegistry(state)
    runtime: Final = RuntimeConfig(
        state,
        config_store
        if config_store is not None
        else PostgresStore.build(settings.database_url)
        if settings.database_url is not None
        else None,
        config_stream
        if config_stream is not None
        else RedisStream.build(settings.redis_url, settings.config_stream, settings.config_stream_maxlen)
        if settings.redis_url is not None
        else None,
    )
    sessions: Final = SessionTokenCodec(
        master_key=master_key,
        issuer=settings.session_issuer,
        audience=settings.session_audience,
        ttl=timedelta(seconds=settings.session_ttl_seconds),
        policy=policy,
    )
    password: Final = settings.ui_password
    telemetry: Final = build_telemetry(settings, tracer_provider)
    return Container(
        settings=settings,
        policy=policy,
        token_verifier=build_token_verifier(settings, policy, jwks),
        login_service=LoginService(
            sessions=sessions,
            policy=policy,
            ttl_seconds=settings.session_ttl_seconds,
            admin_username=settings.ui_username,
            admin_password=None if password is None else password.get_secret_value(),
            throttle=LoginThrottle(time.monotonic),
        ),
        registry=registry,
        dataplane_client=DataplaneClient(
            transport=http,
            timeout_seconds=settings.dataplane_timeout_seconds,
            retry=RetryPolicy(attempts=settings.dataplane_retry_attempts),
            tracing=telemetry.recorder,
        ),
        fanout=Fanout(concurrency=settings.fanout_concurrency),
        audit_log=build_audit_log(
            settings.audit_capacity,
            pipeline=build_audit_pipeline(settings, audit_sinks),
            product=litellm_product(),
            known_dataplane_ids=lambda: frozenset(dataplane.id for dataplane in registry.all()),
        ),
        telemetry=telemetry,
        runtime_config=runtime,
    )
