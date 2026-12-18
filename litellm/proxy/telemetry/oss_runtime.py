import asyncio
import contextlib
import os
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import httpx
from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.custom_httpx.http_handler import (
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # legacy params: dict signature
)
from litellm.proxy.telemetry.store import Database, TelemetryStore, store_read_errors
from litellm.telemetry.oss import (
    DEFAULT_OSS_WARMUP_INTERVAL_SECONDS,
    JsonValue,
    OssActivityTracker,
    OssEventName,
    build_event_payload,
    canonical_callback_type,
    canonical_guardrail_type,
    canonical_model_name,
    canonical_provider_for_model,
    detect_runtime_environment,
    is_internal_callback_name,
    load_or_create_machine_id,
    maybe_emit_first_run_notice,
    oss_heartbeat_interval_seconds,
    oss_telemetry_enabled,
    oss_telemetry_endpoint,
    oss_telemetry_env_opt_in,
    oss_telemetry_hard_disabled,
    serialize_event_payload,
)
from litellm.types.llms.custom_http import httpxSpecialProvider

OSS_HTTP_TIMEOUT_SECONDS: Final = 3.0


@dataclass(frozen=True, slots=True)
class GatewayFeatureSnapshot:
    has_db: bool = False
    has_redis: bool = False
    rust_router_enabled: bool = False
    store_model_in_db: bool = False
    routing_strategy: str | None = None
    cache_backend: str | None = None
    configured_providers: tuple[str, ...] = ()
    configured_models: tuple[str, ...] = ()
    guardrail_types: tuple[str, ...] = ()
    callback_types: tuple[str, ...] = ()
    mcp_server_count: int = 0
    mcp_transports: tuple[str, ...] = ()
    has_a2a_agents: bool = False
    has_virtual_keys: bool = False
    has_teams: bool = False
    has_budgets: bool = False
    has_jwt_auth: bool = False
    has_sso: bool = False

    def to_properties(self) -> Mapping[str, JsonValue]:
        optional: Final[Mapping[str, JsonValue]] = {
            **({"routing_strategy": self.routing_strategy} if self.routing_strategy is not None else {}),
            **({"cache_backend": self.cache_backend} if self.cache_backend is not None else {}),
        }
        return {
            "has_db": self.has_db,
            "has_redis": self.has_redis,
            "rust_router_enabled": self.rust_router_enabled,
            "store_model_in_db": self.store_model_in_db,
            "configured_providers": list(self.configured_providers),
            "configured_models": list(self.configured_models),
            "guardrail_types": list(self.guardrail_types),
            "callback_types": list(self.callback_types),
            "mcp_server_count": self.mcp_server_count,
            "mcp_transports": list(self.mcp_transports),
            "has_a2a_agents": self.has_a2a_agents,
            "has_virtual_keys": self.has_virtual_keys,
            "has_teams": self.has_teams,
            "has_budgets": self.has_budgets,
            "has_jwt_auth": self.has_jwt_auth,
            "has_sso": self.has_sso,
            **optional,
        }


_STR_MAPPING_ADAPTER: Final = TypeAdapter(dict[str, object])
_STR_MAPPING_LIST_ADAPTER: Final = TypeAdapter(list[dict[str, object]])


def _as_str_mapping(value: object) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        return {}
    try:
        return _STR_MAPPING_ADAPTER.validate_python(value)
    except ValidationError:
        return {}


def _resolve_cache_backend(litellm_settings: Mapping[str, object]) -> str | None:
    cache_params: Final = _as_str_mapping(litellm_settings.get("cache_params"))
    raw_type: Final = cache_params.get("type")
    if isinstance(raw_type, str) and raw_type.strip():
        return raw_type.strip().lower()
    if litellm_settings.get("cache") is True:
        return "local"
    return None


def _model_from_entry(entry: Mapping[str, object]) -> str | None:
    params: Final = _as_str_mapping(entry.get("litellm_params"))
    raw_model: Final = params.get("model")
    if isinstance(raw_model, str) and raw_model.strip():
        return raw_model.strip()
    return None


def _extract_model_strings(model_list: Sequence[Mapping[str, object]]) -> tuple[str, ...]:
    return tuple(model for entry in model_list if (model := _model_from_entry(entry)) is not None)


def _shared_http_client() -> httpx.AsyncClient:
    return get_async_httpx_client(
        httpxSpecialProvider.LoggingCallback,
        params={"timeout": OSS_HTTP_TIMEOUT_SECONDS},
    ).client


_TRUTHY_ENV: Final = frozenset({"1", "true", "yes", "on"})


def _is_truthy_env(value: str | None) -> bool:
    return value is not None and value.strip().lower() in _TRUTHY_ENV


def _callback_name(cb: object) -> str | None:
    if isinstance(cb, str):
        return None if is_internal_callback_name(cb) else cb
    cls_name: Final = type(cb).__name__
    if is_internal_callback_name(cls_name):
        return None
    return cls_name


def collect_gateway_feature_snapshot(
    *,
    has_db: bool,
    general_settings: Mapping[str, object],
    router_settings: Mapping[str, object],
    litellm_settings: Mapping[str, object],
    model_list: Sequence[Mapping[str, object]],
    known_models: Mapping[str, object] | frozenset[str],
    callbacks: Sequence[object],
    guardrail_names: Sequence[str],
    mcp_transports: Sequence[str],
    has_a2a_agents: bool,
    env: Mapping[str, str] | None = None,
) -> GatewayFeatureSnapshot:
    environ: Final = os.environ if env is None else env
    model_strings: Final = _extract_model_strings(model_list)
    providers: Final = frozenset(canonical_provider_for_model(m) for m in model_strings)
    models: Final = frozenset(canonical_model_name(m, known_models) for m in model_strings)
    cb_types: Final = frozenset(
        canonical_callback_type(name) for cb in callbacks if (name := _callback_name(cb)) is not None
    )
    guardrails: Final = frozenset(canonical_guardrail_type(g) for g in guardrail_names if g)
    transports: Final[tuple[str, ...]] = tuple(sorted({t.strip().lower() for t in mcp_transports if t.strip()}))

    routing_raw: Final = router_settings.get("routing_strategy")
    routing_strategy: Final = str(routing_raw) if isinstance(routing_raw, str) and routing_raw else None
    cache_backend: Final = _resolve_cache_backend(litellm_settings)

    has_redis: Final = bool(
        router_settings.get("redis_host")
        or router_settings.get("redis_url")
        or general_settings.get("coordination_redis")
        or environ.get("REDIS_HOST")
        or environ.get("REDIS_URL")
    )
    rust_router_enabled: Final = bool(
        general_settings.get("use_rust_router")
        or _is_truthy_env(environ.get("LITELLM_RUST_FIRST"))
        or _is_truthy_env(environ.get("LITELLM_USE_RUST_ROUTER"))
        or _is_truthy_env(environ.get("LITELLM_RUST_FORWARD"))
    )
    has_sso: Final = bool(
        environ.get("GENERIC_CLIENT_ID")
        or environ.get("GOOGLE_CLIENT_ID")
        or environ.get("MICROSOFT_CLIENT_ID")
        or environ.get("OKTA_CLIENT_ID")
    )
    has_jwt_auth: Final = bool(general_settings.get("enable_jwt_auth"))
    has_master_key: Final = bool(general_settings.get("master_key") or environ.get("LITELLM_MASTER_KEY"))
    has_teams: Final = bool(
        general_settings.get("enable_team_auth")
        or general_settings.get("default_team_settings")
        or general_settings.get("team_budget_duration")
    )
    has_budgets: Final = bool(
        general_settings.get("max_budget")
        or litellm_settings.get("max_budget")
        or general_settings.get("budget_duration")
        or general_settings.get("max_parallel_requests")
    )

    return GatewayFeatureSnapshot(
        has_db=has_db,
        has_redis=has_redis,
        rust_router_enabled=rust_router_enabled,
        store_model_in_db=bool(general_settings.get("store_model_in_db") or environ.get("STORE_MODEL_IN_DB")),
        routing_strategy=routing_strategy,
        cache_backend=cache_backend,
        configured_providers=tuple(sorted(providers))[:64],
        configured_models=tuple(sorted(models))[:64],
        guardrail_types=tuple(sorted(guardrails))[:64],
        callback_types=tuple(sorted(cb_types))[:64],
        mcp_server_count=len(mcp_transports),
        mcp_transports=transports,
        has_a2a_agents=has_a2a_agents,
        has_virtual_keys=has_db and has_master_key,
        has_teams=has_teams,
        has_budgets=has_budgets,
        has_jwt_auth=has_jwt_auth,
        has_sso=has_sso,
    )


class OssUsageCallback(CustomLogger):
    """In-memory callback that records coarse (provider, model), guardrail, callback, and cache activity."""

    def __init__(
        self,
        *,
        on_model_usage: Callable[[str | None, str | None], None],
        on_cache_hit: Callable[[], None],
        on_guardrail: Callable[[str], None] | None = None,
        on_active_callbacks: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]  # base callback constructor accepts untyped kwargs
        self._on_model_usage: Final = on_model_usage
        self._on_cache_hit: Final = on_cache_hit
        self._on_guardrail: Final = on_guardrail
        self._on_active_callbacks: Final = on_active_callbacks

    def _record_from_kwargs(self, kwargs: Mapping[str, object]) -> None:
        slo: Final = _as_str_mapping(kwargs.get("standard_logging_object"))
        raw_provider: Final = slo.get("custom_llm_provider")
        raw_model: Final = slo.get("model") or kwargs.get("model")
        provider: Final = raw_provider if isinstance(raw_provider, str) else None
        model: Final = raw_model if isinstance(raw_model, str) else None
        if provider or model:
            self._on_model_usage(provider, model)
        if slo.get("cache_hit") is True:
            self._on_cache_hit()
        if self._on_guardrail is not None:
            self._record_guardrails(slo)
        if self._on_active_callbacks is not None:
            self._on_active_callbacks()

    def _record_guardrails(self, slo: Mapping[str, object]) -> None:
        if self._on_guardrail is None:
            return
        guardrail_info: Final = slo.get("guardrail_information")
        if guardrail_info is None:
            return
        single: Final = _as_str_mapping(guardrail_info)
        if single:
            name: Final = single.get("guardrail_name")
            if isinstance(name, str) and name.strip():
                self._on_guardrail(name)
            return
        try:
            entries: Final = _STR_MAPPING_LIST_ADAPTER.validate_python(guardrail_info)
        except ValidationError:
            return
        for entry in entries:
            name_item = entry.get("guardrail_name")
            if isinstance(name_item, str) and name_item.strip():
                self._on_guardrail(name_item)

    async def async_log_success_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: object,
        end_time: object,
    ) -> None:
        with contextlib.suppress(Exception):
            self._record_from_kwargs(kwargs)

    async def async_log_failure_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: object,
        end_time: object,
    ) -> None:
        with contextlib.suppress(Exception):
            self._record_from_kwargs(kwargs)


class OssTelemetryRuntime:
    """Manages opt-in OSS telemetry for the proxy gateway (hard-disabled for Enterprise)."""

    def __init__(self) -> None:
        self.activity: Final = OssActivityTracker()
        self._enabled: bool = False
        self._distinct_id: str = ""
        self._ephemeral: bool = False
        self._litellm_version: str = ""
        self._endpoint: str = ""
        self._is_enterprise: Callable[[], bool] = lambda: False
        self._db: Callable[[], Database | None] = lambda: None
        self._env: Mapping[str, str] | None = None
        self._interval_seconds: float | None = None
        self._warmup_seconds: float = DEFAULT_OSS_WARMUP_INTERVAL_SECONDS
        self._emit_notice: Callable[[str], None] | None = None
        self._register_callback: Callable[[CustomLogger], None] | None = None
        self._snapshot_provider: Callable[[], GatewayFeatureSnapshot] = GatewayFeatureSnapshot
        self._http_client: Callable[[], httpx.AsyncClient] = _shared_http_client
        self._heartbeat_task: asyncio.Task[None] | None = None
        self._callback_registered: bool = False
        self._last_callback_types: tuple[str, ...] = ()
        self._pending: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: keeps fire-and-forget tasks alive

    @property
    def active(self) -> bool:
        return self._enabled and not self._is_enterprise()

    async def start(
        self,
        *,
        litellm_version: str,
        is_enterprise: Callable[[], bool],
        db: Callable[[], Database | None],
        snapshot_provider: Callable[[], GatewayFeatureSnapshot],
        http_client: Callable[[], httpx.AsyncClient] = _shared_http_client,
        env: Mapping[str, str] | None = None,
        interval_seconds: float | None = None,
        warmup_seconds: float = DEFAULT_OSS_WARMUP_INTERVAL_SECONDS,
        emit_notice: Callable[[str], None] | None = None,
        register_callback: Callable[[CustomLogger], None] | None = None,
    ) -> None:
        self._is_enterprise = is_enterprise
        self._db = db
        self._env = env
        self._interval_seconds = interval_seconds
        self._warmup_seconds = warmup_seconds
        self._emit_notice = emit_notice
        self._register_callback = register_callback
        self._snapshot_provider = snapshot_provider
        self._http_client = http_client
        self._litellm_version = litellm_version

        database: Final = db()
        db_consent: Final = await self._load_db_consent(database)
        if not oss_telemetry_enabled(env, is_enterprise=is_enterprise(), db_consent=db_consent):
            self._enabled = False
            return

        await self._activate(database, env=env)

    async def _activate(self, database: Database | None, *, env: Mapping[str, str] | None = None) -> None:
        resolved_env: Final = self._env if env is None else env
        self._endpoint = oss_telemetry_endpoint(resolved_env)
        self._distinct_id, self._ephemeral = await self._resolve_distinct_id(database)
        self._enabled = True

        if self._register_callback is not None and not self._callback_registered:
            self._register_callback(
                OssUsageCallback(
                    on_model_usage=self.record_model_usage,
                    on_cache_hit=self.record_cache_hit,
                    on_guardrail=self.record_guardrail,
                    on_active_callbacks=self.record_active_callbacks,
                )
            )
            self._callback_registered = True

        if self._emit_notice is not None:
            maybe_emit_first_run_notice(self._emit_notice)

        await self.send_heartbeat()
        period: Final = (
            oss_heartbeat_interval_seconds(resolved_env) if self._interval_seconds is None else self._interval_seconds
        )
        if self._heartbeat_task is None or self._heartbeat_task.done():
            self._heartbeat_task = asyncio.create_task(self._heartbeat_loop(period, self._warmup_seconds))

    async def _load_db_consent(self, database: Database | None) -> bool | None:
        if database is None:
            return None
        try:
            return await TelemetryStore(database, retention_days=30).oss_telemetry_consent()
        except store_read_errors() as exc:
            verbose_proxy_logger.debug("oss_telemetry: failed to read stored consent: %s", exc)
            return None

    async def should_prompt_login_consent(
        self,
        *,
        database: Database | None = None,
        env: Mapping[str, str] | None = None,
    ) -> bool:
        resolved_db: Final = self._db() if database is None else database
        if resolved_db is None:
            return False
        resolved_env: Final = self._env if env is None else env
        if oss_telemetry_hard_disabled(resolved_env, is_enterprise=self._is_enterprise()):
            return False
        if oss_telemetry_env_opt_in(resolved_env):
            return False
        try:
            stored: Final = await TelemetryStore(resolved_db, retention_days=30).oss_telemetry_consent()
        except store_read_errors() as exc:
            verbose_proxy_logger.debug("oss_telemetry: failed to read consent for login prompt: %s", exc)
            return False
        return stored is None

    async def consent_status(
        self,
        *,
        database: Database | None = None,
        env: Mapping[str, str] | None = None,
    ) -> tuple[bool, bool | None, bool]:
        resolved_db: Final = self._db() if database is None else database
        resolved_env: Final = self._env if env is None else env
        hard_disabled: Final = oss_telemetry_hard_disabled(resolved_env, is_enterprise=self._is_enterprise())
        env_opt_in: Final = oss_telemetry_env_opt_in(resolved_env)
        locked: Final = hard_disabled or env_opt_in
        stored: Final = await self._load_db_consent(resolved_db)
        effective: Final = oss_telemetry_enabled(
            resolved_env,
            is_enterprise=self._is_enterprise(),
            db_consent=stored,
        )
        return effective, stored, locked

    async def set_consent(
        self,
        enabled: bool,
        *,
        database: Database | None = None,
        env: Mapping[str, str] | None = None,
    ) -> bool:
        resolved_db: Final = self._db() if database is None else database
        resolved_env: Final = self._env if env is None else env
        if resolved_db is not None:
            await TelemetryStore(resolved_db, retention_days=30).save_oss_telemetry_consent(enabled)
        if enabled:
            if not self._enabled and oss_telemetry_enabled(
                resolved_env, is_enterprise=self._is_enterprise(), db_consent=True
            ):
                await self._activate(resolved_db, env=resolved_env)
        elif self._enabled:
            await self.stop(flush_timeout=0)
        return self.active

    async def _resolve_distinct_id(self, database: Database | None) -> tuple[str, bool]:
        if database is not None:
            try:
                return await TelemetryStore(database, retention_days=30).instance_id(), False
            except store_read_errors() as exc:
                verbose_proxy_logger.debug("oss_telemetry: falling back to machine id: %s", exc)
        return load_or_create_machine_id()

    def record_request(self, endpoint: str, handled_by_rust: bool) -> None:
        if not self.active:
            return
        is_first: Final = self.activity.record_request(endpoint=endpoint, handled_by_rust=handled_by_rust)
        if is_first:
            self._spawn(self.send_milestone("first_request_served"))

    def record_model_usage(self, provider: str | None, model: str | None) -> None:
        if not self.active:
            return
        self.activity.record_model_usage(provider=provider, model=model)

    def record_cache_hit(self) -> None:
        if not self.active:
            return
        self.activity.record_cache_hit()

    def record_guardrail(self, guardrail_type: str) -> None:
        if not self.active:
            return
        self.activity.record_guardrail(guardrail_type)

    def record_active_callbacks(self) -> None:
        if not self.active:
            return
        for cb_type in self._last_callback_types:
            self.activity.record_callback(cb_type)

    def emit_milestone(self, milestone: str) -> None:
        if not self.active:
            return
        self._spawn(self.send_milestone(milestone))

    def emit_setting_toggled(self, setting: str, enabled: bool) -> None:
        if not self.active:
            return
        self._spawn(self._send_event("setting_toggled", {"setting": setting, "enabled": enabled}))

    async def send_milestone(self, milestone: str) -> None:
        await self._send_event("feature_milestone", {"milestone": milestone})

    async def _is_still_consented(self) -> bool:
        database: Final = self._db()
        if database is None:
            return True
        db_consent: Final = await self._load_db_consent(database)
        if not oss_telemetry_enabled(self._env, is_enterprise=self._is_enterprise(), db_consent=db_consent):
            self._enabled = False
            return False
        return True

    async def send_heartbeat(self) -> None:
        if not self.active:
            return
        try:
            if not await self._is_still_consented():
                return
            runtime_props: Final = detect_runtime_environment(self._litellm_version).to_properties()
            snapshot: Final = self._snapshot_provider()
            self._last_callback_types = snapshot.callback_types
            feature_props: Final = snapshot.to_properties()
            window: Final = self.activity.snapshot_and_reset()
            properties: Final[Mapping[str, JsonValue]] = {
                **runtime_props,
                **feature_props,
                "ephemeral": self._ephemeral,
                "window_seconds": window.window_seconds,
                "volume_bucket": window.volume_bucket,
                "endpoint_volume_buckets": dict(window.endpoint_volume_buckets),
                "used_in_last_24h": window.used_in_last_24h,
            }
            await self._send_event("deployment_heartbeat", properties, skip_consent_check=True)
        except Exception:  # noqa: BLE001 -- OSS telemetry must always fail silently
            verbose_proxy_logger.debug("oss_telemetry: failed to build/send heartbeat", exc_info=True)

    async def _send_event(
        self,
        event: OssEventName,
        properties: Mapping[str, JsonValue],
        *,
        skip_consent_check: bool = False,
    ) -> None:
        if not self.active:
            return
        try:
            if not skip_consent_check and not await self._is_still_consented():
                return
            payload: Final = build_event_payload(
                event=event,
                surface="gateway",
                distinct_id=self._distinct_id,
                properties=properties,
            )
            await self._http_client().post(
                self._endpoint,
                content=serialize_event_payload(payload),
                headers={"content-type": "application/json"},
                timeout=OSS_HTTP_TIMEOUT_SECONDS,
            )
        except Exception:  # noqa: BLE001 -- OSS telemetry must always fail silently
            verbose_proxy_logger.debug("oss_telemetry: failed to send %s", event, exc_info=True)

    def _spawn(self, coroutine: Coroutine[object, object, None]) -> None:
        task: Final = asyncio.create_task(coroutine)
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)

    async def _heartbeat_loop(self, interval_seconds: float, warmup_seconds: float) -> None:
        if 0 < warmup_seconds < interval_seconds:
            await asyncio.sleep(warmup_seconds)
            await self.send_heartbeat()
        while True:
            await asyncio.sleep(interval_seconds)
            await self.send_heartbeat()

    async def stop(self, *, flush_timeout: float | None = OSS_HTTP_TIMEOUT_SECONDS) -> None:
        task: Final = self._heartbeat_task
        self._heartbeat_task = None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if self._pending:
            await asyncio.gather(*self._pending, return_exceptions=True)
        can_flush: Final = flush_timeout is None or flush_timeout > 0
        if self.active and self.activity.has_activity and can_flush:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.send_heartbeat(), timeout=flush_timeout)
        self._enabled = False
