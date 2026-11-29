import asyncio
import json
import random
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import asdict, dataclass
from itertools import chain
from typing import TYPE_CHECKING, Final, Protocol, TypeAlias, cast  # noqa: TID251  # untyped prisma/redis boundary

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.repositories.prisma_protocols import RowT_co, TableActions

if TYPE_CHECKING:
    from litellm.caching.redis_cache import RedisCache


class _ConfigSyncPubSub(Protocol):
    def subscribe(self, *channels: str) -> Awaitable[object]: ...

    def get_message(self, *, ignore_subscribe_messages: bool, timeout: float) -> Awaitable[object]: ...

    def aclose(self) -> Awaitable[object]: ...


ConfigSyncPubSub = _ConfigSyncPubSub


class _PublishPipeline(Protocol):
    def publish(self, channel: str, message: str) -> object: ...

    def execute(self) -> Awaitable[object]: ...


class _ConfigSyncPubSubClient(Protocol):
    def publish(self, channel: str, message: str) -> Awaitable[int]: ...

    def pubsub(self) -> ConfigSyncPubSub: ...

    def pipeline(self, transaction: bool = True) -> _PublishPipeline: ...


CONFIG_SYNC_CHANNEL: Final = "litellm_proxy.config_change"
CONFIG_SYNC_DEBOUNCE_SECONDS: Final = 1.0
CONFIG_SYNC_JITTER_MAX_SECONDS: Final = 5.0
CONFIG_SYNC_MIN_RESYNC_INTERVAL_SECONDS: Final = 10.0
_POLL_TIMEOUT_SECONDS: Final = 1.0
_BACKOFF_INITIAL_SECONDS: Final = 5.0
_BACKOFF_MAX_SECONDS: Final = 60.0
_RESYNC_RETRY_ATTEMPTS: Final = 3

_WRITE_ACTION_NAMES: Final[frozenset[str]] = frozenset(
    {"create", "create_many", "update", "update_many", "upsert", "delete", "delete_many"}
)

_CONFIG_SYNCED_TABLE_NAMES: Final[frozenset[str]] = frozenset(
    {
        "litellm_proxymodeltable",
        "litellm_credentialstable",
        "litellm_guardrailstable",
        "litellm_policytable",
        "litellm_policyattachmenttable",
        "litellm_managedvectorstorestable",
        "litellm_managedvectorstoreindextable",
        "litellm_mcpservertable",
        "litellm_agentstable",
        "litellm_prompttable",
        "litellm_searchtoolstable",
        "litellm_ssoconfig",
        "litellm_cacheconfig",
        "litellm_configoverrides",
        "litellm_uisettings",
    }
)

_RESYNC_APPLIED_CONFIG_PARAM_NAMES: Final[frozenset[str]] = frozenset(
    {
        "general_settings",
        "router_settings",
        "litellm_settings",
        "model_cost_map_reload_config",
        "anthropic_beta_headers_reload_config",
    }
)


def coordination_redis_cache() -> "RedisCache | None":
    from litellm.proxy.proxy_server import redis_usage_cache

    return redis_usage_cache


def config_sync_channel(redis_cache: "RedisCache") -> str:
    if redis_cache.namespace is None:
        return CONFIG_SYNC_CHANNEL
    return f"{redis_cache.namespace}:{CONFIG_SYNC_CHANNEL}"


def pubsub_capable_client(redis_cache: "RedisCache") -> _ConfigSyncPubSubClient:
    return cast(  # cast-ok: protocol view of the pub/sub-capable async redis client
        _ConfigSyncPubSubClient,
        redis_cache.init_pubsub_client(),  # pyright: ignore[reportUnknownMemberType]  # redis generics
    )


_pubsub_capable_client: Final = pubsub_capable_client


@dataclass(frozen=True, slots=True)
class _ConfigChangeMessage:
    object_type: str
    model_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _PubSubEnvelope:
    data: str | bytes


class _WrittenModelRow(BaseModel):
    model_config = ConfigDict(from_attributes=True, frozen=True)

    model_id: str


_CONFIG_CHANGE_MESSAGE: Final = TypeAdapter(_ConfigChangeMessage)
_PUBSUB_ENVELOPE: Final = TypeAdapter(_PubSubEnvelope)
_MODEL_TABLE_NAME: Final = "litellm_proxymodeltable"
_TARGETED_WRITE_ACTION_NAMES: Final[frozenset[str]] = frozenset({"create", "update", "upsert"})

PublishConfigChange: TypeAlias = Callable[[str, tuple[str, ...]], Awaitable[None]]


def _config_change_message_json(object_type: str, model_ids: tuple[str, ...]) -> str:
    return json.dumps(asdict(_ConfigChangeMessage(object_type=object_type, model_ids=model_ids)))


def parse_config_change(message: object) -> _ConfigChangeMessage | None:
    try:
        payload: Final = (
            message if isinstance(message, (str, bytes)) else _PUBSUB_ENVELOPE.validate_python(message).data
        )
        return _CONFIG_CHANGE_MESSAGE.validate_json(payload)
    except ValidationError:
        return None


def written_model_ids(object_type: str, action_name: str, result: object) -> tuple[str, ...]:
    if object_type != _MODEL_TABLE_NAME or action_name not in _TARGETED_WRITE_ACTION_NAMES:
        return ()
    try:
        return (_WrittenModelRow.model_validate(result).model_id,)
    except ValidationError:
        return ()


async def publish_config_change(
    redis_cache: "RedisCache | None", object_type: str, model_ids: tuple[str, ...] = ()
) -> None:
    if redis_cache is None:
        return
    try:
        client: Final = pubsub_capable_client(redis_cache)
        await client.publish(config_sync_channel(redis_cache), _config_change_message_json(object_type, model_ids))
    except Exception as e:  # noqa: BLE001  # best-effort publish; writes must never fail on redis errors
        verbose_proxy_logger.warning("config sync publish for %s failed: %s", object_type, e)


async def publish_config_change_for_object_type(object_type: str, model_ids: tuple[str, ...] = ()) -> None:
    await publish_config_change(redis_cache=coordination_redis_cache(), object_type=object_type, model_ids=model_ids)


async def publish_model_rows_written(model_ids: tuple[str, ...]) -> None:
    await publish_config_change_for_object_type(_MODEL_TABLE_NAME, model_ids)


async def publish_config_param_change(param_name: str) -> None:
    if param_name not in _RESYNC_APPLIED_CONFIG_PARAM_NAMES:
        verbose_proxy_logger.debug(
            "config sync publish for %s skipped: no resync callback applies this param outside proxy startup",
            param_name,
        )
        return
    await publish_config_change_for_object_type(param_name)


class _PublishOnWriteActions:
    __slots__ = ("_actions", "_object_type", "_publish")

    def __init__(self, actions: object, object_type: str, publish: PublishConfigChange) -> None:
        self._actions = actions
        self._object_type = object_type
        self._publish = publish

    def __getattr__(self, name: str) -> object:
        attribute: Final = cast(object, getattr(self._actions, name))  # cast-ok: getattr on dynamic prisma actions
        if name not in _WRITE_ACTION_NAMES:
            return attribute
        write_action: Final = cast(Callable[..., Awaitable[object]], attribute)  # cast-ok: prisma actions are untyped
        object_type: Final = self._object_type
        publish: Final = self._publish

        async def _write_then_publish(
            *args: object,
            **kwargs: object,  # kwargs-ok: transparent passthrough to untyped prisma action
        ) -> object:
            result: Final = await write_action(*args, **kwargs)
            await publish(object_type, written_model_ids(object_type, name, result))
            return result

        return _write_then_publish


def wrap_table_actions_for_config_sync(
    actions: "TableActions[RowT_co]",
    table_name: str,
    publish: PublishConfigChange = publish_config_change_for_object_type,
) -> "TableActions[RowT_co]":
    if table_name not in _CONFIG_SYNCED_TABLE_NAMES:
        return actions
    wrapped: Final = _PublishOnWriteActions(actions=actions, object_type=table_name, publish=publish)
    return cast("TableActions[RowT_co]", wrapped)  # cast-ok: dynamic write-through proxy keeps the wrapped row type


def _published_model_ids(messages: tuple[object, ...]) -> tuple[str, ...]:
    changes: Final = (parse_config_change(message) for message in messages)
    return tuple(dict.fromkeys(chain.from_iterable(change.model_ids for change in changes if change is not None)))


class ConfigSyncSubscriber:
    __slots__ = (
        "_apply_model_ids",
        "_backoff_initial_seconds",
        "_backoff_max_seconds",
        "_debounce_seconds",
        "_jitter_max_seconds",
        "_last_resync_at",
        "_min_resync_interval_seconds",
        "_monotonic",
        "_pending_callbacks",
        "_redis_cache",
        "_resync_callbacks",
        "_resync_required",
        "_rng",
        "_sleep",
        "_task",
    )

    def __init__(
        self,
        redis_cache: "RedisCache",
        resync_callbacks: tuple[Callable[[], Awaitable[None]], ...],
        apply_model_ids: Callable[[tuple[str, ...]], Awaitable[None]] | None = None,
        debounce_seconds: float = CONFIG_SYNC_DEBOUNCE_SECONDS,
        jitter_max_seconds: float = CONFIG_SYNC_JITTER_MAX_SECONDS,
        min_resync_interval_seconds: float = CONFIG_SYNC_MIN_RESYNC_INTERVAL_SECONDS,
        backoff_initial_seconds: float = _BACKOFF_INITIAL_SECONDS,
        backoff_max_seconds: float = _BACKOFF_MAX_SECONDS,
        rng: random.Random | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._redis_cache = redis_cache
        self._resync_callbacks = resync_callbacks
        self._apply_model_ids = apply_model_ids
        self._debounce_seconds = debounce_seconds
        self._jitter_max_seconds = jitter_max_seconds
        self._min_resync_interval_seconds = min_resync_interval_seconds
        self._backoff_initial_seconds = backoff_initial_seconds
        self._backoff_max_seconds = backoff_max_seconds
        self._rng = rng if rng is not None else random.Random()
        self._sleep = sleep
        self._monotonic = monotonic
        self._task: asyncio.Task[None] | None = None
        self._last_resync_at: float | None = None
        self._resync_required = False
        self._pending_callbacks: tuple[Callable[[], Awaitable[None]], ...] = resync_callbacks

    def start(self) -> None:
        if self._task is not None:
            return
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        task: Final = self._task
        if task is None:
            return
        self._task = None
        _ = task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def _run(self) -> None:
        backoff_seconds = self._backoff_initial_seconds
        while True:
            try:
                client = pubsub_capable_client(self._redis_cache)
                pubsub = client.pubsub()
                try:
                    await pubsub.subscribe(config_sync_channel(self._redis_cache))
                    if self._resync_required:
                        self._pending_callbacks = self._resync_callbacks
                        await self._debounce_and_resync(pubsub)
                    backoff_seconds = self._backoff_initial_seconds
                    await self._consume(pubsub)
                finally:
                    await self._close_pubsub(pubsub)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001  # any redis failure falls through to backoff and reconnect
                self._resync_required = True
                verbose_proxy_logger.warning(
                    "config sync subscriber redis error: %s; reconnecting in %.0fs",
                    e,
                    backoff_seconds,
                )
                await self._sleep(backoff_seconds)
                backoff_seconds = min(backoff_seconds * 2, self._backoff_max_seconds)

    async def _consume(self, pubsub: ConfigSyncPubSub) -> None:
        while True:
            message = await pubsub.get_message(ignore_subscribe_messages=True, timeout=_POLL_TIMEOUT_SECONDS)
            if message is None:
                if self._resync_required:
                    await self._debounce_and_resync(pubsub)
                continue
            self._resync_required = True
            self._pending_callbacks = self._resync_callbacks
            await self._apply(pubsub, message)
            await self._debounce_and_resync(pubsub)

    async def _debounce_and_resync(self, pubsub: ConfigSyncPubSub) -> None:
        saw_message: Final = await self._apply_until(
            pubsub, self._monotonic() + self._debounce_seconds + self._rng.uniform(0.0, self._jitter_max_seconds)
        )
        throttled_message: Final = await self._apply_until(pubsub, self._next_resync_at())
        drained_message: Final = await self._drain_pending(pubsub)
        if saw_message or throttled_message or drained_message:
            self._pending_callbacks = self._resync_callbacks
        succeeded: Final = await self._run_resync_callbacks()
        self._last_resync_at = self._monotonic()
        if succeeded:
            self._resync_required = False

    def _next_resync_at(self) -> float:
        if self._last_resync_at is None:
            return self._monotonic()
        next_resync_at: Final = self._last_resync_at + self._min_resync_interval_seconds
        throttled_for: Final = next_resync_at - self._monotonic()
        if throttled_for > 0:
            verbose_proxy_logger.debug(
                "config sync resync throttled for %.1fs to cap fleet-wide reload rate",
                throttled_for,
            )
        return next_resync_at

    async def _apply_until(self, pubsub: ConfigSyncPubSub, deadline: float) -> bool:
        saw_message = False  # rebind-ok: loop accumulator for whether any message arrived before the deadline
        while True:
            remaining = deadline - self._monotonic()
            if remaining <= 0:
                return saw_message
            message = await pubsub.get_message(
                ignore_subscribe_messages=True, timeout=min(remaining, _POLL_TIMEOUT_SECONDS)
            )
            if message is not None:
                saw_message = True
                await self._apply(pubsub, message)

    @staticmethod
    async def _drain_pending(pubsub: ConfigSyncPubSub) -> bool:
        drained = False  # rebind-ok: loop accumulator for whether any pending message was drained
        while await pubsub.get_message(ignore_subscribe_messages=True, timeout=0) is not None:
            drained = True
        return drained

    @staticmethod
    async def _ready_messages(pubsub: ConfigSyncPubSub) -> AsyncIterator[object]:
        while (message := await pubsub.get_message(ignore_subscribe_messages=True, timeout=0)) is not None:
            yield message

    async def _apply(self, pubsub: ConfigSyncPubSub, message: object) -> None:
        apply: Final = self._apply_model_ids
        if apply is None:
            return
        ready: Final = (message, *[ready_message async for ready_message in self._ready_messages(pubsub)])
        model_ids: Final = _published_model_ids(ready)
        if not model_ids:
            return
        try:
            await apply(model_ids)
        except Exception as e:  # noqa: BLE001  # the debounced full resync retries what a targeted apply could not
            verbose_proxy_logger.warning("config sync targeted apply of %s failed: %s", model_ids, e)

    @staticmethod
    async def _failed_resync_callbacks(
        callbacks: tuple[Callable[[], Awaitable[None]], ...],
    ) -> AsyncIterator[Callable[[], Awaitable[None]]]:
        for callback in callbacks:
            try:
                await callback()
            except Exception as e:  # noqa: BLE001  # one failing resync callback must not kill the subscriber
                verbose_proxy_logger.warning("config sync resync callback failed: %s", e)
                yield callback

    async def _run_resync_callbacks(
        self,
        callbacks: tuple[Callable[[], Awaitable[None]], ...] | None = None,
        attempt: int = 0,
    ) -> bool:
        pending: Final = self._pending_callbacks if callbacks is None else callbacks
        failed: Final = tuple([callback async for callback in self._failed_resync_callbacks(pending)])
        if not failed:
            self._pending_callbacks = ()
            return True
        if attempt + 1 >= _RESYNC_RETRY_ATTEMPTS:
            verbose_proxy_logger.warning("config sync reload attempts exhausted; reconciliation remains pending")
            self._pending_callbacks = failed
            return False
        retry_delay: Final = min(self._backoff_initial_seconds * 2.0**attempt, self._backoff_max_seconds)
        await self._sleep(retry_delay)
        return await self._run_resync_callbacks(failed, attempt + 1)

    @staticmethod
    async def _close_pubsub(pubsub: ConfigSyncPubSub) -> None:
        try:
            await pubsub.aclose()
        except Exception as e:  # noqa: BLE001  # best-effort close of a possibly-broken connection
            verbose_proxy_logger.debug("config sync pubsub close failed: %s", e)
