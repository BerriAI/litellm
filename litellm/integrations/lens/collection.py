import asyncio
import os
import sys
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass
from typing import Final, Literal, Protocol, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, StrictBool, TypeAdapter

import litellm
from litellm.constants import PROXY_DB_LOOKUP_DEADLINE_SECONDS

CONFIG_NAME: Final = "lens_gateway_collection"
REFRESH_SECONDS: Final = 5.0
UNREAD_RETRY_SECONDS: Final = 1.0
MAX_RULES: Final = 2000

CollectionMode: TypeAlias = Literal["selected", "everyone", "paused"]
Scope: TypeAlias = Literal["key", "user", "team", "organization"]
DecisionSource: TypeAlias = Literal["gateway", "key", "user", "team", "organization", "paused"]


class Writer(Protocol):
    async def query_raw(self, query: str, *args: object) -> object: ...


class CollectionSettings(BaseModel):
    """What an administrator saved for the whole gateway. Rules are keyed "<scope>:<id>"."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    mode: CollectionMode | None = None
    message_content: StrictBool | None = None
    rules: Mapping[str, StrictBool] = Field(default_factory=dict)

    def rule(self, scope: Scope, entity_id: str | None) -> bool | None:
        return self.rules.get(f"{scope}:{entity_id}") if entity_id else None


@dataclass(frozen=True, slots=True)
class Subject:
    """Who a request belongs to. key_off and team_off carry a switch set before collection was managed here."""

    key: str | None = None
    user: str | None = None
    team: str | None = None
    organization: str | None = None
    key_off: bool = False
    team_off: bool = False


@dataclass(frozen=True, slots=True)
class CollectionDecision:
    enabled: bool
    source: DecisionSource


def _rule(settings: CollectionSettings, scope: Scope, entity_id: str | None, switched_off: bool) -> bool | None:
    saved: Final = settings.rule(scope, entity_id)
    return False if saved is None and switched_off else saved


def decide(settings: CollectionSettings, subject: Subject) -> CollectionDecision:
    """The most specific rule wins: key, then user, then team, then organization, then the gateway default."""
    if settings.mode == "paused":
        return CollectionDecision(enabled=False, source="paused")
    scopes: Final[tuple[tuple[Scope, str | None, bool], ...]] = (
        ("key", subject.key, subject.key_off),
        ("user", subject.user, False),
        ("team", subject.team, subject.team_off),
        ("organization", subject.organization, False),
    )
    rules: Final[Iterator[tuple[Scope, bool | None]]] = (
        (scope, _rule(settings, scope, entity_id, off)) for scope, entity_id, off in scopes
    )
    return next(
        (CollectionDecision(enabled=rule, source=scope) for scope, rule in rules if rule is not None),
        CollectionDecision(enabled=settings.mode == "everyone", source="gateway"),
    )


_ROWS: Final = TypeAdapter(tuple[dict[str, CollectionSettings], ...])
_READ: Final = 'SELECT param_value FROM "LiteLLM_Config" WHERE param_name=$1'
_MERGE: Final = """INSERT INTO "LiteLLM_Config" (param_name, param_value) VALUES ($1, $2::jsonb)
ON CONFLICT (param_name) DO UPDATE SET param_value =
COALESCE("LiteLLM_Config".param_value,'{}'::jsonb) || EXCLUDED.param_value
RETURNING param_value"""
_SET_RULE: Final = """UPDATE "LiteLLM_Config" SET param_value = jsonb_set(param_value, '{rules}',
COALESCE(param_value->'rules','{}'::jsonb) || jsonb_build_object($2::text, $3::boolean))
WHERE param_name=$1 AND (COALESCE(param_value->'rules','{}'::jsonb) ? $2
OR (SELECT count(*) FROM jsonb_object_keys(COALESCE(param_value->'rules','{}'::jsonb))) < $4)
RETURNING param_value"""
_CLEAR_RULE: Final = """UPDATE "LiteLLM_Config" SET param_value = param_value #- ARRAY['rules', $2::text]
WHERE param_name=$1 RETURNING param_value"""


def _saved(rows: object) -> CollectionSettings | None:
    found: Final = _ROWS.validate_python(rows)
    return found[0]["param_value"] if found else None


async def read_settings(writer: Writer) -> CollectionSettings:
    return _saved(await writer.query_raw(_READ, CONFIG_NAME)) or CollectionSettings()


async def save_settings(writer: Writer, change: CollectionSettings) -> CollectionSettings:
    """Merge the fields set on change into the stored settings."""
    saved: Final = _saved(await writer.query_raw(_MERGE, CONFIG_NAME, change.model_dump_json(exclude_unset=True)))
    return saved or CollectionSettings()


async def save_rule(writer: Writer, scope: Scope, entity_id: str, enabled: bool | None) -> CollectionSettings | None:
    """Set or clear one rule in a single statement. None means the settings already hold MAX_RULES other rules."""
    name: Final = f"{scope}:{entity_id}"
    if enabled is None:
        return _saved(await writer.query_raw(_CLEAR_RULE, CONFIG_NAME, name)) or CollectionSettings()
    return _saved(await writer.query_raw(_SET_RULE, CONFIG_NAME, name, enabled, MAX_RULES))


class CollectionState:
    """The settings this process last read, so no request and no export waits on the database for them."""

    def __init__(
        self,
        writer: Writer,
        on_configured: Callable[[], None],
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.writer: Final = writer
        self.on_configured: Final = on_configured
        self.sleep: Final = sleep
        self.settings: CollectionSettings | None = None
        self.announced = False
        self.task: asyncio.Task[None] | None = None

    def apply(self, settings: CollectionSettings) -> None:
        self.settings = settings
        if settings.mode is not None and not self.announced:
            self.announced = True
            self.on_configured()

    async def refresh(self) -> None:
        try:
            settings: Final = await asyncio.wait_for(
                read_settings(self.writer), timeout=PROXY_DB_LOOKUP_DEADLINE_SECONDS
            )
        except Exception:  # noqa: BLE001  # A failed read keeps the last settings and is retried.
            return
        self.apply(settings)

    async def _run(self) -> None:
        while True:
            await self.sleep(REFRESH_SECONDS if self.settings is not None else UNREAD_RETRY_SECONDS)
            await self.refresh()

    def start(self) -> None:
        if self.task is None:
            self.task = asyncio.create_task(self._run())

    async def aclose(self) -> None:
        if self.task is not None:
            self.task.cancel()
            with suppress(asyncio.CancelledError):
                await self.task


def collection_state() -> CollectionState | None:
    proxy: Final = sys.modules.get("litellm.proxy.proxy_server")
    state: Final = getattr(getattr(getattr(proxy, "app", None), "state", None), "lens_collection", None)
    return state if isinstance(state, CollectionState) else None


def saved_collection() -> CollectionSettings | None:
    """The saved settings once an administrator has chosen a default, else None."""
    state: Final = collection_state()
    settings: Final = state.settings if state is not None else None
    return settings if settings is not None and settings.mode is not None else None


def lens_callback_settings() -> Mapping[str, object]:
    return (litellm.callback_settings or {}).get("lens") or {}


def capture_locked() -> bool:
    """Whether the deployment's own configuration decides message capture, so the saved switch does not."""
    return bool(
        litellm.turn_off_message_logging
        or lens_callback_settings().get("turn_off_message_logging") is True
        or os.getenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT")
    )


def message_capture(saved: CollectionSettings) -> bool | None:
    """Whether traces and cost records carry message content, or None when the deployment's configuration decides."""
    return None if capture_locked() else saved.message_content is True
