import asyncio
import os
import sys
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, Protocol, TypeAlias

from pydantic import ConfigDict, Field, StrictBool, TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import PROXY_DB_LOOKUP_DEADLINE_SECONDS
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.types.llms.base_model import LiteLLMBaseModel
from litellm.types.utils import PROMPT_QUOTING_ROUTING_DECISION_FIELDS

CONFIG_NAME: Final = "lens_gateway_collection"
REFRESH_SECONDS: Final = 5.0
UNREAD_RETRY_SECONDS: Final = 1.0
MAX_RULES: Final = 2000

CollectionMode: TypeAlias = Literal["selected", "everyone", "paused"]
Scope: TypeAlias = Literal["key", "user", "team", "organization"]
RuleScope: TypeAlias = Literal["user", "organization"]
DecisionSource: TypeAlias = Literal["gateway", "key", "user", "team", "organization", "paused"]


class Writer(Protocol):
    async def query_raw(self, query: str, *args: object) -> object: ...


class CollectionSettings(LiteLLMBaseModel):
    """What an administrator saved for the whole gateway. Rules cover users and organizations, keyed "<scope>:<id>".
    A key or team carries its own switch."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    mode: CollectionMode | None = None
    message_content: StrictBool | None = None
    rules: Mapping[str, StrictBool] = Field(default_factory=dict)

    def rule(self, scope: RuleScope, entity_id: str | None) -> bool | None:
        return self.rules.get(f"{scope}:{entity_id}") if entity_id else None


UNMANAGED: Final = CollectionSettings(mode="everyone")
"""How a gateway with no saved default behaves: a key or team follows its own switch and the rest is collected."""


@dataclass(frozen=True, slots=True)
class Subject:
    """Who a request belongs to. key_rule and team_rule are the Lens switch on the key and on its team."""

    key_rule: bool | None = None
    user: str | None = None
    team_rule: bool | None = None
    organization: str | None = None


@dataclass(frozen=True, slots=True)
class CollectionDecision:
    enabled: bool
    source: DecisionSource


def decide(settings: CollectionSettings, subject: Subject) -> CollectionDecision:
    """The most specific setting wins: key, then user, then team, then organization, then the gateway default."""
    if settings.mode == "paused":
        return CollectionDecision(enabled=False, source="paused")
    rules: Final[tuple[tuple[Scope, bool | None], ...]] = (
        ("key", subject.key_rule),
        ("user", settings.rule("user", subject.user)),
        ("team", subject.team_rule),
        ("organization", settings.rule("organization", subject.organization)),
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


async def save_rule(
    writer: Writer, scope: RuleScope, entity_id: str, enabled: bool | None
) -> CollectionSettings | None:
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
        self.failing = False
        self.task: asyncio.Task[None] | None = None

    def apply(self, settings: CollectionSettings) -> None:
        self.settings = settings
        if settings.mode is not None and not self.announced:
            try:
                self.on_configured()
            except Exception as error:  # noqa: BLE001  # A failed gateway trace start is retried by the refresh.
                self._retrying(error)
                return
            self.announced = True
        self.failing = False

    def _retrying(self, error: Exception) -> None:
        if not self.failing:
            verbose_proxy_logger.warning(
                "Lens collection settings could not be read or gateway traces could not start, retrying. "
                "This worker follows the last settings it read, and gateway traces it has not started stay off until then: %r",
                error,
            )
        self.failing = True

    async def refresh(self) -> None:
        try:
            settings: Final = await asyncio.wait_for(
                read_settings(self.writer), timeout=PROXY_DB_LOOKUP_DEADLINE_SECONDS
            )
        except Exception as error:  # noqa: BLE001  # A failed read keeps the last state and is retried.
            self._retrying(error)
            return
        self.apply(settings)

    async def _run(self) -> None:
        while True:
            await self.sleep(UNREAD_RETRY_SECONDS if self.settings is None or self.failing else REFRESH_SECONDS)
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


_NO_CONTENT: Final = frozenset(("FALSE", "0", "NO_CONTENT"))


def lens_callback_settings() -> Mapping[str, object]:
    return (litellm.callback_settings or {}).get("lens") or {}


def capture_locked() -> bool:
    """Whether the deployment's own configuration decides message capture, so the saved switch does not."""
    return bool(
        litellm.turn_off_message_logging
        or lens_callback_settings().get("turn_off_message_logging") is True
        or os.getenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT")
    )


def capture_turned_off() -> bool:
    """Whether the deployment's own configuration turns message content off, with or without a saved default."""
    return bool(
        litellm.turn_off_message_logging
        or lens_callback_settings().get("turn_off_message_logging") is True
        or os.getenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "").upper() in _NO_CONTENT
    )


def capture_off_without_a_saved_default() -> bool:
    """Whether records leave message content out before any default is saved, the same as the config's lens logger."""
    return capture_turned_off() or lens_callback_settings().get("message_logging") is False


def message_capture(saved: CollectionSettings) -> bool | None:
    """Whether traces and cost records carry message content. A deployment that turns message logging off decides
    it for both. None leaves a trace to the capture mode the deployment set in its environment."""
    if capture_turned_off():
        return False
    if os.getenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"):
        return None
    return saved.message_content is True


_QUOTED_METADATA: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {
        "mcp_tool_call_metadata": frozenset(("arguments", "result")),
        "prompt_management_metadata": frozenset(("prompt_variables",)),
        "routing_decision": PROMPT_QUOTING_ROUTING_DECISION_FIELDS,
        "vector_store_request_metadata": frozenset(("query", "vector_store_search_response")),
    }
)


def _without_fields(value: object, fields: frozenset[str]) -> object:
    entry: Final = as_str_mapping(value)
    return value if entry is None else {key: item for key, item in entry.items() if key not in fields}


def _unquoted(value: object, fields: frozenset[str]) -> object:
    entries: Final = as_object_list(value)
    return _without_fields(value, fields) if entries is None else [_without_fields(entry, fields) for entry in entries]


def quotes_content(metadata: str) -> bool:
    return any(name in metadata for name in _QUOTED_METADATA)


def without_quoted_content(metadata: Mapping[str, object]) -> Mapping[str, object]:
    """Request metadata without what can quote the conversation: prompt template inputs, the arguments, results,
    and searches of tool calls, and the routing fields that repeat prompt text. Names and ids stay."""
    return {
        key: _unquoted(value, _QUOTED_METADATA[key]) if key in _QUOTED_METADATA else value
        for key, value in metadata.items()
    }
