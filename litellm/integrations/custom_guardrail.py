import asyncio
import contextlib
import contextvars
import copy
import hashlib
import json
import os
import secrets
import threading
import weakref
from collections.abc import Awaitable, Callable, Coroutine, Generator, Iterable, Mapping, Sequence
from datetime import datetime
from functools import reduce
from itertools import chain
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Final,
    Literal,
    NamedTuple,
    Optional,
    Protocol,
    TypeAlias,
    TypeVar,
    cast,
    get_args,
)

import httpx
from pydantic import BaseModel, TypeAdapter

from litellm._internal_context import with_service_target
from litellm._logging import verbose_logger
from litellm.caching import DualCache
from litellm.caching.evicted_client_closer import running_loop_token
from litellm.cost.shared.guardrail_cost import (
    ProxyRecordedGuardrailInformation,
    log_guardrail_entries,
    proxy_recorded,
    proxy_recorded_entries,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    attribute_or_none,
    get_metadata_variable_name_from_kwargs,
    get_or_create_metadata_bucket,
    redact_nested_match_and_regex_keys,
    require_attributes,
)
from litellm.llms.base_llm.guardrail_translation.utils import UnappliableRequestRewrite
from litellm.secret_managers.main import str_to_bool
from litellm.types.guardrails import (
    DEFAULT_GUARDRAIL_STREAM_SCOPE,
    DynamicGuardrailParams,
    GuardrailEventHooks,
    GuardrailStreamScope,
    LitellmParams,
    LoggingOnlyScope,
    Mode,
    runtime_stream_scope,
)
from litellm.types.llms.openai import AllMessageValues
from litellm.types.proxy.guardrails.guardrail_hooks.base import GuardrailConfigModel
from litellm.types.utils import (
    CallTypes,
    GenericGuardrailAPIInputs,
    GuardrailStatus,
    GuardrailTracingDetail,
    LLMResponseTypes,
    ReplayedReasoningScanResult,
    StandardLoggingGuardrailInformation,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.llms.base_llm.guardrail_translation.base_translation import BaseTranslation
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
dc: Final = DualCache()


from litellm.constants import (
    DEFAULT_MAX_RECURSE_DEPTH,
    GUARDRAIL_SCANNED_MESSAGES_CACHE_TTL_SECONDS,
    LOGS_GUARDRAIL_INFORMATION_MARKER,
    PRE_CALL_EXECUTED_GUARDRAILS_KEY,
    REPLAYED_REASONING_GUARDRAIL_SCOPE,
    SERVER_STREAMING_CLASSIFICATION_KEY,
    SERVER_STREAMING_CLASSIFICATION_MARKER,
)
from litellm.exceptions import (
    BlockedPiiEntityError,
    GuardrailRaisedException,
    ModifyResponseException,
    SensitiveDataRouteException,
)

GUARDRAIL_SESSIONS_TARGET: Final = "guardrail_sessions"

MCP_SERVER_GUARDRAILS_KEY: Final = "mcp_server_guardrails"

MCP_TOOL_CALL_EVENTS: Final = frozenset(
    {GuardrailEventHooks.pre_mcp_call, GuardrailEventHooks.during_mcp_call, GuardrailEventHooks.post_mcp_call}
)

# Per-process secret tagging each recorded marker. The deployment hook only
# honors markers carrying this token, so a caller cannot forge the metadata
# field to suppress a guardrail on the direct-SDK path that never reaches the
# proxy's metadata sanitizer.
_PRE_CALL_EXECUTED_TOKEN: Final = secrets.token_hex(16)
_WEB_SEARCH_DENIED_MARKER: Final = f"web_search_denied:{_PRE_CALL_EXECUTED_TOKEN}"
_PRE_CALL_RAISED_TOKEN: Final = secrets.token_hex(16)
_DEPLOYMENT_HOOK_RAN_TOKEN: Final = secrets.token_hex(16)
_POST_CALL_CHECKED_TOKEN: Final = secrets.token_hex(16)

_GUARDRAIL_BLOCK_STATUS_CODES: Final = frozenset({400, 403, 422})

GUARDRAIL_REFUSAL_ERRORS: Final = (GuardrailRaisedException, BlockedPiiEntityError)

DEFAULT_ADVISORY_MESSAGE: Final = (
    "The user's latest message was flagged for {reason} by a content safety "
    "guardrail. This may be a false positive. Use your judgment: respond "
    "helpfully if the request is legitimate, or decline if it is not."
)

_guardrail_self_recorded: Final[contextvars.ContextVar[bool]] = contextvars.ContextVar(
    "litellm_guardrail_self_recorded", default=False
)
guardrail_scope: Final[contextvars.ContextVar[str | None]] = contextvars.ContextVar(
    "litellm_guardrail_scope", default=None
)
_SCANNED_TEXTS_LOCKS: Final = weakref.WeakValueDictionary[tuple[int | None, str], asyncio.Lock]()
_SCANNED_TEXTS_LOCKS_GUARD: Final = threading.Lock()


def _scanned_texts_lock(cache_key: str) -> asyncio.Lock:
    key: Final = (running_loop_token(), cache_key)
    with _SCANNED_TEXTS_LOCKS_GUARD:
        lock: Final = _SCANNED_TEXTS_LOCKS.get(key)
        if lock is not None:
            return lock
        created: Final = asyncio.Lock()
        _SCANNED_TEXTS_LOCKS[key] = created
        return created


_Started = TypeVar("_Started")


class DuringRunCollector(Protocol):
    def add(self, record: object) -> None: ...

    def replace(self, records: Sequence[object], record: object) -> None: ...

    def start_alongside(self, run: Coroutine[object, object, _Started]) -> "asyncio.Task[_Started]": ...


# Set while a during_call or during_mcp_call hook task starts, so the records its guardrail runs log are collected
during_records: Final[contextvars.ContextVar[DuringRunCollector | None]] = contextvars.ContextVar(
    "litellm_during_records", default=None
)


def _infer_event_type_from_function_name(
    func_name: str,
) -> GuardrailEventHooks | None:
    """Infer the actual event type from the function name"""
    if func_name == "async_pre_call_hook":
        return GuardrailEventHooks.pre_call
    elif func_name == "async_moderation_hook":
        return GuardrailEventHooks.during_call
    elif func_name in (
        "async_post_call_success_hook",
        "async_post_call_streaming_hook",
    ):
        return GuardrailEventHooks.post_call
    return None


class _GuardrailCall(NamedTuple):
    guardrail: "CustomGuardrail"
    method: object
    method_name: str
    request_data: Mapping[str, object] | None


class _ParentCallOutcome(NamedTuple):
    returned: tuple[object] | None
    raised: Exception | None
    original_inputs: object = None


_guardrail_call_being_logged: Final[contextvars.ContextVar[_GuardrailCall | None]] = contextvars.ContextVar(
    "litellm_guardrail_call_being_logged", default=None
)
_guardrail_parent_call_outcome: Final[contextvars.ContextVar[_ParentCallOutcome | None]] = contextvars.ContextVar(
    "litellm_guardrail_parent_call_outcome", default=None
)


def _request_data_handed_to(kwargs: Mapping[str, object]) -> Mapping[str, object] | None:
    request_data: Final = kwargs.get("data") if kwargs.get("data") is not None else kwargs.get("request_data")
    return cast("Mapping[str, object]", request_data) if isinstance(request_data, dict) else None  # cast-ok: JSON


def _statuses_logged_by(guardrail: "CustomGuardrail", bucket: object) -> tuple[object, ...]:
    entries: Final = (
        cast("Mapping[str, object]", bucket).get("standard_logging_guardrail_information")  # cast-ok: JSON object
        if isinstance(bucket, dict)
        else None
    )
    return tuple(
        cast("Mapping[str, object]", entry).get("guardrail_status")  # cast-ok: an entry is a JSON object
        for entry in (cast("list[object]", entries) if isinstance(entries, list) else ())  # cast-ok: JSON array
        if isinstance(entry, dict) and entry.get("guardrail_name") == guardrail.guardrail_name
    )


def _statuses_logged_on(call: _GuardrailCall) -> tuple[tuple[object, ...], tuple[object, ...]]:
    request_data: Final = call.request_data or {}
    return (
        _statuses_logged_by(call.guardrail, request_data.get("metadata")),
        _statuses_logged_by(call.guardrail, request_data.get("litellm_metadata")),
    )


def _is_parent_implementation_of_the_call_being_logged(call: _GuardrailCall) -> bool:
    child_call: Final = _guardrail_call_being_logged.get()
    return (
        child_call is not None
        and call.request_data is not None
        and child_call.request_data is call.request_data
        and child_call.guardrail is call.guardrail
        and child_call.method_name == call.method_name
        and child_call.method is not call.method
    )


_UNCOPYABLE_INPUTS: Final = object()


def _original_inputs_handed_to(call: _GuardrailCall, kwargs: Mapping[str, object]) -> object:
    with contextlib.suppress(Exception):
        return _original_inputs_for(
            call.method_name, kwargs, call.request_data or {}, _infer_event_type_from_function_name(call.method_name)
        )
    return _UNCOPYABLE_INPUTS


@contextlib.contextmanager
def _telling_the_child_call_what_was_logged(
    call: _GuardrailCall, kwargs: Mapping[str, object]
) -> Generator[Callable[[object], None]]:
    """A logged method reached through ``super()`` logs its own entry. The subclass call that
    made it adds a second entry only when it ends differently from the parent call."""
    request_data: Final = call.request_data
    tell_the_child_call: Final = request_data is not None and _is_parent_implementation_of_the_call_being_logged(call)
    logged_before: Final = _statuses_logged_on(call)
    original_inputs: Final = _original_inputs_handed_to(call, kwargs) if tell_the_child_call else None

    def statuses_the_call_logged() -> tuple[object, ...]:
        return tuple(
            status
            for before, after in zip(logged_before, _statuses_logged_on(call), strict=True)
            for status in after[len(before) :]  # comprehension-ok: flattens the two metadata buckets
        )

    def returned(result: object) -> None:
        if tell_the_child_call and statuses_the_call_logged():
            with contextlib.suppress(Exception):
                _guardrail_parent_call_outcome.set(_ParentCallOutcome((copy.deepcopy(result),), None, original_inputs))

    call_token: Final = _guardrail_call_being_logged.set(call)
    own_parent_outcome_token: Final = _guardrail_parent_call_outcome.set(None)
    try:
        yield returned
    except Exception as e:
        _guardrail_parent_call_outcome.reset(own_parent_outcome_token)
        _guardrail_call_being_logged.reset(call_token)
        if tell_the_child_call:
            _guardrail_parent_call_outcome.set(
                _ParentCallOutcome(None, e) if _error_status(e) in statuses_the_call_logged() else None
            )
        raise
    except BaseException:
        _guardrail_parent_call_outcome.reset(own_parent_outcome_token)
        _guardrail_call_being_logged.reset(call_token)
        raise
    _guardrail_parent_call_outcome.reset(own_parent_outcome_token)
    _guardrail_call_being_logged.reset(call_token)
    if tell_the_child_call:
        _guardrail_parent_call_outcome.set(None)


def _error_status(e: Exception) -> str:
    return "guardrail_intervened" if is_guardrail_intervention(e) else "guardrail_failed_to_respond"


def _parent_call_raised(e: Exception) -> bool:
    outcome: Final = _guardrail_parent_call_outcome.get()
    if outcome is None or outcome.raised is None:
        return False
    return e is outcome.raised or (e.__cause__ is outcome.raised and _error_status(e) == _error_status(outcome.raised))


def _parent_call_returned(response: object, original_inputs: Mapping[str, object] | None) -> bool:
    outcome: Final = _guardrail_parent_call_outcome.get()
    if outcome is None or outcome.returned is None:
        return False
    with contextlib.suppress(Exception):
        return bool(outcome.returned[0] == response and outcome.original_inputs == original_inputs)
    return False


async def _await_telling_the_child_call(
    logged_method: Callable[..., Awaitable[object]],
    call: _GuardrailCall,
    args: tuple[object, ...],
    kwargs: Mapping[str, object],
) -> object:
    with _telling_the_child_call_what_was_logged(call, kwargs) as returned:
        result: Final = await logged_method(*args, **kwargs)
    returned(result)
    return result


def _call_telling_the_child_call(
    logged_method: Callable[..., object],
    call: _GuardrailCall,
    args: tuple[object, ...],
    kwargs: Mapping[str, object],
) -> object:
    with _telling_the_child_call_what_was_logged(call, kwargs) as returned:
        result: Final = logged_method(*args, **kwargs)
    returned(result)
    return result


ScannedTextScope: TypeAlias = Literal["texts", "tool_calls"]


async def _scan_failure(scan: Awaitable[object]) -> Exception | None:
    try:
        await scan
    except Exception as error:  # noqa: BLE001  # returned so the next scan still runs and logs its entry
        return error
    return None


def is_guardrail_intervention(e: Exception) -> bool:
    """
    Returns True if the exception represents an intentional guardrail block
    (this was logged previously as an API failure - guardrail_failed_to_respond).

    Guardrails signal intentional blocks by raising:
    - GuardrailRaisedException (generic guardrail API, tool permission)
    - BlockedPiiEntityError (Presidio PII detection)
    - SensitiveDataRouteException (sensitive-data reroute to on-premise model)
    - HTTPException with a block-signalling status (400, 403, 422)
    - ModifyResponseException (passthrough mode violation)

    Only the statuses guardrails use in-tree to signal a deliberate rejection
    count as an intervention: 400 (content policy), 403 (e.g. akto) and 422
    (e.g. llm_as_a_judge). Other 4xx codes are commonly propagated from an
    upstream guardrail provider response (401 bad key, 408 timeout, 429 rate
    limit, or a raw upstream status), which are technical failures, not
    blocks, so they stay guardrail_failed_to_respond.
    """
    if isinstance(e, ModifyResponseException):
        return True
    if isinstance(
        e,
        (
            GuardrailRaisedException,
            BlockedPiiEntityError,
            SensitiveDataRouteException,
        ),
    ):
        return True
    from litellm.proxy.guardrails.exception_utils import is_fastapi_http_exception

    return is_fastapi_http_exception(e, _GUARDRAIL_BLOCK_STATUS_CODES)


def _user_api_key_auth_from_request(request_data: Mapping[str, object]) -> "UserAPIKeyAuth":
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

    metadata: Final = request_data.get(get_metadata_variable_name_from_kwargs(request_data))
    stamped: Final[Mapping[str, object]] = metadata if isinstance(metadata, dict) else {}

    def stamped_str(field: str) -> str | None:
        value: Final = stamped.get(field)
        return value if isinstance(value, str) else None

    return UserAPIKeyAuth(
        user_id=stamped_str("user_api_key_user_id"),
        team_id=stamped_str("user_api_key_team_id"),
        end_user_id=stamped_str("user_api_key_end_user_id"),
        api_key=stamped_str("user_api_key_hash"),
        request_route=stamped_str("user_api_key_request_route"),
    )


def _request_team_id(request_data: Mapping[str, object]) -> str | None:
    """Team id of the key that made the request, from the first metadata bucket that carries one."""
    params: Final = _str_keyed_dict(request_data.get("litellm_params"))
    holders: Final = (request_data, params) if params is not None else (request_data,)
    for holder in holders:
        for bucket_name in ("metadata", "litellm_metadata"):
            bucket = _str_keyed_dict(holder.get(bucket_name))
            if bucket is not None and "user_api_key_team_id" in bucket:
                team_id = bucket["user_api_key_team_id"]
                return team_id if isinstance(team_id, str) and team_id else None
    return None


# interface-ok: call sites that hand a client body to guardrails use it so the key's team is the one they read
def stamp_request_team_id(request_data: dict[str, object], team_id: str | None) -> None:  # mutable-ok: stamps in place
    """Set the key's team in `metadata`, the first bucket `_request_team_id` reads, over any client value."""
    metadata: Final = _str_keyed_dict(request_data.get("metadata"))
    stamped: Final = {**(metadata or {}), "user_api_key_team_id": team_id}
    request_data["metadata"] = stamped  # rebind-ok: stamping the caller's request is this function's job


def _unified_hook_fields(guardrail: "CustomGuardrail", request_data: Mapping[str, object]) -> Mapping[str, object]:
    metadata_bucket: Final = request_data.get(get_metadata_variable_name_from_kwargs(request_data))
    return {
        "guardrail_to_apply": guardrail,
        **({"litellm_metadata": metadata_bucket} if isinstance(metadata_bucket, dict) else {}),
    }


def _instance_attributes(value: object) -> Mapping[str, object]:
    return vars(value)


def _strict_guardrail_modes_enabled() -> bool:
    """Whether guardrail-mode validation raises (default) or logs a warning.

    Set `LITELLM_STRICT_GUARDRAIL_MODES=false` to keep the pre-LIT-4226 behavior
    for guardrails whose supported_event_hooks list newly includes their
    configured mode: log the mismatch and continue instead of raising at boot.
    """
    raw: Final = os.environ.get("LITELLM_STRICT_GUARDRAIL_MODES")
    if raw is None:
        return True
    parsed: Final = str_to_bool(raw)
    return True if parsed is None else parsed


class _SupportsGet(Protocol):
    def get(self, key: str, /) -> object: ...


class _PostCallSuccessHook(Protocol):
    async def async_post_call_success_hook(
        self, data: dict[str, object], user_api_key_dict: "UserAPIKeyAuth", response: LLMResponseTypes
    ) -> object: ...


def get_session_id_from_request_data(request_data: Mapping[str, object]) -> str | None:
    """Extract session_id from request data (litellm_session_id or metadata)."""
    session_id = request_data.get("litellm_session_id")
    if session_id:
        return str(session_id)

    metadata: Final = require_attributes(request_data.get("metadata") or {}, _SupportsGet, "get")
    session_id = metadata.get("session_id")
    if session_id:
        return str(session_id)

    litellm_metadata: Final = require_attributes(request_data.get("litellm_metadata") or {}, _SupportsGet, "get")
    session_id = litellm_metadata.get("session_id")
    if session_id:
        return str(session_id)

    return None


_ROUTE_HAS_NO_DURING_CALL_STEP: Final[contextvars.ContextVar[bool]] = contextvars.ContextVar(
    "guardrail_route_has_no_during_call_step", default=False
)


@contextlib.contextmanager
def route_without_during_call_step() -> Generator[None]:
    token: Final = _ROUTE_HAS_NO_DURING_CALL_STEP.set(True)
    try:
        yield
    finally:
        _ROUTE_HAS_NO_DURING_CALL_STEP.reset(token)


_RunsByTag: TypeAlias = Callable[[Mapping[str, object], Mode, GuardrailEventHooks], bool | None]


def _header_tag_moved_check_to_during_call(data: object, mode: Mode, runs_by_tag: _RunsByTag) -> bool:
    """Whether only a tag read from the request headers moves a guardrail from pre_call to during_call."""
    request: Final[Mapping[str, object]] = _str_keyed_dict(data) or MappingProxyType({})
    without_headers: Final[Mapping[str, object]] = {**request, "proxy_server_request": {}}
    return bool(
        runs_by_tag(request, mode, GuardrailEventHooks.during_call)
        and runs_by_tag(without_headers, mode, GuardrailEventHooks.pre_call)
    )


_REALTIME_STREAMING_HOOKS: Final = frozenset({GuardrailEventHooks.realtime_input_transcription})


def without_server_streaming_classification(data: Mapping[str, object]) -> dict[str, object]:
    return {
        key: value
        for key, value in data.items()
        if key != SERVER_STREAMING_CLASSIFICATION_KEY or value != SERVER_STREAMING_CLASSIFICATION_MARKER
    }


def guardrail_request_data_with_streaming(
    data: Mapping[str, object],
    *,
    is_streaming: bool,
) -> dict[str, object]:
    data_without_server_classification: Final = without_server_streaming_classification(data)
    if not is_streaming:
        return data_without_server_classification
    return {
        **data_without_server_classification,
        SERVER_STREAMING_CLASSIFICATION_KEY: SERVER_STREAMING_CLASSIFICATION_MARKER,
    }


_GUARDRAIL_ENTRY_WITH_SETTINGS: Final = TypeAdapter(Mapping[str, object])


def merged_guardrail_entries(*entry_lists: Iterable[object]) -> list[object]:
    """Merges guardrail lists so each guardrail is named once: the first ``{name: settings}`` entry naming it wins over
    any plain name in either order, else its first plain name stays"""
    entries: Final = tuple(chain.from_iterable(entry_lists))
    settings_names: Final = tuple(_settings_entry_names(entry) for entry in entries)
    named_with_settings: Final = frozenset[str]().union(*settings_names)
    return [
        entry
        for index, entry in enumerate(entries)
        if not _superseded_guardrail_entry(entries, settings_names, named_with_settings, index)
    ]


def guardrail_entry_names(entry: object) -> tuple[str, ...]:
    if isinstance(entry, str):
        return (entry,)
    if isinstance(entry, dict):
        return tuple(_GUARDRAIL_ENTRY_WITH_SETTINGS.validate_python(entry))
    return ()


def _settings_entry_names(entry: object) -> frozenset[str]:
    return frozenset(guardrail_entry_names(entry)) if isinstance(entry, dict) else frozenset()


def _superseded_guardrail_entry(
    entries: tuple[object, ...],
    settings_names: tuple[frozenset[str], ...],
    named_with_settings: frozenset[str],
    index: int,
) -> bool:
    entry: Final = entries[index]
    if isinstance(entry, str):
        return entry in named_with_settings or entry in entries[:index]
    return bool(settings_names[index]) and settings_names[index] <= frozenset[str]().union(*settings_names[:index])


def request_is_streaming(data: object, event_type: GuardrailEventHooks | None = None) -> bool:
    if event_type in _REALTIME_STREAMING_HOOKS:
        return True
    if not isinstance(data, Mapping):
        return False
    return (
        data.get("stream") is True
        or data.get(SERVER_STREAMING_CLASSIFICATION_KEY) is SERVER_STREAMING_CLASSIFICATION_MARKER
    )


def _str_collection(value: object) -> frozenset[str]:
    if not isinstance(value, (list, tuple, set, frozenset)):
        return frozenset()
    items: Final = cast("Iterable[object]", value)  # cast-ok: a metadata collection of guardrail names
    return frozenset(item for item in items if isinstance(item, str))


def _request_carries_marker(data: Mapping[str, object], marker: str | None) -> bool:
    if marker is None:
        return False
    for meta_key in ("metadata", "litellm_metadata"):
        meta = data.get(meta_key)
        if isinstance(meta, dict):
            executed = meta.get(PRE_CALL_EXECUTED_GUARDRAILS_KEY)
            if isinstance(executed, list) and marker in executed:
                return True
    return False


def _record_guardrail_marker(
    data: dict[str, object],  # mutable-ok: the request payload the marker is recorded on
    marker: str | None,
) -> None:
    if marker is None:
        return
    for meta_key in ("metadata", "litellm_metadata"):
        meta = data.get(meta_key)
        if isinstance(meta, dict):
            executed = meta.get(PRE_CALL_EXECUTED_GUARDRAILS_KEY)
            if isinstance(executed, list):
                if marker not in executed:
                    executed.append(marker)
            else:
                meta[PRE_CALL_EXECUTED_GUARDRAILS_KEY] = [marker]
            return
    data["metadata"] = {PRE_CALL_EXECUTED_GUARDRAILS_KEY: [marker]}


def record_web_search_denied(
    data: dict[str, object],  # mutable-ok: the request payload the marker is recorded on
) -> None:
    _record_guardrail_marker(data, _WEB_SEARCH_DENIED_MARKER)


def web_search_was_denied(data: Mapping[str, object]) -> bool:
    return _request_carries_marker(data, _WEB_SEARCH_DENIED_MARKER)


_RESPONSE_METADATA_KEYS: Final = frozenset(
    {
        "id",
        "created",
        "created_at",
        "model",
        "usage",
        "usage_info",
        "system_fingerprint",
        "_hidden_params",
        "_response_ms",
    }
)


_TOKEN_DATA_KEYS: Final = frozenset({"token_ids", "logprobs"})
_TOKEN_DATA_HOLDERS: Final = frozenset({"choices", "output"})
_RESPONSE_ITEMS: Final = TypeAdapter(list[object])


def _without_token_data(value: object, depth: int = 0) -> object:
    match value:
        case list() if depth < DEFAULT_MAX_RECURSE_DEPTH:
            return [_without_token_data(item, depth + 1) for item in _RESPONSE_ITEMS.validate_python(value)]
        case dict() if depth < DEFAULT_MAX_RECURSE_DEPTH:
            return {
                key: _without_token_data(item, depth + 1)
                for key, item in _REQUEST_FIELDS.validate_python(value).items()
                if key not in _TOKEN_DATA_KEYS
            }
        case _:
            return value


def _response_fingerprint(response: object) -> str | None:
    """Digest of everything but layer metadata and token data a rewrite drops, so an unknown field counts as content."""
    try:
        fields: Final[Mapping[str, object]] = (
            response.model_dump(mode="json")
            if isinstance(response, BaseModel)
            else _REQUEST_FIELDS.validate_python(response)
        )
        content: Final = {key: value for key, value in fields.items() if key not in _RESPONSE_METADATA_KEYS}
        if not content:
            return None
        hashed: Final = {
            key: _without_token_data(value) if key in _TOKEN_DATA_HOLDERS else value for key, value in content.items()
        }
        return hashlib.sha256(
            json.dumps(hashed, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
    except (TypeError, ValueError):
        return None


_RESPONSE_GUARDRAIL_CHECKS_KEY: Final = "guardrail_checks"


def _str_keyed_dict(value: object) -> Mapping[str, object] | None:
    if not isinstance(value, dict):
        return None
    return cast("Mapping[str, object]", value)  # cast-ok: response bodies and _hidden_params are keyed by field name


def _response_hidden_params(response: object) -> Mapping[str, object] | None:
    as_dict: Final = _str_keyed_dict(response)
    return _str_keyed_dict(
        as_dict.get("_hidden_params") if as_dict is not None else getattr(response, "_hidden_params", None)
    )


def _write_response_marker(response: object, marker: str | None) -> None:
    """Record a check on the response itself, so it survives the router copying request metadata per hop."""
    if marker is None:
        return
    hidden: Final = _response_hidden_params(response)
    if not isinstance(hidden, dict):
        return
    hidden[_RESPONSE_GUARDRAIL_CHECKS_KEY] = tuple(
        _str_collection(hidden.get(_RESPONSE_GUARDRAIL_CHECKS_KEY)) | {marker}
    )


def _response_carries_marker(response: object, marker: str | None) -> bool:
    hidden: Final = _response_hidden_params(response)
    return (
        marker is not None
        and hidden is not None
        and marker in _str_collection(hidden.get(_RESPONSE_GUARDRAIL_CHECKS_KEY))
    )


_REQUEST_FIELDS: Final = TypeAdapter(Mapping[str, object])


def _guardrails_listed_in(metadata: object) -> list[str | dict[str, DynamicGuardrailParams]]:
    if not isinstance(metadata, dict):
        return []
    return metadata.get("guardrails") or []


class GuardrailSetupError(Exception):
    pass


class CustomGuardrail(CustomLogger):
    mcp_block_behavior: Literal["tool_result", "raise"] | None = None
    # If True, during_call runs async_moderation_hook instead of the unified apply_guardrail path.
    use_native_during_call_hook: ClassVar[bool] = False

    # If True, every proxy lifecycle event runs this guardrail's own hooks, not apply_guardrail.
    use_native_lifecycle_hooks: ClassVar[bool] = False

    records_own_guardrail_information: ClassVar[bool] = False
    logging_only_scope: LoggingOnlyScope | None
    logging_only_continue_on_input_failure: bool
    team_id: str | None = None
    team_submitted: bool = False
    scan_tool_descriptions_as_text: bool | None = None
    scan_tool_calls_as_text: bool | None = None

    stream_scope_default: GuardrailStreamScope = DEFAULT_GUARDRAIL_STREAM_SCOPE
    stream_scope_by_hook: tuple[tuple[str, GuardrailStreamScope], ...] = ()

    timeout: float | httpx.Timeout | None = None

    def __init_subclass__(cls, **kwargs: object) -> None:  # kwargs-ok: forwarded to cooperative __init_subclass__ hooks
        super().__init_subclass__(**kwargs)
        own_apply_guardrail: Final[object] = cls.__dict__.get("apply_guardrail")
        if own_apply_guardrail is None or LOGS_GUARDRAIL_INFORMATION_MARKER in vars(own_apply_guardrail):
            return
        cls.apply_guardrail = log_guardrail_information(own_apply_guardrail)

    def __init__(
        self,
        guardrail_name: str | None = None,
        supported_event_hooks: list[GuardrailEventHooks] | None = None,
        event_hook: GuardrailEventHooks | list[GuardrailEventHooks] | Mode | None = None,
        default_on: bool = False,
        mask_request_content: bool = False,
        mask_response_content: bool = False,
        violation_message_template: str | None = None,
        end_session_after_n_fails: int | None = None,
        on_violation: str | None = None,
        realtime_violation_message: str | None = None,
        on_sensitive_data: str | None = None,
        sensitive_data_route_to_model: str | None = None,
        sticky_session_routing: bool = True,
        run_in_parallel: bool = False,
        scan_raw_request: bool = False,
        only_scan_new_messages: bool = False,
        timeout: float | None = None,
        **kwargs,
    ):
        """
        Initialize the CustomGuardrail class

        Args:
            guardrail_name: The name of the guardrail. This is the name used in your requests.
            supported_event_hooks: The event hooks that the guardrail supports
            event_hook: The event hook to run the guardrail on
            default_on: If True, the guardrail will be run by default on all requests
            mask_request_content: If True, the guardrail will mask the request content
            mask_response_content: If True, the guardrail will mask the response content
            end_session_after_n_fails: For /v1/realtime sessions, end the session after this many violations
            on_violation: For /v1/realtime sessions, 'warn' or 'end_session'
            realtime_violation_message: Message the bot speaks aloud when a /v1/realtime guardrail fires
            on_sensitive_data: Action when sensitive data is detected. 'block' (default) or 'route'
            sensitive_data_route_to_model: Model to route to when on_sensitive_data='route'
            sticky_session_routing: When True, all subsequent requests in the session use the same model
            run_in_parallel: When True, this pre_call or post_call guardrail runs concurrently with
                other opted-in guardrails of the same hook. Only safe for block-only guardrails that
                do not mutate the request or response.
            scan_raw_request: When True, this pre_call guardrail always evaluates the request as it
                was before any guardrail in this hook ran, regardless of where it's declared in the
                guardrails list -- so an earlier guardrail that masks/rewrites content (e.g. PII
                redaction) can never hide a violation from this one. Only safe for block-only
                guardrails: any data this guardrail returns is discarded, matching run_in_parallel's
                contract, since applying its mutations on top of a stale snapshot would silently
                undo whatever later guardrails already did to the live request.
            timeout: Per-request timeout in seconds for the guardrail provider's API call. When
                None, the guardrail keeps whatever default its HTTP handler or SDK already uses.
        """
        self.guardrail_name = guardrail_name
        self.supported_event_hooks = supported_event_hooks
        self.event_hook: GuardrailEventHooks | list[GuardrailEventHooks] | Mode | None = event_hook
        self.default_on: bool = default_on
        self.mask_request_content: bool = mask_request_content
        self.mask_response_content: bool = mask_response_content
        self.violation_message_template: str | None = violation_message_template
        self.end_session_after_n_fails: int | None = end_session_after_n_fails
        self.on_violation: str | None = on_violation
        self.realtime_violation_message: str | None = realtime_violation_message
        self.on_sensitive_data: str | None = on_sensitive_data
        self.sensitive_data_route_to_model: str | None = sensitive_data_route_to_model
        self.sticky_session_routing: bool = sticky_session_routing
        self.run_in_parallel: bool = run_in_parallel
        self.scan_raw_request: bool = scan_raw_request
        self.only_scan_new_messages: bool = only_scan_new_messages
        stream_scope_arg: Final[object] = cast(object, kwargs.pop("stream_scope", None))  # cast-ok: config
        self.apply_stream_scope(stream_scope_arg)
        self.logging_only_scope = None
        self.logging_only_continue_on_input_failure = False
        if timeout is not None:
            self.timeout = timeout

        if supported_event_hooks:
            ## validate event_hook is in supported_event_hooks
            try:
                self._validate_event_hook(event_hook, supported_event_hooks)
            except ValueError as validation_error:
                if _strict_guardrail_modes_enabled():
                    raise
                verbose_logger.warning(
                    "%s. LITELLM_STRICT_GUARDRAIL_MODES=false; continuing "
                    "with unsupported event_hook. Set the env var to true "
                    "(default) to enforce validation and fail at startup.",
                    validation_error,
                )
        super().__init__(**kwargs)

    def render_violation_message(self, default: str, context: Mapping[str, object] | None = None) -> str:
        """Return a custom violation message if template is configured."""

        if not self.violation_message_template:
            return default

        format_context: Final[dict[str, object]] = {"default_message": default}
        if context:
            format_context.update(context)
        try:
            return self.violation_message_template.format(**format_context)
        except Exception as e:
            verbose_logger.warning(
                "Failed to format violation message template for guardrail %s: %s",
                self.guardrail_name,
                e,
            )
            return default

    def raise_passthrough_exception(
        self,
        violation_message: str,
        request_data: dict[str, Any],
        detection_info: Mapping[str, object] | None = None,
        original_response: object = None,
    ) -> None:
        """
        Raise a passthrough exception for guardrail violations.

        This helper method should be used by guardrails when they detect a violation
        in passthrough mode.

        The exception will be caught by the proxy endpoints and converted to a 200 response
        with the violation message, preventing the LLM call from being made (pre_call/during_call)
        or replacing the LLM response (post_call).

        Args:
            violation_message: The formatted violation message to return to the user
            request_data: The original request data dictionary
            detection_info: Optional dictionary with detection metadata (scores, rules, etc.)
            original_response: The blocked LLM response when raising from a post-call
                hook. It carries the real token usage the upstream call consumed, so
                the synthetic block response reports it instead of zeros. Leave None
                for pre-call/during-call blocks (the LLM was never invoked).

        Raises:
            ModifyResponseException: Always raises this exception to short-circuit
                                     the LLM call and return the violation message

        Example:
            if violation_detected and self.on_flagged_action == "passthrough":
                message = self._format_violation_message(detection_info)
                self.raise_passthrough_exception(
                    violation_message=message,
                    request_data=data,
                    detection_info=detection_info
                )
        """
        model: Final = request_data.get("model", "unknown")

        raise ModifyResponseException(
            message=violation_message,
            model=model,
            request_data=request_data,
            guardrail_name=self.guardrail_name,
            detection_info=detection_info,
            original_response=original_response,
        )

    def inject_advisory_message(
        self,
        data: dict[str, object],  # mutable-ok: caller's dict is mutated in place, matching mark_pre_call_hook_ran
        message: str,
    ) -> bool:
        """
        Append an advisory system message to the request in place, so the LLM
        itself can weigh a possible false-positive guardrail flag rather than
        the request being hard-blocked or silently allowed.

        Unlike raise_passthrough_exception, this does NOT short-circuit the LLM
        call; the request proceeds normally with the extra message appended.
        Guardrails should call this from on_flagged handling analogous to how
        passthrough-supporting guardrails call raise_passthrough_exception.

        Args:
            data: The request data dictionary, mutated in place to append the
                advisory message to its "messages" list and/or "input"/
                "instructions" text.
            message: The formatted advisory message to append as a system message.

        Returns:
            True if the advisory was actually written somewhere the model will
            see it. False if ``data["input"]`` is a structured Responses-API
            list (not a plain string) -- the Responses API reads only
            ``input``, so appending to ``messages`` would be inert regardless
            of whether a ``messages`` list also happens to be present, and
            there is no field this helper can safely append into. The caller
            must treat this like any other case where the mitigation can't
            land and degrade to blocking instead of silently letting the
            flagged request through unmodified.
        """
        advisory_message: Final = {"role": "system", "content": message}
        existing_messages: Final = data.get("messages")
        existing_input: Final = data.get("input")
        existing_instructions: Final = data.get("instructions")
        if isinstance(existing_instructions, str):
            # Responses API "instructions" is the privileged, developer-set
            # system-level field the model treats as authoritative -- unlike
            # "input", which the caller controls and could use to tell the
            # model to disregard a trailing warning. Prefer it over "input"
            # whenever present.
            if isinstance(existing_messages, list):
                messages_with_instructions_note: Final = [
                    *existing_messages,
                    advisory_message,
                ]
                data["messages"] = messages_with_instructions_note  # rebind-ok: mutates caller's dict by design
            data["instructions"] = f"{existing_instructions}\n\n{message}"  # rebind-ok: mutates caller's dict by design
            return True
        if isinstance(existing_input, str):
            # A plain-string "input" doesn't rule out "messages" also being a
            # real, read field (e.g. a chat-completions call carrying a stray
            # "input"), so write to both when both are present.
            if isinstance(existing_messages, list):
                messages_with_input_note: Final = [*existing_messages, advisory_message]
                data["messages"] = messages_with_input_note  # rebind-ok: mutates caller's dict by design
            # The Responses API reads "input", not "messages" -- appending only to
            # "messages" would leave the advisory unreachable for that endpoint.
            data["input"] = f"{existing_input}\n\n{message}"  # rebind-ok: mutates caller's dict by design
            return True
        if existing_input is not None:
            # existing_input is a structured (non-string) Responses-API item
            # list. That endpoint reads only "input", so appending to
            # "messages" -- even if "messages" also happens to be present --
            # would never reach the model. Leave data untouched and report
            # non-delivery so the caller degrades to blocking.
            return False
        if isinstance(existing_messages, list):
            messages_without_input_note: Final = [*existing_messages, advisory_message]
            data["messages"] = messages_without_input_note  # rebind-ok: mutates caller's dict by design
            return True
        sole_message: Final = [advisory_message]
        data["messages"] = sole_message  # rebind-ok: mutates caller's dict by design
        return True

    def raise_sensitive_data_route_exception(
        self,
        route_to_model: str,
        request_data: dict[str, object],
        detection_info: dict[str, object] | None = None,
    ) -> None:
        """
        Raise an exception to reroute the request to a different model.

        Use this when sensitive data is detected and the guardrail is configured
        to route to an on-premise model instead of blocking.

        The exception will reroute this request to the specified model. When
        sticky_session_routing is enabled (the default), it also stores the
        routing decision so subsequent requests in this session reuse the model.

        Args:
            route_to_model: The model to route this request (and session) to
            request_data: The original request data dictionary
            detection_info: Optional non-sensitive detection metadata (e.g. matched
                entity types, rule ids, scores). This is surfaced in request metadata
                and logs, so it must not contain the raw detected sensitive values.

        Raises:
            SensitiveDataRouteException: Always raises to trigger rerouting
        """
        session_id: Final = self._get_session_id_from_request_data(request_data)
        if not session_id:
            raise ValueError(
                "Cannot route sensitive data without a session_id. "
                "Ensure the request includes a session_id in metadata or headers."
            )

        raise SensitiveDataRouteException(
            route_to_model=route_to_model,
            session_id=session_id,
            guardrail_name=self.guardrail_name,
            detection_info=detection_info,
            sticky_session_routing=self.sticky_session_routing,
        )

    def _get_session_id_from_request_data(self, request_data: dict[str, object]) -> str | None:
        """Extract session_id from request data."""
        return get_session_id_from_request_data(request_data)

    @staticmethod
    def _scanned_text_hash(text: str) -> str:
        """Stable content hash for a single scannable text segment.

        Hashing the exact text the provider would receive means an edited earlier
        segment produces a different hash and gets re-scanned, while an unchanged
        segment repeated on a later turn is skipped.
        """
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _scanned_texts_cache_key(self, session_id: str, cache_scope: ScannedTextScope) -> str:
        return f"guardrail_scanned_{cache_scope}:{self.guardrail_name}:{session_id}"

    @with_service_target(GUARDRAIL_SESSIONS_TARGET)
    async def filter_new_texts_for_session(
        self,
        texts: list[str] | None,
        request_data: dict[str, object],
        cache: DualCache,
        cache_scope: ScannedTextScope = "texts",
    ) -> list[str] | None:
        """Return only the text segments not already scanned earlier in this session.

        Returns ``None`` when incremental scanning is inactive (feature off, no
        session id, masking enabled, or the cache read failed). ``None`` signals
        the caller to fall back to a full scan; a returned list (possibly empty)
        signals the caller to scan only that subset and skip masking write-back.
        """
        if not self.only_scan_new_messages or not texts:
            return None

        if self.mask_request_content or self.mask_response_content:
            verbose_logger.warning(
                "Guardrail %s: only_scan_new_messages is not supported with masking; scanning full context.",
                self.guardrail_name,
            )
            return None

        session_id: Final = get_session_id_from_request_data(request_data)
        if not session_id:
            verbose_logger.debug(
                "Guardrail %s: only_scan_new_messages enabled but request has no session id; scanning full context.",
                self.guardrail_name,
            )
            return None

        try:
            cached: Final[object] = await cache.async_get_cache(
                key=self._scanned_texts_cache_key(session_id, cache_scope)
            )
        except Exception as e:  # noqa: BLE001  # cache is best-effort; any failure must fall back to a full scan
            verbose_logger.warning(
                "Guardrail %s: failed to read scanned-message cache (%s); scanning full context.",
                self.guardrail_name,
                e,
            )
            return None

        seen: Final[set[str]] = {str(h) for h in cached} if isinstance(cached, list) else set()
        return [text for text in texts if self._scanned_text_hash(text) not in seen]

    @with_service_target(GUARDRAIL_SESSIONS_TARGET)
    async def mark_texts_scanned(
        self,
        texts: list[str] | None,
        request_data: dict[str, object],
        cache: DualCache,
        cache_scope: ScannedTextScope = "texts",
    ) -> None:
        """Record the hashes of all text segments present on a successful (non-blocked) scan.

        Called only after the guardrail allows the request, so a blocked segment is
        never marked scanned and will be re-checked if the client retries.
        """
        if not self.only_scan_new_messages or not texts:
            return
        if self.mask_request_content or self.mask_response_content:
            return
        session_id: Final = get_session_id_from_request_data(request_data)
        if not session_id:
            return

        cache_key: Final = self._scanned_texts_cache_key(session_id, cache_scope)
        current_hashes: Final = [self._scanned_text_hash(text) for text in texts]
        try:
            async with _scanned_texts_lock(cache_key):
                existing: Final[object] = await cache.async_get_cache(key=cache_key)
                existing_hashes: Final[list[str]] = [str(h) for h in existing] if isinstance(existing, list) else []
                merged: Final[list[str]] = list(dict.fromkeys(existing_hashes + current_hashes))
                await cache.async_set_cache(
                    key=cache_key,
                    value=merged,
                    ttl=GUARDRAIL_SCANNED_MESSAGES_CACHE_TTL_SECONDS,
                )
        except Exception as e:  # noqa: BLE001  # cache is best-effort; any failure must not block the request
            verbose_logger.warning(
                "Guardrail %s: failed to persist scanned-message cache (%s); next call will re-scan.",
                self.guardrail_name,
                e,
            )

    def should_route_on_sensitive_data(self) -> bool:
        """
        Returns True if this guardrail is configured to route requests
        to a different model when sensitive data is detected.
        """
        return self.on_sensitive_data == "route" and self.sensitive_data_route_to_model is not None

    def handle_sensitive_data_detection(
        self,
        request_data: dict[str, object],
        detection_info: dict[str, object] | None = None,
    ) -> None:
        """
        Handle sensitive data detection based on guardrail configuration.

        If on_sensitive_data='route', raises SensitiveDataRouteException to reroute.
        Otherwise, raises GuardrailRaisedException to block. When routing is
        configured but the request carries no session_id, routing is not possible
        so the request falls back to a graceful block.

        Args:
            request_data: The request data dictionary
            detection_info: Optional non-sensitive detection metadata. When routing,
                this is surfaced in request metadata and logs, so it must not contain
                the raw detected sensitive values.

        Raises:
            SensitiveDataRouteException: When configured to route and a session_id is present
            GuardrailRaisedException: When configured to block, or when routing is
                configured but no session_id is available
        """
        if self.should_route_on_sensitive_data():
            try:
                self.raise_sensitive_data_route_exception(
                    route_to_model=self.sensitive_data_route_to_model,
                    request_data=request_data,
                    detection_info=detection_info,
                )
            except ValueError:
                raise GuardrailRaisedException(
                    message=(
                        f"Sensitive data detected by {self.guardrail_name} (routing skipped: request has no session_id)"
                    ),
                    guardrail_name=self.guardrail_name,
                    blocked_content=True,
                )
        else:
            raise GuardrailRaisedException(
                message=f"Sensitive data detected by {self.guardrail_name}",
                guardrail_name=self.guardrail_name,
                blocked_content=True,
            )

    @staticmethod
    def get_config_model() -> type["GuardrailConfigModel"] | None:
        """
        Returns the config model for the guardrail

        This is used to render the config model in the UI.
        """
        return None

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks] | None:
        """
        Returns the event hooks this guardrail supports, for the UI to render.

        Subclasses should override to return their supported hooks list. When a
        subclass returns None, the endpoint omits it from the per-provider map
        and the UI is expected to fall back to the global `supported_modes`
        list client-side.
        """
        return None

    def _validate_event_hook(
        self,
        event_hook: GuardrailEventHooks | list[GuardrailEventHooks] | Mode | None,
        supported_event_hooks: list[GuardrailEventHooks],
    ) -> None:
        allowed_hooks: Final = frozenset(supported_event_hooks) | (
            frozenset((GuardrailEventHooks.logging_only,)) if self.accepts_logging_only_mode() else frozenset()
        )

        def _validate_event_hook_list_is_in_supported_event_hooks(
            event_hook: list[GuardrailEventHooks] | list[str],
            supported_event_hooks: Sequence[GuardrailEventHooks],
        ) -> None:
            for hook in event_hook:
                if isinstance(hook, str):
                    hook = GuardrailEventHooks(hook)
                if hook not in allowed_hooks:
                    raise ValueError(f"Event hook {hook} is not in the supported event hooks {supported_event_hooks}")

        if event_hook is None:
            return
        if isinstance(event_hook, str):
            event_hook = GuardrailEventHooks(event_hook)
        if isinstance(event_hook, list):
            _validate_event_hook_list_is_in_supported_event_hooks(event_hook, supported_event_hooks)
        elif isinstance(event_hook, Mode):
            tag_values_flat: Final[list[str]] = []
            for v in event_hook.tags.values():
                if isinstance(v, list):
                    tag_values_flat.extend(v)
                else:
                    tag_values_flat.append(v)
            _validate_event_hook_list_is_in_supported_event_hooks(tag_values_flat, supported_event_hooks)
            if event_hook.default:
                default_list = event_hook.default if isinstance(event_hook.default, list) else [event_hook.default]
                _validate_event_hook_list_is_in_supported_event_hooks(default_list, supported_event_hooks)
        elif isinstance(event_hook, GuardrailEventHooks):
            if event_hook not in allowed_hooks:
                raise ValueError(f"Event hook {event_hook} is not in the supported event hooks {supported_event_hooks}")

    @staticmethod
    def _get_admin_metadata(data: Mapping[str, object]) -> dict:
        """Return merged admin-configured key and team metadata from the request data.

        The proxy may inject admin metadata (user_api_key_metadata,
        user_api_key_team_metadata) into either ``metadata`` or
        ``litellm_metadata`` depending on endpoint. Check both so a caller
        cannot shadow admin config by pre-populating the other key.
        Key-level settings override team-level.
        """
        team_meta: dict = {}
        key_meta: dict = {}
        for key in ("metadata", "litellm_metadata"):
            # Defensive: an unparsed JSON-string metadata could leak past the
            # proxy's normal parse path; don't AttributeError on .get().
            meta = data.get(key)
            if not isinstance(meta, dict):
                continue
            team_meta = meta.get("user_api_key_team_metadata") or team_meta
            key_meta = meta.get("user_api_key_metadata") or key_meta
        return {**team_meta, **key_meta}

    def get_disable_global_guardrail(self, data: Mapping[str, object]) -> bool | None:
        """
        Returns True if the global guardrail should be disabled.

        Reads from admin-configured key/team metadata only, not from
        the request body, to prevent callers from disabling guardrails.
        """
        return self._get_admin_metadata(data).get("disable_global_guardrails", False)

    def get_opted_out_global_guardrails_from_metadata(self, data: Mapping[str, object]) -> list[str]:
        """
        Returns the list of global guardrail names the team/key has opted out of.

        Reads from admin-configured key/team metadata only.
        """
        value: Final = self._get_admin_metadata(data).get("opted_out_global_guardrails")
        return value if isinstance(value, list) else []

    def _is_valid_response_type(self, result: object) -> bool:
        """
        Check if result is a valid LLMResponseTypes instance.

        Safely handles TypedDict types which don't support isinstance checks.
        For non-LiteLLM responses (like passthrough httpx.Response), returns True
        to allow them through.
        """
        if result is None:
            return False

        try:
            # Try isinstance check on valid types that support it
            response_types: Final = get_args(LLMResponseTypes)
            return isinstance(result, response_types)
        except TypeError as e:
            # TypedDict types don't support isinstance checks
            # In this case, we can't validate the type, so we allow it through
            if "TypedDict" in str(e):
                return True
            raise

    def get_guardrail_from_metadata(self, data: dict) -> list[str | dict[str, DynamicGuardrailParams]]:
        """
        Returns the guardrail(s) to be run from the root, else from both metadata fields together
        """

        if "guardrails" in data:
            return data["guardrails"]
        request_fields: Final = _REQUEST_FIELDS.validate_python(data)
        return [
            *_guardrails_listed_in(request_fields.get("metadata")),
            *_guardrails_listed_in(request_fields.get("litellm_metadata")),
        ]

    def _guardrail_is_in_requested_guardrails(
        self,
        requested_guardrails: Sequence[str | dict[str, DynamicGuardrailParams]],
    ) -> bool:
        for _guardrail in requested_guardrails:
            if isinstance(_guardrail, dict):
                if self.guardrail_name in _guardrail:
                    return True
            elif isinstance(_guardrail, str):
                if self.guardrail_name == _guardrail:
                    return True

        return False

    def _marker(self, token: str) -> str | None:
        name: Final = self.guardrail_name
        if not name:
            return None
        return f"{token}:{name}"

    def _pre_call_marker(self, *, raised: bool = False) -> str | None:
        return self._marker(_PRE_CALL_RAISED_TOKEN if raised else _PRE_CALL_EXECUTED_TOKEN)

    def mark_pre_call_hook_ran(self, data: dict[str, object], *, raised: bool = False) -> None:
        """
        Record that this guardrail's ``async_pre_call_hook`` already ran for this
        request, so the deployment-level hook does not run it a second time.

        The proxy runs pre-call guardrails in ``ProxyLogging.pre_call_hook``. The
        router later spreads a deployment's model-level ``guardrails`` into the
        top-level request kwargs, which would otherwise re-trigger the same hook
        from ``async_pre_call_deployment_hook``.

        With ``raised``, records instead that the hook raised as a policy pipeline
        step the pipeline then moved past. The deployment-level hook still runs it.
        """
        _record_guardrail_marker(data, self._pre_call_marker(raised=raised))

    def pre_call_hook_ran_or_raised(self, data: Mapping[str, object]) -> bool:
        """Whether this guardrail's ``async_pre_call_hook`` ran for this request, whatever it decided."""
        return self._pre_call_hook_already_ran(data) or self._pre_call_hook_already_ran(data, raised=True)

    def _pre_call_hook_already_ran(self, data: Mapping[str, object], *, raised: bool = False) -> bool:
        return _request_carries_marker(data, self._pre_call_marker(raised=raised))

    def deployment_hook_ran(self, data: Mapping[str, object]) -> bool:
        """Whether a deployment-level hook ran this guardrail as a policy pipeline step of this request."""
        return _request_carries_marker(data, self._marker(_DEPLOYMENT_HOOK_RAN_TOKEN))

    def _record_deployment_hook_run(
        self,
        data: dict[str, object],  # mutable-ok: the request payload the run is recorded on
    ) -> None:
        """
        Record that a deployment-level hook ran this guardrail when it is a policy pipeline step of
        this request, and name it in the applied guardrails when the request's metadata lists it.
        """
        name: Final = self.guardrail_name
        marker: Final = self._marker(_DEPLOYMENT_HOOK_RAN_TOKEN)
        buckets: Final = tuple(
            cast("dict[str, object]", bucket)  # cast-ok: metadata buckets are str-keyed
            for bucket in (data.get("metadata"), data.get("litellm_metadata"))
            if isinstance(bucket, dict)
        )
        policy_state: Final = next(
            (bucket for bucket in buckets if name in _str_collection(bucket.get("_pipeline_managed_guardrails"))),
            None,
        )
        if marker is None or policy_state is None:
            return
        recorded: Final = policy_state.get(PRE_CALL_EXECUTED_GUARDRAILS_KEY)
        if not isinstance(recorded, list):
            policy_state[PRE_CALL_EXECUTED_GUARDRAILS_KEY] = [marker]
        elif marker not in recorded:
            cast("list[object]", recorded).append(marker)  # cast-ok: markers are only compared as strings
        if not any(name in _str_collection(bucket.get("guardrails")) for bucket in buckets):
            return
        named_lists: Final = tuple(
            cast("list[object]", bucket["applied_guardrails"])  # cast-ok: entries are only compared with names
            for bucket in buckets
            if isinstance(bucket.get("applied_guardrails"), list)
        )
        for applied in named_lists:
            if name not in applied:
                applied.append(name)
        if named_lists:
            return
        metadata_bucket: Final = cast("dict[str, object]", get_or_create_metadata_bucket(data)[1])  # cast-ok: str keys
        metadata_bucket["applied_guardrails"] = [name]

    @classmethod
    def uses_apply_guardrail_interface(cls) -> bool:
        return cls.apply_guardrail is not CustomGuardrail.apply_guardrail

    @classmethod
    def accepts_logging_only_mode(cls) -> bool:
        return cls.uses_apply_guardrail_interface() and not cls.use_native_lifecycle_hooks

    @classmethod
    def supports_logging_only_scope(cls) -> bool:
        return (
            cls.apply_guardrail is not CustomGuardrail.apply_guardrail
            and cls.async_logging_hook is CustomGuardrail.async_logging_hook
        )

    def _deployment_hook_target(self) -> "CustomLogger":
        if not self.uses_apply_guardrail_interface() or self.use_native_lifecycle_hooks:
            return self
        try:
            from litellm.proxy.utils import unified_guardrail
        except ImportError as e:
            raise ImportError(
                f"Guardrail {self.guardrail_name or type(self).__name__} implements apply_guardrail, which needs "
                "the litellm proxy dependencies to run at the deployment level. "
                "Install them with: pip install 'litellm[proxy]'"
            ) from e
        return unified_guardrail

    def _post_call_success_hook_target(self) -> _PostCallSuccessHook:
        return self._deployment_hook_target()

    async def async_pre_call_deployment_hook(
        self, kwargs: dict[str, object], call_type: CallTypes | None
    ) -> dict[str, object] | None:
        # should run guardrail
        litellm_guardrails: Final = kwargs.get("guardrails")
        if litellm_guardrails is None or not isinstance(litellm_guardrails, list):
            return kwargs

        if self._pre_call_hook_already_ran(kwargs):
            return kwargs

        if self.should_run_guardrail(data=kwargs, event_type=GuardrailEventHooks.pre_call) is not True:
            return kwargs

        # CHECK IF GUARDRAIL REJECTS THE REQUEST
        if call_type == CallTypes.completion or call_type == CallTypes.acompletion:
            target: Final = self._deployment_hook_target()
            if target is not self:
                kwargs["guardrail_to_apply"] = self
            try:
                result: Final = await target.async_pre_call_hook(
                    user_api_key_dict=_user_api_key_auth_from_request(kwargs),
                    cache=dc,
                    data=kwargs,
                    call_type="completion" if call_type == CallTypes.completion else "acompletion",
                )
            finally:
                self._record_deployment_hook_run(kwargs)

            if result is not None and isinstance(result, dict):
                result_messages: Final = result.get("messages")
                if result_messages is not None:  # update for any pii / masking logic
                    kwargs["messages"] = result_messages

        return kwargs

    async def async_pre_call_hook_on_messages(
        self,
        request_data: Mapping[str, object],
        messages: Sequence[AllMessageValues],
    ) -> tuple[AllMessageValues, ...]:
        from litellm.proxy.guardrails.exception_utils import (
            enrich_http_exception_with_guardrail_context,
            pre_call_rejection,
        )

        target: Final = self._deployment_hook_target()
        scan_request: Final[dict[str, object]] = {  # mutable-ok: async_pre_call_hook writes into the dict it is handed
            **{key: value for key, value in request_data.items() if key not in _PRE_CALL_CONTENT_KEYS},
            "messages": list(messages),
            **({} if target is self else _unified_hook_fields(self, request_data)),
        }
        try:
            result: Final = await target.async_pre_call_hook(
                user_api_key_dict=_user_api_key_auth_from_request(scan_request),
                cache=dc,
                data=scan_request,
                call_type="acompletion",
            )
        except SensitiveDataRouteException as e:
            unroutable: Final = pre_call_rejection(
                f"{e.guardrail_name or self.guardrail_name} asked to reroute the request to {e.route_to_model} "
                "over retrieved content; a request cannot be rerouted after retrieval, so it was blocked",
                self.guardrail_name,
            )
            enrich_http_exception_with_guardrail_context(unroutable, self)
            raise unroutable from e
        except Exception as e:
            enrich_http_exception_with_guardrail_context(e, self)
            raise
        if result is None:
            return tuple(messages)
        if isinstance(result, dict):
            scanned: Final = result.get("messages")
            return tuple(scanned) if isinstance(scanned, list) else tuple(messages)
        if isinstance(result, str):
            rejection: Final = pre_call_rejection(result, self.guardrail_name)
            enrich_http_exception_with_guardrail_context(rejection, self)
            raise rejection
        enrich_http_exception_with_guardrail_context(result, self)
        raise result

    def runs_post_call_deployment_hook(self, request_data: Mapping[str, object]) -> bool:
        return (
            isinstance(request_data.get("guardrails"), list)
            and self.should_run_guardrail(data=request_data, event_type=GuardrailEventHooks.post_call) is True
        )

    async def async_post_call_success_deployment_hook(
        self,
        request_data: dict[str, object],
        response: LLMResponseTypes,
        call_type: CallTypes | None,
    ) -> object:
        """
        Allow modifying / reviewing the response just after it's received from the deployment.
        """
        if not self.runs_post_call_deployment_hook(request_data):
            return None

        target: Final = self._post_call_success_hook_target()
        try:
            if target is not self:
                request_data["guardrail_to_apply"] = self  # rebind-ok: dispatch consumes this key
            result: Final = await target.async_post_call_success_hook(
                user_api_key_dict=_user_api_key_auth_from_request(request_data),
                data=request_data,
                response=response,
            )
        finally:
            if target is not self:
                request_data.pop("guardrail_to_apply", None)
            self._record_deployment_hook_run(request_data)

        returned: Final = result if self._is_valid_response_type(result) else None
        if target is self:
            return returned
        checked: Final = returned if returned is not None else response
        marker: Final = self._post_call_check_marker(checked)
        _record_guardrail_marker(request_data, marker)
        _write_response_marker(checked, marker)
        return returned

    def _post_call_check_marker(self, response: object) -> str | None:
        fingerprint: Final = _response_fingerprint(response)
        return self._marker(f"{_POST_CALL_CHECKED_TOKEN}:{fingerprint}") if fingerprint is not None else None

    def post_call_already_checked(self, data: Mapping[str, object], response: object) -> bool:
        """Whether a deployment-level hook of this request already ran this guardrail on this exact response."""
        marker: Final = self._post_call_check_marker(response)
        return _request_carries_marker(data, marker) or _response_carries_marker(response, marker)

    async def async_logging_hook(
        self,
        kwargs: dict,  # mutable-ok: CustomLogger.async_logging_hook contract
        result: object,
        call_type: str,
    ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger.async_logging_hook contract
        """logging_only: scan copies of the logged request and/or response according to logging_only_scope."""
        from litellm.llms import get_guardrail_translation_mapping

        if not self.uses_apply_guardrail_interface():
            return kwargs, result
        if not self._event_hook_is_event_type(GuardrailEventHooks.logging_only):
            return kwargs, result
        try:
            translation: Final = get_guardrail_translation_mapping(CallTypes(call_type))()
        except ValueError:
            verbose_logger.debug(
                "Guardrail %s: no guardrail translation for call_type=%s, skipping logging_only scan",
                self.guardrail_name,
                call_type,
            )
            return kwargs, result
        litellm_params: Final = kwargs.get("litellm_params") or {}
        scratch_metadata: Final[dict[str, object]] = {  # mutable-ok: apply_guardrail records its verdict here
            key: value
            for key, value in (litellm_params.get("metadata") or {}).items()
            if key != "standard_logging_guardrail_information"
        }
        response: Final = (
            kwargs.get("async_complete_streaming_response") or kwargs.get("complete_streaming_response") or result
        )
        from litellm.types.utils import ModelResponse

        output_translation: Final = (
            get_guardrail_translation_mapping(CallTypes.acompletion)()
            if isinstance(response, ModelResponse)
            else translation
        )
        try:
            await self._scan_logged_call(kwargs, response, translation, output_translation, scratch_metadata)
        except Exception as e:
            verbose_logger.warning("Guardrail %s: logging_only scan raised: %s", self.guardrail_name, e)
        recorded: Final = scratch_metadata.get("standard_logging_guardrail_information")
        standard_logging_object: Final = kwargs.get("standard_logging_object")
        if not recorded or not isinstance(standard_logging_object, dict):
            return kwargs, result
        entries: Final = recorded if isinstance(recorded, list) else [recorded]
        existing: Final = standard_logging_object.get("guardrail_information") or []
        return {
            **kwargs,
            "standard_logging_object": {**standard_logging_object, "guardrail_information": [*existing, *entries]},
        }, result

    def _copy_scratch_request_fields(
        self,
        kwargs: Mapping[str, object],
    ) -> tuple[object, object] | None:
        optional_params: Final = kwargs.get("optional_params")
        try:
            return (
                copy.deepcopy(kwargs.get("messages") or kwargs.get("input")),
                copy.deepcopy(optional_params.get("tools") if isinstance(optional_params, Mapping) else None),
            )
        except Exception as e:
            if self.logging_only_scope == "output":
                return None
            if self.logging_only_continue_on_input_failure:
                verbose_logger.warning(
                    "Guardrail %s: logging_only request copy failed, skipping request scan: %s",
                    self.guardrail_name,
                    e,
                )
                return None
            raise

    async def _scan_logged_call(
        self,
        kwargs: dict[str, object],  # mutable-ok: CustomLogger.async_logging_hook contract
        response: object | None,
        translation: "BaseTranslation",
        output_translation: "BaseTranslation",
        scratch_metadata: dict[str, object],  # mutable-ok: apply_guardrail records its verdict into request metadata
    ) -> None:
        scratch_fields: Final = self._copy_scratch_request_fields(kwargs)
        scratch_input, scratch_tools = scratch_fields or (None, None)
        scratch_request: Final = {
            "model": kwargs.get("model"),
            "messages": scratch_input,
            "input": scratch_input,
            "tools": scratch_tools,
            "litellm_call_id": kwargs.get("litellm_call_id"),
            "metadata": scratch_metadata,
        }
        if self.logging_only_scope != "output" and scratch_fields is not None:
            if self.logging_only_continue_on_input_failure:
                try:
                    await self._scan_logged_request(translation, scratch_request)
                except Exception as e:  # noqa: BLE001  # one direction's scan failure must not drop the other direction's verdict
                    verbose_logger.warning("Guardrail %s: logging_only scan raised: %s", self.guardrail_name, e)
            else:
                with contextlib.suppress(UnappliableRequestRewrite):
                    await self._scan_logged_request(translation, scratch_request)
        if response is None or self.logging_only_scope == "input":
            return
        await output_translation.process_output_response(
            response=copy.deepcopy(response), guardrail_to_apply=self, request_data=scratch_request
        )

    async def _scan_logged_request(
        self,
        translation: "BaseTranslation",
        scratch_request: dict[str, object],  # mutable-ok: the translation masks the scratch copy in place
    ) -> None:
        text_failure: Final = await _scan_failure(
            translation.process_input_messages(data=scratch_request, guardrail_to_apply=self)
        )
        descriptions_failure: Final = await _scan_failure(self._scan_logged_tool_descriptions(scratch_request))
        failures: Final = sorted(
            (failure for failure in (text_failure, descriptions_failure) if failure is not None),
            key=lambda failure: isinstance(failure, UnappliableRequestRewrite),
        )
        if failures:
            raise failures[0]

    async def _scan_logged_tool_descriptions(
        self,
        scratch_request: dict[str, object],  # mutable-ok: scanned_request_tools takes the hook's request dict
    ) -> None:
        if self.scan_tool_descriptions_as_text is not True:
            return
        from litellm.proxy.guardrails.guardrail_hooks.unified_guardrail.tool_descriptions import (
            scanned_request_tools,
        )

        await scanned_request_tools(self, scratch_request, None)

    def supports_scan_tool_descriptions_as_text(self) -> bool:
        return False

    def supports_scan_tool_calls_as_text(self) -> bool:
        return False

    def supports_token_map(self) -> bool:
        return False

    def supports_scan_only_tool_results(self) -> bool:
        """Whether this guardrail can scan tool-result content.

        Guardrails whose own role filtering only ever scans human-authored
        messages override this to return False, so configuring them with
        ``scan_only_tool_results`` is rejected at initialization instead of
        silently scanning nothing on every request.
        """
        return True

    def scans_all_response_texts_in_one_call(self) -> bool:
        return False

    def scans_each_text_separately(self) -> bool:
        return True

    def structured_messages_cover_full_request(self) -> bool:
        """Whether returned ``structured_messages`` span the whole request.

        Translation handlers hand guardrails only the in-scope subset of the
        conversation and merge a returned ``structured_messages`` list back
        into the full request. A guardrail that already rebuilds the complete
        conversation itself (like CrowdStrike AIDR with its skip filters
        active) overrides this to return True so the handler installs the
        returned list as-is instead of merging it a second time, which would
        duplicate the out-of-scope messages.
        """
        return False

    def supports_structured_messages(self) -> bool:
        """Whether this guardrail scans every row of ``structured_messages`` and returns texts that agree with them.

        Guardrails that scan only part of the rows (the latest user turn, the
        last row, the turns after the last assistant turn, or no tool results),
        derive their returned texts from the rows, or cannot rewrite rows whose
        content is a list of parts, override this to return False. Translation handlers that can rewrite the request from ``texts``
        alone, like Bedrock Converse, then hand them only ``texts``.
        """
        return True

    def _suppressed_by_auto_router_compression(self) -> bool:
        """True when an auto router's own compression policy suppresses this guardrail.

        Reads request-scoped state set by `arm_pre_call`, never request metadata. The
        caller controls metadata, and metadata reaches spend logs the caller can read,
        so a suppression list carried there would be one a request could replay to
        switch off a PII or content-filter guardrail for itself.
        """
        name: Final = self.guardrail_name
        if not name:
            return False
        from litellm.proxy.guardrails.auto_router_compression import (
            suppressed_compression_guardrails,
        )

        return name in suppressed_compression_guardrails()

    def apply_stream_scope(self, stream_scope: object) -> None:
        default, by_hook = runtime_stream_scope(stream_scope)
        self.stream_scope_default = default
        self.stream_scope_by_hook = tuple(by_hook.items())

    def stream_scope_allows(self, data: object, event_type: GuardrailEventHooks) -> bool:
        scope: Final = next(
            (scope for hook, scope in self.stream_scope_by_hook if hook == event_type.value),
            self.stream_scope_default,
        )
        if scope == "both":
            return True
        is_streaming: Final = request_is_streaming(data, event_type)
        if scope == "streaming":
            return is_streaming
        return not is_streaming

    def team_scope_allows(self, data: Mapping[str, object]) -> bool:
        return self.team_id is None or self.team_id == _request_team_id(data)

    def should_run_guardrail(
        self,
        data,
        event_type: GuardrailEventHooks,
    ) -> bool:
        """
        Returns True if the guardrail should be run on the event_type
        """
        if self._suppressed_by_auto_router_compression():
            return False

        attached_data: Final = cast(object, data)  # cast-ok: untyped data param
        if not self.team_scope_allows(_str_keyed_dict(attached_data) or {}):
            return False

        if self._attached_to_mcp_server(attached_data, event_type):
            return self._runs_on_event(attached_data, event_type)

        requested_guardrails: Final = self.get_guardrail_from_metadata(data)
        disable_global_guardrail: Final = self.get_disable_global_guardrail(data)
        opted_out_global_guardrails: Final = self.get_opted_out_global_guardrails_from_metadata(data)
        verbose_logger.debug(
            "inside should_run_guardrail for guardrail=%s event_type= %s guardrail_supported_event_hooks= %s requested_guardrails= %s self.default_on= %s",
            self.guardrail_name,
            event_type,
            self.event_hook,
            requested_guardrails,
            self.default_on,
        )
        if self.default_on is True and self.guardrail_name in opted_out_global_guardrails:
            return False

        if self.default_on is True and disable_global_guardrail is True:
            return False

        if self.default_on is True and disable_global_guardrail is not True:
            return self._runs_on_event(attached_data, event_type)

        if (
            self.event_hook
            and not self._guardrail_is_in_requested_guardrails(requested_guardrails)
            and event_type.value != "logging_only"
        ):
            return False

        return self._runs_on_event(attached_data, event_type)

    def _runs_on_event(self, data: object, event_type: GuardrailEventHooks) -> bool:
        if not self._event_hook_is_event_type(event_type):
            return False
        if isinstance(self.event_hook, Mode):
            try:
                from litellm_enterprise.integrations.custom_guardrail import (
                    EnterpriseCustomGuardrailHelper,
                )
            except ImportError:
                raise ImportError(
                    "Setting tag-based guardrails is only available in litellm-enterprise. You must be a premium user to use this feature."
                )
            result = EnterpriseCustomGuardrailHelper._should_run_if_mode_by_tag(data, self.event_hook, event_type)
            if result is not None:
                runs: Final = bool(cast(object, result)) or (  # cast-ok: helper
                    event_type is GuardrailEventHooks.pre_call
                    and _ROUTE_HAS_NO_DURING_CALL_STEP.get()
                    and _header_tag_moved_check_to_during_call(
                        data,
                        self.event_hook,
                        cast(_RunsByTag, EnterpriseCustomGuardrailHelper._should_run_if_mode_by_tag),  # cast-ok: helper
                    )
                )
                return runs and self.stream_scope_allows(data, event_type)
        return self.stream_scope_allows(data, event_type)

    def runs_on_mcp_events(self, events: Iterable[GuardrailEventHooks]) -> bool:
        return any(self._event_hook_is_event_type(event) for event in events)

    def _attached_to_mcp_server(self, data: object, event_type: GuardrailEventHooks) -> bool:
        if event_type not in MCP_TOOL_CALL_EVENTS or not isinstance(data, Mapping):
            return False
        server_guardrails: Final = cast(Mapping[str, object], data).get(MCP_SERVER_GUARDRAILS_KEY)  # cast-ok: data
        return isinstance(server_guardrails, list) and self.guardrail_name in server_guardrails

    def _event_hook_is_event_type(self, event_type: GuardrailEventHooks) -> bool:
        """
        Returns True if the event_hook is the same as the event_type

        eg. if `self.event_hook == "pre_call" and event_type == "pre_call"` -> then True
        eg. if `self.event_hook == "pre_call" and event_type == "post_call"` -> then False
        """

        if self.event_hook is None:
            return True
        if isinstance(self.event_hook, list):
            return event_type.value in self.event_hook
        if isinstance(self.event_hook, Mode):
            for tag_value in self.event_hook.tags.values():
                if isinstance(tag_value, list):
                    if event_type.value in tag_value:
                        return True
                elif event_type.value == tag_value:
                    return True
            if self.event_hook.default:
                default_list: Final = (
                    self.event_hook.default if isinstance(self.event_hook.default, list) else [self.event_hook.default]
                )
                return event_type.value in default_list
            return False
        return self.event_hook == event_type.value

    def get_guardrail_dynamic_request_body_params(self, request_data: dict[str, object]) -> dict:
        """
        Returns `extra_body` to be added to the request body for the Guardrail API call

        Use this to pass dynamic params to the guardrail API call - eg. success_threshold, failure_threshold, etc.

        ```
        [{"lakera_guard": {"extra_body": {"foo": "bar"}}}]
        ```

        Will return: for guardrail=`lakera-guard`:
        {
            "foo": "bar"
        }

        Args:
            request_data: The original `request_data` passed to LiteLLM Proxy
        """
        requested_guardrails: Final = self.get_guardrail_from_metadata(request_data)

        # Look for the guardrail configuration matching self.guardrail_name
        for guardrail in requested_guardrails:
            if isinstance(guardrail, dict) and self.guardrail_name in guardrail:
                # Get the configuration for this guardrail
                guardrail_config: DynamicGuardrailParams = DynamicGuardrailParams(**guardrail[self.guardrail_name])
                extra_body = guardrail_config.get("extra_body", {})
                if self._validate_premium_user() is not True:
                    if isinstance(extra_body, dict) and extra_body:
                        verbose_logger.warning(
                            "Guardrail %s: ignoring dynamic extra_body keys %s because premium_user is False",
                            self.guardrail_name,
                            list(extra_body.keys()),
                        )
                    return {}

                # Return the extra_body if it exists, otherwise empty dict
                return extra_body

        return {}

    def _validate_premium_user(self) -> bool:
        """
        Returns True if the user is a premium user
        """
        from litellm.proxy.proxy_server import CommonProxyErrors, premium_user

        if premium_user is not True:
            verbose_logger.warning(
                "Trying to use premium guardrail without premium user %s", CommonProxyErrors.not_premium_user.value
            )
            return False
        return True

    def add_standard_logging_guardrail_information_to_request_data(
        self,
        guardrail_json_response: object,
        request_data: dict,
        guardrail_status: GuardrailStatus,
        start_time: float | None = None,
        end_time: float | None = None,
        duration: float | None = None,
        masked_entity_count: dict[str, int] | None = None,
        guardrail_provider: str | None = None,
        event_type: GuardrailEventHooks | None = None,
        tracing_detail: GuardrailTracingDetail | None = None,
    ) -> None:
        """
        Builds `StandardLoggingGuardrailInformation` and adds it to the request metadata so it can be used for logging to DataDog, Langfuse, etc.

        Args:
            tracing_detail: Optional typed dict with provider-specific tracing fields
                (guardrail_id, policy_template, detection_method, confidence_score,
                classification, match_details, patterns_checked, alert_recipients).
        """
        if isinstance(guardrail_json_response, Exception):
            guardrail_json_response = str(guardrail_json_response)
        from litellm.types.utils import GuardrailMode

        # Use event_type if provided, otherwise fall back to self.event_hook
        guardrail_mode: GuardrailEventHooks | GuardrailMode | list[GuardrailEventHooks]
        if event_type is not None:
            guardrail_mode = event_type
        elif isinstance(self.event_hook, Mode):
            guardrail_mode = GuardrailMode(
                tags=copy.deepcopy(self.event_hook.tags),
                default=copy.deepcopy(self.event_hook.default),
            )
        else:
            guardrail_mode = self.event_hook

        from litellm.litellm_core_utils.core_helpers import (
            filter_exceptions_from_params,
        )

        # Sanitize the response to ensure it's JSON serializable and free of circular refs
        # This prevents RecursionErrors in downstream loggers (Langfuse, Datadog, etc.)
        clean_guardrail_response = filter_exceptions_from_params(guardrail_json_response)

        # Strip secret_fields to prevent plaintext Authorization headers from
        # being persisted to spend logs, OTEL traces, or other logging backends.
        # This matches the pattern used by Langfuse and Arize integrations.
        if isinstance(clean_guardrail_response, dict):
            clean_guardrail_response.pop("secret_fields", None)
        elif isinstance(clean_guardrail_response, list):
            for item in clean_guardrail_response:
                if isinstance(item, dict):
                    item.pop("secret_fields", None)

        # Default-safe behavior: never persist raw matched spans in standard
        # guardrail logging payloads (single shared implementation; Bedrock hooks pass
        # raw provider JSON so redaction is not duplicated upstream).
        clean_guardrail_response = redact_nested_match_and_regex_keys(clean_guardrail_response)

        from litellm.litellm_core_utils.sensitive_data_masker import (
            mask_credentials_in_payload,
        )

        clean_guardrail_response = mask_credentials_in_payload(clean_guardrail_response)

        recorded_entry: Final = StandardLoggingGuardrailInformation(
            guardrail_name=self.guardrail_name,
            guardrail_provider=guardrail_provider,
            guardrail_mode=guardrail_mode,
            guardrail_response=clean_guardrail_response,
            guardrail_status=guardrail_status,
            start_time=start_time,
            end_time=end_time,
            duration=duration,
            masked_entity_count=masked_entity_count,
            **(tracing_detail or {}),
        ) | (
            StandardLoggingGuardrailInformation(guardrail_scope=scope)
            if (scope := guardrail_scope.get())
            else StandardLoggingGuardrailInformation()
        )
        slg: Final = proxy_recorded(recorded_entry)

        def _append_guardrail_info(container: dict[str, object]) -> None:
            key: Final = "standard_logging_guardrail_information"
            existing: Final = container.get(key)
            if existing is None:
                container[key] = [slg]
            elif isinstance(existing, list):
                existing.append(slg)
            else:
                # should not happen
                container[key] = [existing, slg]

        if (collector := during_records.get()) is not None:
            collector.add(slg)
        _, metadata_bucket = get_or_create_metadata_bucket(request_data)
        _append_guardrail_info(metadata_bucket)
        _sync_guardrail_info_to_logging_obj(request_data, request_data.get("litellm_logging_obj"), fresh=slg)

        _guardrail_self_recorded.set(True)

        # Emit the otel guardrail span here, where every guardrail execution lands,
        # rather than relying on a post-call hook that does not fire on every path
        # (e.g. a pass-through request that passes its guardrails). A replayed reasoning
        # scan's span waits for the scan to be folded, so one evaluation emits one span.
        if scope != REPLAYED_REASONING_GUARDRAIL_SCOPE:
            _emit_guardrail_span(slg)

    async def apply_guardrail(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: dict[str, object],
        input_type: Literal["request", "response"],
        logging_obj: Optional["LiteLLMLoggingObj"] = None,
    ) -> GenericGuardrailAPIInputs:
        """
        Apply your guardrail logic to the given inputs

        Args:
            inputs: Dictionary containing:
                - texts: List of texts to apply the guardrail to
                - images: Optional list of images to apply the guardrail to
                - tool_calls: Optional list of tool calls to apply the guardrail to
            request_data: The request data dictionary - containing user api key metadata (e.g. user_id, team_id, etc.)
            input_type: The type of input to apply the guardrail to - "request" or "response"
            logging_obj: Optional logging object for tracking the guardrail execution

        Any of the custom guardrails can override this method to provide custom guardrail logic

        Returns the texts with the guardrail applied and the images with the guardrail applied (if any)

        Raises:
            Exception:
                - If the guardrail raises an exception

        """
        return inputs

    def _process_response(
        self,
        response: dict[str, object] | None,
        request_data: dict[str, object],
        start_time: float | None = None,
        end_time: float | None = None,
        duration: float | None = None,
        event_type: GuardrailEventHooks | None = None,
        original_inputs: dict[str, object] | None = None,
    ):
        """
        Add StandardLoggingGuardrailInformation to the request data

        This gets logged on downsteam Langfuse, DataDog, etc.
        """
        guardrail_response: Final = self._summarize_guardrail_response(
            response=response,
            original_inputs=original_inputs,
            event_type=event_type,
        )

        verbose_logger.debug("Guardrail response: %s", response)

        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response=guardrail_response,
            request_data=request_data,
            guardrail_status="success",
            duration=duration,
            start_time=start_time,
            end_time=end_time,
            event_type=event_type,
        )
        return response

    def _summarize_guardrail_response(
        self,
        response: object,
        original_inputs: Mapping[str, object] | None,
        event_type: GuardrailEventHooks | None,
    ) -> object:
        """Reduce a hook's return value to what is safe to log as ``guardrail_response``.

        ``apply_guardrail`` returns the (possibly masked) inputs and ``async_pre_call_hook``
        returns the (possibly modified) request payload. Neither is a provider verdict, and
        logging them verbatim ships the user's prompt to every logging sink (OTEL spans,
        Datadog, spend logs), so both collapse to ``"allow"`` / ``"mask"`` by comparing
        against ``original_inputs``, a copy taken before the hook ran. A pre_call baseline only
        holds the prompt-bearing keys, so the returned request is narrowed to those same keys
        before the comparison. A string result is the hook's own rejection message (the proxy
        turns it into a 400), not user input, so it is logged as is.
        """
        if response is None:
            return {}
        if original_inputs is None or not isinstance(response, Mapping):
            return response
        is_pre_call: Final = event_type == GuardrailEventHooks.pre_call
        compared_response: Final[Mapping[str, object]] = (
            MappingProxyType({key: value for key, value in response.items() if key in _PRE_CALL_CONTENT_KEYS})
            if is_pre_call
            else response
        )
        return (
            "mask"
            if self._inputs_were_modified(original_inputs, compared_response, include_missing_keys=is_pre_call)
            else "allow"
        )

    @staticmethod
    def _is_guardrail_intervention(e: Exception) -> bool:
        """Retained spelling for existing callers; prefer ``is_guardrail_intervention``."""
        return is_guardrail_intervention(e)

    def _process_error(
        self,
        e: Exception,
        request_data: dict[str, object],
        start_time: float | None = None,
        end_time: float | None = None,
        duration: float | None = None,
        event_type: GuardrailEventHooks | None = None,
    ):
        """
        Add StandardLoggingGuardrailInformation to the request data

        This gets logged on downsteam Langfuse, DataDog, etc.
        """
        guardrail_status: Final[GuardrailStatus] = (
            "guardrail_intervened" if self._is_guardrail_intervention(e) else "guardrail_failed_to_respond"
        )
        # For custom_code_guardrail scenario, log as "deny" instead of full exception
        # Check if this is from custom_code_guardrail by checking the class name
        guardrail_response: Exception | str = e
        if "CustomCodeGuardrail" in self.__class__.__name__:
            guardrail_response = "deny"

        self.add_standard_logging_guardrail_information_to_request_data(
            guardrail_json_response=guardrail_response,
            request_data=request_data,
            guardrail_status=guardrail_status,
            duration=duration,
            start_time=start_time,
            end_time=end_time,
            event_type=event_type,
        )
        raise e

    def _inputs_were_modified(
        self,
        original_inputs: Mapping[str, object],
        response: Mapping[str, object],
        *,
        include_missing_keys: bool = False,
    ) -> bool:
        """True when any compared content key differs from the original input (mask), False otherwise (allow)."""
        keys: Final = (original_inputs.keys() | response.keys()) if include_missing_keys else response.keys()
        compared_keys: Final = keys - _STREAM_CONTROL_KEYS
        return any(original_inputs.get(key) != response.get(key) for key in compared_keys)

    def mask_content_in_string(
        self,
        content_string: str,
        mask_string: str,
        start_index: int,
        end_index: int,
    ) -> str:
        """
        Mask the content in the string between the start and end indices.
        """

        # Do nothing if the start or end are not valid
        if not (0 <= start_index < end_index <= len(content_string)):
            return content_string

        # Mask the content
        return content_string[:start_index] + mask_string + content_string[end_index:]

    def update_in_memory_litellm_params(self, litellm_params: LitellmParams) -> None:
        """
        Update the guardrails litellm params in memory
        """
        for key, value in _instance_attributes(litellm_params).items():
            setattr(self, key, value)

    def get_guardrails_messages_for_call_type(
        self, call_type: CallTypes, data: dict | None = None
    ) -> list[AllMessageValues] | None:
        """
        Returns the messages for the given call type and data
        """
        if call_type is None or data is None:
            return None

        #########################################################
        # /chat/completions
        # /messages
        # Both endpoints store the messages in the "messages" key
        #########################################################
        if (
            call_type == CallTypes.completion.value
            or call_type == CallTypes.acompletion.value
            or call_type == CallTypes.anthropic_messages.value
            or call_type == CallTypes.call_mcp_tool.value
            or call_type == CallTypes.list_mcp_tools.value
        ):
            return data.get("messages")

        #########################################################
        # /responses
        # User/System messages are stored in the "input" key, use litellm transformation to get the messages
        #########################################################
        if call_type == CallTypes.responses.value or call_type == CallTypes.aresponses.value:
            from litellm.litellm_core_utils.tool_fields import qualified_member_name
            from litellm.responses.litellm_completion_transformation.transformation import (
                LiteLLMCompletionResponsesConfig,
            )

            input_data: Final = data.get("input")
            if input_data is None:
                return None

            messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
                input=input_data,
                responses_api_request=data,
                member_name=qualified_member_name,
            )
            return cast(list[AllMessageValues], messages)

        if call_type in (CallTypes.embedding.value, CallTypes.aembedding.value):
            from litellm.llms.openai.embeddings.guardrail_translation.handler import embedding_input_texts
            from litellm.types.llms.openai import ChatCompletionTextObject, ChatCompletionUserMessage

            texts: Final = embedding_input_texts(
                cast("Mapping[str, object]", data).get("input")  # cast-ok: request bodies are keyed by field name
            )
            if not texts:
                return None
            return [
                ChatCompletionUserMessage(
                    role="user",
                    content=[ChatCompletionTextObject(type="text", text=text) for text in texts],
                )
            ]
        return None


def _append_slg_to_litellm_params(lp: object, entries: Sequence[object], fresh: object = None) -> None:
    """Merge guardrail entries into a single litellm_params dict."""
    if not isinstance(lp, dict):
        return
    if lp.get("metadata") is None:
        lp["metadata"] = {}
    log_guardrail_entries(lp["metadata"].setdefault("standard_logging_guardrail_information", []), entries, fresh)


def _guardrail_log_in(metadata: object) -> list[object] | None:
    fields: Final = as_str_mapping(metadata)
    log: Final = None if fields is None else fields.get("standard_logging_guardrail_information")
    return cast("list[object]", log) if isinstance(log, list) else None  # cast-ok: list items are untyped


def _metadata_in(litellm_params: object) -> object:
    fields: Final = as_str_mapping(litellm_params)
    return None if fields is None else fields.get("metadata")


def guardrail_log_entries(request_data: Mapping[str, object]) -> tuple[StandardLoggingGuardrailInformation, ...]:
    log: Final = _guardrail_log_in(request_data.get(get_metadata_variable_name_from_kwargs(request_data)))
    if log is None:
        return ()
    return tuple(
        cast(  # cast-ok: only the guardrail logging helpers write this metadata key
            "list[StandardLoggingGuardrailInformation]", log
        )
    )


def _name(entry: StandardLoggingGuardrailInformation) -> str | None:
    if "guardrail_name" not in entry:
        return None
    return entry["guardrail_name"]


def guardrail_log_entries_since(
    request_data: Mapping[str, object],
    logged_before: Sequence[StandardLoggingGuardrailInformation],
    guardrail_name: str | None,
) -> tuple[StandardLoggingGuardrailInformation, ...]:
    earlier_ids: Final = frozenset(map(id, logged_before))
    return tuple(
        entry
        for entry in guardrail_log_entries(request_data)
        if id(entry) not in earlier_ids and _name(entry) == guardrail_name
    )


def clear_masked_entity_counts(entries: Iterable[StandardLoggingGuardrailInformation]) -> None:
    for entry in entries:
        entry["masked_entity_count"] = {}


def _summed(earlier: float | None, later: float | None) -> float | None:
    present: Final = tuple(value for value in (earlier, later) if value is not None)
    return sum(present) if present else None


def _summed_usage(earlier: Mapping[str, int] | None, later: Mapping[str, int] | None) -> dict[str, int]:
    both: Final = (earlier or {}, later or {})
    return {key: both[0].get(key, 0) + both[1].get(key, 0) for key in {**both[0], **both[1]}}


def _summed_unit_costs(
    earlier: Mapping[str, float | None] | None, later: Mapping[str, float | None] | None
) -> dict[str, float | None] | None:
    if earlier is None and later is None:
        return None
    both: Final = (earlier or {}, later or {})
    return {key: _summed(both[0].get(key), both[1].get(key)) for key in {**both[0], **both[1]}}


def _usage(entry: StandardLoggingGuardrailInformation) -> Mapping[str, int] | None:
    if "guardrail_usage" not in entry:
        return None
    return entry["guardrail_usage"]


def _cost(entry: StandardLoggingGuardrailInformation) -> float | None:
    if "guardrail_cost" not in entry:
        return None
    return entry["guardrail_cost"]


def _unit_costs(entry: StandardLoggingGuardrailInformation) -> Mapping[str, float | None] | None:
    if "guardrail_cost_by_unit" not in entry:
        return None
    return entry["guardrail_cost_by_unit"]


def _folded_entry(
    earlier: StandardLoggingGuardrailInformation, later: StandardLoggingGuardrailInformation
) -> StandardLoggingGuardrailInformation:
    timed: Final = later | StandardLoggingGuardrailInformation(
        start_time=earlier.get("start_time"), duration=_summed(earlier.get("duration"), later.get("duration"))
    )
    if "guardrail_usage" not in earlier and "guardrail_usage" not in later:
        return timed
    return timed | StandardLoggingGuardrailInformation(
        guardrail_usage=_summed_usage(_usage(earlier), _usage(later)),
        guardrail_cost=_summed(_cost(earlier), _cost(later)),
        guardrail_cost_by_unit=_summed_unit_costs(_unit_costs(earlier), _unit_costs(later)),
    )


def _rewrite_guardrail_logs(
    request_data: Mapping[str, object],
    replaced: StandardLoggingGuardrailInformation,
    folded: StandardLoggingGuardrailInformation,
    removed: Sequence[StandardLoggingGuardrailInformation],
) -> None:
    removed_ids: Final = frozenset(map(id, removed))
    logging_obj: Final = request_data.get("litellm_logging_obj")
    model_call_details: Final = as_str_mapping(attribute_or_none(logging_obj, "model_call_details"))
    metadata_dicts: Final = (
        request_data.get(get_metadata_variable_name_from_kwargs(request_data)),
        _metadata_in(attribute_or_none(logging_obj, "litellm_params")),
        _metadata_in(None if model_call_details is None else model_call_details.get("litellm_params")),
    )
    logs: Final = tuple(_guardrail_log_in(metadata) for metadata in metadata_dicts)
    for log in logs:
        if log is not None:
            log[:] = tuple(folded if entry is replaced else entry for entry in log if id(entry) not in removed_ids)


def _kept_proxy_recorded(
    folded: StandardLoggingGuardrailInformation, entries: Sequence[StandardLoggingGuardrailInformation]
) -> StandardLoggingGuardrailInformation:
    # Scans the proxy recorded stay proxy-recorded once folded, so a failed request still bills them.
    return proxy_recorded(folded) if len(proxy_recorded_entries(tuple(entries))) == len(entries) else folded


def fold_guardrail_log_entries(
    request_data: Mapping[str, object],
    earlier: StandardLoggingGuardrailInformation,
    later: StandardLoggingGuardrailInformation,
) -> StandardLoggingGuardrailInformation:
    folded: Final = _kept_proxy_recorded(_folded_entry(earlier, later), (earlier, later))
    _rewrite_guardrail_logs(request_data, later, folded, (earlier,))
    return folded


_STATUS_SEVERITY: Final[Mapping[GuardrailStatus, int]] = MappingProxyType(
    {
        "not_run": 0,
        "success": 1,
        "guardrail_flagged": 2,
        "guardrail_failed_to_respond": 3,
        "guardrail_intervened": 4,
    }
)


def _severity(status: GuardrailStatus) -> int:
    return _STATUS_SEVERITY.get(status, 0)


def _worse_status(first: GuardrailStatus | None, second: GuardrailStatus | None) -> GuardrailStatus | None:
    if first is None or second is None:
        return second if first is None else first
    return second if _severity(second) > _severity(first) else first


def _longer(first: float | None, second: float | None) -> float | None:
    present: Final = tuple(value for value in (first, second) if value is not None)
    return max(present) if present else None


def _earlier(first: float | None, second: float | None) -> float | None:
    present: Final = tuple(value for value in (first, second) if value is not None)
    return min(present) if present else None


def _summed_counts(first: Mapping[str, int] | None, second: Mapping[str, int] | None) -> Mapping[str, int] | None:
    if first is None and second is None:
        return None
    return _summed_usage(first, second)


def _status(entry: StandardLoggingGuardrailInformation) -> GuardrailStatus | None:
    if "guardrail_status" not in entry:
        return None
    return entry["guardrail_status"]


def _start_time(entry: StandardLoggingGuardrailInformation) -> float | None:
    if "start_time" not in entry:
        return None
    return entry["start_time"]


def _end_time(entry: StandardLoggingGuardrailInformation) -> float | None:
    if "end_time" not in entry:
        return None
    return entry["end_time"]


def _duration(entry: StandardLoggingGuardrailInformation) -> float | None:
    if "duration" not in entry:
        return None
    return entry["duration"]


def _masked_counts(entry: StandardLoggingGuardrailInformation) -> Mapping[str, int] | None:
    if "masked_entity_count" not in entry:
        return None
    return entry["masked_entity_count"]


def guardrail_entry_scope(entry: StandardLoggingGuardrailInformation) -> str | None:
    if "guardrail_scope" not in entry:
        return None
    return entry["guardrail_scope"]


def _folded_scan(entry: StandardLoggingGuardrailInformation) -> ReplayedReasoningScanResult | None:
    if "replayed_reasoning_scan" not in entry:
        return None
    return entry["replayed_reasoning_scan"]


def _scan_result(scan: StandardLoggingGuardrailInformation, *, applied: bool = True) -> ReplayedReasoningScanResult:
    status: Final = _status(scan) or "success"
    return ReplayedReasoningScanResult(
        guardrail_status=status,
        duration=_duration(scan),
        masked_entity_count=_masked_counts(scan),
        **({"blocked_for_fallbacks": True} if not applied and status == "guardrail_intervened" else {}),
    )


def _merged_scan_result(
    recorded: ReplayedReasoningScanResult | None, scan: ReplayedReasoningScanResult
) -> ReplayedReasoningScanResult:
    if recorded is None:
        return scan
    held: Final = recorded.get("blocked_for_fallbacks", False) or scan.get("blocked_for_fallbacks", False)
    return ReplayedReasoningScanResult(
        guardrail_status=_worse_status(recorded.get("guardrail_status"), scan.get("guardrail_status")) or "success",
        duration=_longer(recorded.get("duration"), scan.get("duration")),
        masked_entity_count=_summed_counts(recorded.get("masked_entity_count"), scan.get("masked_entity_count")),
        **({"blocked_for_fallbacks": True} if held else {}),
    )


def _with_reasoning_scan(
    entry: StandardLoggingGuardrailInformation, scan: StandardLoggingGuardrailInformation, *, applied: bool
) -> StandardLoggingGuardrailInformation:
    billed: Final = (
        StandardLoggingGuardrailInformation(
            guardrail_usage=_summed_usage(_usage(entry), _usage(scan)),
            guardrail_cost=_summed(_cost(entry), _cost(scan)),
            guardrail_cost_by_unit=_summed_unit_costs(_unit_costs(entry), _unit_costs(scan)),
        )
        if "guardrail_usage" in entry or "guardrail_usage" in scan
        else StandardLoggingGuardrailInformation()
    )
    status: Final = _worse_status(_status(entry), _status(scan) if applied else None)
    return (
        entry
        | StandardLoggingGuardrailInformation(
            start_time=_earlier(_start_time(entry), _start_time(scan)),
            end_time=_longer(_end_time(entry), _end_time(scan)),
            duration=_longer(_duration(entry), _duration(scan)),
            replayed_reasoning_scan=_merged_scan_result(_folded_scan(entry), _scan_result(scan, applied=applied)),
        )
        | (
            StandardLoggingGuardrailInformation(guardrail_status=status)
            if status is not None
            else StandardLoggingGuardrailInformation()
        )
        | billed
    )


def _emit_guardrail_span(entry: StandardLoggingGuardrailInformation) -> None:
    try:
        from litellm.integrations.otel.logger import emit_guardrail_span

        emit_guardrail_span(entry)
    except Exception:  # noqa: BLE001  # span emission never breaks guardrail evaluation
        pass


class HeldReasoningGuardrailInformation(ProxyRecordedGuardrailInformation):
    """A guardrail entry whose replayed reasoning scan blocked reasoning only fallbacks read. It holds the span of
    that scan until the request's outcome says whether the block applied, so the scan emits one span."""

    def __init__(self, fields: Mapping[str, object], span: StandardLoggingGuardrailInformation) -> None:
        super().__init__(fields)
        self._held_span: StandardLoggingGuardrailInformation | None = span

    def take_held_span(self) -> StandardLoggingGuardrailInformation | None:
        span: Final = self._held_span
        self._held_span = None
        return span

    def __copy__(self) -> ProxyRecordedGuardrailInformation:
        return ProxyRecordedGuardrailInformation(self)

    def __deepcopy__(self, memo: dict[int, object]) -> ProxyRecordedGuardrailInformation:  # mutable-ok: deepcopy's memo
        return ProxyRecordedGuardrailInformation(copy.deepcopy(dict(self), memo))


def _reasoning_span(
    scans: Sequence[StandardLoggingGuardrailInformation], unapplied: frozenset[int]
) -> StandardLoggingGuardrailInformation:
    applied: Final = tuple(scan for scan in scans if id(scan) not in unapplied)
    counts: Final = tuple(count for count in map(_masked_counts, applied) if count)
    return scans[0] | StandardLoggingGuardrailInformation(
        guardrail_status=reduce(_worse_status, (None, *map(_status, applied))) or "success",
        start_time=min(_present(map(_start_time, scans)), default=None),
        end_time=max(_present(map(_end_time, scans)), default=None),
        duration=max(_present(map(_duration, scans)), default=None),
        masked_entity_count={
            key: sum(count.get(key, 0) for count in counts) for key in dict.fromkeys(chain.from_iterable(counts))
        },
    )


def _present(values: Iterable[float | None]) -> tuple[float, ...]:
    return tuple(value for value in values if value is not None)


def _holds_back_a_block(scans: Sequence[StandardLoggingGuardrailInformation], unapplied: frozenset[int]) -> bool:
    return any(id(scan) in unapplied and _status(scan) == "guardrail_intervened" for scan in scans)


def _logged_with_span(
    folded: StandardLoggingGuardrailInformation, span: StandardLoggingGuardrailInformation, *, held: bool
) -> StandardLoggingGuardrailInformation:
    if held and isinstance(folded, ProxyRecordedGuardrailInformation):
        return cast(  # cast-ok: a marked copy of the folded entry
            StandardLoggingGuardrailInformation, HeldReasoningGuardrailInformation(folded, span)
        )
    _emit_guardrail_span(span)
    return folded


def fold_replayed_reasoning_scans(
    request_data: Mapping[str, object],
    logged_before: Sequence[StandardLoggingGuardrailInformation],
    guardrail_name: str | None,
    unapplied: frozenset[int] = frozenset(),
) -> None:
    """Folds the entries a guardrail's replayed reasoning scan logged into the entry of its main scan, so each
    guardrail run still logs one entry, and emits one span for the reasoning scan. A scan in ``unapplied`` blocked
    only reasoning that fallbacks read, so its verdict and its span wait until an attempt is refused or the request
    ends without one."""
    logged: Final = guardrail_log_entries_since(request_data, logged_before, guardrail_name)
    scans: Final = tuple(
        entry for entry in logged if guardrail_entry_scope(entry) == REPLAYED_REASONING_GUARDRAIL_SCOPE
    )
    main: Final = next(
        (entry for entry in logged if guardrail_entry_scope(entry) != REPLAYED_REASONING_GUARDRAIL_SCOPE), None
    )
    if not scans:
        return
    span: Final = _reasoning_span(scans, unapplied)
    if _already_one_entry(main, scans, unapplied):
        _emit_guardrail_span(span)
        return
    base: Final = main if main is not None else _unapplied_view(scans[0], applied=id(scans[0]) not in unapplied)
    folded: Final = reduce(
        lambda entry, scan: _with_reasoning_scan(entry, scan, applied=id(scan) not in unapplied),
        scans if main is not None else scans[1:],
        base,
    )
    first: Final = main if main is not None else scans[0]
    logged_entry: Final = _logged_with_span(
        _kept_proxy_recorded(folded, (first, *scans)), span, held=_holds_back_a_block(scans, unapplied)
    )
    _rewrite_guardrail_logs(request_data, first, logged_entry, tuple(scan for scan in scans if scan is not first))
    if (collector := during_records.get()) is not None:
        collector.replace((first, *scans), logged_entry)


def _already_one_entry(
    main: StandardLoggingGuardrailInformation | None,
    scans: Sequence[StandardLoggingGuardrailInformation],
    unapplied: frozenset[int],
) -> bool:
    return main is None and len(scans) == 1 and id(scans[0]) not in unapplied


def _unapplied_view(scan: StandardLoggingGuardrailInformation, *, applied: bool) -> StandardLoggingGuardrailInformation:
    if applied:
        return scan
    return scan | StandardLoggingGuardrailInformation(
        guardrail_status="success", replayed_reasoning_scan=_scan_result(scan, applied=False)
    )


def holds_fallback_block(entry: object) -> bool:
    """A guardrail entry whose replayed reasoning scan blocked reasoning only fallbacks read, which counts as a block
    once an attempt that would send it is refused or the request fails."""
    fields: Final = as_str_mapping(entry)
    scan: Final = None if fields is None else as_str_mapping(fields.get("replayed_reasoning_scan"))
    return scan is not None and scan.get("blocked_for_fallbacks") is True


def count_replayed_reasoning_block(request_data: Mapping[str, object], guardrail_name: str | None) -> None:
    """Counts a block the guardrail's replayed reasoning scan held back for the attempts that would send it, once
    one of them is refused. The entry changes in place, so every log and payload holding it counts one block."""
    for entry in guardrail_log_entries(request_data):
        if _name(entry) == guardrail_name and holds_fallback_block(entry):
            entry["guardrail_status"] = "guardrail_intervened"
            _release_held_span(entry)


def _release_held_span(entry: object) -> None:
    if not isinstance(entry, HeldReasoningGuardrailInformation):
        return
    held: Final = entry.take_held_span()
    if held is None:
        return
    blocked: Final = entry.get("guardrail_status") == "guardrail_intervened"
    _emit_guardrail_span(
        held | StandardLoggingGuardrailInformation(guardrail_status="guardrail_intervened") if blocked else held
    )


def release_held_reasoning_spans(entries: Iterable[object]) -> None:
    """Emits the span each held replayed reasoning scan in ``entries`` still holds, an error once its block was
    counted because an attempt was refused, and a pass otherwise."""
    for entry in entries:
        _release_held_span(entry)


def _sync_guardrail_info_to_logging_obj(request_data: dict, logging_obj: object, fresh: object = None) -> None:
    """Copy standard_logging_guardrail_information from request_data into logging_obj.

    The @log_guardrail_information decorator writes guardrail info to
    request_data["metadata"] or request_data["litellm_metadata"].  For
    passthrough routes (/v1/messages, /v1/responses) the spend-log payload is
    built from logging_obj.litellm_params["metadata"], which is a separate dict
    that does not share identity with the one in request_data.  This helper
    bridges that gap so guardrail_information is non-null in spend logs for all
    routes, not just /v1/chat/completions.
    """
    if logging_obj is None:
        return
    meta_src: Final = request_data.get(get_metadata_variable_name_from_kwargs(request_data)) or {}
    slg_info: Final = meta_src.get("standard_logging_guardrail_information")
    if not slg_info:
        return
    entries: Final[list[object]] = slg_info if isinstance(slg_info, list) else [slg_info]
    mcd: Final = getattr(logging_obj, "model_call_details", None) or {}
    _append_slg_to_litellm_params(getattr(logging_obj, "litellm_params", None), entries, fresh)
    _append_slg_to_litellm_params(mcd.get("litellm_params"), entries, fresh)


_PRE_CALL_CONTENT_KEYS: Final = frozenset(
    {"messages", "input", "prompt", "system", "instructions", "tools", "functions", "function_call", "tool_choice"}
)
_STREAM_CONTROL_KEYS: Final = frozenset({"stream_holdback_chars"})


def _original_inputs_for(
    func_name: str,
    kwargs: Mapping[str, object],
    request_data: Mapping[str, object],
    event_type: GuardrailEventHooks | None,
) -> dict[str, object] | None:  # mutable-ok: matches _process_response(original_inputs=) signature
    """Baseline the hook's return value is compared against to decide "allow" vs "mask".

    Hooks may edit their argument in place and return it, so the baseline is always a deep
    copy taken before the hook runs: the whole ``inputs`` dict for ``apply_guardrail``, the
    prompt-bearing request keys for pre-call hooks.
    """
    if func_name == "apply_guardrail":
        inputs: Final = kwargs.get("inputs")
        return copy.deepcopy(inputs) if isinstance(inputs, dict) else None
    if event_type != GuardrailEventHooks.pre_call:
        return None
    return {key: copy.deepcopy(value) for key, value in request_data.items() if key in _PRE_CALL_CONTENT_KEYS}


def log_guardrail_information(func):
    """
    Decorator to add standard logging guardrail information to any function

    Add this decorator to ensure your guardrail response is logged to DataDog, OTEL, s3, GCS etc.

    Logs for:
        - pre_call
        - during_call
        - post_call

    Some guardrails (e.g. ``block_code_execution``) call
    ``add_standard_logging_guardrail_information_to_request_data`` directly
    from inside the wrapped function so they can record a richer payload
    (structured detections, tracing detail) than this decorator's
    "allow"/"mask"/raw-response default. To avoid double-recording in that
    case (which would emit two spans, two Datadog records, two spend-log
    entries, etc.), a context-local flag records whether the wrapped function
    appended its own entry; if so, the auto-record is skipped. The flag is a
    ``ContextVar`` rather than a count of entries in the shared ``request_data``
    so it stays correct when guardrails run concurrently (asyncio copies the
    context into each gathered task): counting shared entries would let one
    guardrail's append hide another guardrail's missing record.

    A guardrail that only records an entry when it actually runs (e.g.
    ``HeadroomGuardrail``, which returns the inputs untouched on an endpoint
    whose payload it cannot act on) sets ``records_own_guardrail_information =
    True`` so the auto-record is skipped even on the return paths where it
    recorded nothing; otherwise a no-op early return would be logged as an
    "allow"/"success" run even though the guardrail did nothing. The exception
    branch below still records so a genuine failure is not lost.
    """
    import functools
    import inspect

    method: Final = object()
    method_name: Final = cast("str", func.__name__)  # cast-ok: a function name is always a str

    @functools.wraps(func)
    async def async_wrapper(*args, **kwargs):
        start_time: Final = datetime.now()  # Move start_time inside the wrapper
        self: Final = cast("CustomGuardrail", args[0])  # cast-ok: only CustomGuardrail methods are decorated
        request_data: Final[dict] = (
            kwargs["data"]
            if kwargs.get("data") is not None
            else kwargs["request_data"]
            if kwargs.get("request_data") is not None
            else {}
        )
        event_type: Final = _infer_event_type_from_function_name(func.__name__)

        # Store original inputs for comparison (for apply_guardrail functions)
        original_inputs: Final = _original_inputs_for(func.__name__, kwargs, request_data, event_type)

        logging_obj: Final = kwargs.get("logging_obj") or request_data.get("litellm_logging_obj")
        self_recorded_token: Final = _guardrail_self_recorded.set(False)
        try:
            response: Final = await func(*args, **kwargs)
            if (
                self.records_own_guardrail_information
                or _guardrail_self_recorded.get()
                or _parent_call_returned(cast("object", response), original_inputs)  # cast-ok: an untyped method
            ):
                return response
            return self._process_response(
                response=response,
                request_data=request_data,
                start_time=start_time.timestamp(),
                end_time=datetime.now().timestamp(),
                duration=(datetime.now() - start_time).total_seconds(),
                event_type=event_type,
                original_inputs=original_inputs,
            )
        except Exception as e:
            if _guardrail_self_recorded.get() or _parent_call_raised(e):
                raise
            return self._process_error(
                e=e,
                request_data=request_data,
                start_time=start_time.timestamp(),
                end_time=datetime.now().timestamp(),
                duration=(datetime.now() - start_time).total_seconds(),
                event_type=event_type,
            )
        finally:
            _guardrail_self_recorded.reset(self_recorded_token)
            _sync_guardrail_info_to_logging_obj(request_data, logging_obj)

    @functools.wraps(func)
    def sync_wrapper(*args, **kwargs):
        start_time: Final = datetime.now()  # Move start_time inside the wrapper
        self: Final = cast("CustomGuardrail", args[0])  # cast-ok: only CustomGuardrail methods are decorated
        request_data: Final[dict] = (
            kwargs["data"]
            if kwargs.get("data") is not None
            else kwargs["request_data"]
            if kwargs.get("request_data") is not None
            else {}
        )
        event_type: Final = _infer_event_type_from_function_name(func.__name__)

        # Store original inputs for comparison (for apply_guardrail functions)
        original_inputs: Final = _original_inputs_for(func.__name__, kwargs, request_data, event_type)

        logging_obj: Final = kwargs.get("logging_obj") or request_data.get("litellm_logging_obj")
        self_recorded_token: Final = _guardrail_self_recorded.set(False)
        try:
            response: Final = func(*args, **kwargs)
            if (
                self.records_own_guardrail_information
                or _guardrail_self_recorded.get()
                or _parent_call_returned(cast("object", response), original_inputs)  # cast-ok: an untyped method
            ):
                return response
            return self._process_response(
                response=response,
                request_data=request_data,
                duration=(datetime.now() - start_time).total_seconds(),
                event_type=event_type,
                original_inputs=original_inputs,
            )
        except Exception as e:
            if _guardrail_self_recorded.get() or _parent_call_raised(e):
                raise
            return self._process_error(
                e=e,
                request_data=request_data,
                duration=(datetime.now() - start_time).total_seconds(),
                event_type=event_type,
            )
        finally:
            _guardrail_self_recorded.reset(self_recorded_token)
            _sync_guardrail_info_to_logging_obj(request_data, logging_obj)

    @functools.wraps(func)
    def wrapper(*args: object, **kwargs: object):
        call: Final = _GuardrailCall(
            cast("CustomGuardrail", args[0]),  # cast-ok: only CustomGuardrail methods are decorated
            method,
            method_name,
            _request_data_handed_to(kwargs),
        )
        if inspect.iscoroutinefunction(func):
            return _await_telling_the_child_call(
                cast("Callable[..., Awaitable[object]]", async_wrapper),  # cast-ok: the decorated method is untyped
                call,
                args,
                kwargs,
            )
        return _call_telling_the_child_call(
            cast("Callable[..., object]", sync_wrapper),  # cast-ok: the decorated method is untyped
            call,
            args,
            kwargs,
        )

    vars(wrapper)[LOGS_GUARDRAIL_INFORMATION_MARKER] = True
    return wrapper
