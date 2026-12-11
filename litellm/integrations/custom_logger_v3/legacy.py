from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from types import MappingProxyType
from typing import Final, TypeAlias

from litellm.caching.dual_cache import DualCache
from litellm.integrations.custom_logger import CustomLogger, subclass_overrides_hook
from litellm.integrations.custom_logger_v3.authoring import snake_case
from litellm.integrations.custom_logger_v3.capabilities import BoundCapabilities
from litellm.integrations.custom_logger_v3.contract import HOOK_SPECS, Activation, FailPolicy, Hook, Record, Surface
from litellm.integrations.custom_logger_v3.executor import Participant
from litellm.integrations.custom_logger_v3.keys import HookValueKey, Key, RecordKey, SurfaceKey
from litellm.integrations.custom_logger_v3.manifest import Manifest, Selection, Subscription
from litellm.integrations.custom_logger_v3.outcomes import Abort, CallFailed, Patch, Result, SetValue
from litellm.integrations.custom_logger_v3.view import View, items_of, string_keyed
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.utils import CallTypesLiteral

RequestDict: TypeAlias = dict[str, object]

MESSAGES: Final = SurfaceKey(Surface.request_messages)
PARAMS: Final = SurfaceKey(Surface.request_params)
HEADERS: Final = SurfaceKey(Surface.request_headers)
ROUTE: Final = SurfaceKey(Surface.route)
METADATA: Final = SurfaceKey(Surface.metadata)
RESPONSE_BODY: Final = SurfaceKey(Surface.response_body)
ERROR: Final = RecordKey(Record.error)
CALL_RESULT: Final = HookValueKey("call_result")
REQUEST_SURFACES: Final = (MESSAGES, PARAMS, HEADERS, ROUTE, METADATA)

NON_PARAM_FIELDS: Final = frozenset(
    {
        "messages",
        "model",
        "metadata",
        "litellm_metadata",
        "proxy_server_request",
        "litellm_logging_obj",
        "litellm_call_id",
        "secret_fields",
    }
)
_LEGACY_HOOKS: Final[Mapping[Hook, tuple[str, ...]]] = MappingProxyType(
    {
        Hook.pre_call: ("async_pre_call_hook",),
        Hook.post_call: ("async_post_call_success_hook", "async_post_call_failure_hook"),
    }
)


def _metadata_field(data: Mapping[str, object]) -> str:
    return "litellm_metadata" if "litellm_metadata" in data and "metadata" not in data else "metadata"


def _headers(data: Mapping[str, object]) -> object:
    server_request: Final = string_keyed(data.get("proxy_server_request"))
    return None if server_request is None else server_request.get("headers")


def request_value(data: Mapping[str, object], key: SurfaceKey) -> object:
    match key.surface:
        case Surface.request_messages:
            return data.get("messages")
        case Surface.route:
            return data.get("model")
        case Surface.metadata:
            return data.get(_metadata_field(data))
        case Surface.request_headers:
            return _headers(data)
        case Surface.request_params:
            return MappingProxyType({name: value for name, value in data.items() if name not in NON_PARAM_FIELDS})
        case _:
            return None


def _plain(value: object) -> object:
    mapping: Final = string_keyed(value)
    return value if mapping is None else dict(mapping)


def _with_surface(data: RequestDict, key: Key, value: object) -> RequestDict:
    match key:
        case SurfaceKey(surface=Surface.request_messages):
            return {**data, "messages": value}
        case SurfaceKey(surface=Surface.route):
            return {**data, "model": value}
        case SurfaceKey(surface=Surface.metadata):
            return {**data, _metadata_field(data): _plain(value)}
        case SurfaceKey(surface=Surface.request_headers):
            server_request: Final = string_keyed(data.get("proxy_server_request")) or {}
            return {**data, "proxy_server_request": {**server_request, "headers": _plain(value)}}
        case SurfaceKey(surface=Surface.request_params):
            kept: Final = {name: item for name, item in data.items() if name in NON_PARAM_FIELDS}
            return {**kept, **(string_keyed(value) or {})}
        case _:
            return data


def patched_request(data: Mapping[str, object], changed: Mapping[Key, object]) -> RequestDict:
    ordered: Final = sorted(changed.items(), key=lambda item: item[0] != PARAMS)
    return _fold_request(dict(data), tuple(ordered))


def _fold_request(data: RequestDict, changes: tuple[tuple[Key, object], ...]) -> RequestDict:
    if not changes:
        return data
    key, value = changes[0]
    return _fold_request(_with_surface(data, key, value), changes[1:])


@dataclass(frozen=True, slots=True)
class LegacyArgs:
    request: Mapping[str, object] = MappingProxyType({})
    user_api_key_dict: UserAPIKeyAuth = field(default_factory=UserAPIKeyAuth)
    cache: DualCache = field(default_factory=DualCache)
    call_type: CallTypesLiteral = "completion"


def _abort(error: Exception) -> Abort:
    status: Final = getattr(error, "status_code", 500)
    return Abort(status=status if isinstance(status, int) else 500, message=str(error), exception=error)


def _snapshot(value: object) -> object:
    mapping: Final = string_keyed(value)
    if mapping is not None:
        return {name: _snapshot(item) for name, item in mapping.items()}
    items: Final = items_of(value)
    if items is not None:
        return [_snapshot(item) for item in items]
    return value


def _request_snapshot(view: View) -> Mapping[SurfaceKey, object]:
    return MappingProxyType({key: _snapshot(view[key]) for key in REQUEST_SURFACES})


def _request_patch(before: Mapping[SurfaceKey, object], after: Mapping[str, object]) -> Patch:
    changed: Final = tuple(key for key in REQUEST_SURFACES if _snapshot(request_value(after, key)) != before[key])
    return Patch(tuple(SetValue(key, request_value(after, key)) for key in changed))


async def _v1_pre_call(logger: CustomLogger, args: LegacyArgs, data: RequestDict) -> object:
    hook: Final = logger.async_pre_call_hook  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # v1 types data as a bare dict
    return await hook(  # pyright: ignore[reportUnknownVariableType]  # v1 returns a bare dict
        user_api_key_dict=args.user_api_key_dict, cache=args.cache, data=data, call_type=args.call_type
    )


async def _pre_call(logger: CustomLogger, args: LegacyArgs, view: View, _caps: BoundCapabilities) -> Result:
    before: Final = _request_snapshot(view)
    data: Final = patched_request(args.request, {key: view[key] for key in REQUEST_SURFACES})
    try:
        returned: Final = await _v1_pre_call(logger, args, data)
    except Exception as error:  # noqa: BLE001  # a v1 hook rejects a request by raising
        return _abort(error)
    match returned:
        case Exception():
            return _abort(returned)
        case str():
            return Abort(status=400, message=returned)
        case _:
            return _request_patch(before, string_keyed(returned) or data)


async def _post_call(logger: CustomLogger, args: LegacyArgs, view: View, _caps: BoundCapabilities) -> Result:
    data: Final = patched_request(args.request, {key: view[key] for key in REQUEST_SURFACES})
    match view[CALL_RESULT]:
        case CallFailed(error=error):
            return await _post_call_failure(logger, args, data, error)
        case _:
            return await _post_call_success(logger, args, data, view[RESPONSE_BODY])


async def _post_call_success(logger: CustomLogger, args: LegacyArgs, data: RequestDict, response: object) -> Result:
    if not subclass_overrides_hook(type(logger), "async_post_call_success_hook"):
        return None
    try:
        returned: Final[object] = await logger.async_post_call_success_hook(  # pyright: ignore[reportAny]  # the v1 hook returns Any
            data=data,
            user_api_key_dict=args.user_api_key_dict,
            response=response,  # pyright: ignore[reportArgumentType]  # the v1 hook takes whatever the call returned
        )
    except Exception as error:  # noqa: BLE001  # a v1 hook blocks a response by raising
        return _abort(error)
    if returned is None or returned is response:
        return None
    return Patch().set(RESPONSE_BODY, returned)


async def _post_call_failure(logger: CustomLogger, args: LegacyArgs, data: RequestDict, error: Exception) -> Result:
    if not subclass_overrides_hook(type(logger), "async_post_call_failure_hook"):
        return None
    try:
        returned: Final = await logger.async_post_call_failure_hook(
            request_data=data, original_exception=error, user_api_key_dict=args.user_api_key_dict
        )
    except Exception as raised:  # noqa: BLE001  # a v1 hook replaces the error by raising
        return Patch().set(ERROR, raised)
    return None if returned is None else Patch().set(ERROR, returned)


_STEPS: Final[Mapping[Hook, Callable[[CustomLogger, LegacyArgs, View, BoundCapabilities], Awaitable[Result]]]] = (
    MappingProxyType({Hook.pre_call: _pre_call, Hook.post_call: _post_call})
)


def _allowed_writes(hook: Hook) -> tuple[Key, ...]:
    spec: Final = HOOK_SPECS[hook]
    surfaces: Final = tuple(SurfaceKey(surface) for surface in sorted(spec.writes, key=lambda surface: surface.value))
    return (*surfaces, ERROR) if spec.writes_error else surfaces


def legacy_subscription(hook: Hook) -> Subscription:
    return Subscription(
        hook=hook, handler="legacy", reads=None, writes=_allowed_writes(hook), may_abort=True, parallel=False
    )


@dataclass(frozen=True, slots=True)
class LegacyCallback:
    logger: CustomLogger
    name: str

    @property
    def hooks(self) -> tuple[Hook, ...]:
        cls: Final = type(self.logger)
        return tuple(
            hook for hook, methods in _LEGACY_HOOKS.items() if any(subclass_overrides_hook(cls, m) for m in methods)
        )

    def manifest(self) -> Manifest:
        return Manifest(
            selection=Selection(name=self.name, activation=Activation.required),
            subscriptions=tuple(legacy_subscription(hook) for hook in self.hooks),
        )

    def participant(self, hook: Hook, args: LegacyArgs) -> Participant | None:
        if hook not in self.hooks:
            return None
        return Participant(
            name=self.name,
            subscription=legacy_subscription(hook),
            fail_policy=FailPolicy.fail_closed,
            deadline_ms=None,
            capabilities=MappingProxyType({}),
            ask=partial(_STEPS[hook], self.logger, args),
        )


def adapt(logger: CustomLogger) -> LegacyCallback:
    return LegacyCallback(logger=logger, name=f"legacy_{snake_case(type(logger).__name__)}_{id(logger):x}")
