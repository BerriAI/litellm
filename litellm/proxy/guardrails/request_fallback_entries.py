import copy
import itertools
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, TypeAlias, get_args

from fastapi import HTTPException
from pydantic import TypeAdapter

from litellm.constants import (
    OPENAI_CHAT_COMPLETION_PARAMS,
    OPENAI_EMBEDDING_PARAMS,
    OPENAI_TRANSCRIPTION_PARAMS,
    PRE_CALL_EXECUTED_GUARDRAILS_KEY,
    SERVER_STREAMING_CLASSIFICATION_KEY,
)
from litellm.exceptions import ModifyResponseException
from litellm.integrations.custom_guardrail import (
    MCP_SERVER_GUARDRAILS_KEY,
    PRE_CALL_CONTENT_KEYS,
    _sync_guardrail_info_to_logging_obj,  # pyright: ignore[reportPrivateUsage]  # share the guardrail logging bridge
    add_guardrail_run_to_request_log,
    fallback_entry_scan,
    guardrail_log_entries,
)
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    attribute_or_none,
    independent_snapshot,
)
from litellm.proxy.auth.auth_utils import (
    REQUEST_FALLBACK_FIELDS,
    ROUTER_SETTINGS_OVERRIDE_FIELD,
    USER_CONFIG_DEFAULT_FALLBACKS_FIELD,
    USER_CONFIG_FALLBACK_FIELDS,
)
from litellm.proxy.litellm_pre_call_utils import UNTRUSTED_ROOT_CONTROL_FIELDS
from litellm.types.llms.anthropic import AnthropicMessagesRequestOptionalParams
from litellm.types.llms.openai import OpenAIImageGenerationOptionalParams, ResponsesAPIOptionalRequestParams
from litellm.types.router import LiteLLMParamsTypedDict
from litellm.types.utils import all_litellm_params

EntryScanner: TypeAlias = Callable[[dict[str, object]], Awaitable[Mapping[str, object] | None]]
EntryMapper: TypeAlias = Callable[[Mapping[str, object]], Mapping[str, object]]
EntryRenderer: TypeAlias = Callable[[dict[str, object]], Awaitable[None]]

_TARGET_LIST_FIELD: Final = "fallbacks"
_EXTRA_BODY_FIELD: Final = "extra_body"
_USER_CONFIG_FIELD: Final = "user_config"
_FALLBACK_FIELDS_BY_NESTED_SOURCE: Final = MappingProxyType(
    {ROUTER_SETTINGS_OVERRIDE_FIELD: REQUEST_FALLBACK_FIELDS, _USER_CONFIG_FIELD: USER_CONFIG_FALLBACK_FIELDS}
)
_NESTED_SOURCE_FIELDS: Final = tuple(_FALLBACK_FIELDS_BY_NESTED_SOURCE)
_METADATA_FIELDS: Final = ("metadata", "litellm_metadata")
_ROUTER_PARAM_KEYS: Final = frozenset(LiteLLMParamsTypedDict.__annotations__)
_PROMPT_TEXT_PARAMS: Final = frozenset(
    {
        "litellm_system_prompt",
        "custom_prompt_dict",
        "initial_prompt_value",
        "final_prompt_value",
        "user_continue_message",
        "assistant_continue_message",
    }
)
_REQUEST_PARAM_KEYS: Final = (
    (
        frozenset(OPENAI_CHAT_COMPLETION_PARAMS)
        | frozenset(OPENAI_EMBEDDING_PARAMS)
        | frozenset(OPENAI_TRANSCRIPTION_PARAMS)
        | frozenset(get_args(OpenAIImageGenerationOptionalParams))
        | frozenset(ResponsesAPIOptionalRequestParams.__annotations__)
        | frozenset(AnthropicMessagesRequestOptionalParams.__annotations__)
        | frozenset(all_litellm_params)
        | _ROUTER_PARAM_KEYS
    )
    - PRE_CALL_CONTENT_KEYS
    - _PROMPT_TEXT_PARAMS
)
_GUARDRAIL_SELECTION_FIELDS: Final = frozenset(
    {
        *_METADATA_FIELDS,
        "litellm_params",
        "guardrails",
        "tags",
        "stream",
        SERVER_STREAMING_CLASSIFICATION_KEY,
        MCP_SERVER_GUARDRAILS_KEY,
        *UNTRUSTED_ROOT_CONTROL_FIELDS,
    }
)
_KEPT_FROM_ENTRY: Final = _GUARDRAIL_SELECTION_FIELDS | frozenset(REQUEST_FALLBACK_FIELDS)
_LEFT_OUT_OF_EVERY_SCAN: Final = frozenset((*REQUEST_FALLBACK_FIELDS, *_NESTED_SOURCE_FIELDS, "litellm_logging_obj"))
_GUARDRAIL_LOG_KEYS: Final = ("standard_logging_guardrail_information", PRE_CALL_EXECUTED_GUARDRAILS_KEY)
_TEMPLATE_FIELDS: Final = frozenset(
    {"prompt_id", "prompt_variables", "prompt_label", "prompt_version", "prompt_environment"}
)
MAX_SCANNED_FALLBACK_ENTRIES: Final = 25
_SNAPSHOT: Final = TypeAdapter(dict[str, object])


def _overlaid(key: str) -> bool:
    return key not in _KEPT_FROM_ENTRY


def _is_content(key: str, value: object) -> bool:
    if key in PRE_CALL_CONTENT_KEYS:
        return True
    return key not in _REQUEST_PARAM_KEYS and key != _EXTRA_BODY_FIELD and isinstance(value, (str, list, dict))


def _carries_own_content(entry: Mapping[str, object]) -> bool:
    return entry.get("prompt_id") is not None or any(
        _is_content(key, value) for key, value in entry.items() if _overlaid(key)
    )


def _sets_template_fields(entry: Mapping[str, object]) -> bool:
    return not _TEMPLATE_FIELDS.isdisjoint(entry)


def _renders_inherited_template(entry: Mapping[str, object], inherited: Mapping[str, object]) -> bool:
    return inherited.get("prompt_id") is not None and _sets_template_fields(entry)


def _extra_body_content(entry: Mapping[str, object]) -> Mapping[str, object]:
    extra_body: Final = as_str_mapping(entry.get(_EXTRA_BODY_FIELD)) or {}
    return {key: value for key, value in extra_body.items() if key in PRE_CALL_CONTENT_KEYS}


def _needs_scan(entry: Mapping[str, object]) -> bool:
    return _carries_own_content(entry) or bool(_extra_body_content(entry))


def _entry_after_scan(entry: Mapping[str, object], scanned: Mapping[str, object]) -> Mapping[str, object]:
    return {
        key: scanned[key] if _overlaid(key) else value
        for key, value in entry.items()
        if not _overlaid(key) or key in scanned
    }


def _with_extra_body_after_scan(
    entry: Mapping[str, object], content: Mapping[str, object], scanned: Mapping[str, object]
) -> Mapping[str, object]:
    extra_body: Final = as_str_mapping(entry.get(_EXTRA_BODY_FIELD)) or {}
    return {**entry, _EXTRA_BODY_FIELD: {**extra_body, **{key: scanned[key] for key in content if key in scanned}}}


def _sets_a_param(entry: Mapping[str, object] | None) -> bool:
    return entry is not None and any(
        key in _ROUTER_PARAM_KEYS and not isinstance(value, list) for key, value in entry.items()
    )


def _is_target_list(field: str, entries: Sequence[object]) -> bool:
    if field != _TARGET_LIST_FIELD or not entries:
        return False
    entry_maps: Final = tuple(as_str_mapping(entry) for entry in entries)
    return all(isinstance(entry, str) for entry in entries) or (
        None not in entry_maps and any(_sets_a_param(entry) for entry in entry_maps)
    )


def _is_one_chain(field: str, entries: Sequence[object]) -> bool:
    return field == USER_CONFIG_DEFAULT_FALLBACKS_FIELD or _is_target_list(field, entries)


def _group_chain(entry: object) -> Sequence[object] | None:
    groups: Final = as_str_mapping(entry)
    return as_object_list(next(iter(groups.values()), None)) if groups is not None else None


def _dict_targets(chain: Sequence[object]) -> Iterator[Mapping[str, object]]:
    return (entry for target in chain if (entry := as_str_mapping(target)) is not None)


def _list_chains(field: str, value: object) -> Iterator[tuple[Mapping[str, object], ...]]:
    entries: Final = as_object_list(value) or ()
    if _is_one_chain(field, entries):
        yield tuple(_dict_targets(entries))
        return
    for entry in entries:
        yield tuple(_dict_targets(_group_chain(entry) or ()))


def _override_applies(request: Mapping[str, object], user_config: Mapping[str, object] | None, field: str) -> bool:
    return field not in request and (user_config is None or field not in user_config)


def _fallback_lists(request: Mapping[str, object]) -> Iterator[tuple[str, object]]:
    user_config: Final = as_str_mapping(request.get(_USER_CONFIG_FIELD))
    override: Final = as_str_mapping(request.get(ROUTER_SETTINGS_OVERRIDE_FIELD))
    yield from ((field, request.get(field)) for field in REQUEST_FALLBACK_FIELDS)
    if override is not None:
        applied: Final = (field for field in REQUEST_FALLBACK_FIELDS if _override_applies(request, user_config, field))
        yield from ((field, override.get(field)) for field in applied)
    if user_config is not None:
        yield from ((field, user_config.get(field)) for field in USER_CONFIG_FALLBACK_FIELDS)


def _request_fallback_chains(request: Mapping[str, object]) -> Iterator[tuple[Mapping[str, object], ...]]:
    for field, value in _fallback_lists(request):
        yield from _list_chains(field, value)


def _request_fallback_targets(request: Mapping[str, object]) -> Iterator[Mapping[str, object]]:
    for chain in _request_fallback_chains(request):
        yield from chain


def _follows_a_template(chain: Sequence[Mapping[str, object]], index: int) -> bool:
    return any(entry.get("prompt_id") is not None for entry in chain[:index])


def _scanned_chain_targets(chain: Sequence[Mapping[str, object]]) -> Iterator[Mapping[str, object]]:
    return (
        target
        for index, target in enumerate(chain)
        if _needs_scan(target) or (_follows_a_template(chain, index) and _sets_template_fields(target))
    )


def has_content_fallback_entries(request: Mapping[str, object]) -> bool:
    return any(_needs_scan(target) for target in _request_fallback_targets(request))


def _mapped_target(target: object, mapper: EntryMapper) -> object:
    entry: Final = as_str_mapping(target)
    return target if entry is None else mapper(entry)


def _mapped_group_map(entry: object, mapper: EntryMapper) -> object:
    groups: Final = as_str_mapping(entry)
    chain: Final = _group_chain(entry)
    if groups is None or chain is None:
        return entry
    return {**groups, next(iter(groups)): [_mapped_target(target, mapper) for target in chain]}


def _mapped_list(field: str, value: object, mapper: EntryMapper) -> object:
    entries: Final = as_object_list(value)
    if entries is None:
        return value
    if _is_one_chain(field, entries):
        return [_mapped_target(target, mapper) for target in entries]
    return [_mapped_group_map(entry, mapper) for entry in entries]


def _mapped_fields(
    source: Mapping[str, object], mapper: EntryMapper, fields: Sequence[str] = REQUEST_FALLBACK_FIELDS
) -> Mapping[str, object]:
    return {field: _mapped_list(field, source[field], mapper) for field in fields if field in source}


def _mapped_nested_source(
    source: Mapping[str, object] | None, mapper: EntryMapper, fields: Sequence[str]
) -> Mapping[str, object] | None:
    return None if source is None else {**source, **_mapped_fields(source, mapper, fields)}


def map_request_fallback_targets(
    request: dict[str, object],  # mutable-ok: the proxy request payload, returned as a new dict
    mapper: EntryMapper,
) -> dict[str, object]:  # mutable-ok: the proxy request payload callers keep handing on
    nested: Final = {
        field: mapped
        for field, fields in _FALLBACK_FIELDS_BY_NESTED_SOURCE.items()
        if (mapped := _mapped_nested_source(as_str_mapping(request.get(field)), mapper, fields)) is not None
    }
    return {**request, **_mapped_fields(request, mapper), **nested}


@dataclass(frozen=True, slots=True)
class _Scanned:
    scanned: Mapping[str, object]
    rerouted: Mapping[str, object]
    rendered: Mapping[str, object] | None


def _log_records_with_scan(
    request_bucket: Mapping[str, object], scanned_bucket: Mapping[str, object]
) -> Mapping[str, object]:
    return {
        key: [*own, *added[len(own) :]]
        for key in _GUARDRAIL_LOG_KEYS
        if isinstance(added := scanned_bucket.get(key), list) and isinstance(own := request_bucket.get(key, []), list)
    }


def _adopt_log_records_into(
    request: dict[str, object],  # mutable-ok: the proxy request payload guardrails log their runs in
    field: str,
    scanned_bucket: Mapping[str, object],
) -> None:
    request_bucket: Final = request.get(field)
    records: Final = _log_records_with_scan(as_str_mapping(request_bucket) or {}, scanned_bucket)
    if isinstance(request_bucket, dict):
        request_bucket.update(records)
        return
    adopted: Final = dict(records)
    request[field] = adopted  # rebind-ok: the request keeps the blocking scan's guardrail records


def _adopt_scan_log_records(
    request: dict[str, object],  # mutable-ok: the proxy request payload guardrails log their runs in
    scanned: Mapping[str, object],
) -> None:
    for field in _METADATA_FIELDS:
        if (scanned_bucket := as_str_mapping(scanned.get(field))) is not None:
            _adopt_log_records_into(request, field, scanned_bucket)


def _scan_bucket(bucket: object) -> object:
    fields: Final = as_str_mapping(bucket)
    if fields is None:
        return bucket
    return _SNAPSHOT.validate_python(independent_snapshot(dict(fields)))


def _detached_params(params: object) -> object:
    fields: Final = as_str_mapping(params)
    if fields is None or "metadata" not in fields:
        return params
    return {**fields, "metadata": _scan_bucket(fields["metadata"])}


def _detached_details(details: object) -> object:
    fields: Final = as_str_mapping(details)
    if fields is None or "litellm_params" not in fields:
        return details
    return {**fields, "litellm_params": _detached_params(fields["litellm_params"])}


class _ScanLogger:
    def __init__(self, logger: object) -> None:
        self._logger: Final = logger
        self.litellm_params: Final = _detached_params(attribute_or_none(logger, "litellm_params"))
        self.model_call_details: Final = _detached_details(attribute_or_none(logger, "model_call_details"))

    def __getattr__(self, name: str) -> object:
        if not hasattr(self._logger, name):
            raise AttributeError(name)
        return attribute_or_none(self._logger, name)


def _scan_logger(request: Mapping[str, object]) -> Mapping[str, object]:
    logger: Final = request.get("litellm_logging_obj")
    return {} if logger is None else {"litellm_logging_obj": _ScanLogger(logger)}


def _scan_input(
    request: Mapping[str, object], overlay: Mapping[str, object], left_out: frozenset[str]
) -> dict[str, object]:  # mutable-ok: the payload a guardrail scan reads and edits
    copied: Final = {key: copy.deepcopy(value) for key, value in overlay.items()}
    base: Final = {
        key: value
        for key, value in request.items()
        if key not in copied and key not in left_out and key not in _LEFT_OUT_OF_EVERY_SCAN
    }
    content: Final = _SNAPSHOT.validate_python(
        independent_snapshot({key: value for key, value in base.items() if key in PRE_CALL_CONTENT_KEYS})
    )
    buckets: Final = {field: _scan_bucket(base[field]) for field in _METADATA_FIELDS if field in base}
    return {**base, **content, **buckets, **_scan_logger(request), **copied}


async def _rendered_content(
    scan_input: dict[str, object],  # mutable-ok: the template step rewrites the payload it is handed
    renderer: EntryRenderer,
) -> Mapping[str, object] | None:
    await renderer(scan_input)
    if "prompt_id" in scan_input:
        return None
    return {key: copy.deepcopy(scan_input[key]) for key in PRE_CALL_CONTENT_KEYS if key in scan_input}


def _request_block(
    blocked: ModifyResponseException,
    request: dict[str, object],  # mutable-ok: the proxy request payload the block reply and its logs are built from
) -> ModifyResponseException:
    request_model: Final = request.get("model")
    return ModifyResponseException(
        message=blocked.message,
        model=request_model if isinstance(request_model, str) else blocked.model,
        request_data=request,
        guardrail_name=blocked.guardrail_name,
        detection_info=blocked.detection_info,
        original_response=blocked.original_response,
        log_as_failure=blocked.log_as_failure,
    )


async def _scan_once(
    request: dict[str, object],  # mutable-ok: the proxy request payload guardrails keep their state in
    overlay: Mapping[str, object],
    scanner: EntryScanner,
    left_out: frozenset[str] = frozenset(),
    renderer: EntryRenderer | None = None,
) -> _Scanned:
    scan_input: Final = _scan_input(request, overlay, left_out)
    rendered: Final = (
        await _rendered_content(scan_input, renderer)
        if renderer is not None and overlay.get("prompt_id") is not None
        else None
    )
    sent_model: Final = scan_input.get("model")
    try:
        with fallback_entry_scan():
            result: Final = await scanner(scan_input)
    except ModifyResponseException as blocked:
        _adopt_scan_log_records(request, scan_input)
        _sync_guardrail_info_to_logging_obj(request, request.get("litellm_logging_obj"))
        raise _request_block(blocked, request) from blocked
    except Exception:
        _adopt_scan_log_records(request, scan_input)
        _sync_guardrail_info_to_logging_obj(request, request.get("litellm_logging_obj"))
        raise
    scanned: Final = scan_input if result is None else result
    for run in guardrail_log_entries(scanned)[len(guardrail_log_entries(request)) :]:
        add_guardrail_run_to_request_log(request, run)
    rerouted: Final = {"model": scanned["model"]} if scanned.get("model", sent_model) != sent_model else {}
    return _Scanned(scanned=scanned, rerouted=rerouted, rendered=rendered)


def _changed_template_entry() -> HTTPException:
    return HTTPException(
        status_code=400,
        detail={
            "error": (
                "Rejected Request: a guardrail would change the text a fallbacks entry's prompt template renders. "
                "Send that entry's text as messages instead of a prompt template."
            )
        },
    )


def _entry_after_rendered_scan(
    target: Mapping[str, object], scanned: Mapping[str, object], rendered: Mapping[str, object]
) -> Mapping[str, object]:
    if all(scanned.get(key) == value for key, value in rendered.items()):
        return target
    raise _changed_template_entry()


@dataclass(frozen=True, slots=True)
class _ScanState:
    request: dict[str, object]  # mutable-ok: the proxy request payload every scan keeps its guardrail state in
    entries: Mapping[int, Mapping[str, object]]
    renderer: EntryRenderer | None

    def with_entry(self, target: Mapping[str, object], entry: Mapping[str, object]) -> "_ScanState":
        entries: Final = MappingProxyType({**self.entries, id(target): entry})
        return _ScanState(request=self.request, entries=entries, renderer=self.renderer)

    async def after_own_content(
        self, target: Mapping[str, object], inherited: Mapping[str, object], scanner: EntryScanner
    ) -> "_ScanState":
        if not (_carries_own_content(target) or _renders_inherited_template(target, inherited)):
            return self.with_entry(target, target)
        overlay: Final = {**inherited, **{key: value for key, value in target.items() if _overlaid(key)}}
        renderer: Final = self.renderer if _sets_template_fields(target) else None
        result: Final = await _scan_once(self.request, overlay, scanner, renderer=renderer)
        rebuilt: Final = (
            _entry_after_scan(target, result.scanned)
            if result.rendered is None
            else _entry_after_rendered_scan(target, result.scanned, result.rendered)
        )
        return self.with_entry(target, {**rebuilt, **result.rerouted})

    async def after_extra_body_content(
        self, target: Mapping[str, object], inherited: Mapping[str, object], scanner: EntryScanner
    ) -> "_ScanState":
        entry: Final = self.entries[id(target)]
        content: Final = _extra_body_content(entry)
        if not content:
            return self
        settings: Final = {
            key: value
            for key, value in {**inherited, **entry}.items()
            if _overlaid(key) and key not in PRE_CALL_CONTENT_KEYS
        }
        result: Final = await _scan_once(self.request, {**settings, **content}, scanner, PRE_CALL_CONTENT_KEYS)
        rebuilt: Final = _with_extra_body_after_scan(entry, content, result.scanned)
        return self.with_entry(target, {**rebuilt, **result.rerouted})

    async def after(
        self, target: Mapping[str, object], inherited: Mapping[str, object], scanner: EntryScanner
    ) -> "_ScanState":
        own: Final = await self.after_own_content(target, inherited, scanner)
        return await own.after_extra_body_content(target, inherited, scanner)

    def inherited_after(self, target: Mapping[str, object], inherited: Mapping[str, object]) -> Mapping[str, object]:
        entry: Final = self.entries.get(id(target), target)
        return {**inherited, **{key: value for key, value in entry.items() if _overlaid(key) and key != "model"}}

    async def after_chain(self, chain: Sequence[Mapping[str, object]], scanner: EntryScanner) -> "_ScanState":
        state: _ScanState = self  # rebind-ok: each scanned entry adds its rebuilt entry
        inherited: Mapping[str, object] = MappingProxyType({})  # rebind-ok: the router lays each entry over the last
        for target in chain:
            if _needs_scan(target) or _renders_inherited_template(target, inherited):
                state = await state.after(target, inherited, scanner)
            inherited = state.inherited_after(target, inherited)
        return state


def _too_many_entries(count: int) -> HTTPException:
    return HTTPException(
        status_code=400,
        detail={
            "error": (
                f"Rejected Request: at most {MAX_SCANNED_FALLBACK_ENTRIES} fallbacks entries can bring their own "
                f"messages or other content while guardrails run, and this request has {count}."
            )
        },
    )


def _entry_messages(targets: Sequence[Mapping[str, object]]) -> Iterator[object]:
    for target in targets:
        yield from (source["messages"] for source in (target, _extra_body_content(target)) if "messages" in source)


def _malformed_messages() -> HTTPException:
    return HTTPException(
        status_code=400,
        detail={"error": "Rejected Request: a fallbacks entry's messages must be a list of messages."},
    )


def _has_malformed_prompt_variables(target: Mapping[str, object]) -> bool:
    variables: Final = target.get("prompt_variables")
    return variables is not None and not isinstance(variables, Mapping)


def _malformed_prompt_variables() -> HTTPException:
    return HTTPException(
        status_code=400,
        detail={"error": "Rejected Request: a fallbacks entry's prompt_variables must be an object."},
    )


async def scan_request_fallback_entries(
    request: dict[str, object],  # mutable-ok: the proxy request payload, returned as-is or replaced
    scanner: EntryScanner,
    renderer: EntryRenderer | None = None,
) -> dict[str, object]:  # mutable-ok: the proxy request payload callers keep handing on
    targets: Final = tuple(
        itertools.chain.from_iterable(_scanned_chain_targets(chain) for chain in _request_fallback_chains(request))
    )
    if not targets:
        return request
    if len(targets) > MAX_SCANNED_FALLBACK_ENTRIES:
        raise _too_many_entries(len(targets))
    if any(not isinstance(messages, list) for messages in _entry_messages(targets)):
        raise _malformed_messages()
    if any(map(_has_malformed_prompt_variables, targets)):
        raise _malformed_prompt_variables()
    state: _ScanState = _ScanState(request, MappingProxyType({}), renderer)  # rebind-ok: each chain adds its entries
    for chain in _request_fallback_chains(request):
        state = await state.after_chain(chain, scanner)
    final: Final = state
    return map_request_fallback_targets(request, lambda entry: final.entries.get(id(entry), entry))
