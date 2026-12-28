import asyncio
import functools
import itertools
import json
import os
import re
import uuid
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, Final

import httpx
from pydantic import BaseModel, ConfigDict, TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.exceptions import GuardrailRaisedException
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,  # pyright: ignore[reportUnknownVariableType]  # the decorator is untyped
)
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, get_async_httpx_client, httpxSpecialProvider
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.guardrails.guardrail_hooks.llm_shield_proxy.payload import (
    MutableRequest,
    RequestTooDeep,
    Slot,
    StreamStep,
    as_array,
    as_object,
    choice_index,
    collect_json_leaves,
    collect_response_item,
    detached,
    read_field,
    read_list,
    write_field,
)
from litellm.proxy.guardrails.guardrail_hooks.llm_shield_proxy.request_walk import locate_request_texts
from litellm.proxy.guardrails.guardrail_hooks.llm_shield_proxy.stream_restorers import (
    AnthropicSSERestorer,
    CarryKey,
    ResponsesStreamRestorer,
    carry_sort_key,
    continuation_delta,
    responses_event_type,
)
from litellm.types.guardrails import GuardrailEventHooks, Mode
from litellm.types.utils import CallTypes, Delta, LLMResponseTypes

if TYPE_CHECKING:
    from litellm.caching.caching import DualCache
    from litellm.types.proxy.guardrails.guardrail_hooks.opami_protect import OpamiProtectConfigModel

GUARDRAIL_NAME: Final = "opami_protect"
SEPARATOR: Final = "\n<<<OPAMI_SPLIT>>>\n"
MAX_CHARS_PER_CALL: Final = 18_000

_DEFAULT_API_BASE: Final = "https://api-protect.opami.ai"
_DEFAULT_MODEL: Final = "protect-v1"
_DEFAULT_TIMEOUT_SECONDS: Final = 30.0
_CONNECT_TIMEOUT_SECONDS: Final = 3.0
_MAX_RETRY_WAIT_SECONDS: Final = 5.0
_TABLE_TTL_SECONDS: Final = 900
_MAX_TABLES: Final = 10_000
_MAX_ENTRY_BYTES: Final = 1_000
_CALL_SLOTS: Final = asyncio.Semaphore(4)
_REF_KEY: Final = "opami_protect_ref"
_WITHHELD: Final = "[withheld by Opami Protect]"
_LABEL: Final = re.compile(r"\[[\w.\-]{1,48}_[0-9]{1,9}\]")
_JSON_STRING_OR_LABEL: Final = re.compile(rf'("(?:\\.|[^"\\])*")|{_LABEL.pattern}')
_CONTROL_CHARACTERS: Final = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_FUNCTION_CALL_WINDOW: Final = -2
_REFUSAL_WINDOW: Final = -3
_JSON_STRING: Final = TypeAdapter(str)
_SECONDS: Final = TypeAdapter(float)


class _Entry(BaseModel):
    model_config = ConfigDict(frozen=True)

    placeholder: str
    text: str
    type: str | None = None


class _Table(BaseModel):
    model_config = ConfigDict(frozen=True)

    language: str | None = None
    entries: tuple[_Entry, ...] = ()


class _Detected(BaseModel):
    model_config = ConfigDict(frozen=True)

    placeholder_text: str
    labels: _Table


@dataclass(frozen=True, slots=True)
class _Issued:
    values: Mapping[str, str]


def _update_logged_copies(data: MutableRequest) -> None:
    """LiteLLM keeps its own copy of the request body and of the prompt for spend records and logging tools."""
    from litellm.proxy.litellm_pre_call_utils import refresh_proxy_server_request_body_snapshot

    refresh_proxy_server_request_body_snapshot(data, guardrails_applied=True)
    logging_obj: Final = data.get("litellm_logging_obj")
    logged: Final = data.get("messages") or data.get("input") or data.get("prompt")
    messages: Final = logged if isinstance(logged, str) else as_array(logged)
    if isinstance(logging_obj, Logging) and messages:
        logging_obj.update_messages(messages)


def _placeholders() -> Mapping[str, object]:
    """One harmless value of a valid shape for every request field that carries text."""
    return MappingProxyType(
        {
            "messages": [{"role": "user", "content": _WITHHELD}],
            "input": _WITHHELD,
            "prompt": _WITHHELD,
            "suffix": _WITHHELD,
            "system": _WITHHELD,
            "instructions": _WITHHELD,
            "tools": [],
            "functions": [],
            "prediction": {"type": "content", "content": _WITHHELD},
            "response_format": {"type": "text"},
            "text": {"format": {"type": "text"}},
            "web_search_options": {},
            "user": _WITHHELD,
            "safety_identifier": _WITHHELD,
            "extra_body": {},
        }
    )


def _stamped_user(data: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth) -> str | None:
    """The key hash LiteLLM wrote into `user` itself. Anything else there is the caller's own text."""
    from litellm.proxy.litellm_pre_call_utils import (
        _stampable_key_hash,  # pyright: ignore[reportPrivateUsage]  # the rule for what LiteLLM stamps
    )

    if litellm.overwrite_user_with_key_hash is not True:
        return None
    key_hash: Final = _stampable_key_hash(user_api_key_dict)
    return key_hash if key_hash == data.get("user") else None


def _withhold(data: MutableRequest, key_hash: str | None) -> None:
    """LiteLLM logs a refused request as it stands, so its text is taken out first."""
    kept: Final = () if key_hash is None else ("user",)
    for name, placeholder in _placeholders().items():
        if data.get(name) is not None and name not in kept:
            data[name] = placeholder  # rebind-ok: LiteLLM logs this same object
    _update_logged_copies(data)


def _sendable(entry: _Entry) -> _Entry:
    text: Final = _CONTROL_CHARACTERS.sub(" ", entry.text).encode()[:_MAX_ENTRY_BYTES].decode(errors="ignore")
    return entry.model_copy(update={"text": text})


def _split(text: str) -> Iterator[str]:
    start = 0  # rebind-ok: walks the text
    while len(text) - start > MAX_CHARS_PER_CALL:
        limit = start + MAX_CHARS_PER_CALL
        space = max(text.rfind(" ", start, limit), text.rfind("\n", start, limit))
        end = space + 1 if space >= start else limit
        yield text[start:end]
        start = end
    yield text[start:]


def _numbered_pieces(texts: Sequence[str]) -> Iterator[tuple[int, str]]:
    for index, text in enumerate(texts):
        for piece in _split(text):
            yield index, piece


def _batches(pieces: Sequence[str]) -> Iterator[Sequence[str]]:
    start = 0  # rebind-ok: first piece of the open batch
    size = 0  # rebind-ok: length of the open batch once joined
    for index, piece in enumerate(pieces):
        alone = SEPARATOR.strip() in piece
        grown = size + len(piece) + (len(SEPARATOR) if index > start else 0)
        if index > start and (alone or grown > MAX_CHARS_PER_CALL):
            yield pieces[start:index]
            start, size = index, len(piece)
        else:
            size = grown
        if alone:
            yield pieces[start : index + 1]
            start, size = index + 1, 0
    if start < len(pieces):
        yield pieces[start:]


def _is_json_document(text: str) -> bool:
    if not text.lstrip().startswith(("{", "[")):
        return False
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        return False
    return True


def _readable(text: str) -> str:
    """JSON escapes such as \\u00e3 hide a name from detection, so a JSON document is rewritten without them."""
    if "\\u" not in text or not _is_json_document(text):
        return text
    return json.dumps(json.loads(text), ensure_ascii=False)


def _quote_bare_labels(document: str) -> str:
    return _JSON_STRING_OR_LABEL.sub(lambda match: match.group(1) or f'"{match.group(0)}"', document)


def _unescaped(value: str, plain_texts: str) -> str:
    if "\\" not in value or value in plain_texts:
        return value
    try:
        return _JSON_STRING.validate_json(f'"{value}"')
    except ValueError:
        return value


def _restore(text: str, values: Mapping[str, str]) -> str:
    return _LABEL.sub(lambda match: values.get(match.group(0), match.group(0)), text)


def _json_escaped(values: Mapping[str, str]) -> Mapping[str, str]:
    return MappingProxyType({label: json.dumps(value, ensure_ascii=False)[1:-1] for label, value in values.items()})


def _restore_any(text: str, values: Mapping[str, str]) -> str:
    return _restore(text, _json_escaped(values) if _is_json_document(text) else values)


async def _restore_all(values: Mapping[str, str], texts: Sequence[str]) -> Sequence[str]:
    return tuple(_restore_any(text, values) for text in texts)


async def _step(values: Mapping[str, str], text: str, carry: str, final: bool) -> tuple[str, str]:
    combined: Final = carry + text
    bracket: Final = combined.rfind("[")
    tail: Final = combined[bracket:]
    unfinished: Final = not final and bracket >= 0 and any(label != tail and label.startswith(tail) for label in values)
    cut: Final = bracket if unfinished else len(combined)
    return _restore(combined[:cut], values), combined[cut:]


def _expects_json(data: Mapping[str, object]) -> bool:
    options: Final = as_object(data.get("text"))
    declared: Final = (data.get("response_format"), options.get("format") if options else None)
    return any(str((as_object(entry) or {}).get("type", "")).startswith("json") for entry in declared)


def _text_slot(holder: object, name: str) -> Iterator[Slot]:
    value: Final = read_field(holder, name)
    if isinstance(value, str) and value:
        yield value, functools.partial(write_field, holder, name)


def _history_refusals(data: MutableRequest) -> Iterator[Slot]:
    for payload in (data, as_object(data.get("extra_body"))):
        for entry in (*read_list(payload, "messages"), *read_list(payload, "input")):
            yield from _text_slot(entry, "refusal")
            for part in read_list(entry, "content"):
                yield from _text_slot(part, "refusal")


def _message_slots(message: object) -> Iterator[Slot]:
    yield from _text_slot(message, "content")
    yield from _text_slot(message, "refusal")
    for call in read_list(message, "tool_calls"):
        yield from _text_slot(read_field(call, "function"), "arguments")
    yield from _text_slot(read_field(message, "function_call"), "arguments")


def _reply_slots(reply: object) -> Sequence[Slot]:
    slots: Final[list[Slot]] = []  # mutable-ok: the shared walkers append to it
    for block in read_list(reply, "content"):
        if read_field(block, "type") == "text":
            slots.extend(_text_slot(block, "text"))
        elif read_field(block, "type") == "tool_use":
            collect_json_leaves(read_field(block, "input"), slots)
    for item in read_list(reply, "output"):
        collect_response_item(item, slots)
    for choice in read_list(reply, "choices"):
        slots.extend(_text_slot(choice, "text"))
        slots.extend(_message_slots(read_field(choice, "message")))
    return tuple(slots)


def _extend(holder: object, name: str, text: str) -> None:
    write_field(holder, name, f"{read_field(holder, name) or ''}{text}")


def _append(choice: object, window: int | None, text: str) -> None:
    delta: Final = read_field(choice, "delta")
    if delta is None:
        _extend(choice, "text", text)
    elif window is None:
        _extend(delta, "content", text)
    elif window == _REFUSAL_WINDOW:
        _extend(delta, "refusal", text)
    elif window == _FUNCTION_CALL_WINDOW:
        function_call: Final = read_field(delta, "function_call")
        if function_call is None:
            write_field(delta, "function_call", {"name": None, "arguments": text})
        else:
            _extend(function_call, "arguments", text)
    else:
        calls: Final = read_list(delta, "tool_calls")
        call: Final = next((entry for entry in calls if read_field(entry, "index") == window), None)
        if call is None:
            write_field(delta, "tool_calls", [*calls, *continuation_delta(window, text)])
        else:
            _extend(read_field(call, "function"), "arguments", text)


def _single_choice_copy(chunk: object, index: int) -> object:
    copied: Final = detached(chunk)
    choices: Final = read_list(copied, "choices")
    choice: Final = next((entry for entry in choices if choice_index(entry) == index), choices[0])
    write_field(choice, "index", index)
    write_field(choice, "finish_reason", None)
    if read_field(choice, "delta") is None:
        write_field(choice, "text", "")
    else:
        write_field(choice, "delta", Delta())
    write_field(copied, "choices", [choice])
    if hasattr(copied, "usage"):
        delattr(copied, "usage")
    return copied


class _StreamRestorer:
    """Restores one streamed answer, holding back only an unfinished label per text, tool call, and choice."""

    def __init__(self, values: Mapping[str, str], json_reply: bool) -> None:
        arguments_step: Final = functools.partial(_step, _json_escaped(values))
        text_step: Final = arguments_step if json_reply else functools.partial(_step, values)
        self._text_step: Final = text_step
        self._arguments_step: Final = arguments_step
        self._sse: Final = AnthropicSSERestorer(text_step, arguments_step)
        self._events: Final = ResponsesStreamRestorer(
            text_step, functools.partial(_restore_all, values), arguments_step
        )
        self._carries: Final[dict[CarryKey, tuple[str, StreamStep]]] = {}  # mutable-ok: windows advance per chunk
        self._last: object = None

    async def feed(self, chunk: object) -> Sequence[object]:
        if isinstance(chunk, (bytes, str)):
            return await self._sse.feed(chunk)
        if responses_event_type(chunk) is not None:
            return await self._events.restore(detached(chunk))
        restored: Final = detached(chunk)
        for choice in read_list(restored, "choices"):
            await self._restore_choice(choice)
        if read_list(restored, "choices"):
            self._last = restored
        return (restored,)

    async def finish(self) -> Sequence[object]:
        native: Final = (*await self._sse.finish(), *await self._events.finish())
        held: Final = tuple(sorted((key for key, (carry, _) in self._carries.items() if carry), key=carry_sort_key))
        trailing: Final = tuple([await self._trailing(index) for index in dict.fromkeys(key[0] for key in held)])
        return (*native, *trailing)

    async def _trailing(self, index: int) -> object:
        chunk: Final = _single_choice_copy(self._last, index)
        await self._flush(read_list(chunk, "choices")[0])
        return chunk

    def _windows(self, choice: object) -> Iterator[tuple[CarryKey, object, str, StreamStep]]:
        index: Final = choice_index(choice)
        delta: Final = read_field(choice, "delta")
        if delta is None:
            yield (index, None), choice, "text", self._text_step
            return
        yield (index, None), delta, "content", self._text_step
        yield (index, _REFUSAL_WINDOW), delta, "refusal", self._text_step
        function_call: Final = read_field(delta, "function_call")
        yield (index, _FUNCTION_CALL_WINDOW), function_call, "arguments", self._arguments_step
        for call in read_list(delta, "tool_calls"):
            position = read_field(call, "index")
            if isinstance(position, int):
                yield (index, position), read_field(call, "function"), "arguments", self._arguments_step

    async def _restore_choice(self, choice: object) -> None:
        for key, holder, name, step in self._windows(choice):
            text = read_field(holder, name)
            if not isinstance(text, str) or not text:
                continue
            emitted, carry = await step(text, self._carries.get(key, ("", step))[0], False)
            self._carries[key] = (carry, step)
            write_field(holder, name, emitted)
        if read_field(choice, "finish_reason"):
            await self._flush(choice)

    async def _flush(self, choice: object) -> None:
        index: Final = choice_index(choice)
        for key in sorted((key for key in self._carries if key[0] == index), key=carry_sort_key):
            carry, step = self._carries.pop(key)
            if carry:
                text, _ = await step("", carry, True)
                _append(choice, key[1], text)


class OpamiProtectGuardrail(CustomGuardrail):
    """Replaces private details with labels before the model is called and restores them in the answer.

    Only texts are sent to the Opami Protect API. The label table of a request stays in this
    process until its answer is restored.
    """

    use_native_lifecycle_hooks: ClassVar[bool] = True

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str | None = None,
        opami_model: str | None = None,
        async_handler: AsyncHTTPHandler | None = None,
        call_slots: asyncio.Semaphore | None = None,
        tables: InMemoryCache | None = None,
        sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
        guardrail_name: str = GUARDRAIL_NAME,
        event_hook: GuardrailEventHooks | list[GuardrailEventHooks] | Mode | None = None,  # mutable-ok: parent's type
        default_on: bool = False,
        timeout: float | None = None,
    ) -> None:
        key: Final = api_key or os.environ.get("OPAMI_API_KEY")
        if not key:
            raise ValueError("Opami Protect needs an API key. Set `api_key` or the OPAMI_API_KEY environment variable.")
        self.api_key: Final = key
        self.api_base: Final = (api_base or os.environ.get("OPAMI_BASE_URL") or _DEFAULT_API_BASE).rstrip("/")
        self.opami_model: Final = opami_model or _DEFAULT_MODEL
        self.async_handler: Final = async_handler or get_async_httpx_client(
            llm_provider=httpxSpecialProvider.GuardrailCallback
        )
        self._call_slots: Final = call_slots or _CALL_SLOTS
        self._tables: Final = tables or InMemoryCache(max_size_in_memory=_MAX_TABLES, default_ttl=_TABLE_TTL_SECONDS)
        self._sleep: Final = sleep
        super().__init__(  # pyright: ignore[reportUnknownMemberType]  # the parent takes untyped kwargs
            guardrail_name=guardrail_name,
            supported_event_hooks=self.get_supported_event_hooks(),
            event_hook=event_hook,
            default_on=default_on,
            timeout=timeout,
        )

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:  # mutable-ok: parent's signature
        return [GuardrailEventHooks.pre_call, GuardrailEventHooks.post_call]

    @staticmethod
    def get_config_model() -> type["OpamiProtectConfigModel"]:
        from litellm.types.proxy.guardrails.guardrail_hooks.opami_protect import OpamiProtectConfigModel

        return OpamiProtectConfigModel

    def _runs(self, data: MutableRequest, event: GuardrailEventHooks) -> bool:
        return self.should_run_guardrail(data=data, event_type=event) is True  # pyright: ignore[reportUnknownMemberType]  # takes the untyped request dict

    def _refusal(self, reason: str) -> GuardrailRaisedException:
        verbose_proxy_logger.warning("Opami Protect refused a request: %s", reason)
        return GuardrailRaisedException(
            guardrail_name=self.guardrail_name,
            message=f"Opami Protect: {reason}, so the request was not sent to the model.",
        )

    async def _post(self, body: Mapping[str, object], seconds: float) -> httpx.Response:
        while True:
            try:
                async with self._call_slots:
                    return await self.async_handler.post(
                        url=f"{self.api_base}/v1/detect",
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        json=body,
                        timeout=httpx.Timeout(seconds, connect=min(_CONNECT_TIMEOUT_SECONDS, seconds)),
                    )
            except httpx.HTTPStatusError as error:
                if error.response.status_code != 429:
                    raise
                asked: object = error.response.headers.get("Retry-After", "1")  # pyright: ignore[reportAny]  # httpx header
                await self._sleep(min(_SECONDS.validate_python(asked), _MAX_RETRY_WAIT_SECONDS))

    async def _detect(self, text: str, table: _Table, seconds: float) -> tuple[str, _Table]:
        sent: Final = table.model_copy(update={"entries": tuple(map(_sendable, table.entries))})
        response: Final = await self._post(
            {
                "model": self.opami_model,
                "text": text,
                "output": "placeholders",
                "labels": sent.model_dump(mode="json", exclude_none=True),
            },
            seconds,
        )
        answer: Final = _Detected.model_validate_json(response.content)
        known: Final = frozenset((entry.placeholder, entry.text) for entry in sent.entries)
        added: Final = tuple(entry for entry in answer.labels.entries if (entry.placeholder, entry.text) not in known)
        return answer.placeholder_text, _Table(language=answer.labels.language, entries=(*table.entries, *added))

    async def _detect_batch(self, batch: Sequence[str], table: _Table, seconds: float) -> tuple[Sequence[str], _Table]:
        if len(batch) > 1:
            joined, joined_table = await self._detect(SEPARATOR.join(batch), table, seconds)
            parts: Final = tuple(joined.split(SEPARATOR))
            if len(parts) == len(batch):
                return parts, joined_table
        hidden: Final[list[str]] = []  # mutable-ok: one result per piece, in order
        carried = table  # rebind-ok: each call extends the table of the one before
        for piece in batch:
            text, carried = await self._detect(piece, carried, seconds) if piece.strip() else (piece, carried)
            hidden.append(text)
        return tuple(hidden), carried

    async def _detect_all(
        self, texts: Sequence[str], typed: Sequence[str], seconds: float
    ) -> tuple[Sequence[str], Mapping[str, str]]:
        pieces: Final = tuple(_numbered_pieces(texts))
        table = _Table(  # rebind-ok: carried from one call to the next
            entries=tuple(_Entry(placeholder=label, text=label) for label in typed)
        )
        hidden: Final[list[str]] = []  # mutable-ok: one result per piece, in order
        for batch in _batches(tuple(piece for _, piece in pieces)):
            parts, table = await self._detect_batch(batch, table, seconds)
            hidden.extend(parts)
        owned: Final = itertools.groupby(zip(pieces, hidden), key=lambda pair: pair[0][0])
        joined: Final = tuple("".join(part for _, part in group) for _, group in owned)
        return joined, MappingProxyType({entry.placeholder: entry.text for entry in reversed(table.entries)})

    async def _detect_within_time(self, texts: Sequence[str]) -> tuple[Sequence[str], Mapping[str, str]]:
        typed: Final = tuple(dict.fromkeys(itertools.chain.from_iterable(map(_LABEL.findall, texts))))
        seconds: Final = self.timeout if isinstance(self.timeout, (int, float)) else _DEFAULT_TIMEOUT_SECONDS
        try:
            return await asyncio.wait_for(self._detect_all(texts, typed, seconds), seconds)
        except httpx.HTTPStatusError as error:
            raise self._refusal(f"the API answered with status {error.response.status_code}") from None
        except (asyncio.TimeoutError, litellm.Timeout, httpx.TimeoutException):
            raise self._refusal("the API stayed busy or did not answer in time") from None
        except Exception:  # noqa: BLE001  # fail closed: any other failure must refuse the request
            raise self._refusal("the API could not be reached or its answer could not be read") from None

    def _locate(self, data: MutableRequest, key_hash: str | None) -> tuple[Sequence[Slot], Sequence[Slot]]:
        if key_hash is not None:
            del data["user"]  # rebind-ok: put back below
        try:
            visible, privileged = locate_request_texts(data)
        except RequestTooDeep:
            raise self._refusal("the request nests text too deep to check") from None
        finally:
            if key_hash is not None:
                data["user"] = key_hash  # rebind-ok: put back as it was
        return (*visible, *_history_refusals(data)), privileged

    async def _hide(self, data: MutableRequest, user_api_key_dict: UserAPIKeyAuth) -> Mapping[str, str]:
        key_hash: Final = _stamped_user(data, user_api_key_dict)
        try:
            return await self._hide_texts(data, key_hash)
        except BaseException:
            _withhold(data, key_hash)
            raise

    async def _hide_texts(self, data: MutableRequest, key_hash: str | None) -> Mapping[str, str]:
        """Writes the labelled texts into `data` and returns what may be restored in the answer."""
        visible, privileged = self._locate(data, key_hash)
        slots: Final = (*privileged, *visible)
        if not slots:
            return MappingProxyType({})
        texts: Final = tuple(_readable(text) for text, _ in slots)
        replaced, values = await self._detect_within_time(texts)
        checked: Final = tuple(map(self._checked, texts, replaced))
        for (_, write), text, replacement in zip(slots, texts, checked):
            if replacement != text:
                write(replacement)
        _update_logged_copies(data)
        shown: Final = SEPARATOR.join(checked[len(privileged) :])
        plain: Final = SEPARATOR.join(text for text in texts if not _is_json_document(text))
        return MappingProxyType(
            {label: _unescaped(value, plain) for label, value in values.items() if label != value and label in shown}
        )

    def _checked(self, original: str, replacement: str) -> str:
        if replacement == original or not _is_json_document(original):
            return replacement
        repaired: Final = _quote_bare_labels(replacement)
        if not _is_json_document(repaired):
            raise self._refusal("hiding a value would break a JSON text")
        return repaired

    def _table(self, data: Mapping[str, object]) -> Mapping[str, str] | None:
        metadata: Final = as_object(data.get("litellm_metadata"))
        ref: Final = metadata.get(_REF_KEY) if metadata else None
        if not isinstance(ref, str):
            return None
        found: Final[object] = self._tables.get_cache(ref)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # untyped cache
        return found.values if isinstance(found, _Issued) else None

    def _drop_ref(self, data: Mapping[str, object]) -> object:
        metadata: Final = as_object(data.get("litellm_metadata"))
        return metadata.pop(_REF_KEY, None) if metadata else None

    def _forget(self, data: Mapping[str, object]) -> None:
        ref: Final = self._drop_ref(data)
        if isinstance(ref, str):
            self._tables.delete_cache(ref)

    @log_guardrail_information
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: "DualCache",
        data: MutableRequest,
        call_type: str,
    ) -> MutableRequest:
        if not self._runs(data, GuardrailEventHooks.pre_call):
            return data
        self._drop_ref(data)
        values: Final = await self._hide(data, user_api_key_dict)
        if values and self._runs(data, GuardrailEventHooks.post_call):
            ref: Final = uuid.uuid4().hex
            self._tables.set_cache(ref, _Issued(values))  # pyright: ignore[reportUnknownMemberType]  # untyped cache
            metadata: Final = data.setdefault("litellm_metadata", {})
            if isinstance(metadata, dict):
                metadata[_REF_KEY] = ref
        return data

    async def async_post_call_success_hook(
        self,
        data: MutableRequest,
        user_api_key_dict: UserAPIKeyAuth,
        response: object,
    ) -> object:
        if not self._runs(data, GuardrailEventHooks.post_call):
            return response
        values: Final = self._table(data)
        if values is None:
            return response
        reply: Final = detached(response)
        for text, write in _reply_slots(reply):
            write(_restore_any(text, values))
        self._forget(data)
        return reply

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        response: AsyncIterable[object],
        request_data: MutableRequest,
    ) -> AsyncGenerator[object, None]:
        runs: Final = self._runs(request_data, GuardrailEventHooks.post_call)
        values: Final = self._table(request_data) if runs else None
        if values is None:
            async for chunk in response:
                yield chunk
            return
        restorer: Final = _StreamRestorer(values, _expects_json(request_data))
        try:
            async for chunk in response:
                for item in await restorer.feed(chunk):
                    yield item
            for item in await restorer.finish():
                yield item
        finally:
            self._forget(request_data)

    async def async_post_call_failure_hook(
        self,
        request_data: MutableRequest,
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        self._forget(request_data)

    async def async_post_call_success_deployment_hook(
        self,
        request_data: MutableRequest,
        response: LLMResponseTypes,
        call_type: CallTypes | None,
    ) -> None:
        # LiteLLM caches what this hook returns, so restoring here would cache one caller's values for the next.
        return None
