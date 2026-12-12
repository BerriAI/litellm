import asyncio
import hmac
import json
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from enum import Enum
from itertools import accumulate
from threading import BoundedSemaphore
from typing import Final, TypeAlias

from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_logger
from litellm.constants import (
    LOGGING_WORKER_CONCURRENCY,
    PREFIX_BLOCK_HASHES_BLOCK_SIZE,
    PREFIX_BLOCK_HASHES_MAX_CHARS,
    REDACTED_BY_LITELLM,
    TOKEN_COUNTER_MAX_CONCURRENT_COUNTS,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.initialize_dynamic_callback_params import initialize_standard_callback_dynamic_params
from litellm.litellm_core_utils.logging_worker import optional_callback_budget
from litellm.litellm_core_utils.redact_messages import (
    should_redact_message_logging,  # pyright: ignore[reportUnknownVariableType]  # legacy helper accepts an untyped dict
)
from litellm.types.utils import ModelResponseStream
from litellm.utils import (
    encode,  # pyright: ignore[reportUnknownVariableType]  # tokenizer SDKs have partial return types
)

_TOKEN_IDS: Final = TypeAdapter(tuple[int, ...])
_ITEMS: Final = TypeAdapter(tuple[object, ...])
_CHAT_CALL_TYPES: Final = frozenset(("completion", "acompletion"))
_RENDER_OVERRIDES: Final = frozenset(
    (
        "add_generation_prompt",
        "add_special_tokens",
        "chat_template",
        "chat_template_content_format",
        "chat_template_kwargs",
        "continue_final_message",
        "documents",
        "mm_processor_kwargs",
        "tokenization_kwargs",
        "tokenizer_kwargs",
        "tool_choice",
        "truncate_prompt_tokens",
    )
)
_PREFIX_HASH_EXECUTOR: Final = ThreadPoolExecutor(
    max_workers=TOKEN_COUNTER_MAX_CONCURRENT_COUNTS,
    thread_name_prefix="prefix_block_hash",
)
_HASH_LOGGING_CAPACITY: Final = max(1, LOGGING_WORKER_CONCURRENCY * 3 // 4)
_HASH_JOB_CAPACITY: Final = min(TOKEN_COUNTER_MAX_CONCURRENT_COUNTS * 3, _HASH_LOGGING_CAPACITY)
_DEFAULT_ADMISSION: Final = BoundedSemaphore(_HASH_JOB_CAPACITY)
_ADMISSION_WAITERS: Final = BoundedSemaphore(_HASH_LOGGING_CAPACITY - _HASH_JOB_CAPACITY)
_ADMISSION_RETRY_SECONDS: Final = 0.025
_MAX_HASH_CALLBACK_SECONDS: Final = 10.0
_HASH_METADATA_KEYS: Final = frozenset(("prefix_block_hashes", "prefix_block_hashes_status"))


class _HashStatus(str, Enum):
    QUEUE_FULL = "queue_full"
    DEADLINE_EXCEEDED = "deadline_exceeded"


ChatTokenizer: TypeAlias = Callable[[str, Sequence[Mapping[str, object]], object], tuple[int, ...] | None]


@dataclass(frozen=True, slots=True)
class _HashResult:
    ids: tuple[str, ...]
    model_tokenized: bool


def _secret() -> str | None:
    return os.getenv("LITELLM_PREFIX_BLOCK_HASHES_SECRET")


def _text(content: object) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: Final = tuple(as_str_mapping(part) or {} for part in _ITEMS.validate_python(content))
    return "".join(str(part.get("text", "")) for part in parts if part.get("type") == "text")


def _message_text(message: object) -> str:
    fields: Final = as_str_mapping(message) or {}
    tool_fields: Final = {key: fields[key] for key in ("tool_calls", "tool_call_id", "name") if key in fields}
    tool_text: Final = json.dumps(tool_fields, sort_keys=True, separators=(",", ":")) if tool_fields else ""
    return f"\n{fields.get('role', '')}\n{_text(fields.get('content'))}{tool_text}"


def _encode_prompt(model: str, prompt: str) -> tuple[int, ...]:
    return _TOKEN_IDS.validate_python(encode(model=model, text=prompt))


def _encode_and_hash(
    tokenizer: Callable[[str, str], tuple[int, ...]], model: str, prompt: str, key: str
) -> tuple[str, ...]:
    return _hash_ids(tokenizer(model, prompt), key)


def _serialize_tokenize_and_hash(
    tokenizer: Callable[[str, str], tuple[int, ...]],
    chat_tokenizer: ChatTokenizer | None,
    *,
    model: str,
    fallback_model: str,
    messages: Sequence[object],
    tools: object,
    key: str,
) -> _HashResult | None:
    prompt: Final = _prompt_from_messages(messages, tools)
    if prompt is None:
        return None
    if chat_tokenizer is not None:
        frames: Final = tuple(as_str_mapping(message) or {} for message in messages)
        try:
            token_ids: Final = chat_tokenizer(model, frames, tools)
        except Exception as error:  # noqa: BLE001  # an optional model tokenizer must not disable the proxy fallback
            verbose_logger.debug("Model prefix tokenizer failed: %s", type(error).__name__)
        else:
            if token_ids is not None:
                return _HashResult(_hash_ids(token_ids, key), True)
    return _HashResult(_encode_and_hash(tokenizer, fallback_model, prompt, key), False)


def _consume_future_exception(completed: asyncio.Future[_HashResult | None]) -> None:
    if not completed.cancelled():
        completed.exception()


def _hash_ids(tokens: tuple[int, ...], key: str) -> tuple[str, ...]:
    blocks: Final = (
        _TOKEN_IDS.dump_json(tokens[offset : offset + PREFIX_BLOCK_HASHES_BLOCK_SIZE])
        for offset in range(0, len(tokens), PREFIX_BLOCK_HASHES_BLOCK_SIZE)
    )
    key_bytes: Final = key.encode()
    digests: Final = accumulate(
        blocks, lambda previous, block: hmac.digest(key_bytes, previous + block, "sha256"), initial=b""
    )
    return tuple(digest.hex()[:16] for digest in digests if digest)


def _prompt_from_messages(messages: Sequence[object], tools: object) -> str | None:
    tools_text: Final = json.dumps(tools, sort_keys=True, separators=(",", ":")) if tools else ""
    prompt: Final = tools_text + "".join(_message_text(message) for message in _ITEMS.validate_python(messages))
    if len(prompt) > PREFIX_BLOCK_HASHES_MAX_CHARS:
        verbose_logger.debug("Prefix block hashing skipped because the prompt exceeds its size budget")
        return None
    return prompt


def _messages_unredacted(value: object) -> Sequence[object] | None:
    messages: Final = as_object_list(value)
    if not messages:
        return None
    if any((as_str_mapping(message) or {}).get("content") == REDACTED_BY_LITELLM for message in messages):
        return None
    return messages


def _exceeds_text_budget(messages: Sequence[object]) -> bool:
    # Reject prompts whose text alone is too large without building a second copy.
    # The executor still checks the exact size including serialized tool data.
    remaining = PREFIX_BLOCK_HASHES_MAX_CHARS  # rebind-ok: count down the remaining character budget
    for message in messages:
        fields = as_str_mapping(message) or {}
        role = fields.get("role")
        content = fields.get("content")
        remaining -= 2 + (len(role) if isinstance(role, str) else 0)
        if isinstance(content, str):
            remaining -= len(content)
        else:
            for part in as_object_list(content) or ():
                values = as_str_mapping(part) or {}
                part_text = values.get("text")
                if values.get("type") == "text" and isinstance(part_text, str):
                    remaining -= len(part_text)
                    if remaining < 0:
                        return True
        if remaining < 0:
            return True
    return False


def _tools_from_logging_kwargs(kwargs: Mapping[str, object]) -> object:
    tools: Final = kwargs.get("tools")
    if tools is not None:
        return tools
    optional_params: Final = as_str_mapping(kwargs.get("optional_params")) or {}
    return optional_params.get("tools")


def _proxy_request_body(params: Mapping[str, object]) -> Mapping[str, object]:
    proxy_request: Final = as_str_mapping(params.get("proxy_server_request")) or {}
    return as_str_mapping(proxy_request.get("body")) or {}


def _has_render_overrides(kwargs: Mapping[str, object], params: Mapping[str, object]) -> bool:
    optional: Final = as_str_mapping(kwargs.get("optional_params")) or {}
    sources: Final = (kwargs, params, optional, _proxy_request_body(params))
    extras: Final = tuple(as_str_mapping(source.get("extra_body")) or {} for source in sources)
    return any(not _RENDER_OVERRIDES.isdisjoint(source) for source in (*sources, *extras))


def _is_final_stream_success(kwargs: Mapping[str, object], result: object) -> bool:
    if kwargs.get("stream") is not True:
        return True
    if kwargs.get("async_complete_streaming_response") is not None:
        return True
    if kwargs.get("complete_streaming_response") is not None:
        return True
    return not isinstance(result, ModelResponseStream)


async def _wait_for_hash_admission(admission: BoundedSemaphore, deadline: float) -> _HashStatus | None:
    loop: Final = asyncio.get_running_loop()
    if deadline <= loop.time():
        return _HashStatus.DEADLINE_EXCEEDED
    if admission.acquire(blocking=False):
        return None
    if not _ADMISSION_WAITERS.acquire(blocking=False):
        return _HashStatus.QUEUE_FULL
    try:
        while (remaining := deadline - loop.time()) > 0:
            if admission.acquire(blocking=False):
                return None
            await asyncio.sleep(min(_ADMISSION_RETRY_SECONDS, remaining))
        return _HashStatus.DEADLINE_EXCEEDED
    finally:
        _ADMISSION_WAITERS.release()


async def _hash_prefix(
    admission: BoundedSemaphore,
    tokenizer: Callable[[str, str], tuple[int, ...]],
    chat_tokenizer: ChatTokenizer | None,
    *,
    model: str,
    fallback_model: str,
    messages: Sequence[object],
    tools: object,
    key: str,
) -> _HashResult | _HashStatus | None:
    if _exceeds_text_budget(messages):
        verbose_logger.debug("Prefix block hashing skipped because the prompt exceeds its size budget")
        return None
    loop: Final = asyncio.get_running_loop()
    deadline: Final = loop.time() + optional_callback_budget(_MAX_HASH_CALLBACK_SECONDS, fraction=0.5)
    pressure: Final = await _wait_for_hash_admission(admission, deadline)
    if pressure is not None:
        return pressure
    if deadline <= loop.time():
        admission.release()
        return _HashStatus.DEADLINE_EXCEEDED
    try:
        concurrent_future: Final = _PREFIX_HASH_EXECUTOR.submit(
            copy_context().run,
            _serialize_tokenize_and_hash,
            tokenizer,
            chat_tokenizer,
            model=model,
            fallback_model=fallback_model,
            messages=messages,
            tools=tools,
            key=key,
        )
    except Exception:
        admission.release()
        raise
    concurrent_future.add_done_callback(lambda completed: admission.release())
    future: Final = asyncio.wrap_future(concurrent_future)
    future.add_done_callback(_consume_future_exception)
    completed, _ = await asyncio.wait((future,), timeout=max(0.0, deadline - loop.time()))
    return future.result() if completed else _HashStatus.DEADLINE_EXCEEDED


def _metadata_buckets(litellm_params: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(
        bucket for bucket in ("litellm_metadata", "metadata") if isinstance(litellm_params.get(bucket), Mapping)
    ) or ("metadata",)


def _should_skip_for_redaction(kwargs: Mapping[str, object], litellm_params: Mapping[str, object]) -> bool:
    dynamic_params: Final = kwargs.get("standard_callback_dynamic_params")
    return should_redact_message_logging(
        {
            "litellm_params": dict(litellm_params),
            "standard_callback_dynamic_params": (
                dynamic_params
                if isinstance(dynamic_params, Mapping)
                else initialize_standard_callback_dynamic_params(dict(litellm_params))
            ),
        }
    )


def _metadata_with_hash_result(value: object, outcome: Mapping[str, object]) -> Mapping[str, object]:
    metadata: Final = as_str_mapping(value) or {}
    spend_metadata: Final = as_str_mapping(metadata.get("spend_logs_metadata"))
    if spend_metadata is None and not outcome:
        return metadata
    retained: Final = {key: item for key, item in (spend_metadata or {}).items() if key not in _HASH_METADATA_KEYS}
    return {**metadata, "spend_logs_metadata": {**retained, **outcome}}


def _hash_outcome(result: _HashResult | _HashStatus, *, report_source: bool) -> Mapping[str, object]:
    if isinstance(result, _HashStatus):
        return {"prefix_block_hashes_status": result.value}
    return {
        "prefix_block_hashes": {
            "block_size": PREFIX_BLOCK_HASHES_BLOCK_SIZE,
            "hash_ids": result.ids,
            **({"tokenizer_source": ("model" if result.model_tokenized else "proxy")} if report_source else {}),
        }
    }


def _with_prefix_hash_result(
    litellm_params: Mapping[str, object], outcome: Mapping[str, object]
) -> Mapping[str, object]:
    return {
        **litellm_params,
        **{
            bucket: _metadata_with_hash_result(litellm_params.get(bucket), outcome)
            for bucket in _metadata_buckets(litellm_params)
        },
    }


def _logging_payload_with_hash_result(
    kwargs: Mapping[str, object], outcome: Mapping[str, object]
) -> Mapping[str, object]:
    payload: Final = as_str_mapping(kwargs.get("standard_logging_object"))
    if payload is None:
        return {}
    return {
        "standard_logging_object": {**payload, "metadata": _metadata_with_hash_result(payload.get("metadata"), outcome)}
    }


class PrefixBlockHashes(CustomLogger):
    def __init__(
        self,
        tokenizer: Callable[[str, str], tuple[int, ...]] = _encode_prompt,
        secret: Callable[[], str | None] = _secret,
        hash_jobs: BoundedSemaphore | None = None,
        *,
        chat_tokenizer: ChatTokenizer | None = None,
    ) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]  # legacy base accepts untyped optional kwargs
        self._tokenizer: Final = tokenizer
        self._chat_tokenizer: Final = chat_tokenizer
        self._secret: Final = secret
        self._admission: Final = hash_jobs if hash_jobs is not None else _DEFAULT_ADMISSION

    async def async_logging_hook(
        self,
        kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
        result: object,
        call_type: str,
    ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
        litellm_params: Final = as_str_mapping(kwargs.get("litellm_params"))
        if litellm_params is None or call_type not in _CHAT_CALL_TYPES:
            return kwargs, result
        if litellm_params.get("no-log") is True and not litellm.global_disable_no_log_param:
            return kwargs, result
        if not _is_final_stream_success(kwargs, result):
            return kwargs, result
        messages: Final = _messages_unredacted(kwargs.get("messages"))
        if messages is None:
            return kwargs, result
        try:
            if _should_skip_for_redaction(kwargs, litellm_params):
                verbose_logger.debug("Prefix block hashing skipped because message logging is redacted")
                return kwargs, result
            key: Final = self._secret()
            if not key:
                verbose_logger.debug("Prefix block hashing skipped because no dedicated secret is configured")
                return kwargs, result
            logged_model: Final = kwargs.get("model")
            model: Final = logged_model if isinstance(logged_model, str) else ""
            requested_model: Final = _proxy_request_body(litellm_params).get("model")
            chat_tokenizer: Final = (
                self._chat_tokenizer
                if self._chat_tokenizer is not None and not _has_render_overrides(kwargs, litellm_params)
                else None
            )
            hash_result: Final = await _hash_prefix(
                self._admission,
                self._tokenizer,
                chat_tokenizer,
                model=model,
                fallback_model=requested_model if isinstance(requested_model, str) else model,
                messages=messages,
                tools=_tools_from_logging_kwargs(kwargs),
                key=key,
            )
            if hash_result is None:
                return kwargs, result
        except Exception as error:  # noqa: BLE001  # optional observability must never fail a request
            verbose_logger.debug("Prefix block hashing skipped: %s", type(error).__name__)
            return kwargs, result
        outcome: Final = _hash_outcome(hash_result, report_source=self._chat_tokenizer is not None)
        return {
            **kwargs,
            "litellm_params": _with_prefix_hash_result(litellm_params, outcome),
            **_logging_payload_with_hash_result(kwargs, outcome if isinstance(hash_result, _HashResult) else {}),
        }, result

    def reads_messages_before_masking(self, call_type: str) -> bool:
        return call_type in _CHAT_CALL_TYPES and bool(self._secret())
