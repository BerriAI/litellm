#### What this tests ####
#    This tests litellm.token_counter.token_counter() function
import asyncio
import base64
import copy
import importlib
import io
import json
import struct
import sys
import threading
import time
import wave
import zlib
from bisect import bisect_left
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence, Set
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import AbstractContextManager, nullcontext, suppress
from dataclasses import dataclass
from functools import partial
from itertools import accumulate, chain
from queue import SimpleQueue
from typing import Final, Literal, cast
from unittest.mock import AsyncMock, MagicMock, patch, sentinel

import anyio.to_thread
import httpx
import pytest
import tiktoken
from PIL import Image
from tokenizers import Tokenizer

import litellm
import litellm.constants
from litellm import decode, encode, get_modified_max_tokens
from litellm import token_counter as token_counter_old
from litellm.constants import (
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_WIDTH,
    GEMINI_HIGH_PDF_PAGE_TOKENS,
    GEMINI_PDF_PAGE_TOKENS,
    HUGGINGFACE_TOKENIZER_LOAD_RETRY_SECONDS,
    PDF_MAX_XOBJECT_DRAWS_PER_PAGE,
    TOKEN_COUNTER_MAX_CONCURRENT_COUNTS,
    TRUNCATED_BASE64_MARKER,
)
from litellm.google_genai.adapters.transformation import generate_content_body_to_completion
from litellm.litellm_core_utils.asyncify import asyncify
from litellm.litellm_core_utils.token_counter import (
    UTF8_BYTE_ENCODING,
    PdfCountBudgetExceeded,
    PdfDocumentPricing,
    TokenCountMemo,
    UnsupportedContentTypeError,
    _charge_pdf_work,
    _count_content_list,
    _encoding_count,
    _get_extrapolating_count_function,
    _get_tiktoken_count_function,
    _pdf_or_none,
    _resolve_exact_count,
    _stated_capability,
    calculate_img_tokens,
    count_pdf_file_tokens,
    deployment_input_tokens,
    estimate_image_tokens,
    estimate_media_block_tokens,
    get_image_dimensions,
    has_only_text_content,
    high_detail_image_token_upper_bound,
    inline_pdf_token_delta,
    inline_pdf_token_deltas,
    is_openai_model,
    messages_reach_token_count,
    offload_token_count,
    openai_tokenizer_encoding,
    pdf_count_budget,
    resize_image_high_res,
    shared_pdf_reads,
    split_embedding_input_tokens,
)
from litellm.litellm_core_utils.token_counter import token_counter as token_counter_new
from litellm.llms.anthropic.messages.adapters.transformation import LiteLLMAnthropicMessagesAdapter
from litellm.types.llms.openai import AllMessageValues, ChatCompletionToolParam
from litellm.types.utils import (
    ChatCompletionCustomToolCallPayload,
    ChatCompletionMessageCustomToolCall,
    ChatCompletionMessageToolCall,
    Function,
    SelectTokenizerResponse,
)
from tests.large_text import text
from tests.unit.litellm_core_utils.event_loop_lag import (
    assert_loop_stayed_free,
    timed_with_loop_lags,
    uncounted_text,
    warm_tokenizer,
)
from tests.unit.litellm_core_utils.handbuilt_pdf import pdf_base64 as _pdf_base64
from tests.unit.litellm_core_utils.messages_with_counts import (
    MESSAGES_TEXT,
    MESSAGES_WITH_IMAGES,
    MESSAGES_WITH_TOOLS,
)


def token_counter_both_assert_same(**args):
    new = token_counter_new(**args)
    old = token_counter_old(**args)
    assert new == old, f"New token counter {new} does not match old token counter {old}"
    return new


## Choose which token_counter the test will use.

# token_counter = token_counter_new
# token_counter = token_counter_old
token_counter = token_counter_both_assert_same


def test_token_counter_basic():
    assert (
        token_counter(
            model="claude-2",
            messages=[
                {
                    "role": "user",
                    "content": "This is a long message that definitely exceeds the token limit.",
                }
            ],
        )
        == 19
    )


def test_token_counter_large_repeated_text_is_encoded_in_bounded_chunks():
    text_length: Final = 1024 * 1024
    messages: Final = [{"role": "user", "content": [{"type": "text", "text": "A" * text_length}]}]

    with patch("litellm.litellm_core_utils.token_counter._encoding_count", wraps=_encoding_count) as encoding_count:
        tokens: Final = token_counter_new(model="us.anthropic.claude-sonnet-4-6", messages=messages)

    encoded_lengths: Final = tuple(len(call.args[1]) for call in encoding_count.call_args_list)
    assert tokens > 0
    assert sum(encoded_lengths) >= text_length
    assert max(encoded_lengths) <= litellm.constants.TIKTOKEN_ENCODE_MAX_CHUNK_SIZE_CHARS


@pytest.mark.parametrize(
    "text",
    [
        "Short text",
        "This is a normal message with punctuation, numbers, and a few words.",
    ],
)
def test_token_counter_short_text_matches_tiktoken(text):
    encoding = tiktoken.get_encoding("cl100k_base")
    expected = len(encoding.encode(text, disallowed_special=()))

    assert token_counter_new(model="us.anthropic.claude-sonnet-4-6", text=text) == expected


def test_token_counter_default_encoding_matches_cl100k():
    encoding: Final = tiktoken.get_encoding("cl100k_base")
    expected: Final = len(encoding.encode("hello world", disallowed_special=()))

    assert token_counter_new(model=None, text="hello world") == expected


def test_token_counter_counts_with_a_custom_openai_tokenizer_encoding():
    japanese: Final = "日本語のテキストを数えます。" * 50
    o200k: Final = tiktoken.get_encoding("o200k_base")
    assert len(o200k.encode(japanese)) != len(tiktoken.get_encoding("cl100k_base").encode(japanese))

    assert token_counter_new(custom_tokenizer={"type": "openai_tokenizer", "tokenizer": o200k}, text=japanese) == len(
        o200k.encode(japanese)
    )


@pytest.mark.parametrize("model", ["gpt-5.6-luna", "openai/gpt-5.6-luna", "azure/gpt-5.6-luna"])
def test_a_custom_openai_tokenizer_never_overrides_an_openai_models_own_encoding(model: str):
    japanese: Final = "日本語のテキストを数えます。" * 50
    own_encoding: Final = openai_tokenizer_encoding(model)
    other: Final = {"type": "openai_tokenizer", "tokenizer": tiktoken.get_encoding("cl100k_base")}
    assert len(own_encoding.encode(japanese)) != len(other["tokenizer"].encode(japanese))

    assert token_counter_new(model=model, custom_tokenizer=other, text=japanese) == token_counter_new(
        model=model, text=japanese
    )


def test_token_counter_text_over_chunk_boundary_stays_close_to_tiktoken():
    text = ("The quick brown fox jumps over the lazy dog. " * 30)[:1025]
    encoding = tiktoken.get_encoding("cl100k_base")
    expected = len(encoding.encode(text, disallowed_special=()))

    actual = token_counter_new(model="us.anthropic.claude-sonnet-4-6", text=text)

    assert abs(actual - expected) <= 4


@pytest.mark.parametrize(
    "configured",
    ["0", "-1", "-1024", "not-an-int", "", "   ", "999999999", "inf", "1e9"],
)
def test_invalid_chunk_size_config_stays_usable(monkeypatch, configured):
    """A misconfigured chunk size must not raise, count zero, or restore the quadratic encode cost."""
    monkeypatch.setenv("TIKTOKEN_ENCODE_CHUNK_SIZE_CHARS", configured)
    try:
        reloaded = importlib.reload(litellm.constants)
        chunk_size = reloaded.TIKTOKEN_ENCODE_CHUNK_SIZE_CHARS
        assert 1 <= chunk_size <= reloaded.TIKTOKEN_ENCODE_MAX_CHUNK_SIZE_CHARS

        encoding = tiktoken.get_encoding("cl100k_base")
        count_tokens = _get_tiktoken_count_function(
            lambda text: len(encoding.encode(text, disallowed_special=())),
            chunk_size=chunk_size,
        )
        assert count_tokens("The quick brown fox jumps over the lazy dog. " * 40) > 0
    finally:
        monkeypatch.delenv("TIKTOKEN_ENCODE_CHUNK_SIZE_CHARS")
        importlib.reload(litellm.constants)


def test_valid_chunk_size_config_is_honoured(monkeypatch):
    monkeypatch.setenv("TIKTOKEN_ENCODE_CHUNK_SIZE_CHARS", "2048")
    try:
        assert importlib.reload(litellm.constants).TIKTOKEN_ENCODE_CHUNK_SIZE_CHARS == 2048
    finally:
        monkeypatch.delenv("TIKTOKEN_ENCODE_CHUNK_SIZE_CHARS")
        importlib.reload(litellm.constants)


async def test_huggingface_count_in_a_worker_thread_leaves_the_event_loop_free():
    warm_tokenizer("claude-fable-5")

    tokens, took, lags = await timed_with_loop_lags(
        lambda: asyncify(token_counter_new)(model="claude-fable-5", text=uncounted_text())
    )

    assert tokens > 0
    assert_loop_stayed_free(took, lags)


@pytest.mark.parametrize("max_exact_chars", [64, 1_000, 2_500])
def test_count_above_the_cap_samples_the_whole_string_and_scales(max_exact_chars: int):
    count_exactly: Final = MagicMock(side_effect=lambda chunk: chunk.count("a") + len(chunk))
    front_heavy: Final = "a" * 1_000 + "b" * 4_000
    exact: Final = 1_000 + len(front_heavy)

    estimate: Final = _get_extrapolating_count_function(count_exactly, max_exact_chars=max_exact_chars)(front_heavy)

    assert abs(estimate - exact) <= exact // 100
    assert sum(len(call.args[0]) for call in count_exactly.call_args_list) <= max_exact_chars


def test_count_at_or_below_the_cap_is_exact():
    count_exactly: Final = MagicMock(side_effect=len)

    assert _get_extrapolating_count_function(count_exactly, max_exact_chars=5_000)("a" * 5_000) == 5_000
    assert count_exactly.call_args_list == [(("a" * 5_000,),)]


def test_the_utf8_byte_encoding_counts_every_byte_of_a_mixed_width_text_past_the_cap():
    max_exact_chars: Final = litellm.constants.TOKEN_COUNTER_MAX_EXACT_CHARS
    mixed_width: Final = "a" * max_exact_chars + "中" * 1_000 + "\ud800"

    counted: Final = token_counter_new(
        custom_tokenizer={"type": "openai_tokenizer", "tokenizer": UTF8_BYTE_ENCODING}, text=mixed_width
    )

    assert counted == len(mixed_width.encode(errors="surrogatepass"))


@pytest.mark.parametrize("max_exact_chars", [64, 1_000, 2_500])
def test_wide_characters_in_the_samples_do_not_lower_a_count_above_the_cap(max_exact_chars: int):
    sample_chars: Final = max_exact_chars // 16
    sample_spacing: Final = 40 * sample_chars
    block: Final = "\u3000" * sample_chars + "a" * (sample_spacing - sample_chars)
    text: Final = block * 15 + "\u3000" * sample_chars

    assert _get_extrapolating_count_function(len, max_exact_chars=max_exact_chars)(text) == len(text)


def test_a_count_above_the_cap_extrapolates_a_text_holding_a_lone_surrogate():
    text: Final = "a" * 1_000 + "\ud800" + "b" * 10

    assert _get_extrapolating_count_function(len, max_exact_chars=64)(text) == pytest.approx(len(text), rel=0.01)


class _SlowEncoder:
    def __init__(self) -> None:
        self._lock: Final = threading.Lock()
        self.in_flight = 0
        self.peak_in_flight = 0

    def encode_batch_fast(self, texts: list[str]) -> list[list[int]]:
        with self._lock:
            self.in_flight += 1
            self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        time.sleep(0.1)
        with self._lock:
            self.in_flight -= 1
        return [[0] * len(text) for text in texts]


@pytest.mark.asyncio
async def test_offloaded_counts_do_not_borrow_from_the_shared_thread_pool():
    encoder: Final = _SlowEncoder()
    count: Final = _resolve_exact_count(None, {"type": "huggingface_tokenizer", "tokenizer": encoder}).count
    shared_pool: Final = anyio.to_thread.current_default_thread_limiter()
    burst: Final = 2 * TOKEN_COUNTER_MAX_CONCURRENT_COUNTS

    async def shared_pool_borrowed_until_done(counting: asyncio.Future[list[int]]) -> tuple[int, ...]:
        if counting.done():
            return ()
        await asyncio.sleep(0.01)
        return (shared_pool.borrowed_tokens, *await shared_pool_borrowed_until_done(counting))

    counting: Final = asyncio.ensure_future(asyncio.gather(*(offload_token_count(count)("abc") for _ in range(burst))))
    borrowed: Final = await shared_pool_borrowed_until_done(counting)

    assert await counting == [3] * burst
    assert len(borrowed) > 1 and max(borrowed) == 0
    assert 1 < encoder.peak_in_flight <= TOKEN_COUNTER_MAX_CONCURRENT_COUNTS


def _count_in_a_fresh_event_loop(text: str, result: Future[int]) -> None:
    def slow_count(counted: str) -> int:
        time.sleep(0.1)
        return len(counted)

    result.set_result(asyncio.run(offload_token_count(slow_count)(text)))


def test_offloaded_counts_finish_in_every_event_loop_that_shares_the_process():
    loops: Final = 2 * TOKEN_COUNTER_MAX_CONCURRENT_COUNTS
    results: Final = tuple(Future[int]() for _ in range(loops))
    threads: Final = tuple(
        threading.Thread(target=_count_in_a_fresh_event_loop, args=("a" * size, result), daemon=True)
        for size, result in enumerate(results, start=1)
    )
    for thread in threads:
        thread.start()

    _, pending = wait(results, timeout=5)

    assert not pending
    assert tuple(result.result() for result in results) == tuple(range(1, loops + 1))


@pytest.mark.parametrize(
    ("configured", "expected"),
    [("8", 8), ("0", 4), ("not-an-int", 4)],
)
def test_max_concurrent_counts_config_is_honoured(monkeypatch: pytest.MonkeyPatch, configured: str, expected: int):
    monkeypatch.setenv("TOKEN_COUNTER_MAX_CONCURRENT_COUNTS", configured)
    try:
        assert importlib.reload(litellm.constants).TOKEN_COUNTER_MAX_CONCURRENT_COUNTS == expected
    finally:
        monkeypatch.delenv("TOKEN_COUNTER_MAX_CONCURRENT_COUNTS")
        importlib.reload(litellm.constants)


def test_token_counter_applies_the_default_cap():
    max_exact_chars: Final = litellm.constants.TOKEN_COUNTER_MAX_EXACT_CHARS
    prose: Final = ("The quick brown fox jumps over the lazy dog. " * (max_exact_chars // 45 + 1))[:max_exact_chars]
    over_the_cap: Final = prose + "a" * 200_000
    exact: Final = _resolve_exact_count("gpt-5.6").count(over_the_cap)

    estimate: Final = token_counter_new(model="gpt-5.6", text=over_the_cap)

    assert estimate != exact
    assert abs(estimate - exact) <= exact // 100


@pytest.mark.parametrize(
    ("configured", "expected"),
    [("2048", 2048), ("0", 4_000_000), ("not-an-int", 4_000_000)],
)
def test_max_exact_chars_config_is_honoured(monkeypatch: pytest.MonkeyPatch, configured: str, expected: int):
    monkeypatch.setenv("TOKEN_COUNTER_MAX_EXACT_CHARS", configured)
    try:
        assert importlib.reload(litellm.constants).TOKEN_COUNTER_MAX_EXACT_CHARS == expected
    finally:
        monkeypatch.delenv("TOKEN_COUNTER_MAX_EXACT_CHARS")
        importlib.reload(litellm.constants)


def test_token_counter_with_prefix():
    messages = [
        {"role": "user", "content": "Who won the world cup in 2022?"},
        {"role": "assistant", "content": "Argentina", "prefix": True},
    ]
    tokens = token_counter(model="gpt-3.5-turbo", messages=messages)
    assert tokens == 22, f"Expected 22 tokens, got {tokens}"


def test_token_counter_normal_plus_function_calling():
    messages = [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "content1"},
        {"role": "assistant", "content": "content2"},
        {"role": "user", "content": "conten3"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_E0lOb1h6qtmflUyok4L06TgY",
                    "function": {
                        "arguments": '{"query":"search query","domain":"google.ca","gl":"ca","hl":"en"}',
                        "name": "SearchInternet",
                    },
                    "type": "function",
                }
            ],
        },
        {
            "tool_call_id": "call_E0lOb1h6qtmflUyok4L06TgY",
            "role": "tool",
            "name": "SearchInternet",
            "content": "tool content",
        },
    ]
    tokens = token_counter(model="gpt-3.5-turbo", messages=messages)
    assert tokens == 80


# test_token_counter_normal_plus_function_calling()


def _tool_turn(tool_call_id: str) -> list[AllMessageValues]:
    return [
        {"role": "user", "content": "What is the weather in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": tool_call_id,
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": tool_call_id, "content": "18C and sunny"},
    ]


def test_token_counter_counts_a_gemini_signed_tool_call_id_like_its_unsigned_id():
    signature: Final = base64.b64encode(bytes(range(256)) * 40).decode()
    plain_id: Final = "call_abc123_" + "weather" * 20

    unsigned: Final = token_counter_new(model="gpt-4o", messages=_tool_turn(plain_id))
    signed: Final = token_counter_new(model="gpt-4o", messages=_tool_turn(f"{plain_id}__thought__{signature}"))
    short_id: Final = token_counter_new(model="gpt-4o", messages=_tool_turn("call_abc123"))

    assert signed == unsigned
    assert unsigned > short_id


def test_token_counter_legacy_function_call_counts_arguments():
    """
    Regression for VERIA-492 (Token-counter function_call bypass).

    The legacy OpenAI assistant `function_call` field carries arbitrary text in
    `arguments`. Before the fix, `_count_messages` had no branch for
    `function_call` and fell through to the unsupported-key `continue`, so an
    assistant turn could smuggle unlimited text past `token_counter` and the
    proxy `/utils/token_counter` endpoint (and downstream pre-call budget /
    `get_modified_max_tokens` math). After the fix it must be counted the
    same as the equivalent `tool_calls` payload.
    """
    long_arg = "A" * 4000
    fc_messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": None,
            "function_call": {"name": "search", "arguments": long_arg},
        },
    ]
    tc_messages = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "search", "arguments": long_arg},
                }
            ],
        },
    ]
    fc_tokens = token_counter(model="gpt-3.5-turbo", messages=fc_messages)
    tc_tokens = token_counter(model="gpt-3.5-turbo", messages=tc_messages)
    assert fc_tokens == tc_tokens, (
        f"function_call arguments must count like tool_calls arguments; "
        f"got function_call={fc_tokens}, tool_calls={tc_tokens}"
    )
    assert fc_tokens > 500, f"4000-char arguments payload must contribute real tokens, got {fc_tokens}"


def _tool_call_turn(tool_call: object) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "run the code"},
        {"role": "assistant", "content": None, "tool_calls": [tool_call]},
        {"role": "tool", "tool_call_id": "call_1", "content": "done"},
    ]


_CUSTOM_CODE = "print('hello world from a custom tool')\n" * 50


@pytest.mark.parametrize(
    "custom_call",
    (
        {"id": "call_1", "type": "custom", "custom": {"name": "code_exec", "input": _CUSTOM_CODE}},
        {"id": "call_1", "type": "custom", "function": None, "custom": {"name": "code_exec", "input": _CUSTOM_CODE}},
        {"id": "call_1", "custom": {"name": "code_exec", "input": _CUSTOM_CODE}},
    ),
    ids=("typed", "sdk-shaped-null-function", "typeless"),
)
def test_token_counter_custom_tool_call_counts_input_like_function_arguments(custom_call: dict[str, object]):
    custom_tokens = token_counter(model="gpt-4o", messages=_tool_call_turn(custom_call))
    function_tokens = token_counter(
        model="gpt-4o",
        messages=_tool_call_turn(
            {"id": "call_1", "type": "function", "function": {"name": "code_exec", "arguments": _CUSTOM_CODE}}
        ),
    )

    assert custom_tokens == function_tokens, (
        f"custom tool call input must count like function arguments, got {custom_tokens} vs {function_tokens}"
    )
    assert custom_tokens > 300, f"custom tool call input must contribute real tokens, got {custom_tokens}"


_FUNCTION_CALL: Final = {"id": "call_1", "type": "function", "function": {"name": "code_exec", "arguments": _CUSTOM_CODE}}


@pytest.mark.parametrize(
    "call_with_function_payload",
    (
        {**_FUNCTION_CALL, "custom": {}},
        {"id": "call_1", "function": _FUNCTION_CALL["function"], "custom": {}},
        {"id": "call_1", "type": "custom", "function": _FUNCTION_CALL["function"], "custom": {"name": "code_exec"}},
    ),
    ids=("function-typed-stray-custom", "typeless-stray-custom", "custom-typed-with-function"),
)
def test_token_counter_tool_call_carrying_a_function_payload_counts_its_arguments(
    call_with_function_payload: dict[str, object],
):
    assert token_counter(model="gpt-4o", messages=_tool_call_turn(call_with_function_payload)) == token_counter(
        model="gpt-4o", messages=_tool_call_turn(_FUNCTION_CALL)
    )


@pytest.mark.parametrize(
    "text_call",
    (
        {"id": "call_1", "type": "function", "function": _CUSTOM_CODE},
        {"id": "call_1", "type": "custom", "custom": _CUSTOM_CODE},
    ),
    ids=("function", "custom"),
)
def test_token_counter_counts_a_plain_text_tool_call_payload_by_its_text(text_call: dict[str, object]):
    assert token_counter(model="gpt-4o", messages=_tool_call_turn(text_call)) == token_counter(
        model="gpt-4o", messages=_tool_call_turn(_FUNCTION_CALL)
    )


_CUSTOM_CALL: Final = {"id": "call_1", "type": "custom", "custom": {"name": "code_exec", "input": _CUSTOM_CODE}}


@pytest.mark.parametrize(
    "call_with_custom_input",
    (
        {**_CUSTOM_CALL, "function": {}},
        {**_CUSTOM_CALL, "type": "function"},
    ),
    ids=("custom-typed-empty-function", "function-typed-custom-only"),
)
def test_token_counter_counts_the_custom_input_of_a_call_whatever_else_it_carries(
    call_with_custom_input: dict[str, object],
):
    assert token_counter(model="gpt-4o", messages=_tool_call_turn(call_with_custom_input)) == token_counter(
        model="gpt-4o", messages=_tool_call_turn(_CUSTOM_CALL)
    )


def test_token_counter_counts_both_payloads_of_a_call_carrying_both():
    both, neither, custom_only, function_only = (
        token_counter(model="gpt-4o", messages=_tool_call_turn(call))
        for call in (
            {**_CUSTOM_CALL, "function": _FUNCTION_CALL["function"]},
            {**_FUNCTION_CALL, "function": {"name": "code_exec", "arguments": ""}},
            _CUSTOM_CALL,
            _FUNCTION_CALL,
        )
    )

    assert both - neither == (custom_only - neither) + (function_only - neither)


@pytest.mark.parametrize(
    ("sdk_call", "dict_call"),
    (
        (
            ChatCompletionMessageToolCall(
                id="call_1", type="function", function=Function(name="code_exec", arguments=_CUSTOM_CODE)
            ),
            {"id": "call_1", "type": "function", "function": {"name": "code_exec", "arguments": _CUSTOM_CODE}},
        ),
        (
            ChatCompletionMessageCustomToolCall(
                id="call_1", custom=ChatCompletionCustomToolCallPayload(name="code_exec", input=_CUSTOM_CODE)
            ),
            {"id": "call_1", "type": "custom", "custom": {"name": "code_exec", "input": _CUSTOM_CODE}},
        ),
        (
            {"id": "call_1", "type": "function", "function": Function(name="code_exec", arguments=_CUSTOM_CODE)},
            {"id": "call_1", "type": "function", "function": {"name": "code_exec", "arguments": _CUSTOM_CODE}},
        ),
    ),
    ids=("function", "custom", "dict-holding-function-object"),
)
def test_token_counter_counts_reused_sdk_tool_call_objects_like_their_dicts(
    sdk_call: object, dict_call: dict[str, object]
):
    sdk_tokens = token_counter(model="gpt-4o", messages=_tool_call_turn(sdk_call))

    assert sdk_tokens == token_counter(model="gpt-4o", messages=_tool_call_turn(dict_call))
    assert sdk_tokens > 300, f"a reused SDK tool call must contribute its payload tokens, got {sdk_tokens}"


@pytest.mark.parametrize(
    ("null_call", "empty_call"),
    (
        (
            {"id": "call_1", "type": "custom", "custom": None},
            {"id": "call_1", "type": "custom", "custom": {"name": "code_exec", "input": ""}},
        ),
        (
            {"id": "call_1", "type": "function", "function": None},
            {"id": "call_1", "type": "function", "function": {"name": "code_exec", "arguments": ""}},
        ),
    ),
    ids=("custom", "function"),
)
def test_token_counter_null_tool_call_payload_counts_as_empty_call(
    null_call: dict[str, object], empty_call: dict[str, object]
):
    assert token_counter(model="gpt-4o", messages=_tool_call_turn(null_call)) == token_counter(
        model="gpt-4o", messages=_tool_call_turn(empty_call)
    )


def test_token_counter_rejects_tool_call_without_function_or_custom_payload():
    with pytest.raises(ValueError, match="must contain a function or custom key"):
        token_counter(model="gpt-4o", messages=_tool_call_turn({"id": "call_1", "type": "function"}))


def test_token_counter_counts_custom_tool_definition_description_and_grammar():
    messages = [{"role": "user", "content": "run the code"}]
    grammar = "start: " + " | ".join(f'"command_{index}"' for index in range(100))

    def custom_tool(**fields: object) -> dict[str, object]:
        return {"type": "custom", "custom": {"name": "code_exec", **fields}}

    no_tools = token_counter(model="gpt-4o", messages=messages)
    bare = token_counter(model="gpt-4o", messages=messages, tools=[custom_tool()])
    described = token_counter(
        model="gpt-4o",
        messages=messages,
        tools=[
            custom_tool(
                description="Runs one shell command",
                format={"type": "grammar", "grammar": {"syntax": "lark", "definition": grammar}},
            )
        ],
    )

    assert bare > no_tools, f"a custom tool's name must count, got {bare} vs {no_tools} without tools"
    assert described - bare > 300, f"description and grammar must count, got {described} vs {bare} bare"


@pytest.mark.parametrize("type_field", ({"type": "function"}, {}), ids=("function-typed", "typeless"))
def test_token_counter_counts_a_flat_function_tool_with_a_stray_custom_key_like_without_it(
    type_field: dict[str, str],
) -> None:
    messages = [{"role": "user", "content": "run the code"}]
    flat_tool = {
        **type_field,
        "name": "code_exec",
        "description": "Runs one shell command",
        "parameters": {
            "type": "object",
            "properties": {f"arg_{index}": {"type": "string", "description": "A command flag"} for index in range(40)},
        },
    }

    assert token_counter(model="gpt-4o", messages=messages, tools=[{**flat_tool, "custom": {}}]) == token_counter(
        model="gpt-4o", messages=messages, tools=[flat_tool]
    )


def test_token_counter_counts_responses_shaped_custom_tool_like_the_chat_shape():
    messages = [{"role": "user", "content": "run the code"}]
    grammar = "start: " + " | ".join(f'"command_{index}"' for index in range(100))
    chat_tool = {
        "type": "custom",
        "custom": {
            "name": "code_exec",
            "description": "Runs one shell command",
            "format": {"type": "grammar", "grammar": {"syntax": "lark", "definition": grammar}},
        },
    }
    responses_tool = {
        "type": "custom",
        "name": "code_exec",
        "description": "Runs one shell command",
        "format": {"type": "grammar", "syntax": "lark", "definition": grammar},
    }

    chat_count = token_counter(model="gpt-4o", messages=messages, tools=[chat_tool])

    assert token_counter(model="gpt-4o", messages=messages, tools=[responses_tool]) == chat_count
    assert token_counter(model="gpt-4o", messages=messages, tools=[{**responses_tool, "custom": {}}]) == chat_count


@pytest.mark.parametrize(
    "message_count_pair",
    MESSAGES_TEXT,
)
def test_token_counter_textonly(message_count_pair):
    counted_tokens = token_counter(
        model="gpt-35-turbo", messages=[message_count_pair["message"]]
    )
    assert counted_tokens == message_count_pair["count"]


@pytest.mark.parametrize(
    "message_count_pair",
    MESSAGES_TEXT,
)
def test_token_counter_count_response_tokens(message_count_pair):
    counted_tokens = token_counter(
        model="gpt-35-turbo",
        messages=[message_count_pair["message"]],
        count_response_tokens=True,
    )
    # 3 tokens are not added because of count_response_tokens=True
    expected = message_count_pair["count"] - 3
    assert counted_tokens == expected


@pytest.mark.parametrize(
    "message_count_pair",
    MESSAGES_WITH_IMAGES,
)
def test_token_counter_with_images(message_count_pair):
    counted_tokens = token_counter(
        model="gpt-4o", messages=[message_count_pair["message"]]
    )
    assert counted_tokens == message_count_pair["count"]


@pytest.mark.parametrize(
    "message_count_pair",
    MESSAGES_WITH_TOOLS,
)
def test_token_counter_with_tools(message_count_pair):
    counted_tokens = token_counter(
        model="gpt-35-turbo",
        messages=[message_count_pair["system_message"]],
        tools=message_count_pair["tools"],
        tool_choice=message_count_pair["tool_choice"],
    )
    expected_tokens = message_count_pair["count"]
    actual_diff = counted_tokens - expected_tokens

    if "count-tolerate" in message_count_pair:
        if message_count_pair["count-tolerate"] == counted_tokens:
            pass  # expected
        else:
            tolerated_diff = message_count_pair["count-tolerate"] - expected_tokens
            assert (
                actual_diff <= tolerated_diff
            ), f"Expected {expected_tokens} tokens, got {counted_tokens}. Counted tokens is only allowed to be off by {tolerated_diff} in the over-counting direction."
            if actual_diff != tolerated_diff:
                raise NeedsToleranceUpdateError(
                    f"SOMETHING BROKEN GOT FIXED! THIS is good! Adjust 'count-tolerate' from {message_count_pair['count-tolerate']} to {counted_tokens}"
                )

    else:
        assert (
            expected_tokens == counted_tokens
        ), f"Expected {expected_tokens} tokens, got {counted_tokens}."


def test_token_counter_counts_gemini_function_declarations():
    openai_tools: Final = [
        {
            "type": "function",
            "function": {
                "name": "lookup_weather",
                "description": "Find current weather conditions for a location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "City and region"},
                        "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["location"],
                },
            },
        }
    ]
    gemini_tools: Final = litellm.utils.get_optional_params(
        model="gemini-2.5-pro",
        custom_llm_provider="gemini",
        tools=openai_tools,
    )["tools"]
    camel_case_tools: Final = [{"functionDeclarations": gemini_tools[0]["function_declarations"]}]

    openai_tokens: Final = token_counter_new(
        model="gemini-2.5-pro",
        messages=[{"role": "user", "content": "What's the weather?"}],
        tools=openai_tools,
    )
    gemini_tokens: Final = token_counter_new(
        model="gemini-2.5-pro",
        messages=[{"role": "user", "content": "What's the weather?"}],
        tools=gemini_tools,
    )
    camel_case_tokens: Final = token_counter_new(
        model="gemini-2.5-pro",
        messages=[{"role": "user", "content": "What's the weather?"}],
        tools=camel_case_tools,
    )

    assert openai_tokens == gemini_tokens == camel_case_tokens


def test_token_counter_skips_non_mapping_tools():
    openai_tool: Final = {
        "type": "function",
        "function": {
            "name": "lookup_weather",
            "description": "Find current weather conditions for a location",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string", "description": "City and region"}},
                "required": ["location"],
            },
        },
    }
    messages: Final = [{"role": "user", "content": "What's the weather?"}]
    valid_tokens: Final = token_counter_new(
        model="gemini-2.5-pro",
        messages=messages,
        tools=[openai_tool],
    )
    mixed_tokens: Final = token_counter_new(
        model="gemini-2.5-pro",
        messages=messages,
        tools=["bad", None, openai_tool],
    )

    assert mixed_tokens == valid_tokens


@pytest.mark.parametrize(
    ("shorthand", "explicit"),
    [({"type": "array"}, {"type": "array", "items": {}}), (True, {})],
    ids=["array_without_items", "boolean_subschema"],
)
def test_token_counter_counts_json_schema_shorthands_like_their_explicit_form(shorthand: object, explicit: object) -> None:
    assert _count_with_property_schema(shorthand) == _count_with_property_schema(explicit)


@pytest.mark.parametrize(
    ("malformed", "without_keyword"),
    [
        (
            {"type": "object", "properties": {"id": {"type": "string"}}, "required": True},
            {"type": "object", "properties": {"id": {"type": "string"}}},
        ),
        ({"type": "object", "properties": [{"id": {"type": "string"}}]}, {"type": "object"}),
        ({"type": "string", "enum": None}, {"type": "string"}),
        ({"type": "integer", "enum": 3}, {"type": "integer"}),
    ],
    ids=["required_true", "properties_list", "string_enum_null", "integer_enum_number"],
)
def test_token_counter_counts_a_malformed_schema_keyword_as_absent(malformed: object, without_keyword: object) -> None:
    assert _count_with_property_schema(malformed) == _count_with_property_schema(without_keyword)


@pytest.mark.parametrize(
    ("without_type", "explicit"),
    [
        ({"enum": ["red", "green"]}, {"type": "string", "enum": ["red", "green"]}),
        (
            {"type": ["string", "null"], "enum": ["red", "green"]},
            {"type": "string", "enum": ["red", "green"]},
        ),
        (
            {"type": "array", "items": {"enum": ["red", "green"]}},
            {"type": "array", "items": {"type": "string", "enum": ["red", "green"]}},
        ),
        ({"enum": []}, {}),
    ],
    ids=["no_type", "type_list", "array_items", "empty_enum"],
)
def test_token_counter_counts_an_enum_without_a_single_type(without_type: object, explicit: object) -> None:
    assert _count_with_property_schema(without_type) == _count_with_property_schema(explicit)


@pytest.mark.parametrize(
    ("literals", "as_strings"),
    [
        ([1, 2, 3], ["1", "2", "3"]),
        ([True, False], ["true", "false"]),
        (["red", None], ["red", "null"]),
        ([{(1, 2): 3}], ["{(1, 2): 3}"]),
    ],
    ids=["integers", "booleans", "nullable_string", "not_json_serializable"],
)
def test_token_counter_counts_typeless_enum_literals_without_quotes(literals: object, as_strings: object) -> None:
    unconstrained: Final = _count_with_property_schema({})
    counted: Final = _count_with_property_schema({"enum": literals})
    assert unconstrained < counted < _count_with_property_schema({"enum": as_strings})


def _count_with_property_schema(property_schema: object) -> int:
    tool: Final = {
        "type": "function",
        "function": {
            "name": "read_files",
            "parameters": {"type": "object", "properties": {"paths": property_schema}},
        },
    }
    return token_counter_new(model="gpt-4o", messages=[{"role": "user", "content": "Read the config files"}], tools=[tool])


_WEATHER_FUNCTION: Final = {
    "name": "get_weather",
    "description": "Get the current weather for a city",
    "parameters": {
        "type": "object",
        "properties": {"location": {"type": "string", "description": "City name"}},
        "required": ["location"],
    },
}
_TIME_FUNCTION: Final = {
    "name": "get_time",
    "description": "Get the local time for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}
_WEB_SEARCH_FUNCTION: Final = {
    "name": "web_search",
    "description": "Search the web",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
}


def _openai_tool(function: Mapping[str, object]) -> dict[str, object]:
    return {"type": "function", "function": function}


def _anthropic_tool(function: Mapping[str, object]) -> dict[str, object]:
    return {"name": function["name"], "description": function["description"], "input_schema": function["parameters"]}


_USER_MESSAGES: Final = ({"role": "user", "content": "What is the weather in Paris today?"},)
_SYSTEM_AND_USER_MESSAGES: Final = ({"role": "system", "content": "You are a helpful assistant."}, *_USER_MESSAGES)


@pytest.mark.parametrize("tool_shape", [_openai_tool, _anthropic_tool])
@pytest.mark.parametrize(
    ("model", "messages", "functions", "billed_prompt_tokens"),
    [
        # usage.prompt_tokens billed for this request by Azure AI Foundry DeepSeek-V4-Flash-0731,
        # Databricks databricks-qwen35-122b-a10b and DashScope qwen3.5-plus on 2026-10-17
        ("DeepSeek-V4-Flash-0731", _USER_MESSAGES, (_WEATHER_FUNCTION,), 295),
        ("DeepSeek-V4-Flash-0731", _USER_MESSAGES, (_WEATHER_FUNCTION, _TIME_FUNCTION), 348),
        ("DeepSeek-V4-Flash-0731", _SYSTEM_AND_USER_MESSAGES, (_WEATHER_FUNCTION,), 300),
        ("databricks-qwen35-122b-a10b", _USER_MESSAGES, (_WEATHER_FUNCTION,), 289),
        ("databricks-qwen35-122b-a10b", _USER_MESSAGES, (_WEATHER_FUNCTION, _TIME_FUNCTION), 352),
        ("databricks-qwen35-122b-a10b", _SYSTEM_AND_USER_MESSAGES, (_WEATHER_FUNCTION,), 296),
        ("qwen3.5-plus", _USER_MESSAGES, (_WEATHER_FUNCTION,), 284),
        ("qwen3.5-plus", _USER_MESSAGES, (_WEATHER_FUNCTION, _TIME_FUNCTION), 342),
    ],
)
def test_token_counter_tools_match_billed_prompt_for_json_tool_chat_templates(
    tool_shape: Callable[[Mapping[str, object]], dict[str, object]],
    model: str,
    messages: tuple[dict[str, str], ...],
    functions: tuple[Mapping[str, object], ...],
    billed_prompt_tokens: int,
):
    counted: Final = token_counter_new(
        model=model,
        messages=list(messages),
        tools=[tool_shape(function) for function in functions],
    )

    assert abs(counted - billed_prompt_tokens) <= billed_prompt_tokens * 0.05


@pytest.mark.parametrize(
    ("model", "counted_like"),
    [
        ("DeepSeek-V4-Pro", "DeepSeek-V4-Flash-0731"),
        ("accounts/fireworks/models/deepseek-v4-flash", "DeepSeek-V4-Flash-0731"),
        ("deepseek/deepseek-chat", "DeepSeek-V4-Flash-0731"),
        ("deepseek/deepseek-chat:free", "DeepSeek-V4-Flash-0731"),
        ("deepseek-reasoner", "DeepSeek-V4-Flash-0731"),
        ("deepseek/deepseek-flash", "DeepSeek-V4-Flash-0731"),
        ("DeepSeek-V4.1-Flash", "accounts/fireworks/models/deepseek-v4p1-flash"),
        ("databricks-deepseek-v4-1-flash", "accounts/fireworks/models/deepseek-v4p1-flash"),
        ("deepseek-ai/deepseek-v4.1-flash-maas", "accounts/fireworks/models/deepseek-v4p1-flash"),
        ("deepseek-v4p1-flash-1017", "accounts/fireworks/models/deepseek-v4p1-flash"),
        ("grok-4.1-fast-non-reasoning", "grok-4-1-fast-reasoning"),
        ("xai.grok-4.1-fast", "grok-4-1-fast-reasoning"),
        ("grok-4.3-latest", "grok-4.3"),
        ("xai.grok-4-3", "grok-4.3"),
        ("Qwen/Qwen3.5-122B-A10B", "databricks-qwen35-122b-a10b"),
        ("qwen3-235b-a22b", "mistral-large-latest"),
    ],
)
def test_token_counter_counts_tools_by_the_models_chat_template_family(model: str, counted_like: str):
    tools: Final = [_openai_tool(_WEATHER_FUNCTION), _openai_tool(_TIME_FUNCTION)]

    assert token_counter_new(model=model, messages=list(_USER_MESSAGES), tools=tools) == token_counter_new(
        model=counted_like, messages=list(_USER_MESSAGES), tools=tools
    )


@pytest.mark.parametrize("model", ["DeepSeek-V4-Flash-0731", "databricks-qwen35-122b-a10b"])
@pytest.mark.parametrize(
    "builtin_tool",
    [
        {"type": "web_search_preview"},
        {"type": "web_search_20250305", "name": "web_search", "max_uses": 5},
        {"name": "web_search"},
    ],
)
def test_token_counter_skips_tools_not_sent_as_functions_for_chat_template_families(
    model: str, builtin_tool: dict[str, object]
):
    weather_tool: Final = _openai_tool(_WEATHER_FUNCTION)

    assert token_counter_new(model=model, messages=list(_USER_MESSAGES), tools=[builtin_tool]) == token_counter_new(
        model=model, messages=list(_USER_MESSAGES)
    )
    assert token_counter_new(
        model=model, messages=list(_USER_MESSAGES), tools=[builtin_tool, weather_tool]
    ) == token_counter_new(model=model, messages=list(_USER_MESSAGES), tools=[weather_tool])


def _responses_tool(function: Mapping[str, object]) -> dict[str, object]:
    return {"type": "function", **function}


def _gemini_tool(function: Mapping[str, object]) -> dict[str, object]:
    return {"function_declarations": [function]}


@pytest.mark.parametrize("model", ["DeepSeek-V4-Flash-0731", "databricks-qwen35-122b-a10b"])
@pytest.mark.parametrize("function", [_WEATHER_FUNCTION, _WEB_SEARCH_FUNCTION])
@pytest.mark.parametrize("tool_shape", [_responses_tool, _gemini_tool])
def test_token_counter_counts_function_tools_like_chat_completions_tools_for_chat_template_families(
    model: str, function: Mapping[str, object], tool_shape: Callable[[Mapping[str, object]], dict[str, object]]
):
    assert token_counter_new(
        model=model, messages=list(_USER_MESSAGES), tools=[tool_shape(function)]
    ) == token_counter_new(model=model, messages=list(_USER_MESSAGES), tools=[_openai_tool(function)])


@pytest.mark.parametrize("model", ["DeepSeek-V4-Flash-0731", "databricks-qwen35-122b-a10b"])
@pytest.mark.parametrize("schema_key", ["parametersJsonSchema", "parameters_json_schema", None])
def test_token_counter_counts_a_gemini_declaration_schema_once_for_chat_template_families(
    model: str, schema_key: str | None
):
    header: Final = {"name": _WEATHER_FUNCTION["name"], "description": _WEATHER_FUNCTION["description"]}
    declaration: Final = header if schema_key is None else {**header, schema_key: _WEATHER_FUNCTION["parameters"]}
    chat_function: Final = header if schema_key is None else _WEATHER_FUNCTION

    assert token_counter_new(
        model=model, messages=list(_USER_MESSAGES), tools=[_gemini_tool(declaration)]
    ) == token_counter_new(model=model, messages=list(_USER_MESSAGES), tools=[_openai_tool(chat_function)])


@pytest.mark.parametrize("model", ["DeepSeek-V4-Flash-0731", "databricks-qwen35-122b-a10b"])
@pytest.mark.parametrize(
    "schema_fields",
    [
        {"parameters": {}},
        {"parametersJsonSchema": {}, "parameters": _WEATHER_FUNCTION["parameters"]},
        {"parameters_json_schema": None, "parameters": _WEATHER_FUNCTION["parameters"]},
        {"parameters": "not a schema"},
    ],
)
def test_token_counter_counts_the_gemini_declaration_schema_the_generate_content_bridge_sends(
    model: str, schema_fields: Mapping[str, object]
):
    google_tool: Final = _gemini_tool({"name": _WEATHER_FUNCTION["name"], **schema_fields})
    bridged: Final = generate_content_body_to_completion(
        {"contents": [{"role": "user", "parts": [{"text": "hi"}]}], "tools": [google_tool]}, model
    )
    assert bridged is not None

    assert token_counter_new(model=model, messages=list(_USER_MESSAGES), tools=[google_tool]) == token_counter_new(
        model=model, messages=list(_USER_MESSAGES), tools=list(bridged["tools"])
    )


@pytest.mark.parametrize("schema_key", ["parametersJsonSchema", "parameters_json_schema"])
def test_token_counter_counts_a_gemini_parameters_json_schema_like_parameters(schema_key: str):
    json_schema_function: Final = {
        "name": _WEATHER_FUNCTION["name"],
        "description": _WEATHER_FUNCTION["description"],
        schema_key: _WEATHER_FUNCTION["parameters"],
    }

    assert token_counter_new(
        model="gemini-2.5-pro", messages=list(_USER_MESSAGES), tools=[_gemini_tool(json_schema_function)]
    ) == token_counter_new(
        model="gemini-2.5-pro", messages=list(_USER_MESSAGES), tools=[_gemini_tool(_WEATHER_FUNCTION)]
    )


@pytest.mark.parametrize("alias_key", ["parametersJsonSchema", "parameters_json_schema"])
def test_token_counter_counts_a_chat_tools_parameters_not_a_schema_alias_beside_it(alias_key: str):
    with_alias: Final = {**_WEATHER_FUNCTION, alias_key: {"type": "object"}}

    assert token_counter_new(
        model="gpt-4o", messages=list(_USER_MESSAGES), tools=[_openai_tool(with_alias)]
    ) == token_counter_new(model="gpt-4o", messages=list(_USER_MESSAGES), tools=[_openai_tool(_WEATHER_FUNCTION)])


@pytest.mark.parametrize("schema_key", ["parametersJsonSchema", "parameters_json_schema"])
def test_token_counter_counts_the_json_schema_a_gemini_declaration_sends_over_its_parameters(schema_key: str):
    json_schema_only: Final = {
        "name": _WEATHER_FUNCTION["name"],
        "description": _WEATHER_FUNCTION["description"],
        schema_key: _WEATHER_FUNCTION["parameters"],
    }
    both: Final = {**json_schema_only, "parameters": {"type": "object"}}

    assert token_counter_new(
        model="gemini-2.5-pro", messages=list(_USER_MESSAGES), tools=[_gemini_tool(both)]
    ) == token_counter_new(model="gemini-2.5-pro", messages=list(_USER_MESSAGES), tools=[_gemini_tool(json_schema_only)])


# Azure AI Foundry DeepSeek-V4-Flash-0731 billed 295 prompt tokens for the weather tool with each of
# these tool_choice values on 2026-10-17, the same as without one. On 2026-10-29 aiand's
# deepseek-v4.1-flash billed 296 for each, and Fireworks' deepseek-v4p1-flash and OpenRouter's
# deepseek-v3.2 billed the same for "required" and the named tool as without one
@pytest.mark.parametrize(
    "model",
    [
        "DeepSeek-V4-Flash-0731",
        "aiand/deepseek-ai/deepseek-v4.1-flash",
        "fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash",
        "openrouter/deepseek/deepseek-v3.2",
    ],
)
@pytest.mark.parametrize("tool_choice", ["none", "required", {"type": "function", "function": {"name": "get_weather"}}])
def test_token_counter_tool_choice_adds_nothing_for_deepseek_v3_and_v4(model: str, tool_choice: object):
    tools: Final = [_openai_tool(_WEATHER_FUNCTION)]

    assert token_counter_new(
        model=model, messages=list(_USER_MESSAGES), tools=tools, tool_choice=tool_choice
    ) == token_counter_new(model=model, messages=list(_USER_MESSAGES), tools=tools)


# Gemini API gemini-3.8-flash, gemini-3.1-pro-preview and gemini-3.5-flash-lite each billed 51 prompt tokens for the
# weather tool with no toolConfig, NONE, ANY and ANY limited to the tool on 2026-11-11
@pytest.mark.parametrize("model", ["gemini/gemini-3.8-flash", "gemini/gemini-3.1-pro-preview", "gemini-3.5-flash-lite"])
@pytest.mark.parametrize("tool_choice", ["none", "required", {"type": "function", "function": {"name": "get_weather"}}])
def test_token_counter_tool_choice_adds_nothing_for_gemini(model: str, tool_choice: object):
    tools: Final = [_openai_tool(_WEATHER_FUNCTION)]

    assert token_counter_new(
        model=model, messages=list(_USER_MESSAGES), tools=tools, tool_choice=tool_choice
    ) == token_counter_new(model=model, messages=list(_USER_MESSAGES), tools=tools)


# xAI grok-4.3 and grok-4-1-fast-reasoning each billed 275 prompt tokens for the weather tool with no tool_choice,
# 296 with "none", 286 with "required" and 289 with the named tool on 2026-11-10, and OpenRouter, which served
# x-ai/grok-4.3 from xAI, billed the same on 2026-11-11. xAI grok-4.5 to 4.7 and grok-4.20 billed the same three
# costs over no tool_choice on 2026-12-03
@pytest.mark.parametrize(
    "model",
    [
        "xai/grok-4.3",
        "grok-4-1-fast-reasoning",
        "openrouter/x-ai/grok-4.3",
        "xai/grok-4.7",
        "xai/grok-4.20-0309-reasoning",
    ],
)
@pytest.mark.parametrize(
    ("tool_choice", "billed_over_unset"),
    [
        pytest.param("none", 21, id="none"),
        pytest.param({"type": "none"}, 21, id="anthropic-none"),
        pytest.param("required", 11, id="required"),
        pytest.param({"type": "any"}, 11, id="anthropic-any"),
        pytest.param({"type": "function", "function": {"name": "get_weather"}}, 14, id="named"),
        pytest.param({"type": "tool", "name": "get_weather"}, 14, id="anthropic-tool"),
        pytest.param({"type": "function", "name": "get_weather"}, 14, id="responses-function"),
        pytest.param("auto", 0, id="auto"),
    ],
)
def test_token_counter_counts_each_grok_tool_choice_the_way_xai_bills_it(
    model: str, tool_choice: str | Mapping[str, object], billed_over_unset: int
):
    tools: Final = [_openai_tool(_WEATHER_FUNCTION)]

    assert (
        token_counter_new(model=model, messages=list(_USER_MESSAGES), tools=tools, tool_choice=tool_choice)
        - token_counter_new(model=model, messages=list(_USER_MESSAGES), tools=tools)
        == billed_over_unset
    )


@pytest.mark.parametrize("new_model", ["xai/grok-9", "grok-9"])
@pytest.mark.parametrize(("template", "named_model"), [("grok-4.1", "grok-4-1-fast-reasoning"), ("grok-4.3", "grok-4.3")])
def test_token_counter_counts_tools_with_the_grok_template_a_new_model_names_in_the_cost_map(
    monkeypatch: pytest.MonkeyPatch, template: str, named_model: str, new_model: str
):
    monkeypatch.setitem(
        litellm.model_cost,
        "xai/grok-9",
        {"litellm_provider": "xai", "mode": "chat", "token_count_tool_template": template},
    )
    tools: Final = [_openai_tool(_WEATHER_FUNCTION)]

    def counts(model: str) -> tuple[int, int]:
        return (
            token_counter_new(model=model, messages=list(_USER_MESSAGES), tools=tools),
            token_counter_new(model=model, messages=list(_USER_MESSAGES), tools=tools, tool_choice="none"),
        )

    assert counts(new_model) == counts(named_model)


# Azure AI Foundry grok-4-1 billed 351 prompt tokens for the weather tool with no tool_choice, 163 with "none" and
# 352 with "required" or the named tool on 2026-11-10, so xAI's costs would count it 10 to 21 over
@pytest.mark.parametrize("model", ["azure_ai/grok-4-1-fast-reasoning", "azure_ai/grok-4.3", "vertex_ai/xai/grok-4.3"])
@pytest.mark.parametrize("tool_choice", ["none", "required", {"type": "function", "function": {"name": "get_weather"}}])
def test_token_counter_tool_choice_adds_nothing_for_grok_served_off_xai(model: str, tool_choice: object):
    tools: Final = [_openai_tool(_WEATHER_FUNCTION)]

    assert token_counter_new(
        model=model, messages=list(_USER_MESSAGES), tools=tools, tool_choice=tool_choice
    ) == token_counter_new(model=model, messages=list(_USER_MESSAGES), tools=tools)


# xAI and OpenAI both answered 400 to a tool_choice sent without tools on 2026-11-11
@pytest.mark.parametrize("model", ["xai/grok-4.3", "gpt-4.1"])
@pytest.mark.parametrize("tool_choice", ["none", {"type": "function", "function": {"name": "get_weather"}}])
def test_token_counter_tool_choice_without_tools_adds_nothing(model: str, tool_choice: object):
    assert token_counter_new(model=model, messages=list(_USER_MESSAGES), tool_choice=tool_choice) == token_counter_new(
        model=model, messages=list(_USER_MESSAGES)
    )


def _counted_with_strict(model: str, **strict: bool) -> int:
    return token_counter_new(
        model=model, messages=list(_USER_MESSAGES), tools=[_openai_tool({**_WEATHER_FUNCTION, **strict})]
    )


# A one-function tool billed the same prompt tokens with strict unset and false on 2026-10-29: 357 through Azure AI
# Foundry grok-4-1-fast-reasoning chat and 283 through xAI grok-4.3
@pytest.mark.parametrize("model", ["grok-4-1-fast-reasoning", "grok-4.3"])
def test_token_counter_renders_a_false_strict_like_an_unset_one_for_grok(model: str):
    assert (
        _counted_with_strict(model, strict=False)
        == _counted_with_strict(model)
        < _counted_with_strict(model, strict=True)
    )


# A one-function tool billed 5 prompt tokens more with strict false than unset, the same as with strict true, on
# 2026-10-30: 310 against 305 through Baseten DeepSeek-V4.1-Flash and 309 against 304 through Together
@pytest.mark.parametrize(
    "model", ["accounts/fireworks/models/deepseek-v4p1-flash", "deepseek-v4-flash", "qwen3.5-plus"]
)
def test_token_counter_renders_a_false_strict_like_a_true_one_for_other_chat_templates(model: str):
    assert (
        _counted_with_strict(model, strict=False)
        == _counted_with_strict(model, strict=True)
        > _counted_with_strict(model)
    )


@pytest.mark.parametrize(
    ("tool_choice", "expected_tool_choice"),
    [
        pytest.param({"type": "auto"}, None, id="anthropic-auto"),
        pytest.param({"type": "any"}, "required", id="anthropic-any"),
        pytest.param({"type": "none"}, "none", id="anthropic-none"),
        pytest.param(
            {"type": "tool", "name": "get_weather"},
            {"type": "function", "function": {"name": "get_weather"}},
            id="anthropic-tool",
        ),
        pytest.param(
            {"type": "function", "name": "get_weather"},
            {"type": "function", "function": {"name": "get_weather"}},
            id="responses-function",
        ),
    ],
)
def test_token_counter_counts_anthropic_tool_choices_like_openai_choices(
    tool_choice: Mapping[str, object], expected_tool_choice: str | Mapping[str, object] | None
) -> None:
    messages: Final = cast(list[AllMessageValues], list(_USER_MESSAGES))
    tools: Final = cast(list[ChatCompletionToolParam], [_openai_tool(_WEATHER_FUNCTION)])

    assert token_counter_new(
        model="gpt-4", messages=messages, tools=tools, tool_choice=tool_choice
    ) == token_counter_new(
        model="gpt-4", messages=messages, tools=tools, tool_choice=expected_tool_choice
    )


@pytest.mark.parametrize("model", ["DeepSeek-V4-Flash-0731", "databricks-qwen35-122b-a10b"])
@pytest.mark.parametrize(
    "anthropic_tool",
    [
        {"name": "get_weather", "input_schema": _WEATHER_FUNCTION["parameters"]},
        _anthropic_tool(_WEATHER_FUNCTION),
        {**_anthropic_tool(_WEATHER_FUNCTION), "strict": True},
        {**_anthropic_tool(_WEATHER_FUNCTION), "defer_loading": True, "input_examples": [{"location": "Paris"}]},
        {**_anthropic_tool(_WEATHER_FUNCTION), "custom": {"eager_input_streaming": True}},
        {**_anthropic_tool(_WEATHER_FUNCTION), "type": "custom", "custom": {"eager_input_streaming": True}},
        _anthropic_tool(_WEB_SEARCH_FUNCTION),
    ],
)
def test_token_counter_counts_anthropic_tools_as_sent_to_chat_template_families(
    model: str, anthropic_tool: dict[str, object]
):
    sent_tools, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_tools_to_openai([anthropic_tool])  # pyright: ignore[reportArgumentType]  # raw Anthropic tool dict

    assert token_counter_new(model=model, messages=list(_USER_MESSAGES), tools=[anthropic_tool]) == token_counter_new(
        model=model, messages=list(_USER_MESSAGES), tools=sent_tools
    )


# Qwen3.5's chat_template.jinja opens a system turn for the tool schemas when the request has none, 5 tokens that a
# request with a system message already pays, while DeepSeek V4's encoding_dsv4.py appends them to the first turn
# either way (both read on Hugging Face on 2026-10-17). A system message cost the same with and without a tool on
# Fireworks deepseek-v4p1-flash, Azure AI Foundry grok-4-1-fast-reasoning and xAI grok-4.3 on 2026-10-29
@pytest.mark.parametrize(
    ("model", "implicit_system_turn_tokens"),
    [
        ("DeepSeek-V4-Flash-0731", 0),
        ("databricks-qwen35-122b-a10b", 5),
        ("accounts/fireworks/models/deepseek-v4p1-flash", 0),
        ("grok-4-1-fast-reasoning", 0),
        ("grok-4.3", 0),
    ],
)
def test_token_counter_counts_the_tools_system_turn_only_without_a_system_message(
    model: str, implicit_system_turn_tokens: int
):
    tools: Final = [_openai_tool(_WEATHER_FUNCTION)]
    system_cost_with_tools: Final = token_counter_new(
        model=model, messages=list(_SYSTEM_AND_USER_MESSAGES), tools=tools
    ) - token_counter_new(model=model, messages=list(_USER_MESSAGES), tools=tools)
    system_cost_without_tools: Final = token_counter_new(
        model=model, messages=list(_SYSTEM_AND_USER_MESSAGES)
    ) - token_counter_new(model=model, messages=list(_USER_MESSAGES))

    assert system_cost_with_tools == system_cost_without_tools - implicit_system_turn_tokens


class NeedsToleranceUpdateError(Exception):
    """Custom exception to mark tests that have improved"""

    pass


# test_tokenizers()


# test_encoding_and_decoding()


# test_gpt_vision_token_counting()


@pytest.mark.parametrize(
    "model",
    [
        "gpt-4-vision-preview",
        "gpt-4o",
        "claude-3-opus-20240229",
        "command-nightly",
        "mistral/mistral-tiny",
    ],
)
def test_load_test_token_counter(model):
    """
    Token count large prompt 100 times.

    Assert time taken is < 1.5s.
    """
    import tiktoken

    messages = [{"role": "user", "content": text}] * 10

    start_time = time.time()
    for _ in range(10):
        _ = token_counter(model=model, messages=messages)
        # enc.encode("".join(m["content"] for m in messages))

    end_time = time.time()

    total_time = end_time - start_time
    print("model={}, total test time={}".format(model, total_time))
    assert total_time < 10, f"Total encoding time > 10s, {total_time}"


@pytest.mark.parametrize(
    "model, base_model, input_tokens, user_max_tokens, expected_value",
    [
        ("random-model", "random-model", 1024, 1024, 1024),
        ("gpt-3.5-turbo", "gpt-3.5-turbo", 4000, 5000, 4096),  # model max output = 4096
    ],
)
def test_get_modified_max_tokens(
    model, base_model, input_tokens, user_max_tokens, expected_value
):
    """
    - Test when max_output is not known => expect user_max_tokens
    - Test when max_output == max_input,
        - input > max_output, no max_tokens => expect None
        - input + max_tokens > max_output => expect remainder
        - input + max_tokens < max_output => expect max_tokens
    - Test when max_tokens > max_output => expect max_output
    """
    args = locals()
    import litellm

    litellm.token_counter = MagicMock()

    def _mock_token_counter(*args, **kwargs):
        return input_tokens

    litellm.token_counter.side_effect = _mock_token_counter
    print(f"_mock_token_counter: {_mock_token_counter()}")
    messages = [{"role": "user", "content": "Hello world!"}]

    calculated_value = get_modified_max_tokens(
        model=model,
        base_model=base_model,
        messages=messages,
        user_max_tokens=user_max_tokens,
        buffer_perc=0,
        buffer_num=0,
    )

    if expected_value is None:
        assert calculated_value is None
    else:
        assert (
            calculated_value == expected_value
        ), "Got={}, Expected={}, Params={}".format(
            calculated_value, expected_value, args
        )


def test_empty_tools():
    messages = [{"role": "user", "content": "hey, how's it going?", "tool_calls": None}]

    result = token_counter(
        messages=messages,
    )

    print(result)


@pytest.mark.parametrize(
    "img_url",
    [
        "https://example.com/test-image.png",
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAL0AAAC9CAMAAADRCYwCAAAAh1BMVEX///8AAAD8/Pz5+fkEBAT39/cJCQn09PRNTU3y8vIMDAwzMzPe3t7v7+8QEBCOjo7FxcXR0dHn5+elpaWGhoYYGBivr686OjocHBy0tLQtLS1TU1PY2Ni6urpaWlpERER3d3ecnJxoaGiUlJRiYmIlJSU4ODhBQUFycnKAgIDBwcFnZ2chISE7EjuwAAAI/UlEQVR4nO1caXfiOgz1bhJIyAJhX1JoSzv8/9/3LNlpYd4rhX6o4/N8Z2lKM2cURZau5JsQEhERERERERERERERERERERHx/wBjhDPC3OGN8+Cc5JeMuheaETSdO8vZFyCScHtmz2CsktoeMn7rLM1u3h0PMAEhyYX7v/Q9wQvoGdB0hlbzm45lEq/wd6y6G9aezvBk9AXwp1r3LHJIRsh6s2maxaJpmvqgvkC7WFS3loUnaFJtKRVUCEoV/RpCnHRvAsesVQ1hw+vd7Mpo+424tLs72NplkvQgcdrsvXkW/zJWqH/fA0FT84M/xnQJt4to3+ZLuanbM6X5lfXKHosO9COgREqpCR5i86pf2zPS7j9tTj+9nO7bQz3+xGEyGW9zqgQ1tyQ/VsxEDvce/4dcUPNb5OD9yXvR4Z2QisuP0xiGWPnemgugU5q/troHhGEjIF5sTOyW648aC0TssuaaCEsYEIkGzjWXOp3A0vVsf6kgRyqaDk+T7DIVWrb58b2tT5xpUucKwodOD/5LbrZC1ws6YSaBZJ/8xlh+XZSYXaMJ2ezNqjB3IPXuehPcx2U6b4t1dS/xNdFzguUt8ie7arnPeyCZroxLHzGgGdqVcspwafizPWEXBee+9G1OaufGdvNng/9C+gwgZ3PH3r87G6zXTZ5D5De2G2DeFoANXfbACkT+fxBQ22YFsTTJF9hjFVO6VbqxZXko4WJ8s52P4PnuxO5KRzu0/hlix1ySt8iXjgaQ+4IHPA9nVzNkdduM9LFT/Aacj4FtKrHA7iAw602Vnht6R8Vq1IOS+wNMKLYqayAYfRuufQPGeGb7sZogQQoLZrGPgZ6KoYn70Iw30O92BNEDpvwouCFn6wH2uS+EhRb3WF/HObZk3HuxfRQM3Y/Of/VH0n4MKNHZDiZvO9+m/ABALfkOcuar/7nOo7B95ACGVAFaz4jMiJwJhdaHBkySmzlGTu82gr6FSTik2kJvLnY9nOd/D90qcH268m3I/cgI1xg1maE5CuZYaWLH+UHANCIck0yt7Mx5zBm5vVHXHwChsZ35kKqUpmo5Svq5/fzfAI5g2vDtFPYo1HiEA85QrDeGm9g//LG7K0scO3sdpj2CBDgCa+0OFs0bkvVgnnM/QBDwllOMm+cN7vMSHlB7Uu4haHKaTwgGkv8tlK+hP8fzmFuK/RQTpaLPWvbd58yWIo66HHM0OsPoPhVqmtaEVL7N+wYcTLTbb0DLdgp23Eyy2VYJ2N7bkLFAAibtoLPe5sLt6Oa2bvU+zyeMa8wrixO0gRTn9tO9NCSThTLGqcqtsDvphlfmx/cPBZVvw24jg1LE2lPuEo35Mhi58U0I/Ga8n5w+NS8i34MAQLos5B1u0xL1ZvCVYVRw/Fs2q53KLaXJMWwOZZ/4MPYV19bAHmgGDKB6f01xoeJKFbl63q9J34KdaVNPJWztQyRkzA3KNs1AdAEDowMxh10emXTCx75CkurtbY/ZpdNDGdsn2UcHKHsQ8Ai3WZi48IfkvtjOhsLpuIRSKZTX9FA4o+0d6o/zOWqQzVJMynL9NsxhSJOaourq6nBVQBueMSyubsX2xHrmuABZN2Ns9jr5nwLFlLF/2R6atjW/67Yd11YQ1Z+kA9Zk9dPTM/o6dVo6HHVgC0JR8oUfmI93T9u3gvTG94bAH02Y5xeqRcjuwnKCK6Q2+ajl8KXJ3GSh22P3Zfx6S+n008ROhJn+JRIUVu6o7OXl8w1SeyhuqNDwNI7SjbK08QrqPxS95jy4G7nCXVq6G3HNu0LtK5J0e226CfC005WKK9sVvfxI0eUbcnzutfhWe3rpZHM0nZ/ny/N8tanKYlQ6VEW5Xuym8yV1zZX58vwGhZp/5tFfhybZabdbrQYOs8F+xEhmPsb0/nki6kIyVvzZzUASiOrTfF+Sj9bXC7DoJxeiV8tjQL6loSd0yCx7YyB6rPdLx31U2qCG3F/oXIuDuqd6LFO+4DNIJuxFZqSsU0ea88avovFnWKRYFYRQDfCfcGaBCLn4M4A1ntJ5E57vicwqq2enaZEF5nokCYu9TbKqCC5yCDfL+GhLxT4w4xEJs+anqgou8DOY2q8FMryjb2MehC1dRJ9s4g9NXeTwPkWON4RH+FhIe0AWR/S9ekvQ+t70XHeimGF78LzuU7d7PwrswdIG2VpgF8C53qVQsTDtBJc4CdnkQPbnZY9mbPdDFra3PCXBBQ5QBn2aQqtyhvlyYM4Hb2/mdhsxCUen04GZVvIJZw5PAamMOmjzq8Q+dzAKLXDQ3RUZItWsg4t7W2DP+JDrJDymoMH7E5zQtuEpG03GTIjGCW3LQqOYEsXgFc78x76NeRwY6SNM+IfQoh6myJKRBIcLYxZcwscJ/gI2isTBty2Po9IkYzP0/SS4hGlxRjFAG5z1Jt1LckiB57yWvo35EaolbvA+6fBa24xodL2YjsPpTnj3JgJOqhcgOeLVsYYwoK0wjY+m1D3rGc40CukkaHnkEjarlXrF1B9M6ECQ6Ow0V7R7N4G3LfOHAXtymoyXOb4QhaYHJ/gNBJUkxclpSs7DNcgWWDDmM7Ke5MJpGuioe7w5EOvfTunUKRzOh7G2ylL+6ynHrD54oQO3//cN3yVO+5qMVsPZq0CZIOx4TlcJ8+Vz7V5waL+7WekzUpRFMTnnTlSCq3X5usi8qmIleW/rit1+oQZn1WGSU/sKBYEqMNh1mBOc6PhK8yCfKHdUNQk8o/G19ZPTs5MYfai+DLs5vmee37zEyyH48WW3XA6Xw6+Az8lMhci7N/KleToo7PtTKm+RA887Kqc6E9dyqL/QPTugzMHLbLZtJKqKLFfzVWRNJ63c+95uWT/F7R0U5dDVvuS409AJXhJvD0EwWaWdW8UN11u/7+umaYjT8mJtzZwP/MD4r57fihiHlC5fylHfaqnJdro+Dr7DajvO+vi2EwyD70s8nCH71nzIO1l5Zl+v1DMCb5ebvCMkGHvobXy/hPumGLyX0218/3RyD1GRLOuf9u/OGQyDmto32yMiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIiIv7GP8YjWPR/czH2AAAAAElFTkSuQmCC",
    ],
)
def test_img_url_token_counter(img_url, monkeypatch):
    """
    Verify get_image_dimensions returns valid (width, height) for both an
    HTTPS URL and a base64 data URI. The HTTPS branch is exercised with a
    mocked HTTP fetch so the test is hermetic - it can't break when a
    third-party image URL goes away.
    """
    import base64

    from litellm.litellm_core_utils.token_counter import get_image_dimensions

    # Minimal valid 1x1 PNG, served by the mocked safe_get for the URL case.
    _tiny_png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
    )

    if img_url.startswith(("http://", "https://")):

        class _FakeResponse:
            headers = {"Content-Length": str(len(_tiny_png))}

            def read(self):
                return _tiny_png

        monkeypatch.setattr(
            "litellm.litellm_core_utils.token_counter.safe_get",
            lambda client, url, **kw: _FakeResponse(),
        )

    width, height = get_image_dimensions(data=img_url)

    print(width, height)

    assert width is not None
    assert height is not None


def _png_base64(width: int, height: int) -> str:
    header: Final = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8 + struct.pack(">LL", width, height)
    return base64.b64encode(header).decode()


def test_get_image_dimensions_reads_base64_without_data_url_prefix() -> None:
    assert get_image_dimensions(data=_png_base64(100, 200)) == (100, 200)


def test_get_image_dimensions_raises_a_clear_error_when_url_fetch_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def _refuse(client: object, url: str, **kwargs: object) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr("litellm.litellm_core_utils.token_counter.safe_get", _refuse)

    with pytest.raises(ValueError, match="Could not fetch the image URL"):
        get_image_dimensions(data="http://127.0.0.1:9/x.png")


@pytest.mark.parametrize("prefix", ["", "data:image/png;base64,"])
def test_get_image_dimensions_raises_for_truncated_image(prefix: str) -> None:
    truncated: Final = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 4).decode()

    with pytest.raises(struct.error):
        get_image_dimensions(data=prefix + truncated)


def test_high_detail_token_count_matches_for_base64_with_and_without_data_url_prefix() -> None:
    encoded: Final = _png_base64(2000, 1000)

    def _count(url: str) -> int:
        content: Final = [{"type": "image_url", "image_url": {"url": url, "detail": "high"}}]
        return token_counter_new(model="gpt-4o", messages=[{"role": "user", "content": content}])

    assert _count(encoded) == _count(f"data:image/png;base64,{encoded}")


def test_token_encode_disallowed_special():
    encode(model="gpt-3.5-turbo", text="Hello, world! <|endoftext|>")
    token_counter(model="gpt-3.5-turbo", text="Hello, world! <|endoftext|>")


def test_token_counter():
    try:
        messages = [{"role": "user", "content": "hi how are you what time is it"}]
        tokens = token_counter(model="gpt-3.5-turbo", messages=messages)
        print("gpt-35-turbo")
        print(tokens)
        assert tokens > 0

        tokens = token_counter(model="claude-2", messages=messages)
        print("claude-2")
        print(tokens)
        assert tokens > 0

        tokens = token_counter(model="gemini/chat-bison", messages=messages)
        print("gemini/chat-bison")
        print(tokens)
        assert tokens > 0

        tokens = token_counter(model="ollama/llama2", messages=messages)
        print("ollama/llama2")
        print(tokens)
        assert tokens > 0

        tokens = token_counter(model="anthropic.claude-instant-v1", messages=messages)
        print("anthropic.claude-instant-v1")
        print(tokens)
        assert tokens > 0
    except Exception as e:
        pytest.fail(f"Error occurred: {e}")


import unittest

from litellm.utils import (
    _HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES,
    _HuggingFaceTokenizerLoadFailure,
    _HuggingFaceTokenizerLoadOutcomes,
    _return_huggingface_tokenizer,
    _select_tokenizer_helper,
    encoding,
    huggingface_tokenizer_loaded,
    huggingface_tokenizer_may_download,
    without_huggingface_tokenizer_downloads,
)

# Clear the cache at module load to ensure clean state
_HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES.flush_cache()


class TestTokenizerSelection(unittest.TestCase):
    def setUp(self):
        """Clear the LRU cache before each test method.

        The HuggingFace tokenizers behind _select_tokenizer_helper are cached with
        @lru_cache, which can cause cache hits from previous tests when running with
        --dist=loadscope (tests from same file run on same worker).
        """
        _HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES.flush_cache()

    @patch("litellm.utils.tokenizer_dispatch.from_pretrained")
    def test_llama3_tokenizer_api_failure(self, mock_from_pretrained):
        # Setup mock to raise an error
        mock_from_pretrained.side_effect = Exception("Failed to load tokenizer")

        # Test with llama-3 model
        result = _select_tokenizer_helper("llama-3-7b")

        # Verify the attempt to load Llama-3 tokenizer
        mock_from_pretrained.assert_called_once_with("Xenova/llama-3-tokenizer")

        # Verify fallback to OpenAI tokenizer
        self.assertEqual(result["type"], "openai_tokenizer")
        self.assertEqual(result["tokenizer"], encoding)

    @patch("litellm.utils.tokenizer_dispatch.from_pretrained")
    def test_cohere_tokenizer_api_failure(self, mock_from_pretrained):
        # Setup mock to raise an error
        mock_from_pretrained.side_effect = Exception("Failed to load tokenizer")

        # Add Cohere model to the list for testing
        litellm.cohere_models = ["command-r-v1"]

        # Test with Cohere model
        result = _select_tokenizer_helper("command-r-v1")

        # Verify the attempt to load Cohere tokenizer
        mock_from_pretrained.assert_called_once_with(
            "Xenova/c4ai-command-r-v01-tokenizer"
        )

        # Verify fallback to OpenAI tokenizer
        self.assertEqual(result["type"], "openai_tokenizer")
        self.assertEqual(result["tokenizer"], encoding)

    @patch("litellm.utils.tokenizer_dispatch.anthropic")
    def test_claude_tokenizer_api_failure(self, mock_anthropic):
        # Setup mock to raise an error
        mock_anthropic.side_effect = Exception("Failed to load tokenizer")

        # Add Claude model to the list for testing
        litellm.anthropic_models = ["claude-2"]

        # Test with Claude model
        result = _select_tokenizer_helper("claude-2")

        # Verify the attempt to load Claude tokenizer
        mock_anthropic.assert_called_once_with()

        # Verify fallback to OpenAI tokenizer
        self.assertEqual(result["type"], "openai_tokenizer")
        self.assertEqual(result["tokenizer"], encoding)

    @patch("litellm.utils.tokenizer_dispatch.from_pretrained")
    def test_llama2_tokenizer_api_failure(self, mock_from_pretrained):
        # Setup mock to raise an error
        mock_from_pretrained.side_effect = Exception("Failed to load tokenizer")

        # Test with Llama-2 model
        result = _select_tokenizer_helper("llama-2-7b")

        # Verify the attempt to load Llama-2 tokenizer
        mock_from_pretrained.assert_called_once_with(
            "hf-internal-testing/llama-tokenizer"
        )

        # Verify fallback to OpenAI tokenizer
        self.assertEqual(result["type"], "openai_tokenizer")
        self.assertEqual(result["tokenizer"], encoding)

    @patch("litellm.utils._return_huggingface_tokenizer")
    def test_disable_hf_tokenizer_download(self, mock_return_huggingface_tokenizer):
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(litellm, "disable_hf_tokenizer_download", True)
        try:
            result = _select_tokenizer_helper("grok-32r22r")
            mock_return_huggingface_tokenizer.assert_not_called()
            assert result["type"] == "openai_tokenizer"
            assert result["tokenizer"] == encoding
        finally:
            monkeypatch.undo()

    @patch("litellm.utils.tokenizer_dispatch.from_pretrained")
    def test_failed_huggingface_tokenizer_download_is_not_retried_on_every_count(
        self, mock_from_pretrained: MagicMock
    ):
        _HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES.flush_cache()
        try:
            mock_from_pretrained.side_effect = RuntimeError("HF unavailable")
            model: Final = "databricks/databricks-meta-llama-3-3-70b-instruct"
            text: Final = "Count the tokens for this message."
            expected: Final = len(encoding.encode(text, disallowed_special=()))

            first_count: Final = litellm.token_counter(model=model, text=text)
            first_attempts: Final = mock_from_pretrained.call_count
            second_count: Final = litellm.token_counter(model=model, text=text)

            assert first_attempts > 0
            assert mock_from_pretrained.call_count == first_attempts
            assert first_count == expected
            assert second_count == expected
        finally:
            _HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES.flush_cache()


_CODE_SAMPLE: Final = "    for item in items:\n        total += item.price * item.quantity\n" * 20


def _deepseek_token_ids(text: str) -> list[int]:
    deepseek_tokenizer: Final = Tokenizer.from_str(
        importlib.resources.files("litellm.litellm_core_utils.tokenizers")
        .joinpath("deepseek_tokenizer.json")
        .read_text(encoding="utf-8")
    )
    return deepseek_tokenizer.encode(text).ids


def _deepseek_token_count(text: str) -> int:
    return len(_deepseek_token_ids(text))


@pytest.mark.parametrize(
    "model",
    [
        "azure_ai/DeepSeek-V4-Flash-0731",
        "deepseek/deepseek-v4-pro",
        "fireworks_ai/deepseek-v4p1-flash",
        "bedrock/us-east-1/deepseek.v3.2",
        "together_ai/deepseek-ai/DeepSeek-V3.1",
        "databricks/databricks-deepseek-v4-flash-0731",
        "replicate/deepseek-ai/deepseek-v3",
        "deepseek-chat",
        "deepseek/deepseek-reasoner",
        "openrouter/deepseek/deepseek-chat-v3-0324",
        "openrouter/deepseek/deepseek-chat:free",
    ],
)
def test_token_counter_counts_deepseek_v3_and_v4_with_the_packaged_deepseek_tokenizer(model: str):
    expected: Final = _deepseek_token_count(_CODE_SAMPLE)

    assert expected != len(tiktoken.get_encoding("cl100k_base").encode(_CODE_SAMPLE))
    assert litellm.token_counter(model=model, text=_CODE_SAMPLE) == expected


@pytest.mark.parametrize(
    "model",
    ["deepinfra/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", "fireworks_ai/accounts/fireworks/models/deepseek-v2p5"],
)
def test_token_counter_skips_the_deepseek_tokenizer_for_deepseek_models_built_on_other_vocabularies(model: str):
    assert litellm.token_counter(model=model, text=_CODE_SAMPLE) != _deepseek_token_count(_CODE_SAMPLE)


def test_encode_and_decode_use_deepseeks_token_ids_for_deepseek_v4():
    token_ids: Final = encode(model="deepseek/deepseek-v4-flash", text=_CODE_SAMPLE)

    assert token_ids == _deepseek_token_ids(_CODE_SAMPLE)
    assert decode(model="deepseek/deepseek-v4-flash", tokens=token_ids) == _CODE_SAMPLE


def test_disable_hf_tokenizer_download_keeps_deepseek_v4_on_cl100k(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "disable_hf_tokenizer_download", True)

    counted: Final = litellm.token_counter(model="deepseek/deepseek-v4-flash", text=_CODE_SAMPLE)

    assert counted != _deepseek_token_count(_CODE_SAMPLE)
    assert counted == litellm.token_counter(model="", text=_CODE_SAMPLE)


@pytest.mark.parametrize("model", ["llama-2-7b", "meta-llama/llama-3-8b-instruct"])
def test_offline_mode_counts_downloaded_tokenizer_models_with_tiktoken(monkeypatch: pytest.MonkeyPatch, model: str):
    _HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES.flush_cache()
    monkeypatch.setenv("LITELLM_OFFLINE_MODE", "true")

    with patch("litellm.utils.tokenizer_dispatch.from_pretrained") as from_pretrained:
        result: Final = _select_tokenizer_helper(model)

    from_pretrained.assert_not_called()
    assert result["type"] == "openai_tokenizer"


def test_offline_mode_keeps_deepseek_v4_on_its_bundled_tokenizer(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LITELLM_OFFLINE_MODE", "true")

    assert litellm.token_counter(model="deepseek/deepseek-v4-flash", text=_CODE_SAMPLE) == _deepseek_token_count(
        _CODE_SAMPLE
    )


def test_concurrent_first_deepseek_counts_share_one_loaded_tokenizer():
    _HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES.flush_cache()
    start: Final = threading.Barrier(8)

    def first_tokenizer(_: int) -> object:
        start.wait()
        return _select_tokenizer_helper("deepseek/deepseek-v4-flash")["tokenizer"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        tokenizers: Final = tuple(pool.map(first_tokenizer, range(8)))

    assert len({id(tokenizer) for tokenizer in tokenizers}) == 1


def test_remembered_tokenizer_failure_warns_once_instead_of_on_every_count(caplog: pytest.LogCaptureFixture):
    _HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES.flush_cache()
    model: Final = "databricks/databricks-meta-llama-3-3-70b-instruct"
    try:
        with (
            patch("litellm.utils.tokenizer_dispatch.from_pretrained", side_effect=RuntimeError("HF unavailable")),
            caplog.at_level("WARNING", logger="LiteLLM"),
        ):
            types: Final = tuple(_select_tokenizer_helper(model)["type"] for _ in range(3))
        fallback_warnings: Final = [r for r in caplog.records if "token counts may be approximate" in r.getMessage()]
        assert types == ("openai_tokenizer",) * 3
        assert len(fallback_warnings) == 1
    finally:
        _HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES.flush_cache()


def test_download_that_fails_after_another_count_loaded_the_tokenizer_counts_with_it():
    _HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES.flush_cache()
    model: Final = "databricks/databricks-meta-llama-3-3-70b-instruct"
    slow_download_started: Final = threading.Event()
    loading_count_finished: Final = threading.Event()

    def download(_: str) -> object:
        if threading.current_thread().name.startswith("slow-download"):
            slow_download_started.set()
            loading_count_finished.wait(timeout=5)
            raise RuntimeError("HF rate limited")
        return sentinel.tokenizer

    try:
        with patch("litellm.utils.tokenizer_dispatch.from_pretrained", side_effect=download):
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="slow-download") as pool:
                slow_count: Final = pool.submit(_select_tokenizer_helper, model)
                assert slow_download_started.wait(timeout=5)
                loading_count: Final = _select_tokenizer_helper(model)
                loading_count_finished.set()
                slow_count_tokenizer: Final = slow_count.result(timeout=5)["tokenizer"]
            later_counts: Final = tuple(_select_tokenizer_helper(model) for _ in range(3))
        assert slow_count_tokenizer is sentinel.tokenizer
        assert loading_count["tokenizer"] is sentinel.tokenizer
        assert tuple(count["tokenizer"] for count in later_counts) == (sentinel.tokenizer,) * 3
    finally:
        _HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES.flush_cache()


def test_loaded_tokenizer_serves_later_counts_without_downloading_it_again():
    _HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES.flush_cache()
    model: Final = "databricks/databricks-meta-llama-3-3-70b-instruct"
    try:
        with patch("litellm.utils.tokenizer_dispatch.from_pretrained", return_value=sentinel.tokenizer):
            loaded: Final = _select_tokenizer_helper(model)
        with patch(
            "litellm.utils.tokenizer_dispatch.from_pretrained", side_effect=RuntimeError("HF rate limited")
        ) as from_pretrained:
            later_counts: Final = tuple(_select_tokenizer_helper(model) for _ in range(3))
        assert loaded["tokenizer"] is sentinel.tokenizer
        assert tuple(count["tokenizer"] for count in later_counts) == (sentinel.tokenizer,) * 3
        assert from_pretrained.call_count == 0
    finally:
        _HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES.flush_cache()


def _run_now(retry: Callable[[], None]) -> None:
    retry()


def _start_retry_resolving(ended: Future[None]) -> Callable[[Callable[[], None]], None]:
    def start(retry: Callable[[], None]) -> None:
        def run_then_resolve() -> None:
            retry()
            ended.set_result(None)

        threading.Thread(target=run_then_resolve, daemon=True).start()

    return start


def _eventually(probe: Callable[[], bool]) -> bool:
    deadline: Final = time.monotonic() + 5
    while time.monotonic() < deadline:
        if probe():
            return True
        time.sleep(0.01)
    return False


def test_a_hub_tokenizer_may_download_only_until_it_has_loaded_once():
    model: Final = "databricks/databricks-meta-llama-3-3-70b-instruct"
    outcomes: Final = _HuggingFaceTokenizerLoadOutcomes()
    before_loading: Final = huggingface_tokenizer_may_download(model, outcomes)

    with patch("litellm.utils.tokenizer_dispatch.from_pretrained", return_value=sentinel.tokenizer):
        _return_huggingface_tokenizer(model, outcomes)

    assert before_loading
    assert not huggingface_tokenizer_may_download(model, outcomes)


def test_a_hub_tokenizer_counts_its_model_only_once_loaded_and_while_online(monkeypatch: pytest.MonkeyPatch):
    model: Final = "meta-llama/llama-3-8b-instruct"
    outcomes: Final = _HuggingFaceTokenizerLoadOutcomes()
    before_loading: Final = huggingface_tokenizer_loaded(model, outcomes)

    with patch("litellm.utils.tokenizer_dispatch.from_pretrained", return_value=sentinel.tokenizer):
        _return_huggingface_tokenizer(model, outcomes)
    once_loaded: Final = huggingface_tokenizer_loaded(model, outcomes)
    monkeypatch.setenv("LITELLM_OFFLINE_MODE", "true")

    assert (before_loading, once_loaded, huggingface_tokenizer_loaded(model, outcomes)) == (False, True, False)


def test_a_hub_tokenizer_that_failed_to_load_does_not_count_its_model():
    model: Final = "meta-llama/llama-3-8b-instruct"
    outcomes: Final = _HuggingFaceTokenizerLoadOutcomes(start_retry=_run_now)

    with patch("litellm.utils.tokenizer_dispatch.from_pretrained", side_effect=RuntimeError("HF unavailable")):
        _return_huggingface_tokenizer(model, outcomes)

    assert not huggingface_tokenizer_loaded(model, outcomes)


def test_a_count_that_must_not_wait_on_a_download_uses_only_a_tokenizer_already_loaded():
    model: Final = "hostinger_router/llama-3.1-8b-instruct"
    outcomes: Final = _HuggingFaceTokenizerLoadOutcomes(start_retry=_run_now)

    with patch("litellm.utils.tokenizer_dispatch.from_pretrained", return_value=sentinel.tokenizer) as from_pretrained:
        with without_huggingface_tokenizer_downloads():
            before_any_load: Final = _return_huggingface_tokenizer(model, outcomes)
        loaded_by_a_normal_count: Final = _return_huggingface_tokenizer(model, outcomes)
        with without_huggingface_tokenizer_downloads():
            after_the_load: Final = _return_huggingface_tokenizer(model, outcomes)
    assert before_any_load is None
    assert from_pretrained.call_count == 1
    assert loaded_by_a_normal_count == after_the_load == {"type": "huggingface_tokenizer", "tokenizer": sentinel.tokenizer}


def test_failed_download_is_retried_once_per_window_until_it_loads():
    model: Final = "databricks/databricks-meta-llama-3-3-70b-instruct"
    clock: Final = MagicMock(return_value=299.0)
    outcomes: Final = _HuggingFaceTokenizerLoadOutcomes(clock=clock, start_retry=_run_now)

    def download(_: str) -> object:
        if from_pretrained.call_count == 1:
            clock.return_value = 322.0
            raise RuntimeError("HF unavailable")
        if from_pretrained.call_count == 2:
            raise RuntimeError("HF rate limited")
        return sentinel.tokenizer

    with patch("litellm.utils.tokenizer_dispatch.from_pretrained", side_effect=download) as from_pretrained:
        first: Final = _return_huggingface_tokenizer(model, outcomes)
        clock.return_value = 322.0 + HUGGINGFACE_TOKENIZER_LOAD_RETRY_SECONDS - 1
        inside_the_window: Final = _return_huggingface_tokenizer(model, outcomes)
        downloads_inside_the_window: Final = from_pretrained.call_count
        clock.return_value = 322.0 + HUGGINGFACE_TOKENIZER_LOAD_RETRY_SECONDS
        claimant: Final = _return_huggingface_tokenizer(model, outcomes)
        inside_the_next_window: Final = _return_huggingface_tokenizer(model, outcomes)
        downloads_inside_the_next_window: Final = from_pretrained.call_count
        clock.return_value = 322.0 + 2 * HUGGINGFACE_TOKENIZER_LOAD_RETRY_SECONDS
        _return_huggingface_tokenizer(model, outcomes)
        after_the_second_retry: Final = _return_huggingface_tokenizer(model, outcomes)
    assert isinstance(first, _HuggingFaceTokenizerLoadFailure)
    assert isinstance(inside_the_window, _HuggingFaceTokenizerLoadFailure)
    assert downloads_inside_the_window == 1
    assert isinstance(claimant, _HuggingFaceTokenizerLoadFailure)
    assert isinstance(inside_the_next_window, _HuggingFaceTokenizerLoadFailure)
    assert downloads_inside_the_next_window == 2
    assert from_pretrained.call_count == 3
    assert after_the_second_retry == {"type": "huggingface_tokenizer", "tokenizer": sentinel.tokenizer}


def test_retry_after_the_window_runs_in_the_background_while_every_count_answers_at_once():
    model: Final = "databricks/databricks-meta-llama-3-3-70b-instruct"
    clock: Final = MagicMock(return_value=0.0)
    outcomes: Final = _HuggingFaceTokenizerLoadOutcomes(clock=clock)
    retry_started: Final = threading.Event()
    retry_released: Final = threading.Event()

    def download(_: str) -> object:
        if from_pretrained.call_count == 1:
            raise RuntimeError("HF unavailable")
        retry_started.set()
        retry_released.wait(timeout=5)
        return sentinel.tokenizer

    with patch("litellm.utils.tokenizer_dispatch.from_pretrained", side_effect=download) as from_pretrained:
        _return_huggingface_tokenizer(model, outcomes)
        clock.return_value = 3 * HUGGINGFACE_TOKENIZER_LOAD_RETRY_SECONDS
        counts_while_retry_runs: Final = tuple(_return_huggingface_tokenizer(model, outcomes) for _ in range(4))
        assert retry_started.wait(timeout=5)
        clock.return_value = 9 * HUGGINGFACE_TOKENIZER_LOAD_RETRY_SECONDS
        later_counts_while_retry_runs: Final = tuple(_return_huggingface_tokenizer(model, outcomes) for _ in range(2))
        downloads_while_retry_runs: Final = from_pretrained.call_count
        retry_released.set()
        retried: Final = _eventually(
            lambda: _return_huggingface_tokenizer(model, outcomes)
            == {"type": "huggingface_tokenizer", "tokenizer": sentinel.tokenizer}
        )
    assert all(
        isinstance(count, _HuggingFaceTokenizerLoadFailure)
        for count in counts_while_retry_runs + later_counts_while_retry_runs
    )
    assert downloads_while_retry_runs == 2
    assert retried
    assert from_pretrained.call_count == 2


def test_download_from_before_the_first_failure_ending_during_a_retry_leaves_it_the_only_retry():
    model: Final = "databricks/databricks-meta-llama-3-3-70b-instruct"
    clock: Final = MagicMock(return_value=0.0)
    outcomes: Final = _HuggingFaceTokenizerLoadOutcomes(clock=clock)
    early_download_started: Final = threading.Event()
    early_download_released: Final = threading.Event()
    retry_started: Final = threading.Event()
    retry_released: Final = threading.Event()

    def download(_: str) -> object:
        if from_pretrained.call_count == 1:
            early_download_started.set()
            early_download_released.wait(timeout=5)
            raise RuntimeError("HF unavailable")
        if from_pretrained.call_count == 2:
            raise RuntimeError("HF unavailable")
        retry_started.set()
        retry_released.wait(timeout=5)
        return sentinel.tokenizer

    with (
        patch("litellm.utils.tokenizer_dispatch.from_pretrained", side_effect=download) as from_pretrained,
        ThreadPoolExecutor(max_workers=1) as early_pool,
    ):
        early_count: Final = early_pool.submit(_return_huggingface_tokenizer, model, outcomes)
        assert early_download_started.wait(timeout=5)
        _return_huggingface_tokenizer(model, outcomes)
        clock.return_value = HUGGINGFACE_TOKENIZER_LOAD_RETRY_SECONDS + 1.0
        _return_huggingface_tokenizer(model, outcomes)
        assert retry_started.wait(timeout=5)
        early_download_released.set()
        early: Final = early_count.result(timeout=5)
        clock.return_value = 5 * HUGGINGFACE_TOKENIZER_LOAD_RETRY_SECONDS
        counts_while_retry_runs: Final = tuple(_return_huggingface_tokenizer(model, outcomes) for _ in range(3))
        downloads_while_retry_runs: Final = from_pretrained.call_count
        retry_released.set()
        retried: Final = _eventually(
            lambda: _return_huggingface_tokenizer(model, outcomes)
            == {"type": "huggingface_tokenizer", "tokenizer": sentinel.tokenizer}
        )
    assert isinstance(early, _HuggingFaceTokenizerLoadFailure)
    assert all(isinstance(count, _HuggingFaceTokenizerLoadFailure) for count in counts_while_retry_runs)
    assert downloads_while_retry_runs == 3
    assert retried


def test_retry_failing_after_an_earlier_download_loaded_the_tokenizer_keeps_it():
    model: Final = "databricks/databricks-meta-llama-3-3-70b-instruct"
    clock: Final = MagicMock(return_value=0.0)
    retry_ended: Final = Future[None]()
    outcomes: Final = _HuggingFaceTokenizerLoadOutcomes(clock=clock, start_retry=_start_retry_resolving(retry_ended))
    early_download_started: Final = threading.Event()
    early_download_released: Final = threading.Event()
    retry_started: Final = threading.Event()
    retry_released: Final = threading.Event()

    def download(_: str) -> object:
        if from_pretrained.call_count == 1:
            early_download_started.set()
            early_download_released.wait(timeout=5)
            return sentinel.tokenizer
        if from_pretrained.call_count == 2:
            raise RuntimeError("HF unavailable")
        retry_started.set()
        retry_released.wait(timeout=5)
        raise RuntimeError("HF rate limited")

    with (
        patch("litellm.utils.tokenizer_dispatch.from_pretrained", side_effect=download) as from_pretrained,
        ThreadPoolExecutor(max_workers=1) as early_pool,
    ):
        early_count: Final = early_pool.submit(_return_huggingface_tokenizer, model, outcomes)
        assert early_download_started.wait(timeout=5)
        _return_huggingface_tokenizer(model, outcomes)
        clock.return_value = HUGGINGFACE_TOKENIZER_LOAD_RETRY_SECONDS
        _return_huggingface_tokenizer(model, outcomes)
        assert retry_started.wait(timeout=5)
        early_download_released.set()
        early: Final = early_count.result(timeout=5)
        retry_released.set()
        retry_ended.result(timeout=5)
        later_counts: Final = tuple(_return_huggingface_tokenizer(model, outcomes) for _ in range(3))
    loaded: Final = {"type": "huggingface_tokenizer", "tokenizer": sentinel.tokenizer}
    assert early == loaded
    assert from_pretrained.call_count == 3
    assert later_counts == (loaded,) * 3


class _NativePanic(BaseException):
    pass


def _fork_guard_error() -> BaseException:
    from litellm.rust_bridge.fork_guard import ForkedAfterRustRuntimeStarted

    return ForkedAfterRustRuntimeStarted("native runtime started before fork")


def _native_panic() -> BaseException:
    return _NativePanic("tokenizer parser panicked")


@pytest.mark.parametrize("escaping_error", (_fork_guard_error, _native_panic), ids=("fork_guard", "native_panic"))
def test_retry_that_raises_past_failure_handling_still_retries_after_the_next_window(
    escaping_error: Callable[[], BaseException],
):
    model: Final = "databricks/databricks-meta-llama-3-3-70b-instruct"
    clock: Final = MagicMock(return_value=0.0)
    error: Final = escaping_error()
    retries: Final = SimpleQueue[Future[None]]()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="tokenizer-retry") as pool:

        def start_retry(retry: Callable[[], None]) -> None:
            retries.put(pool.submit(retry))

        outcomes: Final = _HuggingFaceTokenizerLoadOutcomes(clock=clock, start_retry=start_retry)
        with patch(
            "litellm.utils.tokenizer_dispatch.from_pretrained", side_effect=RuntimeError("HF unavailable")
        ) as from_pretrained:
            _return_huggingface_tokenizer(model, outcomes)
            clock.return_value = HUGGINGFACE_TOKENIZER_LOAD_RETRY_SECONDS
            from_pretrained.side_effect = error
            _return_huggingface_tokenizer(model, outcomes)
            raised: Final = retries.get(timeout=5).exception(timeout=5)
            from_pretrained.side_effect = None
            from_pretrained.return_value = sentinel.tokenizer
            inside_the_next_window: Final = _return_huggingface_tokenizer(model, outcomes)
            no_retry_inside_the_next_window: Final = retries.empty()
            clock.return_value = 2 * HUGGINGFACE_TOKENIZER_LOAD_RETRY_SECONDS
            _return_huggingface_tokenizer(model, outcomes)
            retries.get(timeout=5).result(timeout=5)
            after_the_next_window: Final = _return_huggingface_tokenizer(model, outcomes)
    assert raised is error
    assert isinstance(inside_the_next_window, _HuggingFaceTokenizerLoadFailure)
    assert no_retry_inside_the_next_window
    assert from_pretrained.call_count == 3
    assert after_the_next_window == {"type": "huggingface_tokenizer", "tokenizer": sentinel.tokenizer}


def test_process_forked_during_a_retry_starts_its_own_retry_instead_of_waiting_on_the_parents():
    model: Final = "databricks/databricks-meta-llama-3-3-70b-instruct"
    clock: Final = MagicMock(return_value=0.0)
    pid: Final = MagicMock(return_value=100)
    start_retry: Final = MagicMock()
    outcomes: Final = _HuggingFaceTokenizerLoadOutcomes(clock=clock, start_retry=start_retry, pid=pid)
    with patch(
        "litellm.utils.tokenizer_dispatch.from_pretrained", side_effect=RuntimeError("HF unavailable")
    ) as from_pretrained:
        _return_huggingface_tokenizer(model, outcomes)
        clock.return_value = HUGGINGFACE_TOKENIZER_LOAD_RETRY_SECONDS
        _return_huggingface_tokenizer(model, outcomes)
        _return_huggingface_tokenizer(model, outcomes)
        retries_started_by_the_parent: Final = start_retry.call_count
        pid.return_value = 101
        from_pretrained.side_effect = None
        from_pretrained.return_value = sentinel.tokenizer
        _return_huggingface_tokenizer(model, outcomes)
        start_retry.call_args.args[0]()
        in_the_forked_process: Final = _return_huggingface_tokenizer(model, outcomes)
    assert retries_started_by_the_parent == 1
    assert start_retry.call_count == 2
    assert in_the_forked_process == {"type": "huggingface_tokenizer", "tokenizer": sentinel.tokenizer}


def test_retry_thread_that_cannot_start_answers_the_count_and_retries_after_the_next_window():
    model: Final = "databricks/databricks-meta-llama-3-3-70b-instruct"
    clock: Final = MagicMock(return_value=0.0)
    thread_starts: Final = MagicMock(side_effect=(RuntimeError("can't start new thread"), None))

    def start_thread_then_retry(retry: Callable[[], None]) -> None:
        thread_starts()
        retry()

    outcomes: Final = _HuggingFaceTokenizerLoadOutcomes(clock=clock, start_retry=start_thread_then_retry)
    with patch(
        "litellm.utils.tokenizer_dispatch.from_pretrained", side_effect=RuntimeError("HF unavailable")
    ) as from_pretrained:
        _return_huggingface_tokenizer(model, outcomes)
        clock.return_value = HUGGINGFACE_TOKENIZER_LOAD_RETRY_SECONDS
        when_the_thread_cannot_start: Final = _return_huggingface_tokenizer(model, outcomes)
        from_pretrained.side_effect = None
        from_pretrained.return_value = sentinel.tokenizer
        inside_the_next_window: Final = _return_huggingface_tokenizer(model, outcomes)
        clock.return_value = 2 * HUGGINGFACE_TOKENIZER_LOAD_RETRY_SECONDS
        _return_huggingface_tokenizer(model, outcomes)
        after_the_next_window: Final = _return_huggingface_tokenizer(model, outcomes)
    assert isinstance(when_the_thread_cannot_start, _HuggingFaceTokenizerLoadFailure)
    assert isinstance(inside_the_next_window, _HuggingFaceTokenizerLoadFailure)
    assert from_pretrained.call_count == 2
    assert after_the_next_window == {"type": "huggingface_tokenizer", "tokenizer": sentinel.tokenizer}


def test_fork_guard_error_while_loading_a_tokenizer_is_raised_and_not_remembered():
    from litellm.rust_bridge.fork_guard import ForkedAfterRustRuntimeStarted

    _HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES.flush_cache()
    model: Final = "databricks/databricks-meta-llama-3-3-70b-instruct"
    forked: Final = ForkedAfterRustRuntimeStarted("native runtime started before fork")
    try:
        with patch("litellm.utils.tokenizer_dispatch.from_pretrained", side_effect=forked):
            with pytest.raises(ForkedAfterRustRuntimeStarted):
                _select_tokenizer_helper(model)
        with patch("litellm.utils.tokenizer_dispatch.from_pretrained", return_value=sentinel.tokenizer):
            loaded: Final = _select_tokenizer_helper(model)
        assert loaded["type"] == "huggingface_tokenizer"
        assert loaded["tokenizer"] is sentinel.tokenizer
    finally:
        _HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES.flush_cache()


def test_token_counter_with_anthropic_tool_use():
    """
    Test that _count_anthropic_content() correctly handles tool_use blocks.

    Validates that:
    - 'name' field is counted (string)
    - 'input' field is counted (dict serialized to string)
    - Metadata fields ('type', 'id') are skipped
    """
    messages = [
        {"role": "user", "content": "What's the weather in San Francisco?"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "I'll check the weather for you."},
                {
                    "type": "tool_use",
                    "id": "toolu_01234567890",  # Should be skipped
                    "name": "get_weather",  # Should be counted
                    "input": {  # Should be counted (serialized)
                        "location": "San Francisco, CA",
                        "unit": "fahrenheit",
                    },
                },
            ],
        },
    ]

    tokens = token_counter(model="gpt-3.5-turbo", messages=messages)
    assert tokens > 0, f"Expected positive token count, got {tokens}"
    # Should count: user message + "I'll check" text + "get_weather" name + input dict
    assert (
        tokens > 15
    ), f"Expected reasonable token count for message with tool_use, got {tokens}"


def test_token_counter_with_anthropic_tool_result():
    """
    Test that _count_anthropic_content() correctly handles tool_result blocks.

    Validates that:
    - 'content' field (when string) is counted
    - Metadata fields ('type', 'tool_use_id') are skipped
    - Full conversation with tool_use → tool_result flow works
    """
    messages = [
        {"role": "user", "content": "What's the weather in San Francisco?"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "toolu_01234567890",
                    "name": "get_weather",
                    "input": {"location": "San Francisco, CA"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01234567890",  # Should be skipped
                    "content": "The weather in San Francisco is 65°F and sunny.",  # Should be counted
                }
            ],
        },
    ]

    tokens = token_counter(model="gpt-3.5-turbo", messages=messages)
    assert tokens > 0, f"Expected positive token count, got {tokens}"
    assert (
        tokens > 25
    ), f"Expected reasonable token count for conversation with tool_result, got {tokens}"


def test_token_counter_with_nested_tool_result():
    """
    Test that _count_anthropic_content() recursively handles nested content lists.

    Validates that:
    - tool_result with 'content' as a list (not string) is handled
    - Nested content blocks are recursively counted via _count_content_list()
    - TypedDict inference correctly identifies list fields
    """
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01234567890",
                    "content": [  # Nested list - should recursively count
                        {
                            "type": "text",
                            "text": "The weather in San Francisco is 65°F and sunny.",
                        },
                        {"type": "text", "text": "UV index is moderate."},
                    ],
                }
            ],
        }
    ]

    tokens = token_counter(model="gpt-3.5-turbo", messages=messages)
    assert tokens > 0, f"Expected positive token count, got {tokens}"
    # Should count both nested text blocks
    assert (
        tokens > 15
    ), f"Expected reasonable token count for nested tool_result, got {tokens}"


def test_token_counter_tool_use_and_result_combined():
    """
    Test dynamic field inference with multiple tool_use and tool_result blocks.

    Validates that:
    - Multiple tool_use blocks in same message are handled
    - Multiple tool_result blocks in same message are handled
    - skip_fields correctly filters metadata across all blocks
    - Full realistic conversation flow works end-to-end
    """
    messages = [
        {
            "role": "user",
            "content": "What's the weather in San Francisco and New York?",
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "I'll check the weather in both cities for you.",
                },
                {
                    "type": "tool_use",
                    "id": "toolu_01A",
                    "name": "get_weather",
                    "input": {"location": "San Francisco, CA"},
                },
                {
                    "type": "tool_use",
                    "id": "toolu_01B",
                    "name": "get_weather",
                    "input": {"location": "New York, NY"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01A",
                    "content": "San Francisco: 65°F, sunny",
                },
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01B",
                    "content": "New York: 45°F, cloudy",
                },
            ],
        },
        {
            "role": "assistant",
            "content": "The weather in San Francisco is 65°F and sunny, while New York is cooler at 45°F and cloudy.",
        },
    ]

    tokens = token_counter(model="gpt-3.5-turbo", messages=messages)
    assert tokens > 0, f"Expected positive token count, got {tokens}"
    # Should count all text, tool names, inputs, and results
    assert (
        tokens > 60
    ), f"Expected substantial token count for full tool conversation, got {tokens}"


def test_token_counter_with_image_url():
    """
    Test that _count_image_tokens() correctly handles image_url content blocks.

    Validates that:
    - image_url as dict with 'url' and 'detail' is handled
    - image_url as string is handled
    - 'detail' field validation works ('low', 'high', 'auto')
    - calculate_img_tokens is called with correct parameters
    """
    # Test with dict format (detail: low)
    messages_dict = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What's in this image?"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "https://example.com/image.jpg",
                        "detail": "low",  # Should use low token count (85 base tokens)
                    },
                },
            ],
        }
    ]

    tokens_dict = token_counter(
        model="gpt-3.5-turbo",
        messages=messages_dict,
        use_default_image_token_count=True,  # Avoid actual HTTP request
    )
    assert tokens_dict > 0, f"Expected positive token count, got {tokens_dict}"
    assert tokens_dict > 85, f"Expected at least base image tokens, got {tokens_dict}"

    # Test with string format (defaults to auto/low)
    messages_str = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": "https://example.com/image.jpg",  # String format
                }
            ],
        }
    ]

    tokens_str = token_counter(
        model="gpt-3.5-turbo", messages=messages_str, use_default_image_token_count=True
    )
    assert (
        tokens_str > 0
    ), f"Expected positive token count for string image_url, got {tokens_str}"

    # Test invalid detail value raises error
    messages_invalid = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "https://example.com/image.jpg",
                        "detail": "invalid",  # Should raise ValueError
                    },
                }
            ],
        }
    ]

    with pytest.raises(ValueError, match="Invalid detail value") as exc_info:
        token_counter(model="gpt-3.5-turbo", messages=messages_invalid)
    e = exc_info.value
    assert "Invalid detail value" in str(
        e
    ), f"Expected detail validation error, got: {e}"


def test_token_counter_with_thinking_content():
    """
    Test that _count_content_list() correctly handles Claude's extended thinking content blocks.

    Validates that:
    - 'thinking' content type is recognized and counted
    - 'thinking' text field is counted
    - 'signature' field is skipped (opaque signature blob)
    - Full conversation with thinking blocks works
    """
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Analyze this complex problem: who came first, chicken or egg",
                }
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "This is actually a fascinating question that touches on philosophy, biology, and semantics. Let me break this down: The egg came first from an evolutionary biology perspective.",
                    "signature": "EqcLCkYICxgCKkCrqu6lP...",  # Should be skipped
                },
                {
                    "type": "text",
                    "text": "# The Chicken-or-Egg Question: A Multi-Layered Answer\n\n## **The Short Answer: The Egg Came First**",
                },
            ],
        },
        {"role": "user", "content": [{"type": "text", "text": "Thanks"}]},
    ]

    tokens = token_counter(
        model="anthropic/claude-sonnet-4-5-20250929", messages=messages
    )
    assert tokens > 0, f"Expected positive token count, got {tokens}"
    # Should count: user message + thinking text + response text + "Thanks"
    # The thinking text alone is ~30 tokens, plus other content should be > 50 total
    assert (
        tokens > 50
    ), f"Expected substantial token count for message with thinking, got {tokens}"

    # Test that thinking block without 'thinking' field doesn't crash (edge case)
    messages_no_thinking = [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    # No 'thinking' field - should count as 0 tokens
                    "signature": "EqcLCkYICxgCKkCrqu6lP...",
                },
                {"type": "text", "text": "Response"},
            ],
        }
    ]

    tokens_no_thinking = token_counter(
        model="anthropic/claude-sonnet-4-5-20250929", messages=messages_no_thinking
    )
    assert (
        tokens_no_thinking > 0
    ), f"Expected positive token count even with empty thinking, got {tokens_no_thinking}"
    # Should only count "Response" and message overhead
    assert (
        tokens_no_thinking < 15
    ), f"Expected minimal token count for empty thinking block, got {tokens_no_thinking}"


def test_token_counter_with_redacted_thinking_content():
    """
    A replayed redacted_thinking block (Anthropic redacted reasoning, or the /v1/messages bridge's stand-in
    for a reasoning item with no summary) counts zero tokens for its encrypted payload, like a thinking
    block with no text. It used to raise, which made is_prompt_caching_valid_prompt return False and the
    prompt_caching pre-call check stop pinning the deployment that held the cached prefix.
    """
    model = "anthropic/claude-sonnet-4-5-20250929"
    reply = {"type": "text", "text": "Draw from the box labeled Mixed, because that label must be wrong."}
    redacted_block = {"type": "redacted_thinking", "data": "EqQBCkYIBRgCKkBjZ2xhc3M" * 30}
    user_turn = {"role": "user", "content": [{"type": "text", "text": "Which box do you draw from?"}]}
    follow_up = {"role": "user", "content": [{"type": "text", "text": "Restate that in one sentence."}]}

    without_block = [user_turn, {"role": "assistant", "content": [reply]}, follow_up]
    with_block = [user_turn, {"role": "assistant", "content": [redacted_block, reply]}, follow_up]

    assert token_counter(model=model, messages=with_block) == token_counter(model=model, messages=without_block)


def test_token_counter_with_compaction_block():
    """
    A replayed on-demand compaction block (Anthropic's signed summary of the earlier turns) counts its
    summary text like a text block and nothing for its signature. It used to raise, which turned every
    /v1/messages/count_tokens call on a compacted history into a 500 once the provider count fell back here.
    """
    model = "anthropic/claude-sonnet-5-5"
    summary = "The user is building a recipe app in Python and asked for one-sentence class descriptions."
    follow_up = {"role": "user", "content": [{"type": "text", "text": "Now do the same for Ingredient."}]}
    signed_block = {"type": "compaction", "content": summary, "signature": "EqQBCkYIBRgCKkBjZ2xhc3M" * 40}

    as_compaction = [{"role": "assistant", "content": [signed_block]}, follow_up]
    unsigned = [{"role": "assistant", "content": [{"type": "compaction", "content": summary}]}, follow_up]
    as_text = [{"role": "assistant", "content": [{"type": "text", "text": summary}]}, follow_up]

    assert token_counter(model=model, messages=as_compaction) == token_counter(model=model, messages=as_text)
    assert token_counter(model=model, messages=unsigned) == token_counter(model=model, messages=as_text)


@pytest.mark.parametrize("model", ("anthropic/claude-sonnet-5-5", "gpt-5.4-mini", "deepseek/deepseek-v4-flash"))
def test_token_counter_counts_nothing_for_a_fallback_block(model: str) -> None:
    user_turn: Final = {"role": "user", "content": "hi"}
    reply: Final = {"type": "text", "text": "Hello"}
    fallback_block: Final = {
        "type": "fallback",
        "from": {"model": "first-model"},
        "to": {"model": "second-model"},
        "trigger": {"type": "refusal", "category": "cyber"},
    }

    with_block: Final = [user_turn, {"role": "assistant", "content": [reply, fallback_block, reply]}]
    without_block: Final = [user_turn, {"role": "assistant", "content": [reply, reply]}]

    assert token_counter(model=model, messages=with_block) == token_counter(model=model, messages=without_block)


@pytest.mark.parametrize("model", ("anthropic/claude-sonnet-5-5", "gpt-5.4-mini", "deepseek/deepseek-v4-flash"))
def test_token_counter_counts_the_text_a_fallback_block_carries_like_a_text_block(model: str) -> None:
    user_turn: Final = {"role": "user", "content": "hi"}
    carried: Final = "Text a caller put on the block. " * 20

    with_fallback: Final = [user_turn, {"role": "assistant", "content": [{"type": "fallback", "text": carried}]}]
    with_text: Final = [user_turn, {"role": "assistant", "content": [{"type": "text", "text": carried}]}]

    assert token_counter(model=model, messages=with_fallback) == token_counter(model=model, messages=with_text)


def test_token_counter_counts_chat_compaction_blocks_like_their_summary_text():
    """
    Chat clients replay a compaction block in the assistant message's provider_specific_fields, and inference
    sends it to Anthropic as a content block, so the local count includes its summary text and skips its signature.
    """
    model = "anthropic/claude-sonnet-5-5"
    summary = "The user is building a recipe app in Python and asked for one-sentence class descriptions."
    follow_up = {"role": "user", "content": "Now do the same for Ingredient."}
    signed_block = {"type": "compaction", "content": summary, "signature": "EqQBCkYIBRgCKkBjZ2xhc3M" * 40}

    replayed = [
        {"role": "assistant", "content": None, "provider_specific_fields": {"compaction_blocks": [signed_block]}},
        follow_up,
    ]
    as_text = [{"role": "assistant", "content": summary}, follow_up]

    assert token_counter(model=model, messages=replayed) == token_counter(model=model, messages=as_text)


class _BosEncoder:
    def encode_batch_fast(self, texts: list[str]) -> list[list[int]]:
        return [[0] * (len(text.split()) + 1) for text in texts]


def test_token_counter_charges_nothing_for_a_chat_compaction_block_with_no_summary():
    """
    A tokenizer that prepends a BOS token charges one token for the empty string, so a replayed
    compaction block with an empty summary must not reach it, like an empty thinking block.
    """
    model = "anthropic/claude-sonnet-5-5"
    tokenizer = {"type": "huggingface_tokenizer", "tokenizer": _BosEncoder()}
    follow_up = {"role": "user", "content": "Now do the same for Ingredient."}
    replayed = [
        {
            "role": "assistant",
            "content": None,
            "provider_specific_fields": {"compaction_blocks": [{"type": "compaction", "content": ""}]},
        },
        follow_up,
    ]
    bare = [{"role": "assistant", "content": None}, follow_up]

    assert token_counter(model=model, messages=replayed, custom_tokenizer=tokenizer) == token_counter(
        model=model, messages=bare, custom_tokenizer=tokenizer
    )


def test_count_content_list_skips_the_tokenizer_for_empty_block_text():
    """
    An empty thinking block, a redacted_thinking block (no thinking text at all) and a compaction
    block with no summary carry no tokens, even under a tokenizer that charges for the empty string
    (the llama-2 tokenizer prepends its BOS token to every encode call). Counting them through the
    tokenizer added one token per block on such models.
    """
    from litellm.litellm_core_utils.token_counter import _count_content_list

    def charges_for_empty_text(text: str) -> int:
        return len(text.split()) + 1

    empty_blocks = [
        {"type": "thinking", "thinking": "", "signature": "EqcLCkYICxgCKkCrqu6lP..."},
        {"type": "thinking", "thinking": None, "signature": "EqcLCkYICxgCKkCrqu6lP..."},
        {"type": "redacted_thinking", "data": "EmwKAhgBEgy3va3pzix/LafPsn4aDFIT2Xlxh0L5L8rLVyIw"},
        {"type": "compaction", "content": ""},
        {"type": "text", "text": ""},
    ]

    assert _count_content_list(charges_for_empty_text, empty_blocks, False, None) == 0
    assert _count_content_list(charges_for_empty_text, [{"type": "thinking", "thinking": "two words"}], False, None) == 3


def test_token_counter_with_tool_reference_block():
    """
    Regression test: a message containing an Anthropic tool-search
    `tool_reference` content block must NOT raise.

    Before the fix, token_counter raised
    `Invalid content item type: tool_reference`. On the streaming
    anthropic_messages proxy path this nulled response_cost and caused the
    SpendLogs row to be dropped, silently undercounting cost. token_counter
    must instead count the referenced tool name and return a positive count.
    """
    messages = [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Let me look up the right tool."},
                {"type": "tool_reference", "tool_name": "search_knowledge_base"},
            ],
        }
    ]

    # Must not raise, and must produce a positive token count.
    tokens = token_counter_new(
        model="anthropic/claude-sonnet-4-5-20250929", messages=messages
    )
    assert tokens > 0, f"Expected positive token count, got {tokens}"

    # A tool_reference with no/empty tool_name must also be handled gracefully.
    messages_empty = [
        {
            "role": "assistant",
            "content": [{"type": "tool_reference", "tool_name": ""}],
        }
    ]
    tokens_empty = token_counter_new(
        model="anthropic/claude-sonnet-4-5-20250929", messages=messages_empty
    )
    assert tokens_empty >= 0


@pytest.mark.parametrize("model", ["gpt-4o", "azure/gpt-4o", "openai/gpt-5.9"])
@pytest.mark.parametrize("refusal", ["I cannot help with that request.", ""])
def test_assistant_refusal_part_counts_like_the_same_words_in_a_text_part(refusal: str, model: str) -> None:
    def history(part: Mapping[str, object]) -> list[dict[str, object]]:
        return [
            {"role": "user", "content": "A request"},
            {"role": "assistant", "content": [part]},
            {"role": "user", "content": "Please suggest a safe alternative."},
        ]

    as_refusal: Final = history({"type": "refusal", "refusal": refusal})
    as_text: Final = token_counter_new(model=model, messages=history({"type": "text", "text": refusal}))

    assert token_counter_new(model=model, messages=as_refusal) == as_text
    assert messages_reach_token_count(model=model, messages=as_refusal, threshold=as_text)
    assert not messages_reach_token_count(model=model, messages=as_refusal, threshold=as_text + 1)


@pytest.mark.parametrize(
    "model",
    [
        "anthropic/claude-sonnet-4-5",
        "gemini/gemini-2.5-flash",
        "vertex_ai/gemini-2.5-pro",
        "bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
        "",
    ],
)
def test_refusal_part_stays_uncountable_for_a_model_whose_provider_is_not_sent_the_refusal_turn(model: str) -> None:
    history: Final = [
        {"role": "user", "content": "A request"},
        {"role": "assistant", "content": [{"type": "refusal", "refusal": "I cannot help with that request."}]},
        {"role": "user", "content": "Please suggest a safe alternative."},
    ]

    with pytest.raises(UnsupportedContentTypeError, match="refusal"):
        token_counter_new(model=model, messages=history)
    with pytest.raises(UnsupportedContentTypeError, match="refusal"):
        messages_reach_token_count(model=model, messages=history, threshold=1_000)


def _history_with_assistant_parts(*parts: Mapping[str, object]) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "Which option is cheaper?"},
        {"role": "assistant", "content": [*parts, {"type": "text", "text": "The second one."}]},
        {"role": "user", "content": "Why?"},
    ]


_REASONING_SUMMARY: Final = "Compare both prices first."
_REASONING_CONTENT: Final = "The second option costs less per unit."


_REASONING_MODELS: Final = (
    "mistral/mistral-small-latest",
    "gemini/gemini-2.5-flash",
    "anthropic/claude-sonnet-4-5",
    "databricks/databricks-claude-sonnet-4",
    "gpt-4o",
    "",
)
_REASONING_ENCRYPTED_CONTENT: Final = "gAAAA" + "Q9xZ7bK2" * 2_000


@pytest.mark.parametrize("model", _REASONING_MODELS)
@pytest.mark.parametrize(
    "unsent_fields",
    [
        {"summary": [], "encrypted_content": _REASONING_ENCRYPTED_CONTENT},
        {"content": [{"type": "reasoning_text", "text": _REASONING_CONTENT}], "status": "completed"},
        {"text": "", "summary": None, "encrypted_content": _REASONING_CONTENT},
        {},
    ],
)
def test_reasoning_item_without_text_or_summary_adds_no_tokens(unsent_fields: Mapping[str, object], model: str) -> None:
    with_reasoning: Final = _history_with_assistant_parts({"type": "reasoning", "id": "rs_1", **unsent_fields})
    without: Final = token_counter_new(model=model, messages=_history_with_assistant_parts())

    assert token_counter_new(model=model, messages=with_reasoning) == without
    assert messages_reach_token_count(model=model, messages=with_reasoning, threshold=without)
    assert not messages_reach_token_count(model=model, messages=with_reasoning, threshold=without + 1)


@pytest.mark.parametrize("model", _REASONING_MODELS)
@pytest.mark.parametrize(
    ("sent_fields", "carried_texts"),
    [
        ({"summary": [{"type": "summary_text", "text": _REASONING_SUMMARY}]}, [_REASONING_SUMMARY]),
        ({"summary": _REASONING_SUMMARY}, [_REASONING_SUMMARY]),
        (
            {"summary": [{"type": "summary_text", "text": "", "signature": _REASONING_CONTENT}]},
            [_REASONING_CONTENT],
        ),
        (
            {"text": _REASONING_CONTENT, "summary": [{"type": "summary_text", "text": _REASONING_SUMMARY}]},
            [_REASONING_CONTENT, _REASONING_SUMMARY],
        ),
    ],
)
def test_reasoning_item_counts_its_text_and_summary_and_nothing_else(
    sent_fields: Mapping[str, object], carried_texts: Sequence[str], model: str
) -> None:
    replayed: Final = _history_with_assistant_parts(
        {
            "type": "reasoning",
            "id": "rs_1",
            "status": "completed",
            "encrypted_content": _REASONING_ENCRYPTED_CONTENT,
            **sent_fields,
        }
    )
    sent_only: Final = token_counter_new(
        model=model, messages=_history_with_assistant_parts({"type": "reasoning", **sent_fields})
    )
    carried: Final = token_counter_new(
        model=model,
        messages=_history_with_assistant_parts(*({"type": "text", "text": text} for text in carried_texts)),
    )

    assert token_counter_new(model=model, messages=replayed) == sent_only
    assert sent_only >= carried
    assert messages_reach_token_count(model=model, messages=replayed, threshold=sent_only)
    assert not messages_reach_token_count(model=model, messages=replayed, threshold=sent_only + 1)


@pytest.mark.parametrize("model", _REASONING_MODELS)
def test_reasoning_item_with_only_a_text_counts_as_that_text(model: str) -> None:
    with_reasoning: Final = _history_with_assistant_parts({"type": "reasoning", "id": "rs_1", "text": _REASONING_SUMMARY})
    as_text: Final = _history_with_assistant_parts({"type": "text", "text": _REASONING_SUMMARY})

    assert token_counter_new(model=model, messages=with_reasoning) == token_counter_new(model=model, messages=as_text)


def test_reasoning_item_summary_padding_is_never_counted_as_free() -> None:
    plain: Final = token_counter_new(model="gpt-4o", messages=_history_with_assistant_parts({"type": "reasoning"}))
    padded: Final = token_counter_new(
        model="gpt-4o",
        messages=_history_with_assistant_parts(
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "x"}] * 2_000}
        ),
    )

    assert padded - plain >= 2_000


def test_count_content_list_rejects_unknown_type():
    """
    An unrecognized content block type must raise, naming the type, so a
    future block type isn't silently dropped.
    """
    from litellm.litellm_core_utils.token_counter import _count_content_list

    with pytest.raises(
        ValueError, match=r"^The token counter can't count content blocks of type totally_unknown_block$"
    ):
        _count_content_list(
            count_function=len,
            content_list=[{"type": "totally_unknown_block"}],
            use_default_image_token_count=False,
            default_token_count=None,
        )


_CLAUDE: Final = "anthropic/claude-sonnet-5-5"
_REMOVE_WEATHER: Final = {"type": "tool_removal", "tool": {"type": "tool_reference", "name": "get_weather"}}


def _weather_tool(description: str, *extra_properties: str) -> dict[str, object]:
    return {
        "name": "get_weather",
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                **{name: {"type": "string"} for name in extra_properties},
            },
            "required": ["city"],
        },
    }


def _add_definition(definition: Mapping[str, object]) -> dict[str, object]:
    return {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": definition}}


def _conversation(*system_blocks: Mapping[str, object]) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "What is the weather in Paris?"},
        {"role": "system", "content": [{"type": "text", "text": "Your tools changed."}, *system_blocks]},
    ]


def _then_remove_weather(messages: list[dict[str, object]]) -> list[dict[str, object]]:
    return [*messages, {"role": "user", "content": "Never mind."}, {"role": "system", "content": [_REMOVE_WEATHER]}]


def test_tool_addition_counts_an_inline_definition_like_the_same_tool_declared_in_tools() -> None:
    brief: Final = _weather_tool("Weather.")
    detailed: Final = _weather_tool("Current weather, temperature and wind for a city.", "country", "date")
    add_by_reference: Final = {"type": "tool_addition", "tool": {"type": "tool_reference", "name": "get_weather"}}
    by_reference: Final = _conversation(add_by_reference)

    inline_delta: Final = token_counter_new(model=_CLAUDE, messages=_conversation(_add_definition(detailed))) - (
        token_counter_new(model=_CLAUDE, messages=_conversation(_add_definition(brief)))
    )
    declared_delta: Final = token_counter_new(model=_CLAUDE, messages=by_reference, tools=[detailed]) - (
        token_counter_new(model=_CLAUDE, messages=by_reference, tools=[brief])
    )

    assert declared_delta > 0
    assert inline_delta == declared_delta


@pytest.mark.parametrize("change", ["tool_addition", "tool_removal"])
@pytest.mark.parametrize(
    ("target", "referenced_names"),
    [
        ({"type": "tool_reference", "name": "get_weather"}, ("get_weather",)),
        ({"type": "mcp_tool_reference", "server_name": "calendar", "name": "list_events"}, ("calendar", "list_events")),
        ({"type": "mcp_toolset_reference", "server_name": "calendar"}, ("calendar",)),
    ],
    ids=["tool_reference", "mcp_tool_reference", "mcp_toolset_reference"],
)
def test_tool_change_by_reference_counts_the_referenced_names(
    change: str, target: dict[str, object], referenced_names: tuple[str, ...]
) -> None:
    counted: Final = _count_content_list(len, [{"type": change, "tool": target}], False, None)

    assert counted == sum(map(len, referenced_names))


def test_tool_removal_never_subtracts_an_earlier_inline_definition() -> None:
    with_definition: Final = _conversation(_add_definition(_weather_tool("Current weather for a city.")))
    without_definition: Final = _conversation()

    removal_with_definition: Final = token_counter_new(
        model=_CLAUDE, messages=_then_remove_weather(with_definition)
    ) - token_counter_new(model=_CLAUDE, messages=with_definition)
    removal_without_definition: Final = token_counter_new(
        model=_CLAUDE, messages=_then_remove_weather(without_definition)
    ) - token_counter_new(model=_CLAUDE, messages=without_definition)

    assert removal_with_definition > 0
    assert removal_with_definition == removal_without_definition


def test_messages_reach_token_count_agrees_with_token_counter_across_tool_changes() -> None:
    messages: Final = _then_remove_weather(_conversation(_add_definition(_weather_tool("Current weather for a city."))))
    total: Final = token_counter_new(model=_CLAUDE, messages=messages)

    reached: Final = (
        messages_reach_token_count(model=_CLAUDE, messages=messages, threshold=total),
        messages_reach_token_count(model=_CLAUDE, messages=messages, threshold=total + 1),
    )

    assert reached == (True, False)


def test_counting_tool_changes_leaves_the_messages_unchanged() -> None:
    messages: Final = _then_remove_weather(_conversation(_add_definition(_weather_tool("Current weather for a city."))))
    sent: Final = copy.deepcopy(messages)

    token_counter_new(model=_CLAUDE, messages=messages)
    messages_reach_token_count(model=_CLAUDE, messages=messages, threshold=1)

    assert messages == sent


@pytest.mark.parametrize(
    "tool_change",
    [
        {"type": "tool_addition", "tool": {"type": "future_reference", "name": "get_weather"}},
        {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": "get_weather"}},
        {"type": "tool_removal"},
    ],
    ids=["unknown_target_type", "definition_not_an_object", "missing_target"],
)
def test_tool_change_with_an_unrecognized_target_stays_unsupported(tool_change: dict[str, object]) -> None:
    with pytest.raises(UnsupportedContentTypeError, match=r"^The token counter can't count tool changes whose target"):
        _count_content_list(len, [tool_change], False, None)


@pytest.mark.parametrize(
    "source",
    [
        {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="},
        {"type": "url", "url": "https://example.com/image.png"},
        {"type": "file", "file_id": "file-abc123"},
    ],
    ids=["base64", "url", "file"],
)
def test_token_counter_with_anthropic_image_block(source: dict[str, str]):
    """Anthropic `image` blocks must count for every source variant, not raise `Invalid content item type` (which the router's context-window pre-call check swallows into an unfiltered dispatch)."""
    from litellm.constants import DEFAULT_IMAGE_TOKEN_COUNT

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {"type": "image", "source": source},
            ],
        }
    ]

    tokens = token_counter(
        model="anthropic/claude-sonnet-4-5-20250929",
        messages=messages,
        use_default_image_token_count=True,
    )
    assert tokens > DEFAULT_IMAGE_TOKEN_COUNT, (
        f"Expected the image block to contribute tokens, got {tokens}"
    )


def test_anthropic_image_block_matches_equivalent_image_url():
    """An Anthropic `image` block prices identically to the OpenAI `image_url` carrying the same bytes."""
    anthropic_messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "iVBORw0KGgo=",
                    },
                }
            ],
        }
    ]
    openai_messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
                }
            ],
        }
    ]

    anthropic_tokens = token_counter(
        model="anthropic/claude-sonnet-4-5-20250929", messages=anthropic_messages
    )
    openai_tokens = token_counter(
        model="anthropic/claude-sonnet-4-5-20250929", messages=openai_messages
    )
    assert anthropic_tokens == openai_tokens


def test_anthropic_image_block_nested_in_tool_result():
    """An `image` block nested in a `tool_result.content` list is counted through the same recursion."""
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_01",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "iVBORw0KGgo=",
                            },
                        }
                    ],
                }
            ],
        }
    ]

    tokens = token_counter(
        model="anthropic/claude-sonnet-4-5-20250929",
        messages=messages,
        use_default_image_token_count=True,
    )
    assert tokens > 0


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ({"type": "base64", "media_type": "image/jpeg", "data": "/9j/4AAQ"}, "data:image/jpeg;base64,/9j/4AAQ"),
        ({"type": "url", "url": "https://example.com/image.png"}, "https://example.com/image.png"),
        ({"type": "file", "file_id": "file-abc123"}, ""),
    ],
    ids=["base64", "url", "file"],
)
def test_anthropic_image_source_resolves_to_what_the_image_pricer_reads(source: dict[str, str], expected: str):
    """base64 sources become a data URI, url sources pass through, file sources resolve to an empty string."""
    from litellm.litellm_core_utils.token_counter import _anthropic_image_source_data

    assert _anthropic_image_source_data(source) == expected


def test_anthropic_image_block_with_empty_base64_data():
    """A base64 source with empty `data` prices as an image rather than raising."""
    from litellm.litellm_core_utils.token_counter import _count_content_list

    tokens = _count_content_list(
        count_function=len,
        content_list=[
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ""}}
        ],
        use_default_image_token_count=False,
        default_token_count=None,
    )
    assert tokens > 0


@pytest.mark.parametrize(
    "block, expected",
    (
        (
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": {"status": "done"}},
            "{'status': 'done'}",
        ),
        (
            {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {"query": "release"}},
            "web_search{'query': 'release'}",
        ),
        (
            {
                "type": "mcp_tool_use",
                "id": "mcp_1",
                "server_name": "notes",
                "name": "lookup",
                "input": {"q": "release"},
            },
            "lookup{'q': 'release'}",
        ),
        (
            {
                "type": "web_search_tool_result",
                "tool_use_id": "srv_1",
                "content": [
                    {
                        "type": "web_search_result",
                        "url": "https://example.invalid",
                        "title": "Release",
                        "snippet": "Streaming added.",
                        "encrypted_content": "opaque" * 1000,
                        "page_age": "yesterday",
                    }
                ],
            },
            "https://example.invalidReleaseStreaming added.",
        ),
        (
            {
                "type": "web_fetch_tool_result",
                "tool_use_id": "srv_1",
                "content": {
                    "type": "web_fetch_result",
                    "url": "https://example.invalid",
                    "retrieved_at": "metadata",
                    "content": {
                        "type": "document",
                        "title": "Release",
                        "source": {"type": "text", "media_type": "text/plain", "data": "Streaming added."},
                    },
                },
            },
            "https://example.invalidReleaseStreaming added.",
        ),
        (
            {
                "type": "code_execution_tool_result",
                "tool_use_id": "srv_1",
                "content": {
                    "type": "code_execution_result",
                    "stdout": "42",
                    "stderr": "warning",
                    "return_code": 0,
                    "content": [{"type": "code_execution_output", "file_id": "opaque-file-id"}],
                },
            },
            "42warning",
        ),
        (
            {
                "type": "code_execution_tool_result",
                "tool_use_id": "srv_1",
                "content": {
                    "type": "encrypted_code_execution_result",
                    "encrypted_stdout": "opaque" * 1000,
                    "stderr": "warning",
                    "return_code": 0,
                    "content": [],
                },
            },
            "warning",
        ),
        (
            {
                "type": "mcp_tool_result",
                "tool_use_id": "mcp_1",
                "is_error": False,
                "content": [{"type": "text", "text": "Streaming added."}],
            },
            "Streaming added.",
        ),
        (
            {
                "type": "mcp_tool_result",
                "tool_use_id": "mcp_1",
                "content": {"type": "text", "text": "Streaming added."},
            },
            "Streaming added.",
        ),
        (
            {
                "type": "bash_code_execution_tool_result",
                "tool_use_id": "srv_1",
                "content": {
                    "type": "bash_code_execution_result",
                    "stdout": "42",
                    "stderr": "warning",
                    "return_code": 0,
                    "content": [{"type": "bash_code_execution_output", "file_id": "opaque-file-id"}],
                },
            },
            "42warning",
        ),
        (
            {
                "type": "text_editor_code_execution_tool_result",
                "tool_use_id": "srv_1",
                "content": {
                    "type": "text_editor_code_execution_view_result",
                    "content": "print(42)",
                    "file_type": "text",
                    "num_lines": 1,
                },
            },
            "print(42)",
        ),
        (
            {
                "type": "text_editor_code_execution_tool_result",
                "tool_use_id": "srv_1",
                "content": {
                    "type": "text_editor_code_execution_str_replace_result",
                    "lines": ["first", "second"],
                    "old_lines": 1,
                    "new_lines": 2,
                },
            },
            "firstsecond",
        ),
        (
            {
                "type": "text_editor_code_execution_tool_result",
                "tool_use_id": "srv_1",
                "content": {"type": "text_editor_code_execution_create_result", "is_file_update": False},
            },
            "",
        ),
    ),
)
def test_token_counter_counts_anthropic_tool_readable_content(block: Mapping[str, object], expected: str) -> None:
    from litellm.litellm_core_utils.token_counter import _count_content_list

    assert _count_content_list(len, [block], False, None) == len(expected)


def test_token_counter_bounds_nested_server_results_and_honors_the_fallback() -> None:
    from functools import reduce

    from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
    from litellm.litellm_core_utils.token_counter import UnsupportedContentTypeError, _count_content_list

    def wrap(content: Mapping[str, object], _: int) -> Mapping[str, object]:
        return {"type": "web_fetch_result", "content": content}

    leaf: Final[Mapping[str, object]] = {"type": "web_fetch_result", "url": "https://example.invalid"}
    block: Final = reduce(wrap, range(DEFAULT_MAX_RECURSE_DEPTH + 1), leaf)

    with pytest.raises(UnsupportedContentTypeError, match="nesting exceeds the token counter limit"):
        _count_content_list(len, [block], False, None)
    assert _count_content_list(len, [block], False, 123) == 123


@pytest.mark.parametrize(
    "tool", ("web_search", "web_fetch", "code_execution", "bash_code_execution", "text_editor_code_execution")
)
def test_token_counter_counts_server_tool_errors(tool: str) -> None:
    from litellm.litellm_core_utils.token_counter import _count_content_list

    block: Final = {
        "type": f"{tool}_tool_result",
        "tool_use_id": "srv_1",
        "content": {"type": f"{tool}_tool_result_error", "error_code": "unavailable"},
    }
    assert _count_content_list(len, [block], False, None) == len("unavailable")


@pytest.mark.parametrize(
    ("media", "expected"),
    (
        ({"type": "image", "source": {"type": "url", "url": "https://example.invalid/a.png"}}, None),
        (
            {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "Streaming added."}},
            len("Streaming added."),
        ),
    ),
    ids=("image", "document"),
)
def test_token_counter_counts_a_single_media_block_in_a_tool_result_like_a_one_item_list(
    media: Mapping[str, object], expected: int | None
) -> None:
    from litellm.constants import DEFAULT_IMAGE_TOKEN_COUNT
    from litellm.litellm_core_utils.token_counter import _count_content_list

    def count(content: object) -> int:
        return _count_content_list(
            len, [{"type": "mcp_tool_result", "tool_use_id": "mcp_1", "content": content}], True, None
        )

    assert count(media) == count([media]) == (DEFAULT_IMAGE_TOKEN_COUNT if expected is None else expected)


@pytest.mark.parametrize(
    "block",
    (
        {"type": "web_search_tool_result", "tool_use_id": "srv_1", "content": [{"url": "https://example.invalid"}]},
        {"type": "code_execution_tool_result", "tool_use_id": "srv_1", "content": {"type": "future_result"}},
        {"type": "web_fetch_tool_result", "tool_use_id": "srv_1", "content": {"url": "https://example.invalid"}},
    ),
    ids=("result-without-type", "unknown-result-type", "mapping-without-type"),
)
@pytest.mark.parametrize("nested", (False, True), ids=("assistant-content", "tool-result"))
def test_malformed_server_tool_block_is_unsupported_content(block: Mapping[str, object], nested: bool) -> None:
    from litellm.litellm_core_utils.token_counter import UnsupportedContentTypeError, _count_content_list

    content: Final = [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [block]}] if nested else [block]

    with pytest.raises(
        UnsupportedContentTypeError,
        match=rf"^The token counter can't read the content field of a {block['type']} block: ",
    ):
        _count_content_list(len, content, False, None)
    assert _count_content_list(len, content, False, 7) == 7


def test_token_counter_counts_anthropic_search_result_text() -> None:
    from litellm.litellm_core_utils.token_counter import _count_content_list

    search_result: Final = {
        "type": "search_result",
        "source": "https://example.invalid/notes",
        "title": "Project notes",
        "content": [{"type": "text", "text": "The code word is 7f3a."}],
        "citations": {"enabled": True},
    }

    assert _count_content_list(len, [search_result], False, None) == len(
        "https://example.invalid/notesProject notesThe code word is 7f3a."
    )


def test_token_counter_counts_a_search_result_without_a_title() -> None:
    from litellm.litellm_core_utils.token_counter import _count_content_list

    search_result: Final = {
        "type": "search_result",
        "source": "https://example.invalid/notes",
        "content": [{"type": "text", "text": "The code word is 7f3a."}],
    }

    assert _count_content_list(len, [search_result], False, None) == len(
        "https://example.invalid/notesThe code word is 7f3a."
    )


@pytest.mark.parametrize("container", (None, "tool_result", "web_search_tool_result"))
def test_unknown_content_type_remains_a_value_error_with_an_optional_fallback(container: str | None) -> None:
    from litellm.litellm_core_utils.token_counter import _count_content_list

    unknown: Final = {"type": "future_block"}
    content: Final = [{"type": container, "tool_use_id": "toolu_1", "content": [unknown]}] if container else [unknown]

    with pytest.raises(ValueError, match=r"^The token counter can't count content blocks of type future_block$"):
        _count_content_list(len, content, False, None)
    assert _count_content_list(len, content, False, 7) == 7


def test_anthropic_image_block_without_source_raises():
    """An `image` block with no `source` raises, matching the OpenAI `image_url`-without-`url` behavior."""
    from litellm.litellm_core_utils.token_counter import _count_content_list

    with pytest.raises(ValueError, match="Error getting number of tokens from content list"):
        _count_content_list(
            count_function=len,
            content_list=[{"type": "image"}],
            use_default_image_token_count=False,
            default_token_count=None,
        )

    # ... and `default_token_count`, the caller's opt-out from raising, still wins.
    assert (
        _count_content_list(
            count_function=len,
            content_list=[{"type": "image"}],
            use_default_image_token_count=False,
            default_token_count=7,
        )
        == 7
    )


def _count_user_content(content: list[dict], model: str = "anthropic/claude-fable-5") -> int:
    from litellm.litellm_core_utils.token_counter import token_counter

    return token_counter(
        model=model,
        messages=[{"role": "user", "content": content}],
        use_default_image_token_count=True,
    )


@pytest.mark.parametrize(
    "source",
    [
        {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0xLjQK"},
        {"type": "url", "url": "https://example.com/report.pdf"},
        {"type": "file", "file_id": "file-abc123"},
    ],
    ids=["base64", "url", "file"],
)
def test_anthropic_document_block_with_opaque_source_is_priced_like_an_image(source: dict[str, str]):
    """A `document` with no readable pages (a bare PDF header, a URL, a file id) is priced like an `image`, not raised on."""
    prompt = {"type": "text", "text": "Summarize this file."}

    assert _count_user_content([prompt, {"type": "document", "source": source}]) == _count_user_content(
        [prompt, {"type": "image", "source": source}]
    )


def test_anthropic_document_block_text_sources_count_their_text():
    """`text` and `content` document sources count the text they carry, as inline text blocks would."""
    prompt = {"type": "text", "text": "Summarize this file."}
    body = {"type": "text", "text": "Revenue grew eleven percent while churn fell to two percent."}
    picture = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}

    text_source = {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": body["text"]}}
    assert _count_user_content([prompt, text_source]) == _count_user_content([prompt, body])

    string_content = {"type": "document", "source": {"type": "content", "content": body["text"]}}
    assert _count_user_content([prompt, string_content]) == _count_user_content([prompt, body])

    block_content = {"type": "document", "source": {"type": "content", "content": [body, picture]}}
    assert _count_user_content([prompt, block_content]) == _count_user_content([prompt, body, picture])


def test_anthropic_document_title_and_context_add_their_tokens():
    prompt = {"type": "text", "text": "Summarize this file."}
    source = {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0xLjQK"}
    described = {"type": "document", "source": source, "title": "Q3 board packet", "context": "Shared by finance"}

    assert _count_user_content([prompt, described]) == _count_user_content(
        [
            prompt,
            {"type": "text", "text": "Q3 board packet"},
            {"type": "text", "text": "Shared by finance"},
            {"type": "document", "source": source},
        ]
    )


def test_openai_file_block_prices_like_the_equivalent_anthropic_document():
    """An inline `file` is a `document` in the chat-completions dialect, so it must price identically, not raise.

    Before the fix `file` was missing from the content-block match even though `ChatCompletionFileObject`
    is in the union this counter accepts, so every local count of a Responses `input_file` raised
    `Invalid content item type: file` and surfaced as a 500 on /v1/responses/input_tokens.
    """
    prompt = {"type": "text", "text": "Summarize this file."}
    inline_file = {
        "type": "file",
        "file": {"filename": "report.pdf", "file_data": "data:application/pdf;base64,JVBERi0xLjQK"},
    }
    document = {
        "type": "document",
        "title": "report.pdf",
        "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0xLjQK"},
    }

    assert _count_user_content([prompt, inline_file]) == _count_user_content([prompt, document])
    assert _count_user_content([prompt, inline_file]) > _count_user_content([prompt])

    readable: Final = _pdf_base64(("Revenue grew eleven percent while churn fell to two percent.",))
    readable_file: Final = {"type": "file", "file": {"filename": "report.pdf", "file_data": "data:application/pdf;base64," + readable}}
    readable_document: Final = {"type": "document", "title": "report.pdf", "source": _pdf_source(readable)}
    assert _count_user_content([prompt, readable_file]) == _count_user_content([prompt, readable_document])
    assert _count_user_content([prompt, readable_file]) > _count_user_content([prompt, inline_file])


def test_openai_file_block_without_inline_bytes_counts_what_it_carries():
    """A `file` block naming an uploaded file has no bytes to price, so it adds only the filename's tokens."""
    prompt = {"type": "text", "text": "Summarize this file."}

    by_id = {"type": "file", "file": {"file_id": "file-abc123"}}
    assert _count_user_content([prompt, by_id]) == _count_user_content([prompt])

    named = {"type": "file", "file": {"file_id": "file-abc123", "filename": "report.pdf"}}
    assert _count_user_content([prompt, named]) == _count_user_content(
        [prompt, {"type": "text", "text": "report.pdf"}]
    )


def _pdf_source(pdf_base64: str) -> dict[str, str]:
    return {"type": "base64", "media_type": "application/pdf", "data": pdf_base64}


def test_base64_pdf_document_counts_every_page_text_and_rendering():
    """A base64 PDF is read page by page: each page costs its text plus the image Anthropic renders it to.

    Before the fix the whole document was priced as one 85-token image, so a count_tokens call that fell back
    to the local counter answered 116 for a 12-page PDF the provider then billed at 35941 input tokens.
    """
    prompt: Final = {"type": "text", "text": "Summarize this file."}
    first: Final = "Revenue grew eleven percent while churn fell to two percent."
    second: Final = "Headcount is flat and the office lease was renewed for three years."
    base: Final = _count_user_content([prompt])
    blank_page: Final = _count_user_content([prompt, {"type": "document", "source": _pdf_source(_pdf_base64(("",)))}]) - base

    assert blank_page > 0
    assert _count_user_content([prompt, {"type": "document", "source": _pdf_source(_pdf_base64((first, second)))}]) == (
        _count_user_content([prompt, {"type": "text", "text": first}, {"type": "text", "text": second}]) + 2 * blank_page
    )
    one_page: Final = _count_user_content([prompt, {"type": "document", "source": _pdf_source(_pdf_base64((first,)))}]) - base
    twelve_pages: Final = (
        _count_user_content([prompt, {"type": "document", "source": _pdf_source(_pdf_base64((first,) * 12))}]) - base
    )
    assert one_page > _count_user_content([prompt, {"type": "text", "text": first}]) - base
    assert twelve_pages == 12 * one_page


@pytest.mark.parametrize("fields", [{}, {"title": "Q3 board packet", "context": "Shared by finance"}], ids=["bare", "described"])
def test_pdf_page_rendering_cost_follows_anthropic_image_scaling(fields: dict[str, str]):
    """Anthropic rasterizes each PDF page within its image limits (1568 px long edge, 1.15 MP) and bills
    width * height / 750 tokens for it: https://platform.claude.com/docs/en/build-with-claude/pdf-support and
    https://platform.claude.com/docs/en/build-with-claude/vision, read 2026-10-07, when Bedrock billed about
    1550 tokens per blank Letter page on both Sonnet 4.6 and Opus 4.8.
    """
    prompt: Final = {"type": "text", "text": "Summarize this file."}

    def blank_page_cost(width: int, height: int) -> int:
        with_page: Final = {"type": "document", "source": _pdf_source(_pdf_base64(("",), width, height)), **fields}
        without_page: Final = {"type": "document", "source": _pdf_source(_pdf_base64((), width, height)), **fields}
        return _count_user_content([prompt, with_page]) - _count_user_content([prompt, without_page])

    letter: Final = blank_page_cost(612, 792)
    poster: Final = blank_page_cost(2448, 3168)
    strip: Final = blank_page_cost(1000, 100)

    assert letter == poster == 1534
    assert strip == 328


def _uninstall_pypdf(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pypdf", None)
    monkeypatch.delitem(sys.modules, "litellm.litellm_core_utils.charged_pdf_reader", raising=False)


def test_pdf_document_without_pypdf_is_priced_like_an_image(monkeypatch: pytest.MonkeyPatch):
    prompt: Final = {"type": "text", "text": "Summarize this file."}
    source: Final = _pdf_source(_pdf_base64(("Revenue grew eleven percent while churn fell to two percent.",)))
    priced_by_page: Final = _count_user_content([prompt, {"type": "document", "source": source}])

    _uninstall_pypdf(monkeypatch)

    priced_as_image: Final = _count_user_content([prompt, {"type": "document", "source": source}])
    assert priced_as_image == _count_user_content([prompt, {"type": "image", "source": source}])
    assert priced_as_image < priced_by_page


_REVENUE_LINE: Final = "Revenue grew eleven percent while churn fell to two percent."
_HEADCOUNT_LINE: Final = "Headcount is flat and the office lease was renewed for three years."
_ONE_PIXEL_IMAGE: Final = (
    b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray /BitsPerComponent 8 "
    b"/Length 1 >>\nstream\n\x00\nendstream"
)


_DRAW_X0: Final = b" q 10 0 0 10 0 0 cm /X0 Do Q"
_DRAW_X1: Final = b"/X1 Do"


def _form_xobject(resources_number: int, drawing: bytes = _DRAW_X1) -> bytes:
    return (
        f"<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] /Resources {resources_number} 0 R "
        f"/Length {len(drawing)} >>\nstream\n".encode()
        + drawing
        + b"\nendstream"
    )


def _xobject_resources(xobject_number: int) -> bytes:
    return f"<< /XObject << /X1 {xobject_number} 0 R >> >>".encode()


def _as_pdf_document(pdf_base64: str) -> Mapping[str, object]:
    return {"type": "document", "source": _pdf_source(pdf_base64)}


def _as_pdf_file(pdf_base64: str) -> Mapping[str, object]:
    file_data: Final = "data:application/pdf;base64," + pdf_base64
    return {"type": "file", "file": {"filename": "report.pdf", "file_data": file_data}}


def _as_pdf_tool_result(pdf_base64: str) -> Mapping[str, object]:
    return {"type": "tool_result", "tool_use_id": "t1", "content": [_as_pdf_document(pdf_base64)]}


def _pdf_cost(model: str, pdf_base64: str, wrap: Callable[[str], Mapping[str, object]] = _as_pdf_document) -> int:
    return _count_user_content([wrap(pdf_base64)], model) - _count_user_content([wrap(_pdf_base64(()))], model)


def _text_cost(model: str, *lines: str) -> int:
    return sum(
        _count_user_content([{"type": "text", "text": line}], model) - _count_user_content([], model) for line in lines
    )


def _rendered_page_cost(width: int = 612, height: int = 792) -> int:
    return _pdf_cost("my-private-model", _pdf_base64(("",), width, height))


@pytest.mark.parametrize(
    "wrap", [_as_pdf_document, _as_pdf_file, _as_pdf_tool_result], ids=["document", "file", "tool_result"]
)
@pytest.mark.parametrize(
    "model",
    ["gpt-4o", "azure/gpt-5.6-sol", "o3-2025-04-16", "azure/gpt-41", "eu/gpt-5.6-sol", "gpt-5.6-sol-2026-07-09"],
)
def test_openai_model_prices_each_pdf_text_page_as_its_text_plus_framing(
    model: str, wrap: Callable[[str], Mapping[str, object]]
):
    """OpenAI models bill a PDF page with text as its text plus 13 tokens and a blank page as nothing, with no page
    image. Measured 2026-10-20 on Azure chat completions gpt-5.6-sol (1, 2, and 10 pages of 15 text tokens billed
    +28, +56, +280, and 1, 2, or 10 blank pages billed the same as none) and on OpenAI /v1/responses/input_tokens
    for gpt-4o, gpt-4.1, gpt-5, gpt-5.5, o3, and o4-mini.

    Before the fix every model got Claude's pricing, so count_tokens answered about 1586 for a one-page text PDF
    that Azure gpt-5.6-sol billed at 61.
    """
    one_page: Final = _pdf_cost(model, _pdf_base64((_REVENUE_LINE,)), wrap)

    assert one_page == _text_cost(model, _REVENUE_LINE) + 13
    assert _pdf_cost(model, _pdf_base64((_REVENUE_LINE, _HEADCOUNT_LINE)), wrap) == (
        _text_cost(model, _REVENUE_LINE, _HEADCOUNT_LINE) + 2 * 13
    )
    assert _pdf_cost(model, _pdf_base64((_REVENUE_LINE,) * 10), wrap) == 10 * one_page
    assert _pdf_cost(model, _pdf_base64(("",) * 5), wrap) == 0
    assert _pdf_cost(model, _pdf_base64(("", _REVENUE_LINE, "")), wrap) == one_page


@pytest.mark.parametrize(
    "xobjects",
    [(_ONE_PIXEL_IMAGE,), (_form_xobject(7), _xobject_resources(8), _ONE_PIXEL_IMAGE)],
    ids=["image_on_the_page", "image_inside_a_form"],
)
def test_openai_model_prices_a_page_that_draws_a_raster_image_as_its_text_plus_the_rendered_page(
    xobjects: tuple[bytes, ...],
):
    """A page embedding a raster image keeps the rendered-page estimate every model got before, so a reservation
    never undercounts it: on 2026-10-20 /v1/responses/input_tokens billed a page with one drawn image at 1620 on
    gpt-5.6-sol and gpt-6-sol, above OpenAI's own high-detail page image (765 for Letter), while a vector-drawn
    chart page billed no image.
    """
    model: Final = "gpt-4o"

    assert _pdf_cost(model, _pdf_base64((_REVENUE_LINE,), xobjects=xobjects, drawing=_DRAW_X0)) == (
        _text_cost(model, _REVENUE_LINE) + _rendered_page_cost()
    )
    assert _pdf_cost(model, _pdf_base64(("",), xobjects=xobjects, drawing=_DRAW_X0)) == _rendered_page_cost()
    assert _pdf_cost(model, _pdf_base64(("",), 300, 300, xobjects=xobjects, drawing=_DRAW_X0)) == (
        _rendered_page_cost(300, 300)
    )


def test_openai_model_prices_no_page_image_for_an_image_the_page_lists_but_never_draws():
    """Pages sharing one /Resources all list its logo, but only the page that paints it bills a page image: measured
    2026-10-20 on Azure gpt-5.6-sol, a 3-page PDF drawing a logo on page 1 billed 403, not three page images."""
    model: Final = "gpt-4o"

    assert _pdf_cost(model, _pdf_base64((_REVENUE_LINE,), xobjects=(_ONE_PIXEL_IMAGE,))) == (
        _text_cost(model, _REVENUE_LINE) + 13
    )
    form_listing_an_unused_image: Final = (_form_xobject(7, b""), _xobject_resources(8), _ONE_PIXEL_IMAGE)
    assert _pdf_cost(model, _pdf_base64(("",), xobjects=form_listing_an_unused_image, drawing=_DRAW_X0)) == 0


def test_openai_model_prices_no_image_for_forms_that_draw_none():
    """A vector-drawn form XObject bills no page image, and a form that lists itself cannot loop the walk."""
    model: Final = "gpt-4o"
    self_referencing_form: Final = (_form_xobject(7), _xobject_resources(6))

    assert _pdf_cost(model, _pdf_base64((_REVENUE_LINE,), xobjects=self_referencing_form, drawing=_DRAW_X0)) == (
        _text_cost(model, _REVENUE_LINE) + 13
    )


_INLINE_IMAGE: Final = b" q 200 0 0 200 72 400 cm BI /W 1 /H 1 /CS /G /BPC 8 ID \x00 EI Q"


def test_openai_model_prices_a_page_that_draws_an_inline_image_like_an_image_xobject():
    """An image drawn inline in the content stream (BI ... ID ... EI) bills like an image XObject: measured
    2026-10-20, the same 200x200 pt picture billed 351 either way on Azure gpt-5.6-sol and 303 on gpt-4o."""
    model: Final = "gpt-4o"
    form_drawing_inline_image: Final = (
        f"<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] /Length {len(_INLINE_IMAGE)} >>\nstream\n".encode()
        + _INLINE_IMAGE
        + b"\nendstream"
    )

    assert _pdf_cost(model, _pdf_base64((_REVENUE_LINE,), drawing=_INLINE_IMAGE)) == (
        _text_cost(model, _REVENUE_LINE) + _rendered_page_cost()
    )
    assert _pdf_cost(model, _pdf_base64(("",), drawing=_INLINE_IMAGE, page_resources="<< >>")) == (
        _rendered_page_cost()
    )
    assert _pdf_cost(model, _pdf_base64(("",), xobjects=(form_drawing_inline_image,), drawing=_DRAW_X0)) == (
        _rendered_page_cost()
    )


def test_openai_model_keeps_the_text_of_a_page_whose_forms_nest_too_deep_to_walk():
    """A chain of 2,000 nested form XObjects used to exhaust the stack, which dropped the whole document's text and
    priced it as one image. The walk now stops at a fixed depth and prices the page as if it drew an image."""
    model: Final = "gpt-4o"
    depth: Final = 2000
    first: Final = 6
    chain_objects: Final = tuple(
        chain.from_iterable(
            (_form_xobject(first + 2 * level + 1), _xobject_resources(first + 2 * level + 2)) for level in range(depth)
        )
    )

    assert _pdf_cost(model, _pdf_base64((_REVENUE_LINE,), xobjects=chain_objects, drawing=_DRAW_X0)) == (
        _text_cost(model, _REVENUE_LINE) + _rendered_page_cost()
    )


@pytest.mark.parametrize("drawing", [b" /A Do /B Do", b" /B Do /A Do"])
def test_openai_model_finds_an_image_a_shared_form_without_resources_draws_from_one_parent(drawing: bytes):
    """A form with no /Resources resolves names in the resources of whichever form draws it, so a child that two
    parents share reaches the image only through the parent whose resources list it."""
    model: Final = "gpt-4o"
    child_without_resources: Final = (
        b"<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] /Length 5 >>\nstream\n/Y Do\nendstream"
    )
    parents_and_child: Final = (
        _form_xobject(7, b"/C Do"),
        b"<< /XObject << /C 10 0 R >> >>",
        _form_xobject(9, b"/C Do"),
        b"<< /XObject << /C 10 0 R /Y 11 0 R >> >>",
        child_without_resources,
        _ONE_PIXEL_IMAGE,
    )

    assert _pdf_cost(
        model,
        _pdf_base64(
            ("",),
            xobjects=parents_and_child,
            drawing=drawing,
            page_resources="<< /XObject << /A 6 0 R /B 8 0 R >> >>",
        ),
    ) == _rendered_page_cost()


@pytest.mark.parametrize(
    ("drawing", "draws_image"),
    [(b" /X0 %scale it first\n Do", True), (b" /X0 % Do\n", False)],
    ids=["comment-before-do", "do-inside-a-comment"],
)
def test_openai_model_reads_a_comment_in_a_content_stream_as_whitespace(drawing: bytes, draws_image: bool):
    """A comment runs to the end of its line and separates tokens like whitespace, so it neither hides the Do after
    it nor draws anything itself."""
    model: Final = "gpt-4o"

    assert _pdf_cost(model, _pdf_base64((_REVENUE_LINE,), xobjects=(_ONE_PIXEL_IMAGE,), drawing=drawing)) == (
        _text_cost(model, _REVENUE_LINE) + (_rendered_page_cost() if draws_image else 13)
    )


@pytest.mark.parametrize("shown", [b" BT (50%) Tj ET", b" BT (/X0 Do) Tj ET"], ids=["percent-sign", "a-draw-in-text"])
def test_openai_model_reads_a_shown_string_as_text_that_neither_draws_nor_hides_a_later_draw(shown: bytes):
    """A string is text, so a `%` in it starts no comment that hides the image drawn after it, and a `Do` in it
    draws nothing."""
    model: Final = "gpt-4o"

    def cost(drawing: bytes) -> int:
        return _pdf_cost(model, _pdf_base64((_REVENUE_LINE,), xobjects=(_ONE_PIXEL_IMAGE,), drawing=drawing))

    assert cost(shown + b" /X0 Do") - cost(shown) == _rendered_page_cost() - 13


@pytest.mark.parametrize(
    ("before", "after"),
    [(b"BT <%> Tj ET ", b""), (b"BT <(> Tj ET ", b" BT <)> Tj ET")],
    ids=["percent-sign", "parentheses"],
)
def test_openai_model_reads_a_hex_string_in_a_drawn_form_as_text_that_hides_no_later_draw(before: bytes, after: bytes):
    """A hex string is text, so a `%` or `(` inside its angle brackets starts no comment or string that hides the image
    a drawn form draws after it."""

    def cost(form_drawing: bytes) -> int:
        form: Final = (_form_xobject(7, form_drawing), _xobject_resources(8), _ONE_PIXEL_IMAGE)
        return _pdf_cost("gpt-4o", _pdf_base64(("",), xobjects=form, drawing=_DRAW_X0))

    assert cost(before + _DRAW_X1 + after) - cost(before + after) == _rendered_page_cost()


@pytest.mark.parametrize("nesting", [4, 5, 40])
def test_openai_model_prices_a_draw_after_a_nested_string_like_a_draw_before_it(nesting: int):
    """However deep a shown string nests its parentheses, a `%` in it hides no image drawn later on its line."""
    model: Final = "gpt-4o"
    shown: Final = b" BT (" + b"(" * nesting + b"x" + b")" * nesting + b" 50%) Tj ET"

    def cost(drawing: bytes) -> int:
        return _pdf_cost(model, _pdf_base64((_REVENUE_LINE,), xobjects=(_ONE_PIXEL_IMAGE,), drawing=drawing))

    assert cost(shown + b" /X0 Do") == cost(b" /X0 Do\n" + shown)


@pytest.mark.parametrize("escaped_name", ["/Im#231", "/#C4#E3", "/caf#C3#A9"], ids=["hex_escape", "gbk", "utf8"])
def test_openai_model_finds_an_image_drawn_by_an_escaped_name(escaped_name: str):
    """A name written with #xx escapes reads the same in the content stream and in /Resources, decoded the way pypdf
    decodes it, so an image drawn under such a name still prices the page as rendered."""
    model: Final = "gpt-4o"

    assert _pdf_cost(
        model,
        _pdf_base64(
            ("",),
            xobjects=(_ONE_PIXEL_IMAGE,),
            drawing=f" {escaped_name} Do".encode(),
            page_resources=f"<< /XObject << {escaped_name} 6 0 R >> >>",
        ),
    ) == _rendered_page_cost()


@pytest.mark.parametrize(("parent_count", "draws_too_many"), [(1, False), (2, True)])
def test_openai_model_prices_a_page_whose_forms_draw_too_many_xobjects_as_rendered(
    parent_count: int, draws_too_many: bool
):
    """A page prices as if it drew an image once its forms draw more than PDF_MAX_XOBJECT_DRAWS_PER_PAGE XObjects
    between them, so a page of forms nested to blow up the walk cannot stall the request."""
    model: Final = "gpt-4o"
    first: Final = 6
    child_number: Final = first + 2 * parent_count
    child_drawing: Final = b" ".join((b"/D Do",) * (PDF_MAX_XOBJECT_DRAWS_PER_PAGE // 2))
    child: Final = (
        f"<< /Type /XObject /Subtype /Form /BBox [0 0 1 1] /Length {len(child_drawing)} >>\nstream\n".encode()
        + child_drawing
        + b"\nendstream"
    )
    parents: Final = tuple(
        chain.from_iterable(
            (_form_xobject(first + 2 * index + 1, b"/C Do"), f"<< /XObject << /C {child_number} 0 R >> >>".encode())
            for index in range(parent_count)
        )
    )
    page_resources: Final = (
        "<< /Font << /F1 3 0 R >> /XObject << "
        + " ".join(f"/P{index} {first + 2 * index} 0 R" for index in range(parent_count))
        + " >> >>"
    )
    page_drawing: Final = b" " + b" ".join(f"/P{index} Do".encode() for index in range(parent_count))

    assert _pdf_cost(
        model,
        _pdf_base64(
            (_REVENUE_LINE,), xobjects=(*parents, child), drawing=page_drawing, page_resources=page_resources
        ),
    ) == _text_cost(model, _REVENUE_LINE) + (_rendered_page_cost() if draws_too_many else 13)


_NON_LATIN_SAMPLE: Final = "Привет, как дела? これは日本語のテキストです。 Ceci est un texte en français: éèàç. " * 8


@pytest.mark.parametrize(
    "model",
    [
        "gpt-5.6-sol",
        "gpt-5.4-mini",
        "gpt-6-sol",
        "azure/gpt-41",
        "azure/gpt-5.6-sol",
        "eu/gpt-5.6-sol",
        "gpt-5.6-sol-2026-07-09",
    ],
)
def test_openai_models_tiktoken_does_not_know_count_with_o200k(model: str):
    """OpenAI models newer than the installed tiktoken's map bill text with o200k_base: measured 2026-10-20 on
    /v1/responses/input_tokens, gpt-5, gpt-5.4-mini, gpt-5.5, gpt-5.6-sol, and gpt-6-sol all billed 255 for a
    non-Latin sample like this one that is 249 tokens in o200k_base and 297 in cl100k_base."""
    o200k: Final = tiktoken.get_encoding("o200k_base")

    assert token_counter_new(model=model, text=_NON_LATIN_SAMPLE) == len(o200k.encode(_NON_LATIN_SAMPLE))


@pytest.mark.parametrize(("deployment_name", "model"), [("azure/gpt-4", "gpt-4"), ("eu/gpt-35-turbo", "gpt-35-turbo")])
def test_prefixed_openai_model_names_count_text_like_the_model_they_name(deployment_name: str, model: str):
    assert token_counter_new(model=deployment_name, text=_NON_LATIN_SAMPLE) == token_counter_new(
        model=model, text=_NON_LATIN_SAMPLE
    )


@pytest.mark.parametrize(
    "model", ["azure/gpt-chat-latest", "azure/codex-mini", "azure/gpt-5.3-chat"]
)
def test_azure_openai_models_only_azure_lists_get_openai_pricing_and_o200k(model: str):
    assert _pdf_cost(model, _pdf_base64((_REVENUE_LINE,))) == _text_cost(model, _REVENUE_LINE) + 13
    assert token_counter_new(model=model, text=_NON_LATIN_SAMPLE) == len(
        tiktoken.get_encoding("o200k_base").encode(_NON_LATIN_SAMPLE)
    )


@pytest.mark.parametrize(
    "model",
    [
        "openrouter/openai/gpt-4o",
        "github_copilot/gpt-4o",
        "azure_ai/gpt-4o",
        "azure/responses/gpt-5.6-sol",
        "azure/o_series/o3-mini",
    ],
)
def test_gpt_names_behind_any_provider_or_route_prefix_count_like_the_bare_name(model: str):
    """The proxy counts a deployment with its model name minus the provider prefix, so the SDK prices and encodes
    a prefixed GPT name the same way the bare name counts. OpenRouter gpt-4o billed a text PDF page at 237 on
    2026-10-20, closer to OpenAI's pricing than to Claude's 1534."""
    bare_name: Final = model.rpartition("/")[2]
    pdf_with_a_drawn_image: Final = _pdf_base64((_REVENUE_LINE,), xobjects=(_ONE_PIXEL_IMAGE,), drawing=_DRAW_X0)

    assert _pdf_cost(model, pdf_with_a_drawn_image) == _pdf_cost(bare_name, pdf_with_a_drawn_image)
    assert _pdf_cost(model, _pdf_base64(("",))) == 0
    assert token_counter_new(model=model, text=_NON_LATIN_SAMPLE) == len(
        tiktoken.get_encoding("o200k_base").encode(_NON_LATIN_SAMPLE)
    )


@pytest.mark.parametrize(
    "model",
    [
        "text-embedding-ada-002-v2",
        "tts-1",
        "whisper-1",
        "azure/whisper-1",
        "github_copilot/text-embedding-3-small-inference",
        "azure_text/gpt-35-turbo-instruct",
        "ft:davinci-002:my-org::abc123",
    ],
)
def test_openai_models_that_are_not_chat_models_keep_counting_with_cl100k_and_claude_pdf_pricing(model: str):
    assert token_counter_new(model=model, text=_NON_LATIN_SAMPLE) == len(
        tiktoken.get_encoding("cl100k_base").encode(_NON_LATIN_SAMPLE)
    )
    assert _pdf_cost(model, _pdf_base64(("",))) == 1534


@pytest.mark.parametrize(
    ("fine_tune", "base_model"),
    [
        ("ft:gpt-4o-mini-2024-07-18:my-org::abc123", "gpt-4o-mini-2024-07-18"),
        ("openai/ft:gpt-4.1-2025-04-14:my-org:support:def456", "gpt-4.1-2025-04-14"),
    ],
)
def test_openai_fine_tunes_count_like_their_base_model(fine_tune: str, base_model: str):
    pdf: Final = _pdf_base64((_REVENUE_LINE,))

    assert _pdf_cost(fine_tune, pdf) == _pdf_cost(base_model, pdf) == _text_cost(base_model, _REVENUE_LINE) + 13
    assert token_counter_new(model=fine_tune, text=_NON_LATIN_SAMPLE) == token_counter_new(
        model=base_model, text=_NON_LATIN_SAMPLE
    )


@pytest.mark.parametrize(
    "model",
    [
        "",
        "anthropic/claude-fable-5",
        "DeepSeek-V4-Flash-0731",
        "my-private-model",
        "azure/mistral-large-latest",
        "command-r-plus",
    ],
)
def test_non_openai_models_keep_pricing_pdf_pages_as_claude_renders_them(model: str):
    """Only known OpenAI, Azure OpenAI and Gemini models switch to their provider's PDF billing, so an empty or unknown
    model keeps Claude's text plus rendered page image, 1534 tokens for a blank Letter page."""
    assert _pdf_cost(model, _pdf_base64(("",))) == 1534
    assert _pdf_cost(model, _pdf_base64((_REVENUE_LINE,))) == _text_cost(model, _REVENUE_LINE) + 1534


@pytest.mark.parametrize(
    "wrap", [_as_pdf_document, _as_pdf_file, _as_pdf_tool_result], ids=["document", "file", "tool_result"]
)
@pytest.mark.parametrize(
    ("model", "page_tokens"),
    [
        ("gemini/gemini-3.8-flash", 560),
        ("vertex_ai/gemini-3-flash-preview", 560),
        ("gemini/gemini-4-argon", 560),
        ("gemini/gemini-flash-latest", 560),
        ("vertex_ai/gemini-2.5-flash", 258),
        ("gemini/gemini-2.5-pro", 258),
    ],
)
def test_gemini_prices_every_pdf_page_at_one_flat_rate(
    model: str, page_tokens: int, wrap: Callable[[str], Mapping[str, object]]
):
    """Gemini bills a PDF page the same whatever it holds: on 2026-12-22 countTokens billed 560 tokens a page on
    gemini-3.8-flash, gemini-3-flash-preview, gemini-3.1-flash-lite, gemini-4-argon and gemini-flash-latest, and 258
    a page on Vertex gemini-2.5-flash and gemini-2.5-pro, for 2 to 110 pages of a text ledger
    (https://ai.google.dev/gemini-api/docs/media-resolution gives 560 for Gemini 3's default PDF resolution).

    Before the fix Gemini got Claude's text plus rendered page image, 228484 tokens for that 110-page ledger against
    Gemini's 61600, so /v1/messages compaction fired on the first turn and looped.
    """
    text_pages: Final = _pdf_base64((_REVENUE_LINE, _HEADCOUNT_LINE))
    blank_posters: Final = _pdf_base64(("", ""), 2448, 3168)
    scanned_pages: Final = _pdf_base64(("", ""), xobjects=(_ONE_PIXEL_IMAGE,), drawing=_DRAW_X0)

    assert _pdf_cost(model, text_pages, wrap) == 2 * page_tokens
    assert _pdf_cost(model, blank_posters, wrap) == 2 * page_tokens
    assert _pdf_cost(model, scanned_pages, wrap) == 2 * page_tokens


@pytest.mark.parametrize(
    "wrap", [_as_pdf_document, _as_pdf_file, _as_pdf_tool_result], ids=["document", "file", "tool_result"]
)
@pytest.mark.parametrize(
    ("model", "one_page_tokens"), [("vertex_ai/gemini-2.5-flash", 1290), ("gemini/gemini-3.8-flash", 560)]
)
def test_gemini_2_prices_a_one_page_pdf_at_five_pages(
    model: str, one_page_tokens: int, wrap: Callable[[str], Mapping[str, object]]
):
    """On 2026-12-22 Vertex gemini-2.5-flash countTokens billed a lone PDF page at 1290 tokens for every page size from
    100x100 to A3, and 258 a page from two pages up, while gemini-3.8-flash billed a lone page at its usual 560.

    Pricing the lone page at 258 let a request about 1,000 tokens over a key's ITPM limit through."""
    letter_page: Final = _pdf_base64((_REVENUE_LINE,))
    tiny_page: Final = _pdf_base64(("",), 100, 100)

    assert _pdf_cost(model, letter_page, wrap) == one_page_tokens
    assert _pdf_cost(model, tiny_page, wrap) == one_page_tokens
    assert inline_pdf_token_delta(
        "", [{"role": "user", "content": [_document(letter_page)]}], "gemini_2"
    ) == 1290 - _pdf_cost("", letter_page)


def _as_pdf_file_asking(pdf_base64: str, ask: Mapping[str, str], *, on_part: bool) -> Mapping[str, object]:
    file: Final = {"filename": "report.pdf", "file_data": "data:application/pdf;base64," + pdf_base64}
    return {"type": "file", **ask, "file": file} if on_part else {"type": "file", "file": {**file, **ask}}


@pytest.mark.parametrize(("detail", "page_tokens"), [("low", 560), ("medium", 560), ("high", 1120), ("auto", 560)])
@pytest.mark.parametrize(
    ("key", "on_part"),
    [("detail", False), ("detail", True), ("resolution", False)],
    ids=["file_detail", "part_detail", "file_resolution"],
)
def test_a_file_parts_detail_raises_gemini_3_pdf_pages_to_the_high_rate_and_never_lowers_them(
    detail: str, page_tokens: int, key: str, on_part: bool
):
    """On 2026-12-22 gemini-3.8-flash billed a one-page PDF at 275, 529 and 1111 tokens for detail low, none and high
    on the native route, and at 528 for all three on Vertex AI's OpenAI-compatible route, which gets the part as an
    image_url without its detail. A count sees only the model name, so it takes the higher bill: high raises a page to
    1120 and low keeps 560. Gemini 2 applies a detail to the whole request, so its pages keep their default rate."""
    two_pages: Final = _pdf_base64((_REVENUE_LINE, _HEADCOUNT_LINE))
    asking: Final = partial(_as_pdf_file_asking, ask={key: detail}, on_part=on_part)

    assert _pdf_cost("gemini/gemini-3.8-flash", two_pages, asking) == 2 * page_tokens
    assert _pdf_cost("google/gemini-3.8-flash", two_pages, asking) == 2 * page_tokens
    assert _pdf_cost("vertex_ai/gemini-2.5-flash", two_pages, asking) == 2 * 258
    assert _pdf_cost("my-private-model", two_pages, asking) == _pdf_cost("my-private-model", two_pages, _as_pdf_file)


@pytest.mark.parametrize(
    ("detail", "page_tokens"),
    [("high", GEMINI_HIGH_PDF_PAGE_TOKENS), ("low", GEMINI_PDF_PAGE_TOKENS), (None, GEMINI_PDF_PAGE_TOKENS)],
)
def test_a_held_responses_pdfs_detail_raises_its_gemini_3_pages_like_a_chat_file(detail: str | None, page_tokens: int):
    two_pages: Final = _pdf_base64((_REVENUE_LINE, _HEADCOUNT_LINE))
    file_value: Final = {
        "file_data": "data:application/pdf;base64," + two_pages,
        **({"detail": detail} if detail is not None else {}),
    }

    assert count_pdf_file_tokens("gemini/gemini-3.8-flash", file_value) == 2 * page_tokens


_BEDROCK_DEEPSEEK_R1_MODELS: Final = ("bedrock/us.deepseek.r1-v1:0", "bedrock/converse/deepseek.r1-v1:0")


@pytest.mark.parametrize(
    "wrap", [_as_pdf_document, _as_pdf_file, _as_pdf_tool_result], ids=["document", "file", "tool_result"]
)
@pytest.mark.parametrize("model", _BEDROCK_DEEPSEEK_R1_MODELS)
def test_a_text_only_model_that_reads_pdfs_prices_each_page_as_its_text_with_no_page_image(
    model: str, wrap: Callable[[str], Mapping[str, object]]
):
    """Bedrock DeepSeek R1 reads a PDF as its page text and bills no page image: on 2026-12-08 Converse billed
    us.deepseek.r1-v1:0 125 for one sparse text page and 59 for one scanned page, against 13 for the bare prompt.

    Before the fix R1 got Claude's pricing, about 1600 tokens for the sparse page.
    """
    assert _pdf_cost(model, _pdf_base64((_REVENUE_LINE,)), wrap) == _text_cost(model, _REVENUE_LINE)
    assert _pdf_cost(model, _pdf_base64((_REVENUE_LINE, _HEADCOUNT_LINE)), wrap) == _text_cost(
        model, _REVENUE_LINE, _HEADCOUNT_LINE
    )
    assert _pdf_cost(model, _pdf_base64(("",)), wrap) == 0
    scanned_page: Final = _pdf_base64(("",), xobjects=(_ONE_PIXEL_IMAGE,), drawing=_DRAW_X0)
    assert _pdf_cost(model, scanned_page, wrap) == 0


@pytest.mark.parametrize("model", _BEDROCK_DEEPSEEK_R1_MODELS)
def test_a_text_only_model_that_reads_pdfs_adds_the_document_wrapper_once_per_pdf(model: str):
    """Bedrock wraps each PDF R1 reads in about 46 tokens: on 2026-12-08 Converse billed us.deepseek.r1-v1:0 59 for
    a prompt with one scanned page and 13 for the same prompt with no document."""
    prompt: Final = {"type": "text", "text": "Summarize this document in one word."}
    without_pdf: Final = _count_user_content([prompt], model)
    blank_pdf: Final = _as_pdf_document(_pdf_base64(("",)))

    assert _count_user_content([prompt, blank_pdf], model) - without_pdf == 46
    assert _count_user_content([prompt, blank_pdf, blank_pdf], model) - without_pdf == 92


@pytest.mark.parametrize(
    ("capabilities", "blank_page_cost"),
    [
        ({"supports_pdf_input": True, "supports_vision": False}, 0),
        ({"supports_pdf_input": True}, 1534),
        ({"supports_pdf_input": True, "supports_vision": True}, 1534),
        ({"supports_vision": False}, 1534),
        ({"supports_pdf_input": False, "supports_vision": False}, 1534),
    ],
    ids=["reads-pdfs-sees-no-images", "reads-pdfs", "reads-pdfs-and-images", "sees-no-images", "reads-neither"],
)
def test_only_a_model_stated_to_read_pdfs_but_see_no_images_prices_pages_as_text(
    monkeypatch: pytest.MonkeyPatch, capabilities: Mapping[str, bool], blank_page_cost: int
):
    monkeypatch.setitem(litellm.model_cost, "my-pdf-model", {"litellm_provider": "bedrock", **capabilities})

    assert _pdf_cost("bedrock/my-pdf-model", _pdf_base64(("",))) == blank_page_cost


@dataclass(frozen=True, slots=True)
class _ReadCountingCostMap(Mapping[str, object]):
    rows: Mapping[str, object]
    reads: SimpleQueue[str]

    def __getitem__(self, key: str) -> object:
        self.reads.put(key)
        return self.rows[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)


_HI: Final = ({"role": "user", "content": [{"type": "text", "text": "hi"}]},)


def _counts_and_cost_map_reads_behind(monkeypatch: pytest.MonkeyPatch, prefix: str) -> tuple[tuple[int, int], int]:
    reads: Final = SimpleQueue[str]()
    with monkeypatch.context() as patched:
        patched.setattr(litellm, "model_cost", _ReadCountingCostMap(litellm.model_cost, reads))
        counts: Final = (
            token_counter_new(model=f"{prefix}gpt-4o", messages=list(_HI)),
            _pdf_cost(prefix + _BEDROCK_DEEPSEEK_R1_MODELS[0], _pdf_base64((_REVENUE_LINE,))),
        )
    return counts, reads.qsize()


def test_a_model_name_with_thousands_of_leading_segments_reads_no_more_cost_map_rows_than_a_shorter_one(
    monkeypatch: pytest.MonkeyPatch,
):
    expected: Final = (
        token_counter_new(model="gpt-4o", messages=list(_HI)),
        _text_cost(_BEDROCK_DEEPSEEK_R1_MODELS[0], _REVENUE_LINE),
    )
    shorter_counts, shorter_reads = _counts_and_cost_map_reads_behind(monkeypatch, "a/" * 1_024)
    longer_counts, longer_reads = _counts_and_cost_map_reads_behind(monkeypatch, "a/" * 32_768)

    assert shorter_counts == longer_counts == expected
    assert longer_reads <= shorter_reads


def test_every_cost_map_row_is_still_found_behind_a_routing_prefix():
    missed: Final = tuple(
        key
        for key, entry in litellm.model_cost.items()
        if _stated_capability(f"router/{key}", "litellm_provider") != entry.get("litellm_provider")
    )

    assert missed == ()


def test_messages_reach_token_count_prices_pdf_pages_like_token_counter():
    from litellm.litellm_core_utils.token_counter import messages_reach_token_count

    messages: Final = [{"role": "user", "content": [_as_pdf_document(_pdf_base64((_REVENUE_LINE, "")))]}]
    total: Final = token_counter_new(model="azure/gpt-5.6-sol", messages=messages)

    assert total == token_counter_new(model="azure/gpt-5.6-sol", messages=[{"role": "user", "content": []}]) + (
        _text_cost("azure/gpt-5.6-sol", _REVENUE_LINE) + 13
    )
    assert messages_reach_token_count(model="azure/gpt-5.6-sol", messages=messages, threshold=total) is True
    assert messages_reach_token_count(model="azure/gpt-5.6-sol", messages=messages, threshold=total + 1) is False


def _png_data_url(width: int, height: int) -> str:
    ihdr = b"\x89PNG\r\n\x1a\n" + (13).to_bytes(4, "big") + b"IHDR" + width.to_bytes(4, "big") + height.to_bytes(4, "big")
    return "data:image/png;base64," + base64.b64encode(ihdr + b"\x08\x06\x00\x00\x00").decode()


def _pypdf_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name.startswith("pypdf")]


@pytest.mark.parametrize("size", ["1.00MB", "12.5KB"])
def test_a_redacted_pdf_placeholder_is_priced_like_an_image_without_being_parsed(
    size: str, caplog: pytest.LogCaptureFixture
):
    placeholder: Final = f"data:application/pdf;base64,[base64_data truncated: {size}]"
    caplog.set_level("WARNING", logger="pypdf")

    assert len(base64.b64decode(placeholder.removeprefix("data:application/pdf;base64,"))) == 18

    as_file: Final = _count_user_content([{"type": "file", "file": {"file_data": placeholder}}], model="")
    as_document: Final = _count_user_content(
        [{"type": "document", "source": {"type": "url", "url": placeholder}}], model=""
    )

    assert as_file == as_document == _count_user_content([{"type": "image_url", "image_url": {"url": placeholder}}], "")
    assert _pypdf_warnings(caplog) == []


def test_messages_the_logging_redaction_rewrote_reach_the_counter_without_a_pdf_parse(
    caplog: pytest.LogCaptureFixture,
):
    from litellm.litellm_core_utils.logging_utils import truncate_base64_in_messages

    messages: Final = [{"role": "user", "content": [_as_pdf_file(_pdf_base64(("",)))]}]
    redacted: Final = truncate_base64_in_messages(messages)
    caplog.set_level("WARNING", logger="pypdf")

    assert redacted[0]["content"][0]["file"]["file_data"].startswith(
        "data:application/pdf;base64," + TRUNCATED_BASE64_MARKER
    )

    total: Final = token_counter_new(model="", messages=redacted)

    assert messages_reach_token_count(model="", messages=redacted, threshold=total) is True
    assert messages_reach_token_count(model="", messages=redacted, threshold=total + 1) is False
    assert total < token_counter_new(model="", messages=messages)
    assert _pypdf_warnings(caplog) == []


def test_a_line_wrapped_base64_pdf_keeps_its_page_price():
    encoded: Final = _pdf_base64((_REVENUE_LINE, ""))
    wrapped: Final = "\n".join(encoded[start : start + 76] for start in range(0, len(encoded), 76))

    assert _pdf_cost("", wrapped, _as_pdf_file) == _pdf_cost("", encoded, _as_pdf_file)
    assert _pdf_cost("", wrapped, _as_pdf_file) == _text_cost("", _REVENUE_LINE) + 2 * 1534


def _counts_pdfs_within_pdf_work(pdfs_base64: Sequence[str], max_work: int) -> bool:
    with pdf_count_budget(max_work):
        try:
            _count_user_content([_as_pdf_document(pdf_base64) for pdf_base64 in pdfs_base64])
        except PdfCountBudgetExceeded:
            return False
    return True


def _counts_within_pdf_work(pdf_base64: str, max_work: int) -> bool:
    return _counts_pdfs_within_pdf_work((pdf_base64,), max_work)


def _least_pdf_work_that_counts(pdf_base64: str) -> int:
    return bisect_left(range(10**6), True, key=partial(_counts_within_pdf_work, pdf_base64))


@pytest.mark.parametrize("finish", [partial(int, "1"), partial(int, "one")], ids=["returns", "raises"])
def test_a_pdf_read_that_runs_past_the_pdf_work_limit_has_no_count_even_where_pypdf_carries_on(
    finish: Callable[[], int],
):
    def read_carrying_on() -> int:
        with suppress(PdfCountBudgetExceeded):
            _charge_pdf_work((2,))
        return finish()

    with pdf_count_budget(1), pytest.raises(PdfCountBudgetExceeded):
        _ = _pdf_or_none(read_carrying_on)


def test_each_token_in_a_page_content_stream_adds_to_the_pdf_work_it_needs():
    one_long_string: Final = _pdf_base64((_REVENUE_LINE,), drawing=b" (" + b"a" * 9_997 + b")")
    many_short_tokens: Final = _pdf_base64((_REVENUE_LINE,), drawing=b" n" * 5_000)

    assert _least_pdf_work_that_counts(many_short_tokens) > _least_pdf_work_that_counts(one_long_string)
    assert _pdf_cost("", many_short_tokens) == _pdf_cost("", one_long_string)


def test_each_stream_a_page_content_joins_adds_to_the_pdf_work_it_needs():
    empty_stream: Final = b"<< /Length 0 >>\nstream\n\nendstream"
    one_stream: Final = _pdf_base64((_REVENUE_LINE,), xobjects=(empty_stream,), drawing=b"\n")
    many_streams: Final = _pdf_base64(
        (_REVENUE_LINE,), xobjects=(empty_stream,), contents="[4 0 R" + " 6 0 R" * 100 + "]"
    )

    assert _least_pdf_work_that_counts(many_streams) > _least_pdf_work_that_counts(one_stream)
    assert _pdf_cost("", many_streams) == _pdf_cost("", one_stream)


def _pdf_joining(entries: Sequence[str], extra_bytes: int = 0) -> str:
    empty_stream: Final = b"<< /Length 0 >>\nstream\n\nendstream"
    unread_stream: Final = f"<< /Length {extra_bytes} >>\nstream\n".encode() + b"%" * extra_bytes + b"\nendstream"
    return _pdf_base64(
        (_REVENUE_LINE,), xobjects=(empty_stream, unread_stream), contents=f"[4 0 R {' '.join(entries)}]"
    )


def test_each_entry_a_page_content_cannot_join_needs_more_pdf_work_than_a_stream_it_joins():
    streams: Final = _pdf_joining(("6 0 R",) * 20)
    numbers: Final = _pdf_joining(("0",) * 20)
    nulls: Final = _pdf_joining(("null",) * 20)

    assert _least_pdf_work_that_counts(numbers) > _least_pdf_work_that_counts(streams)
    assert _least_pdf_work_that_counts(nulls) <= _least_pdf_work_that_counts(streams)
    assert _pdf_cost("", numbers) == _pdf_cost("", streams) == _pdf_cost("", nulls)


def test_the_pdf_work_an_entry_pypdf_looks_up_across_the_file_needs_grows_with_the_file():
    looked_up: Final = tuple(f"{100 + entry} 0 R" for entry in range(20))

    def lookup_work(extra_bytes: int) -> int:
        return _least_pdf_work_that_counts(_pdf_joining(looked_up, extra_bytes)) - _least_pdf_work_that_counts(
            _pdf_joining(("6 0 R",) * 20, extra_bytes)
        )

    assert lookup_work(100_000) > lookup_work(0) + 10_000


def _pdf_with_noted_tokens(token: str, times: int = 2_000) -> str:
    return _pdf_base64((_REVENUE_LINE,), page_resources=f"<< /Font << /F1 3 0 R >> /Note [{f' {token}' * times}] >>")


@pytest.mark.parametrize(
    ("repaired", "clean"), [("-", "0"), ("1.2.3", "1.234"), ("(\\q)", "(qq)")], ids=["number", "real", "string"]
)
def test_each_token_pypdf_repairs_adds_to_the_pdf_work_it_needs(repaired: str, clean: str):
    assert _least_pdf_work_that_counts(_pdf_with_noted_tokens(repaired)) >= 2_000 + _least_pdf_work_that_counts(
        _pdf_with_noted_tokens(clean)
    )
    assert _pdf_cost("", _pdf_with_noted_tokens(repaired)) == _pdf_cost("", _pdf_with_noted_tokens(clean))


def test_pypdf_warnings_while_counting_with_no_pdf_work_limit_are_still_logged(caplog: pytest.LogCaptureFixture):
    caplog.set_level("WARNING", logger="pypdf")

    _ = _pdf_cost("", _pdf_with_noted_tokens("-", times=3))

    assert _pypdf_warnings(caplog) == ["NumberObject(b'-') invalid; use 0 instead"] * 3


def _pdf_reaching_a_page(times: int, entries: int) -> str:
    page_entries: Final = "".join(f" /E{entry} 0" for entry in range(entries))
    return _pdf_base64(
        (_REVENUE_LINE,), page_resources=f"<< /Font << /F1 3 0 R >> >>{page_entries}", kids=("5 0 R",) * times
    )


def test_each_entry_of_a_page_adds_to_the_pdf_work_each_time_the_page_tree_reaches_it():
    def work_of_20_more_reaches(entries: int) -> int:
        return _least_pdf_work_that_counts(_pdf_reaching_a_page(40, entries)) - _least_pdf_work_that_counts(
            _pdf_reaching_a_page(20, entries)
        )

    assert work_of_20_more_reaches(500) >= work_of_20_more_reaches(0) + 20 * 500
    assert _pdf_cost("", _pdf_reaching_a_page(20, 500)) == _pdf_cost("", _pdf_reaching_a_page(20, 0))


def _pdf_reaching_a_node_of_pages(times: int, kids: int) -> str:
    node: Final = f"<< /Type /Pages /Count 0 /Kids [{' null' * kids} ] >>".encode()
    return _pdf_base64(
        (_REVENUE_LINE,),
        page_resources="<< /Font << /F1 3 0 R >> >>",
        xobjects=(node,),
        kids=("5 0 R", *("6 0 R",) * times),
    )


def test_each_kid_of_a_node_of_pages_adds_to_the_pdf_work_each_time_the_page_tree_reaches_it():
    def work_of_20_more_reaches(kids: int) -> int:
        return _least_pdf_work_that_counts(_pdf_reaching_a_node_of_pages(40, kids)) - _least_pdf_work_that_counts(
            _pdf_reaching_a_node_of_pages(20, kids)
        )

    assert work_of_20_more_reaches(500) >= work_of_20_more_reaches(0) + 20 * 500
    assert _pdf_cost("", _pdf_reaching_a_node_of_pages(20, 500)) == _pdf_cost("", _pdf_reaching_a_node_of_pages(20, 0))


def _pdf_with_object_stream(
    index: bytes,
    body: bytes,
    looked_up: int = 8,
    reads: int = 1,
    size: int = 10,
    xref_padding: int = 0,
    compress_xref: bool = False,
) -> str:
    """A page whose /Contents reads object `looked_up` `reads` times, where the cross-reference stream (object 7)
    declares `size` entries, followed by `xref_padding` zero bytes, and places objects 8 and 9 in object stream 6, which
    lists `index` before `body`."""
    text: Final = f"BT /F1 12 Tf 72 720 Td ({_REVENUE_LINE}) Tj ET".encode()
    held: Final = index + body
    bodies: Final = (
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [ 5 0 R ] >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(text)} >>\nstream\n".encode() + text + b"\nendstream",
        (
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> "
            f"/Contents [4 0 R{f' {looked_up} 0 R' * reads}] >>"
        ).encode(),
        f"<< /Type /ObjStm /N {len(index.split()) // 2} /First {len(index)} /Length {len(held)} >>\nstream\n".encode()
        + held
        + b"\nendstream",
    )
    header: Final = b"%PDF-1.5\n"
    objects: Final = tuple(
        f"{number} 0 obj\n".encode() + body + b"\nendobj\n" for number, body in enumerate(bodies, start=1)
    )
    offsets: Final = tuple(accumulate((len(header), *map(len, objects))))
    entries: Final = (
        (0, 0, 65535),
        *((1, offset, 0) for offset in offsets),
        (2, 6, 1),
        (2, 6, 0),
    )
    xref: Final = b"".join(
        bytes((kind,)) + first.to_bytes(4, "big") + second.to_bytes(2, "big") for kind, first, second in entries
    ) + bytes(7 * (size - len(entries)) + xref_padding)
    data: Final = zlib.compress(xref) if compress_xref else xref
    xref_filter: Final = " /Filter /FlateDecode" if compress_xref else ""
    xref_stream: Final = (
        f"7 0 obj\n<< /Type /XRef /Size {size} /W [1 4 2] /Root 1 0 R /Length {len(data)}{xref_filter} >>\n".encode()
        + b"stream\n"
        + data
        + b"\nendstream\nendobj\n"
    )
    return base64.b64encode(
        header + b"".join(objects) + xref_stream + f"startxref\n{offsets[-1]}\n%%EOF\n".encode()
    ).decode()


def _pdf_reading_an_object_stream(looked_up: int, reads: int, padding: int) -> str:
    return _pdf_with_object_stream(b"9 0 ", b"null" + b" " * padding, looked_up, reads)


def test_each_read_from_an_object_stream_pypdf_has_not_cached_needs_pdf_work_for_the_whole_stream():
    def extra_work(looked_up: int) -> int:
        return _least_pdf_work_that_counts(_pdf_reading_an_object_stream(looked_up, 20, 10_000)) - (
            _least_pdf_work_that_counts(_pdf_reading_an_object_stream(looked_up, 20, 0))
        )

    assert extra_work(8) >= 20 * 10_000
    assert 10_000 <= extra_work(9) < 2 * 10_000
    assert _pdf_cost("", _pdf_reading_an_object_stream(8, 20, 10_000)) == _pdf_cost(
        "", _pdf_reading_an_object_stream(8, 20, 0)
    )


@pytest.mark.parametrize("index", [b"9 0 8 1 ", b"9 0 8 +1 "], ids=["offsets", "signed_offset"])
def test_a_pdf_whose_object_stream_entries_run_into_the_next_entry_has_no_count_at_any_pdf_work_limit(index: bytes):
    assert not _counts_within_pdf_work(_pdf_with_object_stream(index, b"((x))"), 10**12)
    assert _counts_within_pdf_work(_pdf_with_object_stream(b"9 0 8 4 ", b"(x) (y)"), 10**6)


@pytest.mark.parametrize("index", [b"9 0 8 1 ", b"9 0 8 +1 "], ids=["offsets", "signed_offset"])
def test_a_pdf_whose_stored_objects_overlap_keeps_its_page_count_outside_a_hold(index: bytes):
    assert _pdf_cost("", _pdf_with_object_stream(index, b"((x))")) == _pdf_cost(
        "", _pdf_with_object_stream(b"9 0 8 4 ", b"(x) (y)")
    )


def _without_a_usable_startxref(pdf_base64: str, trailing: bytes = b"") -> str:
    before, _, _ = base64.b64decode(pdf_base64).rpartition(b"startxref\n")
    return base64.b64encode(before + trailing + b"startxref\n1\n%%EOF\n").decode()


def _pdf_with_a_note(note_bytes: int, padding: int = 0, line: str = _REVENUE_LINE) -> str:
    unread_stream: Final = f"<< /Length {padding} >>\nstream\n".encode() + b"%" * padding + b"\nendstream"
    return _pdf_base64(
        (line,),
        xobjects=(unread_stream,),
        page_resources=f"<< /Font << /F1 3 0 R >> /Note ({'a' * note_bytes}) >>",
    )


@pytest.mark.parametrize("place", [str, _without_a_usable_startxref], ids=["placed", "found_by_a_scan"])
@pytest.mark.parametrize("padding", [0, 1_000_000], ids=["small_file", "large_file"])
def test_reads_of_the_pdf_file_past_a_share_each_count_gets_add_to_the_pdf_work_it_needs(
    place: Callable[[str], str], padding: int
):
    least: Final = _least_pdf_work_that_counts(place(_pdf_with_a_note(0, padding)))

    assert _counts_within_pdf_work(place(_pdf_with_a_note(20_000, padding)), least + 10_000)
    assert not _counts_within_pdf_work(place(_pdf_with_a_note(400_000, padding)), least + 100_000)


@pytest.mark.parametrize("reads", [nullcontext, shared_pdf_reads], ids=["own_reads", "shared_reads"])
def test_the_pdfs_in_one_count_share_the_reads_of_the_pdf_file_it_gets_free(
    reads: Callable[[], AbstractContextManager[None]],
):
    pdfs: Final = tuple(_pdf_with_a_note(60_000, line=line) for line in ("first", "second", "third"))

    with reads():
        assert all(_counts_within_pdf_work(pdf, 10_000) for pdf in pdfs)
        assert not _counts_pdfs_within_pdf_work(pdfs, 50_000)


def test_each_token_in_an_object_stream_adds_to_the_pdf_work_it_needs():
    tokens: Final = _pdf_with_object_stream(b"9 0 ", b"[" + b"()" * 50_000 + b"]", 9)
    spaces: Final = _pdf_with_object_stream(b"9 0 ", b"[" + b" " * 100_000 + b"]", 9)

    assert _counts_within_pdf_work(spaces, 110_000)
    assert not _counts_within_pdf_work(tokens, 200_000)


def test_the_pdf_work_a_cross_reference_stream_needs_grows_with_the_entries_it_declares():
    assert _least_pdf_work_that_counts(
        _pdf_with_object_stream(b"9 0 ", b"null", 9, size=50_000)
    ) > _least_pdf_work_that_counts(_pdf_with_object_stream(b"9 0 ", b"null", 9)) + 50_000


def test_the_pdf_work_a_cross_reference_stream_needs_grows_with_the_bytes_it_decodes_to():
    padding: Final = 640_000

    assert _least_pdf_work_that_counts(
        _pdf_with_object_stream(b"9 0 ", b"null", 9, xref_padding=padding, compress_xref=True)
    ) > _least_pdf_work_that_counts(_pdf_with_object_stream(b"9 0 ", b"null", 9, compress_xref=True)) + padding // 128


def test_a_pdf_whose_object_scan_finds_more_objects_than_the_pdf_work_pays_for_has_no_count_at_that_limit():
    found: Final = _pdf_with_object_stream(b"9 0 ", b"null", 9)

    assert not _counts_within_pdf_work(_without_a_usable_startxref(found, b"999 0 obj\n" * 1_000), 10_000)
    assert _counts_within_pdf_work(_without_a_usable_startxref(found, b"999 0 xyz\n" * 1_000), 10_000)


def test_an_object_stream_an_object_scan_finds_needs_pdf_work_for_its_whole_stream_when_no_page_reads_it():
    padding: Final = 50_000

    assert _least_pdf_work_that_counts(
        _without_a_usable_startxref(_pdf_reading_an_object_stream(8, 0, padding))
    ) >= _least_pdf_work_that_counts(_without_a_usable_startxref(_pdf_reading_an_object_stream(8, 0, 0))) + 2 * padding


def _pdf_placing(objects: int, wrong_length: bool) -> str:
    placed: Final = base64.b64decode(_pdf_base64((_REVENUE_LINE,), xobjects=(b"null",) * objects))
    if not wrong_length:
        return base64.b64encode(placed).decode()
    before, marker, rest = placed.partition(b"<< /Length ")
    digits: Final = rest[: rest.index(b" ")]
    return base64.b64encode(before + marker + b"1".rjust(len(digits), b"0") + rest[len(digits) :]).decode()


def test_the_pdf_work_a_stream_with_a_wrong_length_needs_grows_with_the_objects_the_file_places():
    def extra_work(objects: int) -> int:
        return _least_pdf_work_that_counts(_pdf_placing(objects, True)) - _least_pdf_work_that_counts(
            _pdf_placing(objects, False)
        )

    assert extra_work(2_000) >= extra_work(0) + 2_000 // 8
    assert _pdf_cost("", _pdf_placing(2_000, True)) == _pdf_cost("", _pdf_placing(2_000, False))


_REVENUE_CONTENT: Final = f"BT /F1 12 Tf 72 720 Td ({_REVENUE_LINE}) Tj ET".encode() + b" " * 4_000


def _pdf_drawing_stream(data: bytes, dictionary: str) -> str:
    stream: Final = f"<< /Length {len(data)} {dictionary} >>\nstream\n".encode() + data + b"\nendstream"
    return _pdf_base64(("",), xobjects=(stream,), page_resources="<< /Font << /F1 3 0 R >> >>", contents="6 0 R")


def _in_rows(data: bytes, width: int) -> bytes:
    return b"".join(b"\x00" + data[start : start + width] for start in range(0, len(data), width))


def _pdf_drawing_rows(width: int) -> str:
    return _pdf_drawing_stream(
        zlib.compress(_in_rows(_REVENUE_CONTENT, width)),
        f"/Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns {width} >>",
    )


def test_each_row_of_a_page_content_stream_with_decode_parameters_adds_to_the_pdf_work_it_needs():
    plain: Final = _pdf_drawing_stream(zlib.compress(_REVENUE_CONTENT), "/Filter /FlateDecode")

    def extra_work(width: int) -> int:
        return _least_pdf_work_that_counts(_pdf_drawing_rows(width)) - _least_pdf_work_that_counts(plain)

    assert extra_work(1) >= len(_REVENUE_CONTENT)
    assert len(_REVENUE_CONTENT) // 4 <= extra_work(len(_REVENUE_CONTENT)) < len(_REVENUE_CONTENT)
    assert _pdf_cost("", _pdf_drawing_rows(1)) == _pdf_cost("", plain) == _pdf_cost("", _pdf_base64((_REVENUE_LINE,)))


def test_a_pdf_stream_with_decode_parameters_on_an_earlier_filter_has_no_count_at_any_pdf_work_limit():
    rows: Final = "<< /Predictor 12 /Columns 1 >>"
    earlier: Final = _pdf_drawing_stream(
        zlib.compress(zlib.compress(_in_rows(zlib.compress(_REVENUE_CONTENT), 1))),
        f"/Filter [/FlateDecode /FlateDecode] /DecodeParms [{rows} null]",
    )
    last: Final = _pdf_drawing_stream(
        zlib.compress(zlib.compress(_in_rows(_REVENUE_CONTENT, 1))),
        f"/Filter [/FlateDecode /FlateDecode] /DecodeParms [null {rows}]",
    )

    assert not _counts_within_pdf_work(earlier, 10**12)
    assert _counts_within_pdf_work(last, 10**6)


def test_a_page_content_stream_whose_stored_bytes_cannot_bound_its_decoding_has_no_count_at_any_pdf_work_limit():
    stored: Final = base64.a85encode(_REVENUE_CONTENT, adobe=True)

    assert not _counts_within_pdf_work(_pdf_drawing_stream(stored, "/Filter [/DCTDecode /ASCII85Decode]"), 10**12)
    assert _counts_within_pdf_work(_pdf_drawing_stream(stored, "/Filter /ASCII85Decode"), 10**6)


_THREE_PAGE_PDF: Final = _pdf_base64((_REVENUE_LINE,) * 3)
_OTHER_PDF: Final = _pdf_base64((_HEADCOUNT_LINE, ""))


def _document(pdf_base64: str) -> dict[str, object]:
    return {"type": "document", "source": _pdf_source(pdf_base64)}


def _image(pdf_base64: str) -> dict[str, object]:
    return {"type": "image", "source": _pdf_source(pdf_base64)}


def _file(pdf_base64: str) -> dict[str, object]:
    return {"type": "file", "file": {"file_data": f"data:application/pdf;base64,{pdf_base64}"}}


def _image_url(pdf_base64: str) -> dict[str, object]:
    return {"type": "image_url", "image_url": {"url": f"data:application/pdf;base64,{pdf_base64}"}}


def _tool_result(*content: object) -> dict[str, object]:
    return {"type": "tool_result", "tool_use_id": "t1", "content": list(content)}


def _single_image_shapes() -> list[tuple[list[object], list[object]]]:
    shared_document: Final = _document(_THREE_PAGE_PDF)
    shared_image: Final = _image(_THREE_PAGE_PDF)
    return [
        ([_document(_THREE_PAGE_PDF)], [_image(_THREE_PAGE_PDF)]),
        ([_file(_THREE_PAGE_PDF)], [_image_url(_THREE_PAGE_PDF)]),
        ([shared_document, shared_document, _document(_OTHER_PDF)], [shared_image, shared_image, _image(_OTHER_PDF)]),
        (
            [_tool_result(_document(_THREE_PAGE_PDF), _document(_OTHER_PDF))],
            [_tool_result(_image(_THREE_PAGE_PDF), _image(_OTHER_PDF))],
        ),
        (
            [{"type": "document", "source": {"type": "content", "content": [_document(_THREE_PAGE_PDF)]}}],
            [{"type": "document", "source": {"type": "content", "content": [_image(_THREE_PAGE_PDF)]}}],
        ),
    ]


@pytest.mark.parametrize(
    ("pdf_content", "image_content"),
    _single_image_shapes(),
    ids=["document", "file", "repeated_document_and_another", "tool_result", "nested_document"],
)
def test_repricing_inline_pdfs_as_single_images_matches_sending_the_same_bytes_as_images(
    pdf_content: list[object], image_content: list[object]
):
    pdf_messages: Final = [{"role": "user", "content": pdf_content}]

    assert token_counter_new(model="", messages=pdf_messages) + inline_pdf_token_delta(
        "", pdf_messages, "single_image"
    ) == token_counter_new(model="", messages=[{"role": "user", "content": image_content}])


def test_repricing_with_a_custom_tokenizer_moves_the_count_that_tokenizer_made():
    accented: Final = _pdf_base64(("naïve café déjà vu résumé " * 3,))
    o200k: Final[SelectTokenizerResponse] = {
        "type": "openai_tokenizer",
        "tokenizer": tiktoken.get_encoding("o200k_base"),
    }
    pdf_messages: Final = [{"role": "user", "content": [_document(accented)]}]
    image_messages: Final = [{"role": "user", "content": [_image(accented)]}]
    repriced: Final = inline_pdf_token_deltas("", pdf_messages, ("single_image",), custom_tokenizer=o200k)

    assert token_counter_new(model="", messages=pdf_messages, custom_tokenizer=o200k) != token_counter_new(
        model="", messages=pdf_messages
    )
    assert token_counter_new(model="", messages=pdf_messages, custom_tokenizer=o200k) + repriced[
        "single_image"
    ] == token_counter_new(model="", messages=image_messages, custom_tokenizer=o200k)


def test_repricing_inline_pdfs_for_openai_moves_each_occurrence_by_its_page_price_difference():
    encoded: Final = _pdf_base64((_REVENUE_LINE, ""))
    document: Final = _document(encoded)
    once: Final = [{"role": "user", "content": [document]}]
    twice: Final = [
        {"role": "user", "content": [document]},
        {"role": "user", "content": [{"type": "text", "text": "and"}, document]},
    ]

    assert inline_pdf_token_delta("", once, "openai") == 13 - 2 * 1534
    assert inline_pdf_token_delta("", twice, "openai") == 2 * (13 - 2 * 1534)


def test_repricing_inline_pdfs_as_text_drops_each_page_image_and_adds_the_document_wrapper():
    document: Final = _document(_pdf_base64((_REVENUE_LINE, "")))
    once: Final = [{"role": "user", "content": [document]}]
    twice: Final = [{"role": "user", "content": [document, document]}]

    assert inline_pdf_token_delta("", once, "text") == 46 - 2 * 1534
    assert inline_pdf_token_delta("", twice, "text") == 2 * (46 - 2 * 1534)
    assert inline_pdf_token_delta(_BEDROCK_DEEPSEEK_R1_MODELS[0], once, "claude") == 2 * 1534 - 46


@pytest.mark.parametrize(("model", "page_tokens"), [("gemini/gemini-3.8-flash", 560), ("vertex_ai/gemini-2.5-flash", 258)])
def test_repricing_a_pdf_counted_for_gemini_moves_each_page_from_its_flat_rate(model: str, page_tokens: int):
    once: Final = [{"role": "user", "content": [_document(_pdf_base64((_REVENUE_LINE, "")))]}]

    assert inline_pdf_token_delta(model, once, "claude") == _text_cost(model, _REVENUE_LINE) + 2 * (1534 - page_tokens)
    assert inline_pdf_token_delta("", once, "gemini") == 2 * 560 - 2 * 1534 - _text_cost("", _REVENUE_LINE)
    assert inline_pdf_token_delta("", once, "gemini_2") == 2 * 258 - 2 * 1534 - _text_cost("", _REVENUE_LINE)


def _web_fetch_of(document: Mapping[str, object]) -> dict[str, object]:
    return {
        "type": "web_fetch_tool_result",
        "tool_use_id": "srvtoolu_1",
        "content": {"type": "web_fetch_result", "url": "https://example.invalid/report.pdf", "content": document},
    }


def _web_fetch_document(document: Mapping[str, object]) -> dict[str, object]:
    return {"type": "web_fetch_tool_result", "tool_use_id": "srvtoolu_1", "content": document}


@pytest.mark.parametrize("wrap", [_web_fetch_of, _web_fetch_document], ids=["web_fetch_result", "document_content"])
@pytest.mark.parametrize("pdf_pricing", ["single_image", "openai"])
def test_repricing_a_pdf_a_server_tool_returned_moves_only_the_pdf(
    wrap: Callable[[Mapping[str, object]], dict[str, object]], pdf_pricing: PdfDocumentPricing
):
    def returning(document: Mapping[str, object]) -> list[dict[str, object]]:
        return [{"role": "user", "content": [{"type": "text", "text": "the fetched report"}, wrap(document)]}]

    def plain(document: Mapping[str, object]) -> list[dict[str, object]]:
        return [{"role": "user", "content": [document]}]

    def page_price(messages: Callable[[Mapping[str, object]], list[dict[str, object]]]) -> int:
        return token_counter_new(model="", messages=messages(_document(_THREE_PAGE_PDF))) - token_counter_new(
            model="", messages=messages(_document(_pdf_base64(())))
        )

    assert page_price(returning) == page_price(plain) > 0
    assert token_counter_new(model="", messages=returning(_document(_THREE_PAGE_PDF))) > token_counter_new(
        model="", messages=plain(_document(_THREE_PAGE_PDF))
    )
    assert inline_pdf_token_delta("", returning(_document(_THREE_PAGE_PDF)), pdf_pricing) == (
        inline_pdf_token_delta("", plain(_document(_THREE_PAGE_PDF)), pdf_pricing)
    )
    assert inline_pdf_token_delta("", plain(_document(_THREE_PAGE_PDF)), pdf_pricing) < 0


def test_repricing_pdfs_listed_in_a_server_tool_result_matches_sending_them_as_images():
    def mcp_result(*content: object) -> list[dict[str, object]]:
        listed: Final = {"type": "mcp_tool_result", "tool_use_id": "mcptoolu_1", "content": list(content)}
        return [{"role": "user", "content": [listed]}]

    note: Final = {"type": "text", "text": "two reports"}
    pdfs: Final = mcp_result(_document(_THREE_PAGE_PDF), note, _document(_OTHER_PDF))
    images: Final = mcp_result(_image(_THREE_PAGE_PDF), note, _image(_OTHER_PDF))

    assert token_counter_new(model="", messages=pdfs) + inline_pdf_token_delta(
        "", pdfs, "single_image"
    ) == token_counter_new(model="", messages=images)


def test_repricing_a_page_that_draws_an_image_keeps_its_rendered_price_for_openai():
    drawn: Final = _pdf_base64((_REVENUE_LINE,), xobjects=(_ONE_PIXEL_IMAGE,), drawing=_DRAW_X0)
    messages: Final = [{"role": "user", "content": [_document(drawn), _document(_pdf_base64((_REVENUE_LINE,)))]}]

    assert inline_pdf_token_deltas("", messages, ("openai", "single_image"))["openai"] == 13 - 1534


def test_repricing_a_line_wrapped_pdf_matches_the_unwrapped_one():
    encoded: Final = _pdf_base64((_REVENUE_LINE, ""))
    wrapped: Final = "\n".join(encoded[start : start + 76] for start in range(0, len(encoded), 76))

    def deltas(pdf_base64: str) -> Mapping[PdfDocumentPricing, int]:
        messages: Final = [{"role": "user", "content": [_file(pdf_base64)]}]
        return inline_pdf_token_deltas("", messages, ("openai", "single_image"))

    assert deltas(wrapped) == deltas(encoded)
    assert deltas(encoded)["openai"] == 13 - 2 * 1534


def test_repricing_without_pypdf_moves_nothing(monkeypatch: pytest.MonkeyPatch):
    messages: Final = [{"role": "user", "content": [_document(_THREE_PAGE_PDF), _file(_OTHER_PDF)]}]

    _uninstall_pypdf(monkeypatch)

    assert inline_pdf_token_deltas("", messages, ("openai", "single_image")) == {"openai": 0, "single_image": 0}


def test_repricing_an_encrypted_pdf_keeps_its_opaque_document_count():
    from pypdf import PdfWriter

    writer: Final = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    writer.encrypt("private-document")
    output: Final = io.BytesIO()
    writer.write(output)
    encoded: Final = base64.b64encode(output.getvalue()).decode("ascii")
    messages: Final = [{"role": "user", "content": [_document(encoded)]}]

    assert token_counter_new(model="", messages=messages) > 0
    assert inline_pdf_token_deltas("", messages, ("openai", "single_image")) == {"openai": 0, "single_image": 0}


def test_repricing_reads_a_pdf_inside_its_own_tool_result_once():
    content: Final[list[object]] = [_document(_THREE_PAGE_PDF)]  # mutable-ok: closed into a cycle below
    looped: Final = {"type": "tool_result", "tool_use_id": "t1", "content": content}
    content.append(looped)
    once: Final = [{"role": "user", "content": [_tool_result(_document(_THREE_PAGE_PDF))]}]

    assert inline_pdf_token_delta("", [{"role": "user", "content": [looped]}], "single_image") == (
        inline_pdf_token_delta("", once, "single_image")
    )
    assert inline_pdf_token_delta("", once, "single_image") < 0


@pytest.mark.parametrize(
    "content",
    [
        [{"type": "text", "text": _REVENUE_LINE}],
        [{"type": "image_url", "image_url": {"url": _png_data_url(1024, 1024)}}],
        [_as_pdf_file(base64.b64encode(b"not a pdf at all").decode())],
        [_as_pdf_file("[base64_data truncated: 1.00MB]")],
        [{"type": "text", "text": "see the report", "content": [_document(_THREE_PAGE_PDF)]}],
    ],
    ids=["text", "image", "unreadable_pdf", "redacted_pdf", "pdf_the_counter_does_not_read"],
)
@pytest.mark.parametrize("pdf_pricing", ["single_image", "openai"])
def test_repricing_leaves_every_prompt_without_a_counted_readable_pdf_alone(
    content: list[object], pdf_pricing: PdfDocumentPricing
):
    assert inline_pdf_token_delta("", [{"role": "user", "content": content}], pdf_pricing) == 0


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [
        (256, 256, 262),
        (512, 512, 262),
        (768, 768, 772),
        (1024, 1024, 772),
        (1000, 700, 772),
        (700, 1000, 772),
        (3000, 700, 772),
        (2000, 1000, 1112),
    ],
)
@pytest.mark.parametrize("detail", [None, "auto", "high"])
def test_inline_auto_images_count_high_detail_tiles(width: int, height: int, expected: int, detail: str | None) -> None:
    image_url = {"url": _png_data_url(width, height)}
    if detail is not None:
        image_url["detail"] = detail
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": image_url}]}]

    assert token_counter_new(model="gpt-4o", messages=messages) == expected


def _high_detail_image_tokens(model: str, width: int, height: int) -> int:
    image_url: Final = {"url": _png_data_url(width, height), "detail": "high"}
    with_image: Final = [{"role": "user", "content": [{"type": "image_url", "image_url": image_url}]}]
    return token_counter_new(model=model, messages=with_image) - token_counter_new(
        model=model, messages=[{"role": "user", "content": []}]
    )


@pytest.mark.parametrize("model", ["gpt-4o-2024-08-06", "gpt-4.1", "openai/gpt-4o", "azure/gpt-4o"])
@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [(1000, 700, 765), (700, 1000, 765), (769, 100, 425), (3000, 700, 765), (2000, 1000, 1105)],
)
def test_models_billed_at_native_size_do_not_upscale_small_images(
    model: str, width: int, height: int, expected: int
) -> None:
    assert _high_detail_image_tokens(model, width, height) == expected


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [(1000, 700, (1000, 700)), (700, 1000, (700, 1000)), (3000, 700, (2000, 466)), (2000, 1000, (1536, 768))],
)
def test_resize_image_high_res_keeps_images_within_the_limits(
    width: int, height: int, expected: tuple[int, int]
) -> None:
    assert resize_image_high_res(width=width, height=height) == expected


@pytest.mark.parametrize(
    "model",
    ["gpt-4.1-mini", "gpt-4o-mini", "gpt-5", "claude-haiku-4-5", "anthropic/claude-sonnet-4-5", "gemini/gemini-2.5-pro"],
)
@pytest.mark.parametrize(("width", "height", "expected"), [(1000, 700, 1105), (700, 1000, 1105), (769, 100, 765)])
def test_other_models_keep_their_image_estimate(model: str, width: int, height: int, expected: int) -> None:
    assert _high_detail_image_tokens(model, width, height) == expected


@pytest.mark.parametrize("image_format", ["PNG", "JPEG", "GIF", "WEBP"])
def test_inline_auto_images_read_supported_formats(image_format: str) -> None:
    output = io.BytesIO()
    Image.new("RGB", (1024, 1024)).save(output, format=image_format)
    url = f"data:image/{image_format.lower()};base64," + base64.b64encode(output.getvalue()).decode()

    assert calculate_img_tokens(url) == 765


@pytest.mark.parametrize(
    "data",
    [
        "https://example.com/image.png",
        "http://127.0.0.1/image.png",
        "http://169.254.169.254/latest/meta-data/",
        "file:///etc/passwd",
        "data:application/pdf;base64,JVBERi0xLjQK",
        "data:image/png;base64,%%%",
        "data:image/png;base64,iVBORw0KGgo=",
        "data:image/jpeg;base64,/9j/4AAQ",
        "data:image/png,not-base64",
        "",
        _png_data_url(0, 1024),
        _png_data_url(1024, 0),
    ],
)
def test_auto_image_fallback_does_not_fetch_urls_or_raise(data: str) -> None:
    # The unit suite disables sockets; a fetch must also not be attempted and swallowed.
    with patch("httpx.Client.get", side_effect=AssertionError("auto counting must not fetch URLs")) as get:
        assert calculate_img_tokens(data) == 85
    get.assert_not_called()


def test_auto_image_decode_respects_size_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    counter = importlib.import_module("litellm.litellm_core_utils.token_counter")
    monkeypatch.setattr(counter, "MAX_IMAGE_URL_DOWNLOAD_SIZE_MB", 24 / (1024 * 1024))

    with patch("base64.b64decode", side_effect=AssertionError("oversized input must not be decoded")) as decode:
        assert calculate_img_tokens(_png_data_url(1024, 1024)) == 85
    decode.assert_not_called()


def test_low_and_default_image_counts_skip_inline_decoding() -> None:
    with patch("base64.b64decode", side_effect=AssertionError("fixed counts must not decode")) as decode:
        assert calculate_img_tokens(_png_data_url(1024, 1024), mode="low") == 85
        assert (
            calculate_img_tokens(_png_data_url(1024, 1024), use_default_image_token_count=True)
            == litellm.constants.DEFAULT_IMAGE_TOKEN_COUNT
        )
    decode.assert_not_called()


@pytest.mark.parametrize(("width", "height"), [(1, 1), (768, 768), (2000, 768), (768, 2000), (4096, 4096), (8000, 3072)])
def test_high_detail_image_token_upper_bound_covers_every_image_size(width: int, height: int) -> None:
    assert calculate_img_tokens(_png_data_url(width, height), mode="high") <= high_detail_image_token_upper_bound()


def test_high_detail_image_token_upper_bound_is_reached_by_the_largest_high_res_image() -> None:
    assert calculate_img_tokens(_png_data_url(2000, 768), mode="high") == high_detail_image_token_upper_bound()
    assert calculate_img_tokens(_png_data_url(1, 1), mode="high") < high_detail_image_token_upper_bound()


# Image sizing verified 2026-10-28: https://developers.openai.com/api/docs/guides/images-vision
# and https://platform.claude.com/docs/en/build-with-claude/vision-coordinates
@pytest.mark.parametrize(
    ("model", "width", "height", "detail", "expected"),
    [
        ("gpt-4o-mini", 1024, 1024, "low", 2833),
        ("gpt-4o-mini", 1024, 1024, "high", 25501),
        ("gpt-5.1", 512, 512, "auto", 210),
        ("gpt-6-astra", 2048, 2048, "high", 3000),
        ("gpt-6-astra", 4096, 512, "high", 2458),
        ("gpt-6-astra", 2048, 2048, "auto", 4916),
        ("gpt-5.6-sol", 2048, 2048, "low", 308),
        ("gpt-5.5", 6400, 6400, "original", 12000),
        ("gpt-5.4-mini", 2048, 2048, "low", 4916),
        ("gpt-5.4-nano", 2048, 2048, "auto", 3000),
        ("gpt-5.2", 4096, 512, "auto", 615),
        ("gpt-4.1-mini-2025-04-14", 1024, 1024, "low", 1659),
        ("claude-haiku-5-5", 200, 200, "auto", 64),
        ("anthropic/claude-haiku-5-5", 1024, 1024, "auto", 1369),
        ("claude-haiku-5-5", 1920, 1080, "low", 2691),
        ("claude-haiku-4-5", 1920, 1080, "auto", 1560),
        ("claude-haiku-4-5", 1075, 1520, "auto", 1551),
        ("claude-haiku-5-5", 3840, 2160, "auto", 4784),
        ("claude-haiku-5-5", 8000, 100, "auto", 184),
    ],
)
def test_image_estimate_uses_model_resolution_and_detail(
    model: str, width: int, height: int, detail: str, expected: int
) -> None:
    assert estimate_image_tokens(model, _png_data_url(width, height), detail) == expected


# Voyage bills one token per 560 pixels and each image as 50,000 to 2,000,000 pixels, verified 2026-12-12:
# https://docs.voyageai.com/docs/multimodal-embeddings and https://docs.voyageai.com/docs/pricing
@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (_png_data_url(1024, 768), 1405),
        (_png_data_url(100, 100), 90),
        (_png_data_url(4000, 4000), 3572),
        ("https://example.com/photo.png", 90),
        ("data:image/png;base64,AAAA", 3572),
    ],
    ids=["mid_size", "below_billed_minimum", "above_billed_maximum", "remote_url", "unreadable_inline"],
)
def test_voyage_image_estimate_follows_voyage_pixel_billing(data: str, expected: int) -> None:
    assert estimate_image_tokens(("voyage/voyage-multimodal-3.5",), data) == expected


def _jpeg_data_url_behind_metadata(width: int, height: int, segments: int, segment_bytes: int = 65_533) -> str:
    output: Final = io.BytesIO()
    Image.new("RGB", (width, height)).save(output, format="JPEG")
    jpeg: Final = output.getvalue()
    decoy_frame: Final = b"\xff\xc0\x00\x11\x08\x00\x10\x00\x10"
    payload: Final = (decoy_frame + b"\0" * segment_bytes)[:segment_bytes]
    metadata: Final = (b"\xff\xe1" + (segment_bytes + 2).to_bytes(2, "big") + payload) * segments
    return "data:image/jpeg;base64," + base64.b64encode(jpeg[:2] + metadata + jpeg[2:]).decode()


@pytest.mark.parametrize("model", ["voyage/voyage-multimodal-3.5", "gpt-6-astra", "claude-haiku-5-5"])
def test_image_estimate_reads_a_jpeg_size_behind_large_metadata(model: str) -> None:
    behind_metadata: Final = _jpeg_data_url_behind_metadata(1024, 768, segments=16)
    assert estimate_image_tokens(model, behind_metadata) == estimate_image_tokens(model, _png_data_url(1024, 768))


@pytest.mark.parametrize("model", ["voyage/voyage-multimodal-3.5", "gpt-6-astra", "claude-haiku-5-5"])
@pytest.mark.parametrize("length", [3, 21], ids=["after_start_marker", "after_second_marker"])
def test_image_estimate_treats_a_jpeg_cut_off_at_a_marker_as_unreadable(model: str, length: int) -> None:
    output: Final = io.BytesIO()
    Image.new("RGB", (1024, 768)).save(output, format="JPEG")
    truncated: Final = "data:image/jpeg;base64," + base64.b64encode(output.getvalue()[:length]).decode()
    assert estimate_image_tokens(model, truncated) == estimate_image_tokens(model, "data:image/png;base64,AAAA")


@pytest.mark.parametrize(
    "litellm_params",
    [
        {"model": "voyage/voyage-multimodal-3.5"},
        {"model": "voyage-multimodal-3.5", "custom_llm_provider": "voyage"},
    ],
    ids=["prefixed_model", "bare_model_with_provider"],
)
def test_routing_counts_a_voyage_photo_by_its_pixels_however_the_deployment_names_its_provider(
    litellm_params: dict[str, str],
) -> None:
    deployment: Final = {"model_name": "photos", "litellm_params": {**litellm_params, "api_key": "k"}}
    photo: Final = [{"content": [{"type": "image_base64", "image_base64": _png_data_url(1024, 768)}]}]
    counted: Final = deployment_input_tokens(None, photo, (deployment,))(deployment)
    assert 1405 <= counted < 1405 + 50


def test_routing_admits_a_remote_voyage_image_under_a_deployment_tpm_main_admitted() -> None:
    deployment: Final = {
        "model_name": "photos",
        "litellm_params": {"model": "voyage/voyage-multimodal-3.5", "api_key": "k", "tpm": 2000},
    }
    remote: Final = [{"content": [{"type": "image_url", "image_url": "https://example.com/photo.png"}]}]
    counted: Final = deployment_input_tokens(None, remote, (deployment,))(deployment)
    assert 90 <= counted < 90 + 50


def test_routing_counts_a_voyage_content_photo_by_its_pixels_beside_a_text_that_starts_with_data() -> None:
    deployment: Final = {
        "model_name": "photos",
        "litellm_params": {"model": "voyage/voyage-multimodal-3.5", "api_key": "k"},
    }
    label: Final = "data: a label"
    photo: Final = {"content": [{"type": "image_base64", "image_base64": _png_data_url(1024, 768)}]}
    label_only: Final = deployment_input_tokens(None, [label], (deployment,))(deployment)
    counted: Final = deployment_input_tokens(None, [label, photo], (deployment,))(deployment)
    assert 1405 <= counted - label_only < 1405 + 50


# Billed tokens measured 2026-12-11: api.cohere.com /v2/embed meta.billed_units.image_tokens, Bedrock
# InvokeModel's x-amzn-bedrock-input-token-count header, and Azure AI Foundry /models/images/embeddings
# usage.prompt_tokens, for one image per request
@pytest.mark.parametrize(
    ("model", "width", "height", "billed"),
    [
        ("cohere/embed-v4.0", 20, 20, 6),
        ("cohere/embed-v4.0", 15, 30, 8),
        ("cohere/embed-v4.0", 12, 70, 7),
        ("cohere/embed-v4.0", 100, 100, 18),
        ("cohere/embed-v4.0", 640, 640, 531),
        ("cohere/embed-v4.0", 1000, 750, 974),
        ("cohere/embed-v4.0", 30, 500, 20),
        ("cohere/embed-v4.0", 3000, 200, 751),
        ("cohere/embed-v4.0", 1700, 1400, 3052),
        ("cohere/embed-v4.0", 1569, 1566, 3082),
        ("cohere/embed-v4.0", 4000, 3000, 3074),
        ("embed-v4.0", 1024, 1024, 1371),
        ("cohere/embed-v5.0-pro", 40, 40, 6),
        ("cohere/embed-v5.0-pro", 25, 45, 8),
        ("cohere/embed-v5.0-fast", 50, 30, 10),
        ("cohere/embed-v5.0-pro", 100, 100, 11),
        ("cohere/embed-v5.0-pro", 30, 500, 18),
        ("cohere/embed-v5.0-pro", 1700, 1400, 2334),
        ("cohere/embed-v5.0-pro", 4000, 3000, 2354),
        ("cohere/embed-v5.0-fast", 3000, 200, 568),
        ("cohere/embed-v5.0-fast", 1569, 1566, 2356),
        ("bedrock/cohere.embed-v4:0", 40, 40, 24),
        ("bedrock/cohere.embed-v4:0", 1000, 750, 3819),
        ("bedrock/cohere.embed-v4:0", 1568, 1568, 12301),
        ("bedrock/cohere.embed-v4:0", 2000, 1500, 12051),
        ("bedrock/us.cohere.embed-v4:0", 640, 640, 2082),
        ("bedrock/us.cohere.embed-v4:0", 3000, 200, 2944),
        ("cohere/embed-v4.0", 70, 70, 11),
        ("cohere/embed-v4.0", 350, 350, 171),
        ("cohere/embed-v4.0", 1078, 630, 899),
        ("cohere/embed-v4.0", 294, 1022, 409),
        ("cohere/embed-v4.0", 1582, 1540, 3137),
        ("cohere/embed-v5.0-pro", 1280, 720, 922),
        ("cohere/embed-v5.0-fast", 400, 400, 173),
        ("bedrock/cohere.embed-v4:0", 350, 350, 671),
        ("bedrock/cohere.embed-v4:0", 1022, 1022, 5375),
        ("azure_ai/embed-v-4-0", 640, 640, 2082),
        ("azure_ai/embed-v-4-0", 12, 70, 28),
        ("azure_ai/embed-v-4-0", 1078, 630, 3525),
        ("azure_ai/embed-v-4-0", 1582, 1540, 12298),
        ("azure_ai/embed-v-4-0", 4000, 3000, 12051),
    ],
)
def test_cohere_embed_image_estimate_matches_the_billed_tokens(model: str, width: int, height: int, billed: int) -> None:
    assert estimate_image_tokens(model, _png_data_url(width, height)) == billed


@pytest.mark.parametrize("model", ["cohere/embed-v4.0", "cohere/embed-v5.0-fast", "bedrock/cohere.embed-v4:0"])
@pytest.mark.parametrize(("width", "height"), [(100_000, 10), (10, 100_000), (65_535, 65_535), (2, 2)])
def test_cohere_embed_image_estimate_stays_between_the_smallest_image_and_the_unknown_size_ceiling(
    model: str, width: int, height: int
) -> None:
    estimate: Final = estimate_image_tokens(model, _png_data_url(width, height))
    assert estimate_image_tokens(model, _png_data_url(1, 1)) <= estimate
    assert estimate <= estimate_image_tokens(model, "https://image.invalid/photo.png")


# Measured 2026-12-11 with one request holding a 640x640 and a 1000x750 image. Bedrock rounds the batch total once,
# so the per-image estimate may run one token over per image
@pytest.mark.parametrize(
    ("backend", "billed"),
    [("cohere/embed-v4.0", 1505), ("bedrock/us.cohere.embed-v4:0", 5900), ("azure_ai/embed-v-4-0", 5900)],
    ids=["cohere", "bedrock", "azure_ai"],
)
def test_cohere_image_embedding_batch_reserves_its_billed_image_tokens(backend: str, billed: int) -> None:
    images: Final = [_png_data_url(640, 640), _png_data_url(1000, 750)]
    _, media_tokens = split_embedding_input_tokens(images, lambda: (backend,))
    assert billed <= media_tokens <= billed + len(images)


def _jpeg_640(exif: bytes = b"", icc_profile: bytes = b"") -> bytes:
    buffer: Final = io.BytesIO()
    Image.new("RGB", (640, 640)).save(buffer, "JPEG", exif=exif, icc_profile=icc_profile)
    return buffer.getvalue()


@pytest.mark.parametrize("model", ["bedrock/cohere.embed-v4:0", "cohere/embed-v5.0-pro", "claude-haiku-5-5", "gpt-4o"])
@pytest.mark.parametrize(
    "jpeg",
    [
        _jpeg_640(exif=b"Exif\x00\x00" + bytes(60_000)),
        _jpeg_640(icc_profile=bytes(200_000)),
        _jpeg_640().replace(b"\xff\xc0", b"\xff\xff\xff\xc0", 1),
        b"\xff\xd8" + b"\xff\xfe\x00\x02" * 5_000 + _jpeg_640()[2:],
    ],
    ids=["large-exif", "large-icc-profile", "fill-bytes-before-frame", "many-segments-before-frame"],
)
def test_image_estimate_reads_the_jpeg_size_past_its_metadata(model: str, jpeg: bytes) -> None:
    data_url: Final = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
    assert estimate_image_tokens(model, data_url) == estimate_image_tokens(model, _png_data_url(640, 640))


@pytest.mark.parametrize(
    "jpeg",
    [
        b"\xff\xd8\xff\xe0\x00\x10" + bytes(14) + b"\x00\xc0\x00\x11\x08\x02\x80\x02\x80" + bytes(32),
        b"\xff\xd8" + b"\xff" * 52_000 + _jpeg_640()[2:],
        b"\xff\xd8\xff\xe1\xff\xff" + bytes(65_533) + b"\xff\xfe\x00\x02" * 1_100 + _jpeg_640()[2:],
        b"\xff\xd8\xff\xe0\x00\x10" + bytes(16),
    ],
    ids=["broken-marker-chain", "fill-bytes-past-the-header", "too-many-markers-past-the-header", "truncated"],
)
def test_image_estimate_reserves_the_unknown_size_ceiling_for_an_unreadable_jpeg(jpeg: bytes) -> None:
    data_url: Final = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
    unknown_size: Final = estimate_image_tokens("cohere/embed-v4.0", "https://image.invalid/photo.png")
    assert estimate_image_tokens("cohere/embed-v4.0", data_url) == unknown_size


@pytest.mark.parametrize(
    ("models", "fallback", "expected_model"),
    [
        (("azure/deployment-prod",), "gpt-4o", "gpt-4o"),
        (("openai/gpt-4o",), "gpt-4o-mini", "gpt-4o"),
        (("azure/deployment-prod", "openai/gpt-4o"), "gpt-4o-mini", "gpt-4o-mini"),
        (("openai/gpt-4o", "openrouter/openai/gpt-4o-mini"), None, "gpt-4o-mini"),
        (("azure_ai/openai/gpt-6-astra",), None, "gpt-6-astra"),
        (("azure/gpt-41",), None, "gpt-4.1"),
        (("azure/eu/gpt-4o-mini",), None, "gpt-4o-mini"),
        (("unknown", "gpt-4o-mini"), None, "gpt-4o-mini"),
        ((), "gpt-6-astra", "gpt-6-astra"),
        (("other/gpt-4o-mini",), None, "unregistered-model"),
        (("azure/opaque/gpt-4o-mini",), None, "unregistered-model"),
        (("bedrock/anthropic.claude-haiku-5-5",), None, "claude-haiku-5-5"),
        (("bedrock/us.anthropic.claude-sonnet-4-20250514-v1:0",), None, "claude-haiku-4-5"),
        (("vertex_ai/claude-haiku-5-5@default",), None, "claude-haiku-5-5"),
        (("azure_ai/claude-haiku-5-5",), None, "claude-haiku-5-5"),
        (("anthropic/claude-haiku-5-5", "openai/gpt-4o"), "gpt-4o-mini", "claude-haiku-5-5"),
        (("other/claude-haiku-5-5",), None, "unregistered-model"),
        (("bedrock/global.cohere.embed-v4:0",), None, "bedrock/cohere.embed-v4:0"),
        (("eu.cohere.embed-v4:0",), "cohere/embed-v4.0", "bedrock/cohere.embed-v4:0"),
        (("cohere/embed-v4.0", "bedrock/cohere.embed-v4:0"), None, "bedrock/cohere.embed-v4:0"),
        (("unknown",), "cohere/embed-v5.0-fast", "cohere/embed-v5.0-fast"),
        (("other/embed-v4.0",), None, "unregistered-model"),
        (("cohere/embed-v4.0",), "eu", "cohere/embed-v4.0"),
        (("gpt-4o-mini",), "global", "gpt-4o-mini"),
        (("unknown",), "us", "unregistered-model"),
    ],
)
def test_image_estimate_prefers_each_backend_policy_over_the_requested_model(
    models: tuple[str, ...], fallback: str | None, expected_model: str
) -> None:
    data: Final = _png_data_url(1024, 1024)
    assert estimate_image_tokens(models, data, "high", fallback_model=fallback) == estimate_image_tokens(
        expected_model, data, "high"
    )


@pytest.mark.parametrize(
    ("model", "detail"),
    [
        ("unknown", "high"),
        ("claude-unregistered", "auto"),
        ("gpt-6-astra", "invalid"),
        ("cohere/embed-english-v3.0", "auto"),
        ("bedrock/cohere.embed-multilingual-v3", "auto"),
    ],
)
def test_image_estimate_preserves_default_when_policy_is_unavailable(model: str, detail: str) -> None:
    assert (
        estimate_image_tokens(model, _png_data_url(1024, 1024), detail) == litellm.constants.DEFAULT_IMAGE_TOKEN_COUNT
    )


# OpenAI billed detail original exactly like high on these models in live /v1/responses calls on 2026-12-05
@pytest.mark.parametrize("model", ["gpt-4o-mini", "gpt-4o", "gpt-5.1", "gpt-4.1-mini", "gpt-5.2"])
@pytest.mark.parametrize("side", [1024, 4096])
def test_image_estimate_counts_original_detail_like_high_where_openai_bills_it_so(model: str, side: int) -> None:
    data: Final = _png_data_url(side, side)
    assert estimate_image_tokens(model, data, "original") == estimate_image_tokens(model, data, "high")


@pytest.mark.parametrize(
    "data",
    [
        "https://image.invalid/photo.png",
        "data:image/png;base64,invalid!",
        "data:application/octet-stream;base64,bm90LWFuLWltYWdl",
        "data:image/jpeg;base64,/9j/4AAQ",
        "data:image/webp;base64,UklGRgAAAABXRUJQ",
        _png_data_url(0, 1024),
    ],
)
# Accepted patch limits verified 2026-10-28: https://developers.openai.com/api/docs/guides/images-vision
# and https://platform.claude.com/docs/en/build-with-claude/vision. Cohere's largest bills measured 2026-12-11
@pytest.mark.parametrize(
    ("model", "detail", "bound"),
    [
        ("gpt-4o", "high", high_detail_image_token_upper_bound()),
        ("gpt-6-astra", "high", 3000),
        ("gpt-6-astra", "auto", 36000),
        ("claude-haiku-5-5", "auto", 4784),
        ("claude-haiku-4-5", "auto", 1568),
        ("cohere/embed-v4.0", "auto", 3138),
        ("bedrock/cohere.embed-v4:0", "auto", 12301),
    ],
)
def test_image_estimate_uses_bounded_fallback_without_fetching_media(
    data: str, model: str, detail: str, bound: int
) -> None:
    with patch("httpx.Client.send") as send:
        estimate: Final = estimate_image_tokens(model, data, detail)
    send.assert_not_called()
    assert estimate == bound
    assert estimate > estimate_image_tokens(model, _png_data_url(1024, 1024), detail)


@pytest.mark.parametrize("container", ["PNG", "JPEG", "GIF", "WEBP"])
def test_image_estimate_depends_on_dimensions_and_not_compressed_payload_size(container: str) -> None:
    output: Final = io.BytesIO()
    Image.new("RGB", (1024, 1024)).save(output, format=container)
    data: Final = "data:application/octet-stream;base64," + base64.b64encode(output.getvalue()).decode()
    assert estimate_image_tokens("gpt-6-astra", data) == estimate_image_tokens("gpt-6-astra", _png_data_url(1024, 1024))


def test_image_estimate_bounds_header_decoding_for_large_inline_payloads() -> None:
    header: Final = base64.b64decode(_png_data_url(1024, 1024).split(",", 1)[1])
    data: Final = "data:image/png;base64," + base64.b64encode(header + b"\0" * 4_000_000).decode()
    with patch("base64.b64decode", wraps=base64.b64decode) as decode_header:
        estimate: Final = estimate_image_tokens("gpt-6-astra", data)
    assert estimate == estimate_image_tokens("gpt-6-astra", _png_data_url(1024, 1024))
    assert decode_header.call_count == 1
    assert len(decode_header.call_args.args[0]) <= 65_536


def test_custom_openai_tokenizer_without_a_model_counts_with_the_default_encoding() -> None:
    sample: Final = "A custom tokenizer passed with no model still counts."

    assert litellm.token_counter(model=None, custom_tokenizer=litellm.utils.select_tokenizer("gpt-4o"), text=sample) == (
        len(tiktoken.get_encoding("cl100k_base").encode(sample))
    )


def test_empty_custom_tokenizer_uses_model_tokenizer() -> None:
    text_value: Final = "A tokenizer fallback should preserve the model encoding."
    custom_count: Final = _resolve_exact_count("gpt-3.5-turbo", {}).count(text_value)
    model_count: Final = _resolve_exact_count("gpt-3.5-turbo", None).count(text_value)

    assert custom_count == model_count


def _threshold_test_messages(turns: int) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": "You are a terse assistant. " * 20}]
    for index in range(turns):
        messages.append({"role": "user", "content": f"Question {index}: what is the capital of country number {index}?"})
        messages.append(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": f"Answer {index}: the capital is city number {index}."}],
            }
        )
    return messages


_THRESHOLD_TEST_TOOLS: Final = [
    {
        "type": "function",
        "function": {
            "name": "lookup_capital",
            "description": "Look up the capital of a country",
            "parameters": {"type": "object", "properties": {"country": {"type": "string"}}},
        },
    }
]


@pytest.mark.parametrize(
    "model", ["claude-3-5-sonnet-20240620", "DeepSeek-V4-Flash-0731", "databricks-qwen35-122b-a10b"]
)
def test_messages_reach_token_count_agrees_with_token_counter_at_every_threshold(model: str) -> None:
    """The threshold check is the same arithmetic as token_counter(...) >= threshold, including the
    tools and system-message adjustments, so the boundary values must agree exactly."""
    from litellm.litellm_core_utils.token_counter import messages_reach_token_count

    messages = _threshold_test_messages(turns=12)
    total = token_counter_new(
        model=model,
        messages=messages,
        tools=_THRESHOLD_TEST_TOOLS,
        use_default_image_token_count=True,
    )
    assert total > 100
    for threshold in (0, 1, total - 1, total, total + 1, 10 * total):
        assert messages_reach_token_count(
            model=model,
            messages=messages,
            threshold=threshold,
            tools=_THRESHOLD_TEST_TOOLS,
            use_default_image_token_count=True,
        ) is (total >= threshold), threshold


_SHAPE_IMAGE: Final = "data:image/png;base64," + "iVBORw0KGgo=" * 4

_OPENAI_SHAPE_MESSAGES: Final = [
    {"role": "system", "content": "You are a careful assistant. " * 20},
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe this screenshot. " * 30},
            {"type": "image_url", "image_url": {"url": _SHAPE_IMAGE}},
        ],
    },
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "/a/b"}'}}
        ],
    },
    {"role": "tool", "tool_call_id": "c1", "content": "file body line\n" * 40},
    {"role": "assistant", "content": "Here is what the file does. " * 20},
]

_ANTHROPIC_SHAPE_MESSAGES: Final = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe this screenshot. " * 30, "cache_control": {"type": "ephemeral"}},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo=" * 4}},
        ],
    },
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Let me look."},
            {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "/a/b"}},
        ],
    },
    {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "file body line\n" * 40}]}],
    },
    {"role": "assistant", "content": [{"type": "text", "text": "Here is what the file does. " * 20}]},
]

_RESPONSES_SHAPE_INPUT: Final = [
    {
        "type": "message",
        "role": "user",
        "content": [
            {"type": "input_text", "text": "Describe this screenshot. " * 30},
            {"type": "input_image", "image_url": _SHAPE_IMAGE},
        ],
    },
    {"type": "function_call", "call_id": "c1", "name": "read_file", "arguments": '{"path": "/a/b"}'},
    {"type": "function_call_output", "call_id": "c1", "output": "file body line\n" * 40},
]


@pytest.mark.parametrize(
    "messages",
    [
        pytest.param(_OPENAI_SHAPE_MESSAGES, id="openai_chat_shape"),
        pytest.param(_ANTHROPIC_SHAPE_MESSAGES, id="anthropic_messages_shape"),
    ],
)
def test_messages_reach_token_count_agrees_with_token_counter_per_message_shape(messages: list[dict]) -> None:
    """Content lists, images, tool calls, tool results and cache_control blocks in the OpenAI chat shape
    (/v1/chat/completions) and the Anthropic shape (/v1/messages) count the same bounded as in full."""
    from litellm.litellm_core_utils.token_counter import messages_reach_token_count

    total = token_counter_new(
        model="claude-3-5-sonnet-20240620",
        messages=messages,
        tools=_THRESHOLD_TEST_TOOLS,
        use_default_image_token_count=True,
    )
    assert total > 100
    for threshold in (0, 1, total - 1, total, total + 1, 10 * total):
        assert messages_reach_token_count(
            model="claude-3-5-sonnet-20240620",
            messages=messages,
            threshold=threshold,
            tools=_THRESHOLD_TEST_TOOLS,
            use_default_image_token_count=True,
        ) is (total >= threshold), threshold


def test_messages_reach_token_count_rejects_responses_items_exactly_like_token_counter() -> None:
    """Responses API input items are not chat messages; the full counter raises on them and the
    bounded counter raises the same error rather than silently returning a verdict."""
    from litellm.litellm_core_utils.token_counter import messages_reach_token_count

    with pytest.raises(ValueError, match="input_text") as full:
        token_counter_new(model="gpt-4o", messages=_RESPONSES_SHAPE_INPUT, use_default_image_token_count=True)
    with pytest.raises(ValueError, match="input_text") as bounded:
        messages_reach_token_count(
            model="gpt-4o", messages=_RESPONSES_SHAPE_INPUT, threshold=10**6, use_default_image_token_count=True
        )
    assert str(bounded.value) == str(full.value)


def test_messages_reach_token_count_stops_at_the_first_message_past_the_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: the prompt-cache eligibility check used to tokenize every message of a 700k-token
    Claude Code conversation to compare against a 1024-token minimum, costing hundreds of
    milliseconds per request before routing. Counting must stop once the threshold is crossed."""
    import litellm.litellm_core_utils.token_counter as token_counter_module

    messages = _threshold_test_messages(turns=500)
    counted_batches: list[int] = []  # mutable-ok: recorder for the _count_messages double
    real_count_messages = token_counter_module._count_messages

    def counting(params, batch, use_default_image_token_count, default_token_count):
        counted_batches.append(len(batch))
        return real_count_messages(params, batch, use_default_image_token_count, default_token_count)

    monkeypatch.setattr(token_counter_module, "_count_messages", counting)
    assert token_counter_module.messages_reach_token_count(
        model="claude-3-5-sonnet-20240620", messages=messages, threshold=1024
    )
    assert all(size == 1 for size in counted_batches)
    bounded_calls: Final = len(counted_batches)
    assert bounded_calls < len(messages) // 4, bounded_calls

    assert not token_counter_module.messages_reach_token_count(
        model="claude-3-5-sonnet-20240620", messages=messages, threshold=10**9
    )
    assert len(counted_batches) - bounded_calls == len(messages)


def test_messages_reach_token_count_honours_disable_token_counter(monkeypatch: pytest.MonkeyPatch) -> None:
    """With the counter disabled token_counter reports 0, so only a non-positive threshold is reached."""
    from litellm.litellm_core_utils.token_counter import messages_reach_token_count

    monkeypatch.setattr(litellm, "disable_token_counter", True)
    messages = _threshold_test_messages(turns=3)
    assert messages_reach_token_count(model="gpt-4o", messages=messages, threshold=0) is True
    assert messages_reach_token_count(model="gpt-4o", messages=messages, threshold=1) is False


@pytest.mark.usefixtures("local_model_cost_map")
def test_get_modified_max_tokens_leaves_a_gemini_4_long_decode_budget_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "token_counter", lambda **_: 1_000)

    assert (
        get_modified_max_tokens(
            model="gemini/gemini-4-argon",
            base_model="gemini/gemini-4-argon",
            messages=[{"role": "user", "content": "Write a complete proof of the prime number theorem."}],
            user_max_tokens=200_000,
            buffer_perc=None,
            buffer_num=None,
        )
        == 200_000
    )


_MULTILINGUAL_SAMPLE: Final = "日本語のテキストとहिन्दी पाठ और русский текст. " * 20


@pytest.mark.parametrize(
    "model",
    [
        "gpt-6-sol",
        "gpt-6.1-sol",
        "gpt-6.1-terra",
        "azure/gpt-41",
        "azure/gpt-5.1",
        "openai/gpt-5.1",
        "openai/gpt-4o",
        "gpt-41",
        "eu/gpt-6.1-sol",
        "azure/eu/gpt-6.1-sol",
        "azure/gpt-5.1-chat",
        "azure/gpt-6.1-sol-2026-09-29",
        "openai/gpt-6.1-sol-2026-09-29",
        "azure_ai/gpt-6.1-sol",
        "chatgpt/gpt-6.1-sol",
        "perplexity/openai/gpt-5",
    ],
)
def test_token_counter_counts_openai_models_newer_than_tiktokens_table_with_o200k(model: str):
    expected: Final = len(tiktoken.get_encoding("o200k_base").encode(_MULTILINGUAL_SAMPLE))

    assert expected != len(tiktoken.get_encoding("cl100k_base").encode(_MULTILINGUAL_SAMPLE))
    assert litellm.token_counter(model=model, text=_MULTILINGUAL_SAMPLE) == expected, (
        f"{model} should count with o200k_base. OpenAI's /v1/responses/input_tokens gave gpt-5, gpt-5.1, gpt-6-sol, "
        "gpt-6-luna, gpt-6-astra, gpt-6.1-sol and gpt-6.1-terra the same count on this sample, checked 2026-10-28"
    )


@pytest.mark.parametrize("model", ["openai/gpt-5.9", "chatgpt/gpt-5.3-instant", "azure/gpt-5.9-mini"])
def test_token_counter_counts_unlisted_openai_names_with_the_encoding_tiktoken_gives_them(model: str):
    assert litellm.token_counter(model=model, text=_MULTILINGUAL_SAMPLE) == len(
        tiktoken.encoding_for_model(model.rsplit("/", 1)[-1]).encode(_MULTILINGUAL_SAMPLE)
    )


@pytest.mark.parametrize("model", ["gpt-6.2", "openai/gpt-6.2", "azure/gpt-6.2-mini", "azure/eu/o9-mini", "gpt-10"])
def test_token_counter_counts_unlisted_names_of_newer_openai_releases_with_o200k(model: str):
    assert litellm.token_counter(model=model, text=_MULTILINGUAL_SAMPLE) == len(
        tiktoken.get_encoding("o200k_base").encode(_MULTILINGUAL_SAMPLE)
    )


@pytest.mark.parametrize(
    "model",
    [
        "groq/qwen3-32b",
        "openai/my-llama",
        "text-embedding-ada-002-v2",
        "azure/gpt-4",
        "azure/my-deployment",
        "azure/ada",
        "azure/mistral-large-latest",
        "azure_ai/mistral-large-latest",
    ],
)
def test_token_counter_keeps_cl100k_for_non_openai_models_and_variants_of_cl100k_models(model: str):
    assert litellm.token_counter(model=model, text=_MULTILINGUAL_SAMPLE) == len(
        tiktoken.get_encoding("cl100k_base").encode(_MULTILINGUAL_SAMPLE)
    )


def test_openai_model_check_holds_while_openai_models_are_registered_concurrently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(litellm.model_cost, "azure/azure-only-chat-model", {"litellm_provider": "azure", "mode": "chat"})
    registered: Final = tuple(f"concurrently-registered-model-{index}" for index in range(200))
    checked: Final = threading.Semaphore(0)

    def register() -> None:
        for name in registered:
            if not checked.acquire(timeout=10):
                return
            litellm.open_ai_chat_completion_models.add(name)

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            registering: Final = pool.submit(register)
            while not registering.done():
                assert not is_openai_model("azure-only-chat-model")
                checked.release()
            registering.result()
    finally:
        litellm.open_ai_chat_completion_models.difference_update(registered)


@pytest.mark.parametrize(
    ("messages", "text_only"),
    [
        ([{"role": "user", "content": "hi"}, {"role": "assistant", "content": None}], True),
        ([{"role": "user", "content": ["part", {"type": "text", "text": "hi"}, {"type": "thinking"}]}], True),
        ([{"role": "user", "content": "hi"}, "a bare string message"], False),
        ([{"role": "user", "content": "hi"}, 42], False),
        ([None], False),
        ([{"role": "user", "content": {"type": "text", "text": "hi"}}], False),
        (
            [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]}],
            False,
        ),
        ([{"role": "user", "content": [{"type": ["text"], "text": "hi"}]}], False),
        ([{"role": "user", "content": [{"text": "hi"}]}], False),
    ],
    ids=[
        "string_and_empty_content",
        "text_blocks",
        "string_message",
        "number_message",
        "none_message",
        "mapping_content",
        "image_block",
        "non_string_block_type",
        "untyped_block",
    ],
)
def test_has_only_text_content_accepts_only_plain_text_chat_messages(messages: list[object], text_only: bool) -> None:
    assert has_only_text_content(messages) is text_only


_MEMOIZED_TEXT: Final = "a long turn of the conversation, resent with every request. " * 40


class _CallCountingCounter:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, text: str) -> int:
        self.calls += 1
        return len(text) // 4


class _CallCountingEncoder:
    def __init__(self) -> None:
        self.calls = 0

    def encode_batch_fast(self, texts: list[str]) -> list[list[int]]:
        self.calls += 1
        return [[0] * len(text) for text in texts]


def test_token_count_memo_counts_a_repeated_long_text_once():
    counter: Final = _CallCountingCounter()
    count: Final = TokenCountMemo().wrap(object(), counter)

    assert count(_MEMOIZED_TEXT) == count(_MEMOIZED_TEXT) == len(_MEMOIZED_TEXT) // 4
    assert counter.calls == 1


def test_token_count_memo_counts_text_below_the_threshold_every_time():
    counter: Final = _CallCountingCounter()
    count: Final = TokenCountMemo(min_chars=1024).wrap(object(), counter)
    short_text: Final = _MEMOIZED_TEXT[:1023]

    assert count(short_text) == count(short_text)
    assert counter.calls == 2


def test_token_count_memo_evicts_the_least_recently_used_count():
    counter: Final = _CallCountingCounter()
    count: Final = TokenCountMemo(max_entries=2).wrap(object(), counter)
    first, second, third = (f"{index} {_MEMOIZED_TEXT}" for index in range(3))

    tuple(map(count, (first, second, first, third)))
    assert counter.calls == 3
    count(first)
    assert counter.calls == 3
    count(second)
    assert counter.calls == 4


def test_token_count_memo_holds_no_reference_to_the_text():
    memo: Final = TokenCountMemo()
    text: Final = "".join(("fresh ", _MEMOIZED_TEXT))
    references_before: Final = sys.getrefcount(text)

    memo.wrap(object(), len)(text)

    assert sys.getrefcount(text) == references_before


def test_memoized_counts_match_uncached_counts_for_each_model_sharing_the_memo():
    text: Final = "Ünïcödé prose, code() and 🙂 emoji in one long message, counted for several models. " * 60
    models: Final = ("gpt-4o", "gpt-3.5-turbo", "claude-sonnet-4-5")
    uncached: Final = tuple(_resolve_exact_count(model).count(text) for model in models)

    assert len(set(uncached)) == len(models)
    assert tuple(token_counter_new(model=model, text=text) for model in models * 2) == uncached * 2


class _CallCountingByteEncoding(tiktoken.Encoding):
    def __init__(self) -> None:
        super().__init__(
            "call-counting-bytes",
            pat_str=r"\S+|\s+",
            mergeable_ranks={bytes([byte]): byte for byte in range(256)},
            special_tokens={},
        )
        self.calls = 0

    def encode(
        self,
        text: str,
        *,
        allowed_special: Literal["all"] | Set[str] = frozenset(),
        disallowed_special: Literal["all"] | Collection[str] = "all",
    ) -> list[int]:
        self.calls += 1
        return super().encode(text, allowed_special=allowed_special, disallowed_special=disallowed_special)


def test_openai_encoding_custom_tokenizer_counts_are_memoized():
    encoding: Final = _CallCountingByteEncoding()
    custom_tokenizer: Final = {"type": "openai_tokenizer", "tokenizer": encoding}

    first: Final = token_counter_new(custom_tokenizer=custom_tokenizer, text=_MEMOIZED_TEXT)
    calls_for_one_count: Final = encoding.calls
    second: Final = token_counter_new(custom_tokenizer=custom_tokenizer, text=_MEMOIZED_TEXT)

    assert first == second == len(_MEMOIZED_TEXT)
    assert encoding.calls == calls_for_one_count > 0


def test_custom_tokenizer_counts_are_not_memoized():
    encoder: Final = _CallCountingEncoder()
    custom_tokenizer: Final = {"type": "huggingface_tokenizer", "tokenizer": encoder}

    counts: Final = tuple(token_counter_new(custom_tokenizer=custom_tokenizer, text=_MEMOIZED_TEXT) for _ in range(2))

    assert counts == (len(_MEMOIZED_TEXT), len(_MEMOIZED_TEXT))
    assert encoder.calls == 2


def test_token_counter_with_input_audio_content_block():
    from litellm.litellm_core_utils.audio_utils.utils import AUDIO_BYTES_PER_TOKEN, DEFAULT_AUDIO_TOKEN_ESTIMATE

    small_b64: Final = "UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQAAAAA="
    messages: Final = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What does the audio say?"},
                {"type": "input_audio", "input_audio": {"data": small_b64, "format": "wav"}},
            ],
        }
    ]

    tokens: Final = token_counter_new(model="gpt-4o-audio-preview", messages=messages)
    assert tokens >= DEFAULT_AUDIO_TOKEN_ESTIMATE, f"Expected at least the per-block floor, got {tokens}"

    big_b64: Final = "A" * (AUDIO_BYTES_PER_TOKEN * 4000)
    tokens_big: Final = token_counter_new(
        model="gpt-4o-audio-preview",
        messages=[
            {
                "role": "user",
                "content": [{"type": "input_audio", "input_audio": {"data": big_b64, "format": "wav"}}],
            }
        ],
    )
    assert tokens_big >= 2900, f"large audio payload must scale the estimate, got {tokens_big}"
    assert tokens_big > tokens

    tokens_bare: Final = token_counter_new(
        model="gpt-4o-audio-preview",
        messages=[{"role": "user", "content": [{"type": "input_audio", "input_audio": {"format": "wav"}}]}],
    )
    assert tokens_bare >= DEFAULT_AUDIO_TOKEN_ESTIMATE



@pytest.mark.parametrize("model", ["gpt-4o-audio-preview", "gemini/gemini-3.8-flash"])
def test_token_counter_counts_input_audio_like_the_tpm_limiter(model: str):
    buffer: Final = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 16000 * 30)
    audio: Final = {
        "type": "input_audio",
        "input_audio": {"data": base64.b64encode(buffer.getvalue()).decode(), "format": "wav"},
    }
    prompt: Final = {"type": "text", "text": "Transcribe this recording."}

    with_audio: Final = token_counter_new(model=model, messages=[{"role": "user", "content": [prompt, audio]}])
    text_only: Final = token_counter_new(model=model, messages=[{"role": "user", "content": [prompt]}])

    assert with_audio - text_only == estimate_media_block_tokens(audio, (model,), model)

def test_trim_messages_with_input_audio_content_block():
    small_b64: Final = "UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQAAAAA="
    messages: Final = [
        {"role": "user", "content": "filler message " * 200},
        {"role": "user", "content": "filler message " * 200},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What does the audio say?"},
                {"type": "input_audio", "input_audio": {"data": small_b64, "format": "wav"}},
            ],
        },
    ]

    trimmed: Final = litellm.utils.trim_messages(messages, model="gpt-4o-audio-preview", max_tokens=500)

    assert trimmed is not None
    assert len(trimmed) < len(messages), (
        "trim_messages must actually trim an over-budget conversation containing an input_audio block"
    )


def _wav_clip(seconds: int) -> str:
    buffer: Final = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(b"\x00\x00" * 8000 * seconds)
    return base64.b64encode(buffer.getvalue()).decode()


def _in_tool_result(block: Mapping[str, object]) -> Mapping[str, object]:
    return {"type": "tool_result", "tool_use_id": "toolu_01", "content": [block]}


def _in_document(block: Mapping[str, object]) -> Mapping[str, object]:
    return {"type": "document", "source": {"type": "content", "content": [block]}}


@pytest.mark.parametrize("nest", [_in_tool_result, _in_document])
def test_token_counter_counts_nested_input_audio_at_the_model_audio_rate(
    nest: Callable[[Mapping[str, object]], Mapping[str, object]],
) -> None:
    model: Final = "gemini/gemini-3.8-flash"
    clip: Final = {"type": "input_audio", "input_audio": {"data": _wav_clip(30), "format": "wav"}}
    prompt: Final = {"type": "text", "text": "Transcribe this recording."}

    nested: Final = token_counter_new(model=model, messages=[{"role": "user", "content": [prompt, nest(clip)]}])
    top_level: Final = token_counter_new(model=model, messages=[{"role": "user", "content": [prompt, clip]}])

    assert nested == top_level


def test_trim_messages_drops_an_older_audio_turn_that_no_longer_fits():
    history: Final = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Here is the voicemail."},
                {"type": "input_audio", "input_audio": {"data": _wav_clip(60), "format": "wav"}},
            ],
        },
        {"role": "assistant", "content": "The caller wants the delivery moved to Friday."},
        {"role": "user", "content": "Draft a short reply to them."},
    ]

    trimmed: Final = litellm.utils.trim_messages(history, model="gpt-audio-1.5", max_tokens=500)

    assert trimmed == history[1:]


@pytest.mark.parametrize("as_tuple", [False, True], ids=["list", "tuple"])
def test_token_counter_counts_top_level_thinking_blocks(as_tuple: bool) -> None:
    thinking_text: Final = "Let me check every single detail carefully before answering the question."
    blocks: Final = (
        ({"type": "thinking", "thinking": thinking_text},)
        if as_tuple
        else [{"type": "thinking", "thinking": thinking_text}]
    )
    base_message: Final = {"role": "assistant", "content": "Done."}
    with_thinking: Final = {**base_message, "thinking_blocks": blocks}
    with_both: Final = {**with_thinking, "reasoning_content": thinking_text}

    base_count: Final = token_counter_new(model="anthropic/kimi-k3", messages=[base_message])
    thinking_count: Final = token_counter_new(model="anthropic/kimi-k3", messages=[with_thinking])
    both_count: Final = token_counter_new(model="anthropic/kimi-k3", messages=[with_both])

    assert thinking_count > base_count
    assert both_count == thinking_count


@pytest.mark.parametrize(
    "thinking_blocks",
    [
        [{"type": "thinking", "thinking": "   ", "signature": "sig"}],
        [{"type": "thinking", "thinking": "Summary.", "signature": "sig"}],
    ],
    ids=["whitespace_block", "shorter_block"],
)
def test_token_counter_counts_the_echoed_reasoning_content_once_beside_a_shorter_block(
    thinking_blocks: list[dict[str, str]],
) -> None:
    reasoning: Final = "Let me check every single detail carefully before answering the question."
    with_reasoning: Final = {"role": "assistant", "content": "Done.", "reasoning_content": reasoning}
    with_both: Final = {**with_reasoning, "thinking_blocks": thinking_blocks}

    reasoning_count: Final = token_counter_new(model="anthropic/kimi-k3", messages=[with_reasoning])
    both_count: Final = token_counter_new(model="anthropic/kimi-k3", messages=[with_both])

    assert both_count == reasoning_count


def test_token_counter_counts_reasoning_content_once_beside_blocks_with_no_thinking_text() -> None:
    reasoning: Final = "Let me check every single detail carefully before answering the question."
    with_reasoning: Final = {"role": "assistant", "content": "Done.", "reasoning_content": reasoning}
    with_redacted: Final = {
        **with_reasoning,
        "thinking_blocks": [{"type": "redacted_thinking", "data": "EmwKAhgBEgy3va3pzix/LafPsn4aDFIT2Xlxh0L5L8rLVyIw"}],
    }

    assert token_counter_new(model="anthropic/kimi-k3", messages=[with_redacted]) == token_counter_new(
        model="anthropic/kimi-k3", messages=[with_reasoning]
    )


def test_token_counter_never_counts_less_than_the_thinking_blocks() -> None:
    thinking: Final = "Let me check every single detail carefully before answering the question."
    with_blocks: Final = {
        "role": "assistant",
        "content": "Done.",
        "thinking_blocks": [{"type": "thinking", "thinking": thinking}],
    }
    with_both: Final = {**with_blocks, "reasoning_content": "Checked."}

    blocks_count: Final = token_counter_new(model="anthropic/kimi-k3", messages=[with_blocks])
    both_count: Final = token_counter_new(model="anthropic/kimi-k3", messages=[with_both])

    assert both_count >= blocks_count


def test_token_counter_counts_reasoning_content_concatenated_from_the_blocks_once() -> None:
    texts: Final = ("The sum checks out, so I am done", "next I write the answer")
    with_blocks: Final = {
        "role": "assistant",
        "content": "391",
        "thinking_blocks": [{"type": "thinking", "thinking": text, "signature": "sig"} for text in texts],
    }
    with_concatenated_reasoning: Final = {**with_blocks, "reasoning_content": "".join(texts)}

    assert token_counter_new(model="anthropic/kimi-k3", messages=[with_concatenated_reasoning]) == token_counter_new(
        model="anthropic/kimi-k3", messages=[with_blocks]
    )


def test_token_counter_never_counts_less_than_reasoning_content_joined_from_the_blocks_with_newlines() -> None:
    texts: Final = tuple(f"Step {step}: verify the partial sum" for step in range(1, 9))
    reasoning: Final = "\n".join(texts)
    with_reasoning: Final = {"role": "assistant", "content": "391", "reasoning_content": reasoning}
    with_both: Final = {
        **with_reasoning,
        "thinking_blocks": [{"type": "thinking", "thinking": text, "signature": "sig"} for text in texts],
    }

    assert token_counter_new(model="anthropic/kimi-k3", messages=[with_both]) >= token_counter_new(
        model="anthropic/kimi-k3", messages=[with_reasoning]
    )


@pytest.mark.parametrize("blank", ["   ", "\n" * 200], ids=["spaces", "newlines"])
def test_token_counter_counts_whitespace_only_thinking_text(blank: str) -> None:
    base_message: Final = {"role": "assistant", "content": "Done."}
    with_blank_block: Final = {
        **base_message,
        "thinking_blocks": [{"type": "thinking", "thinking": blank, "signature": "sig"}],
    }

    assert token_counter_new(model="anthropic/kimi-k3", messages=[with_blank_block]) > token_counter_new(
        model="anthropic/kimi-k3", messages=[base_message]
    )
