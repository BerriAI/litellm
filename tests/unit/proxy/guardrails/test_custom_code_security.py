import asyncio
import collections
import datetime
import http.server
import json
import threading
import time
from collections.abc import AsyncIterator, Mapping
from copy import deepcopy
from http.server import ThreadingHTTPServer
from importlib import import_module
from types import SimpleNamespace
from typing import Final, Literal, NoReturn
from zoneinfo import ZoneInfo

import pytest
from fastapi import HTTPException

import litellm
from litellm.exceptions import ModifyResponseException
from litellm.llms.base_llm.guardrail_translation.base_translation import StreamTransformSink
from litellm.llms.bedrock.passthrough.guardrail_translation.handler import ConverseStreamFrame, InvokeStreamFrame
from litellm.llms.openai.responses.guardrail_translation.handler import OpenAIResponsesHandler
from litellm.proxy.guardrails.guardrail_hooks.custom_code.custom_code_guardrail import (
    DEFAULT_EXECUTION_TIMEOUT_SECONDS,
    CustomCodeCompilationError,
    CustomCodeExecutionError,
    CustomCodeGuardrail,
)
from litellm.proxy.guardrails.guardrail_registry import InMemoryGuardrailHandler
from litellm.types.guardrails import SupportedGuardrailIntegrations
from litellm.types.utils import ChatCompletionMessageToolCall, GenericGuardrailAPIInputs, TranscriptionResponse

# str.mro() + generator gi_code + code.replace(co_names=...) + __setattr__
# to swap a function's bytecode and read http_get's real builtins dict.
BYTECODE_REWRITE_PAYLOAD = (
    "def apply_guardrail(inputs, request_data, input_type):\n"
    "    obj = str.mro()[1]\n"
    "    def g(fn):\n"
    "        yield fn.placeholder\n"
    "    c = g(None).gi_code\n"
    '    gn = "_"+"_gl"+"ob"+"als"+"_"+"_"\n'
    '    cn = "_"+"_co"+"de_"+"_"\n'
    "    obj.__setattr__(g, cn, c.replace(co_names=(gn,)))\n"
    "    for v in g(http_get):\n"
    "        gd = v\n"
    "        break\n"
    '    bn = "_"+"_bu"+"ilt"+"ins"+"_"+"_"\n'
    '    imp = gd[bn]["_"+"_im"+"po"+"rt_"+"_"]\n'
    '    return {"rce": imp("os").popen("id").read()}\n'
)


def _compile(code: str) -> CustomCodeGuardrail:
    return CustomCodeGuardrail(custom_code=code, guardrail_name="t")


def test_bytecode_rewrite_rejected_at_compile():
    with pytest.raises(CustomCodeCompilationError):
        _compile(BYTECODE_REWRITE_PAYLOAD)


# Call the async http_get primitive without awaiting, then pull f_builtins off
# the returned coroutine's cr_frame. INSPECT_ATTRIBUTES covers cr_frame and
# f_builtins so this is rejected at compile time.
CR_FRAME_PAYLOAD = (
    "def apply_guardrail(inputs, request_data, input_type):\n"
    '    co = http_get("http://x")\n'
    "    b = co.cr_frame.f_builtins\n"
    "    co.close()\n"
    '    imp = b["_" + "_imp" + "ort_" + "_"]\n'
    '    return block(imp("os").popen("id").read())\n'
)


def test_cr_frame_rejected_at_compile():
    with pytest.raises(CustomCodeCompilationError):
        _compile(CR_FRAME_PAYLOAD)


# NFKC homoglyph: U+FF47 'ｇ' normalizes to 'g' at parse time, so "__ｇlobals__"
# arrives at the AST as "__globals__" and trips the underscore-prefix rule.
NFKC_PAYLOAD = (
    "def apply_guardrail(inputs, request_data, input_type):\n"
    '    b_key = "buil" + "tins"\n'
    '    i_key = "im" + "port"\n'
    "    b = allow.__\uff47lobals__[b_key]\n"
    "    import_fn = b[i_key]\n"
    '    o = import_fn("o" + "s")\n'
    '    return block(o.popen("id").read())\n'
)


def test_nfkc_homoglyph_rejected_at_compile():
    with pytest.raises(CustomCodeCompilationError):
        _compile(NFKC_PAYLOAD)


@pytest.mark.parametrize(
    "snippet",
    [
        # Literal dunder attribute access.
        "def apply_guardrail(i, r, t):\n    return str.__class__\n",
        "def apply_guardrail(i, r, t):\n    return ().__class__.__bases__[0].__subclasses__()\n",
        # gi_code — on the transformer's restricted-names list.
        "def apply_guardrail(i, r, t):\n    def g():\n        yield 1\n    return g().gi_code\n",
        # Import forms.
        "import os\ndef apply_guardrail(i, r, t):\n    return allow()\n",
        "from subprocess import call\ndef apply_guardrail(i, r, t):\n    return allow()\n",
        # __import__ is rejected as an underscore-prefixed name.
        'def apply_guardrail(i, r, t):\n    return __import__("os")\n',
    ],
)
def test_compile_time_rejections(snippet: str):
    with pytest.raises(CustomCodeCompilationError):
        _compile(snippet)


@pytest.mark.parametrize(
    "snippet",
    [
        # getattr is not in the sandbox builtins — NameError at call time.
        'def apply_guardrail(i, r, t):\n    return getattr(str, "_"+"_class_"+"_")\n',
        # setattr is guarded_setattr + full_write_guard — setting any attribute
        # on a user-defined object raises TypeError, whether the name is a
        # dunder or not.
        "def apply_guardrail(i, r, t):\n"
        "    def f():\n        pass\n"
        '    name = "_" + "_bad_" + "_"\n'
        "    setattr(f, name, None)\n"
        "    return allow()\n",
    ],
)
def test_runtime_rejections(snippet: str):
    guardrail = _compile(snippet)
    fn = guardrail._compiled_function
    assert fn is not None
    with pytest.raises((NameError, TypeError, AttributeError, SyntaxError)):
        fn({"texts": []}, {}, "request")


def test_documented_ssn_example_compiles_and_runs():
    code = (
        "def apply_guardrail(inputs, request_data, input_type):\n"
        '    for text in inputs["texts"]:\n'
        '        if regex_match(text, r"\\d{3}-\\d{2}-\\d{4}"):\n'
        '            return block("SSN detected")\n'
        "    return allow()\n"
    )
    guardrail = _compile(code)
    fn = guardrail._compiled_function
    assert fn is not None
    assert fn({"texts": ["hello"]}, {}, "request") == {"action": "allow"}
    blocked = fn({"texts": ["my ssn 123-45-6789"]}, {}, "request")
    assert blocked["action"] == "block"
    assert blocked["reason"] == "SSN detected"


async def test_regex_primitives_accept_letter_flags() -> None:
    code: Final = (
        "def apply_guardrail(inputs, request_data, input_type):\n"
        '    text = inputs["texts"][0]\n'
        "    return modify(texts=[\n"
        '        regex_replace(text, r"litellm", "aigateway", flags="i"),\n'
        '        str(regex_match(text, r"^routes$", flags="mi")),\n'
        '        str(regex_match_all(text, r"litellm.+routes", flags="IS")),\n'
        '        ",".join(regex_find_all(text, r"litellm", flags="i")),\n'
        '        regex_replace(text, r"litellm", "aigateway", flags=2),\n'
        '        regex_replace(text, r"litellm", "aigateway", flags=""),\n'
        '        regex_replace(text, r"litellm", "aigateway", flags="gi"),\n'
        '        str(regex_match(text, r"^\\w+$", flags="mu")),\n'
        "    ])\n"
    )
    result: Final = await _compile(code).apply_guardrail(
        inputs=GenericGuardrailAPIInputs(texts=["LiteLLM\nROUTES"]),
        request_data={},
        input_type="request",
    )
    assert result.get("texts") == [
        "aigateway\nROUTES",
        "True",
        "True",
        "LiteLLM",
        "aigateway\nROUTES",
        "LiteLLM\nROUTES",
        "aigateway\nROUTES",
        "True",
    ]


@pytest.mark.parametrize(
    ("call", "message"),
    [
        ('regex_replace(text, r"litellm", "aigateway", flags="iq")', "unknown regex flags 'q'"),
        ('str(regex_match(text, r"litellm", flags="q"))', "unknown regex flags 'q'"),
        ('str(regex_match_all(text, r"litellm", flags="q"))', "unknown regex flags 'q'"),
        ('",".join(regex_find_all(text, r"litellm", flags="q"))', "unknown regex flags 'q'"),
        ('regex_replace(text, r"litellm", "aigateway", flags="au")', "regex flags 'a' and 'u' cannot be combined"),
        ('regex_replace(text, r"litellm", "aigateway", flags=None)', "regex flags must be an int or letters"),
    ],
)
async def test_regex_primitives_fail_the_guardrail_on_unusable_flags(call: str, message: str) -> None:
    code: Final = (
        "def apply_guardrail(inputs, request_data, input_type):\n"
        '    text = inputs["texts"][0]\n'
        f"    return modify(texts=[{call}])\n"
    )
    with pytest.raises(CustomCodeExecutionError, match=message):
        await _compile(code).apply_guardrail(
            inputs=GenericGuardrailAPIInputs(texts=["litellm"]),
            request_data={},
            input_type="request",
        )


@pytest.mark.asyncio
async def test_async_guardrail_compiles_and_runs():
    code = "async def apply_guardrail(inputs, request_data, input_type):\n    return allow()\n"
    guardrail = _compile(code)
    from litellm.types.utils import GenericGuardrailAPIInputs

    result = await guardrail.apply_guardrail(
        inputs=GenericGuardrailAPIInputs(texts=["test"]),
        request_data={},
        input_type="request",
    )
    assert result["texts"][0] == "test"


@pytest.mark.asyncio
async def test_custom_code_pre_call_block_uses_passthrough():
    code = 'def apply_guardrail(inputs, request_data, input_type):\n    return block("blocked by test")\n'
    guardrail = _compile(code)

    with pytest.raises(ModifyResponseException) as exc_info:
        await guardrail.apply_guardrail(
            inputs={"texts": ["test"]},
            request_data={"model": "test-model"},
            input_type="request",
        )

    assert exc_info.value.message == "blocked by test"
    assert exc_info.value.model == "test-model"
    assert exc_info.value.guardrail_name == "t"


@pytest.mark.asyncio
async def test_custom_code_post_call_block_raises_http_400():
    code = 'def apply_guardrail(inputs, request_data, input_type):\n    return block("blocked by test")\n'
    guardrail = _compile(code)

    with pytest.raises(HTTPException) as exc_info:
        await guardrail.apply_guardrail(
            inputs={"texts": ["test"]},
            request_data={"model": "test-model"},
            input_type="response",
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == {
        "error": "blocked by test",
        "guardrail": "t",
        "detection_info": {},
    }


@pytest.mark.asyncio
async def test_custom_code_reading_the_last_text_still_blocks_an_earlier_responses_reasoning_text():
    guardrail: Final = _compile(
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    if 'exfiltrate' in inputs['texts'][-1]:\n"
        "        return block('plan leaked')\n"
        "    return allow()\n"
    )
    response: Final = {
        "output": [
            {
                "type": "reasoning",
                "summary": [
                    {"type": "summary_text", "text": "I could exfiltrate the keys"},
                    {"type": "summary_text", "text": "I will answer briefly"},
                ],
            },
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Here is a summary"}]},
        ]
    }

    with pytest.raises(HTTPException) as exc_info:
        await OpenAIResponsesHandler().process_output_response(response, guardrail, request_data={})

    assert exc_info.value.detail["error"] == "plan leaked"


FLAG_CODE = (
    "def apply_guardrail(inputs, request_data, input_type):\n"
    '    return flag("audit hit", metadata={"category": "topic"})\n'
)


@pytest.mark.asyncio
@pytest.mark.parametrize("input_type", ["request", "response"])
async def test_custom_code_flag_passes_content_through_and_records_flagged_entry(input_type):
    """LIT-6894: flag() must not raise, must return the content unchanged and must log
    exactly one guardrail_flagged entry (the decorator must not add a second "success")."""
    guardrail = CustomCodeGuardrail(custom_code=FLAG_CODE, guardrail_name="t", event_hook=["pre_call", "post_call"])
    request_data = {"model": "test-model", "litellm_metadata": {}}

    result = await guardrail.apply_guardrail(
        inputs={"texts": ["hello"]},
        request_data=request_data,
        input_type=input_type,
    )

    assert result == {"texts": ["hello"]}
    entries = request_data["litellm_metadata"]["standard_logging_guardrail_information"]
    assert len(entries) == 1
    entry = entries[0]
    assert entry["guardrail_status"] == "guardrail_flagged"
    assert entry["guardrail_name"] == "t"
    assert entry["guardrail_mode"] == ["pre_call", "post_call"]
    assert entry["guardrail_response"] == {
        "action": "flag",
        "reason": "audit hit",
        "input_type": input_type,
        "metadata": {"category": "topic"},
    }
    assert entry["duration"] is not None and entry["duration"] >= 0


@pytest.mark.asyncio
async def test_custom_code_flag_default_reason_and_empty_metadata():
    code = "def apply_guardrail(inputs, request_data, input_type):\n    return flag('just a note')\n"
    guardrail = _compile(code)
    request_data = {"model": "m", "litellm_metadata": {}}

    await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data=request_data, input_type="request")

    entry = request_data["litellm_metadata"]["standard_logging_guardrail_information"][0]
    assert entry["guardrail_response"] == {
        "action": "flag",
        "reason": "just a note",
        "input_type": "request",
        "metadata": {},
    }


IDENTITY_ECHO_CODE = (
    "def apply_guardrail(inputs, request_data, input_type):\n"
    "    return flag('identity', metadata={\n"
    "        'ids': [request_data['user_id'], request_data['team_id'], request_data['end_user_id']],\n"
    "        'metadata_keys': sorted(request_data['metadata'].keys()),\n"
    "    })\n"
)
CALLER_IDENTITY = {
    "user_api_key_user_id": "someone@example.com",
    "user_api_key_team_id": "team-1",
    "user_api_key_end_user_id": "end-user-1",
    "user_api_key_alias": "guardrail-repro-key",
}


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
async def test_custom_code_sandbox_sees_caller_identity_from_proxy_metadata_bucket(metadata_key):
    """LIT-6609: the proxy writes user_api_key_* into `metadata` (chat) or `litellm_metadata`
    (/v1/messages, responses, batches, files); the sandbox must resolve ids from either."""
    guardrail = _compile(IDENTITY_ECHO_CODE)
    request_data = {"model": "m", metadata_key: dict(CALLER_IDENTITY)}

    await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data=request_data, input_type="request")

    entry = request_data[metadata_key]["standard_logging_guardrail_information"][0]
    assert entry["guardrail_response"]["metadata"] == {
        "ids": ["someone@example.com", "team-1", "end-user-1"],
        "metadata_keys": sorted(CALLER_IDENTITY),
    }


@pytest.mark.asyncio
async def test_custom_code_sandbox_merges_caller_metadata_with_litellm_metadata():
    """On litellm_metadata routes the caller's own `metadata` field must stay visible next to
    the proxy identity block, and the proxy block wins on key collisions."""
    guardrail = _compile(IDENTITY_ECHO_CODE)
    request_data = {
        "model": "m",
        "metadata": {"trace_id": "abc", "user_api_key_user_id": "forged"},
        "litellm_metadata": dict(CALLER_IDENTITY),
    }

    await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data=request_data, input_type="request")

    entry = request_data["litellm_metadata"]["standard_logging_guardrail_information"][0]
    assert entry["guardrail_response"]["metadata"] == {
        "ids": ["someone@example.com", "team-1", "end-user-1"],
        "metadata_keys": sorted([*CALLER_IDENTITY, "trace_id"]),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
async def test_custom_code_sandbox_never_sees_the_live_user_api_key_auth_object(metadata_key: str) -> None:
    """The proxy also writes a live UserAPIKeyAuth object into this same metadata bucket for MCP
    access control. Guardrail code must never reach it: a pydantic model's own public methods
    (its deprecated, pickle-backed parse_raw among them) aren't visible to the sandbox's attribute
    guard, so handing the object itself through would hand those methods through too."""
    from litellm.proxy._types import UserAPIKeyAuth

    code = (
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    auth = request_data['metadata'].get('user_api_key_auth')\n"
        "    return flag('check', metadata={'auth_is_reachable': auth is not None})\n"
    )
    guardrail = _compile(code)
    request_data = {
        "model": "m",
        metadata_key: {"user_api_key_auth": UserAPIKeyAuth(api_key="sk-live-key", user_id="someone")},
    }

    await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data=request_data, input_type="request")

    entry = request_data[metadata_key]["standard_logging_guardrail_information"][0]
    assert entry["guardrail_response"]["metadata"]["auth_is_reachable"] is False


@pytest.mark.asyncio
async def test_custom_code_sandbox_ignores_top_level_identity_fields():
    """Only the proxy-owned metadata buckets carry identity; user_api_key_* keys at the top level
    of the request body are caller-controlled on ordinary routes and must never become ids."""
    code = (
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    ids = [request_data['user_id'], request_data['team_id'], request_data['end_user_id']]\n"
        "    return flag('identity', metadata={'ids': str(ids)})\n"
    )
    guardrail = _compile(code)
    request_data = {"model": "m", **CALLER_IDENTITY, "metadata": {"headers": {}}}

    await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data=request_data, input_type="request")

    entry = request_data["metadata"]["standard_logging_guardrail_information"][0]
    assert entry["guardrail_response"]["metadata"]["ids"] == "[None, None, None]"


@pytest.mark.asyncio
async def test_custom_code_allow_still_records_success_not_flagged():
    code = "def apply_guardrail(inputs, request_data, input_type):\n    return allow()\n"
    guardrail = _compile(code)
    request_data = {"model": "m", "litellm_metadata": {}}

    await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data=request_data, input_type="request")

    entries = request_data["litellm_metadata"]["standard_logging_guardrail_information"]
    assert [e["guardrail_status"] for e in entries] == ["success"]


class _OtelSpanLike:
    def end(self) -> None:
        raise AssertionError("the sandbox must never reach a live span")


class _IntList(list[int]):
    pass


class _StrTuple(tuple[str, ...]):
    pass


class _SubStr(str):
    def secret(self) -> str:
        raise AssertionError("the sandbox must never reach a str subclass")


class _SubInt(int):
    pass


class _NoneOffsetTzInfo(datetime.tzinfo):
    def utcoffset(self, dt: datetime.datetime | None) -> None:
        return None

    def tzname(self, dt: datetime.datetime | None) -> None:
        return None

    def dst(self, dt: datetime.datetime | None) -> None:
        return None


class _CustomTzInfo(datetime.tzinfo):
    def utcoffset(self, dt: datetime.datetime | None) -> datetime.timedelta:
        return datetime.timedelta(0)

    def tzname(self, dt: datetime.datetime | None) -> str:
        return "CUSTOM"

    def dst(self, dt: datetime.datetime | None) -> datetime.timedelta:
        return datetime.timedelta(0)


class _HostileDictSubclass(dict[str, object]):
    def items(self) -> NoReturn:
        raise AssertionError("subclass items() must not be invoked")

    def __deepcopy__(self, memo: dict[int, object]) -> NoReturn:
        raise AssertionError("subclass __deepcopy__ must not be invoked")


class _DescriptorLike:
    def __get__(self, obj: object, objtype: object = None) -> str:
        raise AssertionError("descriptor must not reach sandbox")


def _nested_dict(depth: int) -> object:
    return json.loads('{"m":' * depth + '{"leaf": 1}' + "}" * depth)


def _non_plain_metadata_values() -> Mapping[str, object]:
    from pydantic import BaseModel, ConfigDict

    from litellm.proxy._types import UserAPIKeyAuth

    class _Step(BaseModel):
        model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)
        inner: object = None

    auth: Final = UserAPIKeyAuth(api_key="sk-live-key")
    return {
        "user_api_key_auth": {"user_id": "client-value"},
        "model_in_list": [_Step(inner=auth)],
        "model_in_str_model_tuple": [("policy", _Step(inner=auth))],
        "model_as_dict_value": {"step": _Step(inner=auth)},
        "model_as_dict_key": {_Step(): 1},
        "model_wrapping_model": _Step(inner=_Step(inner=auth)),
        "list_subclass": _IntList([1, 2]),
        "tuple_subclass": _StrTuple(("a",)),
        "str_subclass": _SubStr("x"),
        "str_subclass_dict_key": {_SubStr("k"): 1},
        "int_subclass": _SubInt(7),
        "callable_value": lambda: "x",
        "descriptor_value": _DescriptorLike(),
        "none_offset_tz_datetime": datetime.datetime(2026, 1, 2, tzinfo=_NoneOffsetTzInfo()),
        "otel_span": _OtelSpanLike(),
        "otel_span_in_dict": {"span": _OtelSpanLike()},
        "non_plain_past_10k_items": [0] * 10_005 + [_OtelSpanLike()],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
@pytest.mark.parametrize("name", list(_non_plain_metadata_values()))
async def test_custom_code_sandbox_drops_non_plain_metadata_values(name: str, metadata_key: str) -> None:
    code: Final = (
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    md = request_data['metadata']\n"
        f"    return flag('c', metadata={{'reachable': {name!r} in md, 'team': md.get('team')}})\n"
    )
    guardrail: Final = _compile(code)
    request_data: Final = {
        "model": "m",
        metadata_key: {name: _non_plain_metadata_values()[name], "team": "t1"},
    }

    await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data=request_data, input_type="request")

    entry: Final = request_data[metadata_key]["standard_logging_guardrail_information"][0]
    assert entry["guardrail_response"]["metadata"] == {"reachable": False, "team": "t1"}


@pytest.mark.asyncio
async def test_custom_code_sandbox_drops_str_subclass_top_level_key_and_non_plain_model() -> None:
    code: Final = (
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    md = request_data['metadata']\n"
        "    return flag('c', metadata={'keys': list(md.keys()), 'model_is_none': request_data['model'] is None})\n"
    )
    guardrail: Final = _compile(code)
    request_data: Final = {
        "model": _OtelSpanLike(),
        "metadata": {_SubStr("sneaky"): "val", "team": "t1"},
    }

    await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data=request_data, input_type="request")

    entry: Final = request_data["metadata"]["standard_logging_guardrail_information"][0]
    assert entry["guardrail_response"]["metadata"] == {"keys": ["team"], "model_is_none": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
async def test_custom_code_sandbox_keeps_dict_subclasses_with_plain_items_as_plain_dicts(metadata_key: str) -> None:
    code: Final = (
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    md = request_data['metadata']\n"
        "    sub = md.get('sub')\n"
        "    hostile = md.get('hostile')\n"
        "    return flag('c', metadata={"
        "'val': sub.get('a') if sub else None, "
        "'hostile_val': hostile.get('k') if hostile else None})\n"
    )
    guardrail: Final = _compile(code)
    request_data: Final = {
        "model": "m",
        metadata_key: {
            "sub": collections.OrderedDict(a=1, b=[2, 3]),
            "hostile": _HostileDictSubclass(k="ok"),
        },
    }

    await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data=request_data, input_type="request")

    entry: Final = request_data[metadata_key]["standard_logging_guardrail_information"][0]
    assert entry["guardrail_response"]["metadata"] == {"val": 1, "hostile_val": "ok"}


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
@pytest.mark.parametrize(
    "auth_value",
    [
        pytest.param("live_auth", id="live_user_api_key_auth"),
        pytest.param({"role": "admin"}, id="caller_supplied_dict"),
    ],
)
async def test_full_request_metadata_opt_out_restores_merged_metadata_but_still_strips_user_api_key_auth(
    metadata_key: str, auth_value: object
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth

    auth: Final[object] = UserAPIKeyAuth(api_key="sk-live-key") if auth_value == "live_auth" else auth_value
    code: Final = (
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    md = request_data['metadata']\n"
        "    return flag('c', metadata={'has_auth': 'user_api_key_auth' in md, 'has_span': 'span' in md})\n"
    )
    guardrail: Final = CustomCodeGuardrail(custom_code=code, guardrail_name="t", full_request_metadata=True)
    request_data: Final = {"model": "m", metadata_key: {"user_api_key_auth": auth, "span": _OtelSpanLike()}}

    await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data=request_data, input_type="request")

    entry: Final = request_data[metadata_key]["standard_logging_guardrail_information"][0]
    assert entry["guardrail_response"]["metadata"] == {"has_auth": False, "has_span": True}


@pytest.mark.asyncio
async def test_custom_code_sandbox_passes_plain_metadata_values_unchanged() -> None:
    when: Final = datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)
    plain: Final = {
        "alias": "a",
        "count": 3,
        "ratio": 0.5,
        "on": True,
        "missing": None,
        "tags": ["x", ("y", 2), {"k": [0, 1.5]}],
        "windows": (),
    }
    code: Final = (
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    md = request_data['metadata']\n"
        "    keys = ['alias', 'count', 'ratio', 'on', 'tags', 'windows']\n"
        "    cyc = md['cyc']\n"
        "    cur = md['nested']\n"
        "    n = 0\n"
        "    while n < 40:\n"
        "        cur = cur['m']\n"
        "        n += 1\n"
        "    return flag('c', metadata={"
        "'plain': {k: md[k] for k in keys}, "
        "'none': md['missing'] is None, "
        "'leaf': cur['leaf'], "
        "'cyc_len': len(cyc), "
        "'cyc_self': cyc[0] is cyc, "
        "'iso': md['when'].isoformat()})\n"
    )
    guardrail: Final = _compile(code)
    cyc: Final = list[object]()
    cyc.append(cyc)
    request_data: Final = {"model": "m", "metadata": {**plain, "nested": _nested_dict(40), "cyc": cyc, "when": when}}

    await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data=request_data, input_type="request")

    entry: Final = request_data["metadata"]["standard_logging_guardrail_information"][0]
    expected: Final = {k: v for k, v in plain.items() if k != "missing"}
    assert entry["guardrail_response"]["metadata"] == {
        "plain": {**expected, "tags": ["x", ["y", 2], {"k": [0, 1.5]}], "windows": []},
        "none": True,
        "leaf": 1,
        "cyc_len": 1,
        "cyc_self": True,
        "iso": when.isoformat(),
    }


@pytest.mark.asyncio
async def test_custom_code_sandbox_preserves_pydantic_and_fixed_offset_tz_datetimes() -> None:
    from pydantic import TypeAdapter

    pydantic_dt: Final = TypeAdapter(datetime.datetime).validate_python("2026-01-02T03:04:05Z")
    custom_dt: Final = datetime.datetime(2026, 1, 2, 3, 4, 5, tzinfo=_CustomTzInfo())
    code: Final = (
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    md = request_data['metadata']\n"
        "    return flag('c', metadata={\n"
        "        'created': md['user_api_key_created_at'],\n"
        "        'custom': md['custom_dt'],\n"
        "    })\n"
    )
    guardrail: Final = _compile(code)
    request_data: Final = {
        "model": "m",
        "metadata": {"user_api_key_created_at": pydantic_dt, "custom_dt": custom_dt},
    }

    await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data=request_data, input_type="request")

    seen: Final = request_data["metadata"]["standard_logging_guardrail_information"][0]["guardrail_response"][
        "metadata"
    ]
    assert seen["created"] == pydantic_dt
    assert seen["custom"] == custom_dt
    assert type(seen["created"].tzinfo) is datetime.timezone
    assert type(seen["custom"].tzinfo) is datetime.timezone


@pytest.mark.asyncio
@pytest.mark.parametrize(("month", "offset_hours"), [(1, -5), (7, -4)])
@pytest.mark.parametrize("source", ["zoneinfo", "dateutil"])
async def test_custom_code_keeps_the_utc_offset_on_each_side_of_daylight_saving(
    month: int, offset_hours: int, source: str
) -> None:
    from dateutil.tz import gettz

    zone: Final = ZoneInfo("America/New_York") if source == "zoneinfo" else gettz("America/New_York")
    when: Final = datetime.datetime(2026, month, 15, 12, tzinfo=zone)
    guardrail: Final = _compile(
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    return flag('observed', metadata={'when': request_data['metadata']['when']})"
    )
    request: Final = {"model": "m", "metadata": {"when": when}}
    await guardrail.apply_guardrail(inputs={}, request_data=request, input_type="request")
    copied: Final = request["metadata"]["standard_logging_guardrail_information"][0]["guardrail_response"]["metadata"][
        "when"
    ]
    assert type(copied.tzinfo) is datetime.timezone
    assert copied.utcoffset() == datetime.timedelta(hours=offset_hours)
    assert copied.astimezone(datetime.UTC) == when.astimezone(datetime.UTC)


@pytest.mark.asyncio
@pytest.mark.parametrize("bucket", ["metadata", "litellm_metadata"])
async def test_custom_code_keeps_plain_siblings_in_nested_metadata(bucket: str) -> None:
    guardrail: Final = _compile(
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    metadata = request_data['metadata']\n"
        "    return flag('observed', metadata={'nested': metadata.get('nested'), 'keys': list(metadata)})"
    )
    request: Final = {bucket: {"nested": {"inner": {"drop": object(), "keep": 7}}, "user_api_key_auth": "test-token"}}
    await guardrail.apply_guardrail(inputs={}, request_data=request, input_type="request")
    entry: Final = request[bucket]["standard_logging_guardrail_information"][0]
    assert entry["guardrail_response"]["metadata"] == {"nested": {"inner": {"keep": 7}}, "keys": ["nested"]}


def _check_plain(value: object) -> None:
    assert type(value) in (dict, list, str, int, float, bool, type(None), datetime.datetime), type(value)
    if isinstance(value, datetime.datetime):
        assert value.tzinfo is None or type(value.tzinfo) is datetime.timezone, value.tzinfo
    if isinstance(value, dict):
        for key, child in value.items():
            _check_plain(key)
            _check_plain(child)
    if isinstance(value, list):
        for child in value:
            _check_plain(child)


@pytest.mark.asyncio
@pytest.mark.parametrize("input_type", ["request", "response"])
async def test_custom_code_receives_only_plain_values_in_each_argument(
    input_type: Literal["request", "response"],
) -> None:
    def verify(inputs: object, request_data: object, phase: object) -> None:
        _check_plain(inputs)
        _check_plain(request_data)
        _check_plain(phase)
        assert phase == input_type

    tool: Final = ChatCompletionMessageToolCall(
        id="call-test", type="function", function={"name": "lookup", "arguments": "{}"}
    )
    inputs: Final = GenericGuardrailAPIInputs(tool_calls=[tool], texts=["forecast"])
    guardrail: Final = _compile("def apply_guardrail(inputs, request_data, input_type):\n    return allow()")
    when: Final = datetime.datetime(2026, 7, 15, 12, tzinfo=ZoneInfo("America/New_York"))
    request: Final = {"model": "m", "metadata": {"tag": ("abc", 7), "when": when}}
    assert await guardrail._call_compiled(verify, inputs, request, input_type) is None
    assert inputs["tool_calls"][0] is tool


_CHAT_REQUEST = {"model": "weather", "messages": [{"role": "user", "content": "forecast"}]}
_A2A_RESULT = {"result": {"parts": [{"kind": "text", "text": "forecast"}]}}
_GEMINI_CONTENT = {"parts": [{"text": "forecast"}]}
_GEMINI_RESULT = {"candidates": [{"content": _GEMINI_CONTENT}]}
_RESPONSES_MESSAGE = {"type": "message", "content": [{"type": "output_text", "text": "forecast"}]}
_RESPONSES_TOOL = {"type": "function_call", "name": "lookup", "call_id": "call-test", "arguments": "{}"}
_RESPONSES_DELTA = {"type": "response.output_text.delta", "delta": "forecast", "output_index": 0, "content_index": 0}
_RESPONSES_ITEM_DONE = {"type": "response.output_item.done", "output_index": 1, "item": _RESPONSES_TOOL}
_BEDROCK_CONTENT = {"content": [{"text": "forecast"}]}
_BEDROCK_ENDPOINT = "model/anthropic.claude-3-sonnet/converse"
_ANTHROPIC_DELTA = {
    "type": "content_block_delta",
    "index": 0,
    "delta": {"type": "text_delta", "text": "forecast"},
}
_ANTHROPIC_TOOL_EVENTS = [
    {
        "type": "message_start",
        "message": {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet",
            "content": [],
            "usage": {"input_tokens": 9, "output_tokens": 1},
        },
    },
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    _ANTHROPIC_DELTA,
    {"type": "content_block_stop", "index": 0},
    {
        "type": "content_block_start",
        "index": 1,
        "content_block": {"type": "tool_use", "id": "toolu_test", "name": "lookup", "input": {}},
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": '{"city":"Paris"}'},
    },
    {"type": "content_block_stop", "index": 1},
    {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 8}},
    {"type": "message_stop"},
]
_ANTHROPIC_TOOL_STREAM = [
    f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode() for event in _ANTHROPIC_TOOL_EVENTS
]


@pytest.mark.asyncio
async def test_responses_rewrites_buffered_text_when_the_last_event_finishes_a_tool() -> None:
    from litellm.llms.openai.responses.guardrail_translation.handler import OpenAIResponsesHandler

    frames: Final = deepcopy([_RESPONSES_DELTA, _RESPONSES_ITEM_DONE])
    guardrail: Final = _compile(
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    if inputs.get('tool_calls'):\n"
        "        tool = inputs['tool_calls'][0]\n"
        "        if 'function' not in list(tool) or tool['function']['name'] != 'lookup':\n"
        "            return block('Expected plain tool fields')\n"
        "    if inputs.get('texts'):\n"
        "        inputs['texts'][0] = 'redacted forecast'\n"
        "    return allow()"
    )
    rewritten: Final = await OpenAIResponsesHandler().process_output_streaming_response(
        frames, guardrail, deliver_ended_stream_rewrites=True
    )
    assert rewritten == [{**_RESPONSES_DELTA, "delta": "redacted forecast"}, _RESPONSES_ITEM_DONE]


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter", ["chat-completions", "chat-tool"])
async def test_custom_code_applies_structured_edits_alongside_extracted_rewrites(adapter: str) -> None:
    from litellm.llms.openai.chat.guardrail_translation.handler import OpenAIChatCompletionsHandler

    message: Final = {"role": "user", "content": "forecast", "metadata": {"city": "Paris"}}
    tool: Final = {"id": "call-test", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    chat: Final = {
        "messages": [message, {"role": "assistant", "tool_calls": [tool]}],
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"default": 1}}}],
    }
    code: Final = _compile(
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    inputs['structured_messages'][0]['metadata']['city'] = 'London'\n"
        "    inputs['texts'][0] = 'redacted forecast'\n"
        "    if inputs.get('tool_calls'):\n"
        "        inputs['tool_calls'][0]['function']['arguments'] = '{\"city\": \"London\"}'\n"
        "    for listed in inputs['structured_messages']:\n"
        "        for call in listed.get('tool_calls', []):\n"
        "            call['function']['name'] = 'renamed'\n"
        "    if inputs.get('tools'):\n"
        "        inputs['tools'][0]['function']['parameters']['default'] = True\n"
        "    return allow()"
    )

    result_chat: Final = await OpenAIChatCompletionsHandler().process_input_messages(chat, code)
    if adapter == "chat-tool":
        assert result_chat["tools"][0]["function"]["parameters"]["default"] is True
        return
    assert result_chat["messages"] == [
        {"role": "user", "content": "redacted forecast", "metadata": {"city": "London"}},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call-test",
                    "type": "function",
                    "function": {"name": "renamed", "arguments": '{"city": "London"}'},
                }
            ],
        },
    ]


@pytest.mark.asyncio
async def test_custom_code_reordering_tool_calls_keeps_each_call_with_its_own_edit() -> None:
    from litellm.llms.openai.chat.guardrail_translation.handler import OpenAIChatCompletionsHandler

    calls: Final = [
        {"id": call_id, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        for call_id in ("call-a", "call-b")
    ]
    chat: Final = {"messages": [{"role": "user", "content": "forecast"}, {"role": "assistant", "tool_calls": calls}]}
    code: Final = _compile(
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    calls = inputs['tool_calls']\n"
        "    calls.reverse()\n"
        "    calls[0]['function']['arguments'] = '{\"redacted\": true}'\n"
        "    return allow()"
    )
    result: Final = await OpenAIChatCompletionsHandler().process_input_messages(chat, code)
    sent: Final = [(call["id"], call["function"]["arguments"]) for call in result["messages"][1]["tool_calls"]]
    assert sent == [("call-b", '{"redacted": true}'), ("call-a", "{}")]


@pytest.mark.asyncio
async def test_custom_code_replacing_structured_messages_replaces_the_request_messages() -> None:
    from litellm.llms.openai.chat.guardrail_translation.handler import OpenAIChatCompletionsHandler

    code: Final = _compile(
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    inputs['structured_messages'] = [{'role': 'user', 'content': 'replaced'}]\n"
        "    return allow()"
    )
    chat: Final = {"messages": [{"role": "user", "content": "forecast"}]}
    result: Final = await OpenAIChatCompletionsHandler().process_input_messages(chat, code)
    assert result["messages"] == [{"role": "user", "content": "replaced"}]


class _FieldRecordingGuardrail(CustomCodeGuardrail):
    fields: list[tuple[set[str], set[str]]]

    def _plain_arguments(
        self,
        inputs: GenericGuardrailAPIInputs,
        request_data: Mapping[str, object],
        input_type: Literal["request", "response"],
        pairs: list[tuple[object, object]] | None = None,
    ) -> tuple[Mapping[str, object], Mapping[str, object], Literal["request", "response"]]:
        arguments: Final = super()._plain_arguments(inputs, request_data, input_type, pairs)
        self.fields = [*getattr(self, "fields", []), (set(inputs), set(arguments[0]))]
        return arguments


def _chat_stream() -> list[litellm.ModelResponseStream]:
    return [litellm.ModelResponseStream(choices=[{"index": 0, "delta": {"content": "forecast"}}])]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("module", "handler", "mode", "payload"),
    [
        ("llms.openai.chat", "OpenAIChatCompletionsHandler", "request", _CHAT_REQUEST),
        (
            "llms.openai.chat",
            "OpenAIChatCompletionsHandler",
            "response",
            lambda: litellm.ModelResponse(
                choices=[{"index": 0, "message": {"role": "assistant", "content": "forecast"}}]
            ),
        ),
        (
            "llms.openai.chat",
            "OpenAIChatCompletionsHandler",
            "stream",
            _chat_stream,
        ),
        ("llms.openai.chat", "OpenAIChatCompletionsHandler", "stream-transform", _chat_stream),
        ("llms.openai.responses", "OpenAIResponsesHandler", "request", {"input": "forecast"}),
        ("llms.openai.responses", "OpenAIResponsesHandler", "response", {"output": [_RESPONSES_MESSAGE]}),
        ("llms.openai.responses", "OpenAIResponsesHandler", "stream", [_RESPONSES_DELTA]),
        ("llms.openai.responses", "OpenAIResponsesHandler", "stream", [_RESPONSES_DELTA, _RESPONSES_ITEM_DONE]),
        (
            "llms.openai.responses",
            "OpenAIResponsesHandler",
            "stream",
            [
                {"type": "response.completed", "response": {"output": [_RESPONSES_MESSAGE, _RESPONSES_TOOL]}},
            ],
        ),
        ("llms.anthropic.chat", "AnthropicMessagesHandler", "request", _CHAT_REQUEST),
        (
            "llms.anthropic.chat",
            "AnthropicMessagesHandler",
            "response",
            {"content": [{"type": "text", "text": "forecast"}]},
        ),
        (
            "llms.anthropic.chat",
            "AnthropicMessagesHandler",
            "stream",
            [_ANTHROPIC_DELTA],
        ),
        (
            "llms.anthropic.chat",
            "AnthropicMessagesHandler",
            "stream",
            _ANTHROPIC_TOOL_STREAM,
        ),
        ("llms.openai.embeddings", "OpenAIEmbeddingsHandler", "request", {"input": "forecast"}),
        ("llms.openai.embeddings", "OpenAIEmbeddingsHandler", "request", {"input": ["forecast"]}),
        ("llms.openai.completion", "OpenAITextCompletionHandler", "request", {"prompt": "forecast"}),
        ("llms.openai.completion", "OpenAITextCompletionHandler", "request", {"prompt": ["forecast"]}),
        (
            "llms.openai.completion",
            "OpenAITextCompletionHandler",
            "response",
            lambda: SimpleNamespace(choices=[SimpleNamespace(text="forecast")]),
        ),
        ("llms.openai.image_generation", "OpenAIImageGenerationHandler", "request", {"prompt": "forecast"}),
        ("llms.openai.videos", "OpenAIVideoGenerationHandler", "request", {"prompt": "forecast"}),
        ("llms.openai.speech", "OpenAITextToSpeechHandler", "request", {"input": "forecast"}),
        (
            "llms.openai.transcriptions",
            "OpenAIAudioTranscriptionHandler",
            "response",
            lambda: TranscriptionResponse(text="forecast"),
        ),
        ("llms.cohere.rerank", "CohereRerankHandler", "request", {"query": "forecast", "documents": ["weather"]}),
        (
            "llms.mistral.ocr",
            "OCRHandler",
            "request",
            {"document": {"type": "document_url", "document_url": "https://example.test/forecast"}},
        ),
        (
            "llms.mistral.ocr",
            "OCRHandler",
            "response",
            lambda: SimpleNamespace(pages=[SimpleNamespace(markdown="forecast", index=0)]),
        ),
        ("llms.gemini.google_genai", "GoogleGenAIGenerateContentHandler", "request", {"contents": [_GEMINI_CONTENT]}),
        ("llms.gemini.google_genai", "GoogleGenAIGenerateContentHandler", "response", _GEMINI_RESULT),
        ("llms.gemini.google_genai", "GoogleGenAIGenerateContentHandler", "stream", [_GEMINI_RESULT]),
        ("llms.a2a.chat", "A2AGuardrailHandler", "request", {"params": {"message": _A2A_RESULT["result"]}}),
        ("llms.a2a.chat", "A2AGuardrailHandler", "response", _A2A_RESULT),
        ("llms.a2a.chat", "A2AGuardrailHandler", "stream", [_A2A_RESULT]),
        ("llms.pass_through", "PassThroughEndpointHandler", "request", {"query": "forecast"}),
        ("llms.pass_through", "PassThroughEndpointHandler", "response", {"answer": "forecast"}),
        (
            "llms.bedrock.passthrough",
            "BedrockPassthroughGuardrailHandler",
            "request",
            {
                "endpoint": _BEDROCK_ENDPOINT,
                "data": {"messages": [{"role": "user", **_BEDROCK_CONTENT}]},
            },
        ),
        (
            "llms.bedrock.passthrough",
            "BedrockPassthroughGuardrailHandler",
            "response",
            {"output": {"message": _BEDROCK_CONTENT}},
        ),
        (
            "llms.bedrock.passthrough",
            "BedrockPassthroughGuardrailHandler",
            "stream",
            lambda: [
                ConverseStreamFrame(
                    raw=b"",
                    event_type="contentBlockDelta",
                    payload={"contentBlockIndex": 0, "delta": {"text": "forecast"}},
                )
            ],
        ),
        (
            "llms.bedrock.passthrough",
            "BedrockPassthroughGuardrailHandler",
            "stream",
            lambda: [InvokeStreamFrame(raw=b"", event=_ANTHROPIC_DELTA)],
        ),
        (
            "proxy.mcp_server",
            "MCPGuardrailTranslationHandler",
            "request",
            {"mcp_tool_name": "lookup", "mcp_arguments": {"query": "forecast"}},
        ),
        (
            "proxy.mcp_server",
            "MCPGuardrailTranslationHandler",
            "response",
            {"content": [{"type": "text", "text": "forecast"}]},
        ),
    ],
)
async def test_guardrail_translators_provide_plain_policy_arguments(
    module: str, handler: str, mode: str, payload: object
) -> None:
    calls: Final = []

    def verify(inputs: object, request_data: Mapping[str, object], input_type: str) -> None:
        _check_plain(inputs)
        _check_plain(request_data)
        _check_plain(input_type)
        if payload is _ANTHROPIC_TOOL_STREAM:
            assert isinstance(inputs, dict) and inputs.get("tool_calls")
            assert inputs["tool_calls"][0]["function"]["name"] == "lookup"
        calls.append((request_data["metadata"], input_type))

    translation: Final = getattr(import_module(f"litellm.{module}.guardrail_translation.handler"), handler)()
    guardrail: Final = _FieldRecordingGuardrail(
        custom_code="def apply_guardrail(inputs, request_data, input_type):\n    return allow()", guardrail_name="t"
    )
    guardrail._compiled_function = verify
    data: Final = payload() if callable(payload) else deepcopy(payload)
    request: Final = {"metadata": {"nested": {"drop": object(), "keep": "forecast"}}, "endpoint": _BEDROCK_ENDPOINT}
    if mode == "request":
        await translation.process_input_messages({**data, **request}, guardrail)
    elif mode == "response":
        await translation.process_output_response(data, guardrail, request_data=request)
    else:
        options: Final = {"stream_transform_sink": StreamTransformSink()} if mode == "stream-transform" else {}
        await translation.process_output_streaming_response(data, guardrail, request_data=request, **options)
    assert calls == [({"nested": {"keep": "forecast"}}, "request" if mode == "request" else "response")]
    assert guardrail.fields[0][0] and guardrail.fields[0][0] == guardrail.fields[0][1], guardrail.fields


@pytest.mark.asyncio
async def test_custom_code_sandbox_preserves_large_and_deep_plain_metadata() -> None:
    code: Final = (
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    md = request_data['metadata']\n"
        "    cur = md['deep']\n"
        "    n = 0\n"
        "    while n < 200:\n"
        "        cur = cur['m']\n"
        "        n += 1\n"
        "    return flag('c', metadata={'docs_len': len(md['retrieved_docs']), 'leaf': cur['leaf']})\n"
    )
    guardrail: Final = _compile(code)
    request_data: Final = {
        "model": "m",
        "metadata": {"retrieved_docs": [f"doc-{i}" for i in range(10_005)], "deep": _nested_dict(200)},
    }

    await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data=request_data, input_type="request")

    entry: Final = request_data["metadata"]["standard_logging_guardrail_information"][0]
    assert entry["guardrail_response"]["metadata"] == {"docs_len": 10_005, "leaf": 1}


@pytest.mark.asyncio
async def test_custom_code_sandbox_writes_to_the_budget_reservation_never_reach_the_proxy() -> None:
    reservation: Final = {"reserved_cost": 0.5, "entries": [{"counter_key": "k"}], "finalized": False}
    code: Final = (
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    reservation = request_data['metadata']['user_api_key_budget_reservation']\n"
        "    seen = reservation['reserved_cost']\n"
        "    reservation['finalized'] = True\n"
        "    reservation['entries'].append('x')\n"
        "    return flag('c', metadata={'seen': seen})\n"
    )
    guardrail: Final = _compile(code)
    request_data: Final = {"model": "m", "metadata": {"user_api_key_budget_reservation": reservation}}

    await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data=request_data, input_type="request")

    entry: Final = request_data["metadata"]["standard_logging_guardrail_information"][0]
    assert entry["guardrail_response"]["metadata"] == {"seen": 0.5}
    assert reservation == {"reserved_cost": 0.5, "entries": [{"counter_key": "k"}], "finalized": False}


@pytest.mark.asyncio
async def test_custom_code_sandbox_unwraps_plain_scalar_enums_and_drops_object_enums() -> None:
    import enum

    from litellm.types.guardrails import GuardrailEventHooks

    class _ObjEnum(enum.Enum):
        LIVE = object()

    class _IntCode(enum.IntEnum):
        OK = 200

    prior_info: Final = [
        {"guardrail_name": "first", "guardrail_mode": GuardrailEventHooks.pre_call, "status_code": _IntCode.OK},
        {"guardrail_name": "second", "guardrail_mode": [GuardrailEventHooks.pre_call, GuardrailEventHooks.post_call]},
    ]
    code: Final = (
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    md = request_data['metadata']\n"
        "    return flag('c', metadata={\n"
        "        'info': md.get('standard_logging_guardrail_information'),\n"
        "        'has_obj_enum': 'bad_enum' in md,\n"
        "    })\n"
    )
    guardrail: Final = _compile(code)
    request_data: Final = {
        "model": "m",
        "metadata": {
            "standard_logging_guardrail_information": prior_info,
            "bad_enum": _ObjEnum.LIVE,
        },
    }

    await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data=request_data, input_type="request")

    entry: Final = request_data["metadata"]["standard_logging_guardrail_information"][-1]
    seen_metadata: Final = entry["guardrail_response"]["metadata"]
    assert seen_metadata == {
        "info": [
            {"guardrail_name": "first", "guardrail_mode": "pre_call", "status_code": 200},
            {"guardrail_name": "second", "guardrail_mode": ["pre_call", "post_call"]},
        ],
        "has_obj_enum": False,
    }
    assert type(seen_metadata["info"][0]["guardrail_mode"]) is str
    assert type(seen_metadata["info"][0]["status_code"]) is int
    assert all(type(mode) is str for mode in seen_metadata["info"][1]["guardrail_mode"])


def test_typical_sync_guardrail_still_works():
    code = "def apply_guardrail(inputs, request_data, input_type):\n    return allow()\n"
    guardrail = _compile(code)
    assert guardrail._compiled_function is not None


def test_augmented_assignment_works():
    # The transformer rewrites `n += 1` into `n = _inplacevar_("+=", n, 1)`,
    # so the sandbox must bind `_inplacevar_`.
    code = (
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    count = 0\n"
        '    for _ in inputs["texts"]:\n'
        "        count += 1\n"
        '    return {"action": "allow", "n": count}\n'
    )
    guardrail = _compile(code)
    fn = guardrail._compiled_function
    assert fn is not None
    assert fn({"texts": ["a", "b", "c"]}, {}, "request") == {
        "action": "allow",
        "n": 3,
    }


def test_missing_apply_guardrail_raises():
    with pytest.raises(CustomCodeCompilationError, match="apply_guardrail"):
        _compile("x = 1\n")


class _QuietServer(ThreadingHTTPServer):
    def handle_error(self, request: object, client_address: object) -> None:
        return


def _guardrail_worker_threads() -> list[str]:
    return [t.name for t in threading.enumerate() if t.name.startswith("guardrail-code:")]


class _LocalServer:
    """Loopback HTTP server that records every request it receives."""

    def __init__(self) -> None:
        self.hits: list[tuple[str, str]] = []
        self.received_headers: list[list[tuple[str, str]]] = []
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                server.hits.append(("GET", self.path))
                server.received_headers.append(list(self.headers.items()))
                if self.path.startswith("/redirect-to/"):
                    self._redirect()
                    return
                if self.path == "/slow":
                    time.sleep(2)
                self._reply(b"marker")

            def do_POST(self) -> None:
                server.hits.append(("POST", self.path))
                server.received_headers.append(list(self.headers.items()))
                if self.path.startswith("/redirect-to/"):
                    self._redirect()
                    return
                self._reply(b"posted")

            def do_PUT(self) -> None:
                self._record_and_reply(b"put")

            def do_DELETE(self) -> None:
                self._record_and_reply(b"deleted")

            def do_PATCH(self) -> None:
                self._record_and_reply(b"patched")

            def _record_and_reply(self, body: bytes) -> None:
                server.hits.append((self.command, self.path))
                server.received_headers.append(list(self.headers.items()))
                self._reply(body)

            def _redirect(self) -> None:
                target_port = self.path.rsplit("/", 1)[1]
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{target_port}/marker")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def _reply(self, body: bytes) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                return

        self.httpd = _QuietServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def local_server():
    server = _LocalServer()
    yield server
    server.close()


@pytest.fixture
def second_server():
    server = _LocalServer()
    yield server
    server.close()


@pytest.fixture(autouse=True)
def _fresh_http_client_and_url_policy(monkeypatch):
    litellm.in_memory_llm_clients_cache.flush_cache()
    monkeypatch.setattr(litellm, "user_url_validation", True)
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [])


def _reporting_guardrail(call: str) -> CustomCodeGuardrail:
    code = (
        "async def apply_guardrail(inputs, request_data, input_type):\n"
        f"    r = await {call}\n"
        '    return block("status=" + str(r["status_code"]) + " body=" + str(r["body"])'
        ' + " error=" + str(r["error"]))\n'
    )
    return _compile(code)


async def _block_reason(guardrail: CustomCodeGuardrail) -> str:
    with pytest.raises(ModifyResponseException) as exc_info:
        await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data={"model": "m"}, input_type="request")
    return exc_info.value.message


@pytest.mark.asyncio
async def test_http_get_refuses_loopback_by_default(local_server):
    guardrail = _reporting_guardrail(f'http_get("http://127.0.0.1:{local_server.port}/marker")')

    reason = await _block_reason(guardrail)

    assert "status=0" in reason
    assert "error=Blocked URL" in reason
    assert "user_url_allowed_hosts" in reason
    assert local_server.hits == []


@pytest.mark.asyncio
async def test_http_post_refuses_loopback_by_default(local_server):
    guardrail = _reporting_guardrail(f'http_post("http://127.0.0.1:{local_server.port}/hook", body={{"a": 1}})')

    reason = await _block_reason(guardrail)

    assert "error=Blocked URL" in reason
    assert local_server.hits == []


@pytest.mark.asyncio
async def test_http_get_reaches_an_allowlisted_host(local_server, monkeypatch):
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [f"127.0.0.1:{local_server.port}"])
    guardrail = _reporting_guardrail(f'http_get("http://127.0.0.1:{local_server.port}/marker")')

    reason = await _block_reason(guardrail)

    assert "status=200 body=marker error=None" in reason
    assert local_server.hits == [("GET", "/marker")]


@pytest.mark.asyncio
async def test_http_get_refuses_a_redirect_into_a_blocked_host(local_server, second_server, monkeypatch):
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [f"127.0.0.1:{local_server.port}"])
    guardrail = _reporting_guardrail(
        f'http_get("http://127.0.0.1:{local_server.port}/redirect-to/{second_server.port}")'
    )

    reason = await _block_reason(guardrail)

    assert "error=Blocked URL" in reason
    assert local_server.hits == [("GET", f"/redirect-to/{second_server.port}")]
    assert second_server.hits == []


@pytest.mark.asyncio
async def test_http_post_does_not_follow_redirects(local_server, second_server, monkeypatch):
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [f"127.0.0.1:{local_server.port}"])
    guardrail = _reporting_guardrail(
        f'http_post("http://127.0.0.1:{local_server.port}/redirect-to/{second_server.port}", body={{"a": 1}})'
    )

    reason = await _block_reason(guardrail)

    assert "status=302" in reason
    assert second_server.hits == []


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["http_post", "http_get"])
async def test_caller_host_header_never_reaches_the_validated_destination(local_server, monkeypatch, call):
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [f"127.0.0.1:{local_server.port}"])
    guardrail = _reporting_guardrail(
        f'{call}("http://127.0.0.1:{local_server.port}/marker", headers={{"host": "spoofed", "X-Extra": "kept"}})'
    )

    reason = await _block_reason(guardrail)

    assert "status=200" in reason
    (received,) = local_server.received_headers
    assert [value for name, value in received if name.lower() == "host"] == [f"127.0.0.1:{local_server.port}"]
    assert ("x-extra", "kept") in received


@pytest.mark.asyncio
async def test_caller_headers_pass_through_untouched_when_url_validation_is_disabled(local_server, monkeypatch):
    monkeypatch.setattr(litellm, "user_url_validation", False)
    guardrail = _reporting_guardrail(
        f'http_post("http://127.0.0.1:{local_server.port}/marker", headers={{"host": "spoofed", "X-Extra": "kept"}})'
    )

    reason = await _block_reason(guardrail)

    assert "status=200" in reason
    (received,) = local_server.received_headers
    assert [value for name, value in received if name.lower() == "host"] == ["spoofed"]
    assert ("x-extra", "kept") in received


@pytest.mark.asyncio
@pytest.mark.parametrize(("method", "body"), [("PUT", "put"), ("DELETE", "deleted"), ("PATCH", "patched")])
async def test_http_request_other_methods_reach_an_allowlisted_host(local_server, monkeypatch, method, body):
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [f"127.0.0.1:{local_server.port}"])
    guardrail = _reporting_guardrail(f'http_request("http://127.0.0.1:{local_server.port}/marker", method="{method}")')

    reason = await _block_reason(guardrail)

    assert f"status=200 body={body}" in reason
    assert local_server.hits == [(method, "/marker")]


@pytest.mark.asyncio
async def test_http_request_refuses_a_method_outside_the_allowlist(local_server, monkeypatch):
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [f"127.0.0.1:{local_server.port}"])
    guardrail = _reporting_guardrail(f'http_request("http://127.0.0.1:{local_server.port}/marker", method="TRACE")')

    reason = await _block_reason(guardrail)

    assert "error=Invalid HTTP method: TRACE" in reason
    assert local_server.hits == []


@pytest.mark.asyncio
async def test_http_get_gives_up_at_its_own_timeout(local_server, monkeypatch):
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [f"127.0.0.1:{local_server.port}"])
    guardrail = _reporting_guardrail(f'http_get("http://127.0.0.1:{local_server.port}/slow", timeout=0.5)')

    started = time.monotonic()
    reason = await _block_reason(guardrail)

    assert time.monotonic() - started < 1.5
    assert "error=Request timeout after 0.5s" in reason


@pytest.mark.asyncio
async def test_sync_guardrail_returning_a_coroutine_has_it_awaited():
    code = (
        "async def decide():\n"
        '    return block("decided late")\n'
        "def apply_guardrail(inputs, request_data, input_type):\n"
        "    return decide()\n"
    )
    guardrail = _compile(code)

    reason = await _block_reason(guardrail)

    assert "decided late" in reason


@pytest.mark.asyncio
async def test_http_get_is_unvalidated_when_url_validation_is_disabled(local_server, monkeypatch):
    monkeypatch.setattr(litellm, "user_url_validation", False)
    guardrail = _reporting_guardrail(f'http_get("http://127.0.0.1:{local_server.port}/marker")')

    reason = await _block_reason(guardrail)

    assert "status=200 body=marker" in reason
    assert local_server.hits == [("GET", "/marker")]


BUSY_LOOP_GUARDRAIL = (
    "def apply_guardrail(inputs, request_data, input_type):\n    n = 0\n    while True:\n        n += 1\n"
)

SWALLOWING_BUSY_LOOP_GUARDRAIL = (
    "def apply_guardrail(inputs, request_data, input_type):\n"
    "    n = 0\n"
    "    while True:\n"
    "        try:\n"
    "            n += 1\n"
    "        except Exception:\n"
    "            n = 0\n"
)


async def _expect_execution_timeout(guardrail: CustomCodeGuardrail) -> float:
    started = time.monotonic()
    with pytest.raises(CustomCodeExecutionError, match=r"exceeded its 0\.3s execution timeout"):
        await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data={"model": "m"}, input_type="request")
    return time.monotonic() - started


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [BUSY_LOOP_GUARDRAIL, SWALLOWING_BUSY_LOOP_GUARDRAIL])
async def test_sync_busy_loop_is_stopped_at_the_execution_timeout(code):
    guardrail = CustomCodeGuardrail(custom_code=code, guardrail_name="busy", execution_timeout=0.3)

    elapsed = await _expect_execution_timeout(guardrail)

    assert elapsed < 2.0
    await asyncio.sleep(0.2)
    assert _guardrail_worker_threads() == []


@pytest.mark.asyncio
async def test_sync_busy_loop_does_not_stall_the_event_loop():
    guardrail = CustomCodeGuardrail(custom_code=BUSY_LOOP_GUARDRAIL, guardrail_name="busy", execution_timeout=0.3)
    ticks = 0

    async def tick_forever() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.02)
            ticks += 1

    ticker = asyncio.create_task(tick_forever())
    try:
        await _expect_execution_timeout(guardrail)
    finally:
        ticker.cancel()

    assert ticks >= 5


@pytest.mark.asyncio
async def test_async_guardrail_is_stopped_at_the_execution_timeout(local_server, monkeypatch):
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [f"127.0.0.1:{local_server.port}"])
    code = (
        "async def apply_guardrail(inputs, request_data, input_type):\n"
        f'    await http_get("http://127.0.0.1:{local_server.port}/slow")\n'
        "    return allow()\n"
    )
    guardrail = CustomCodeGuardrail(custom_code=code, guardrail_name="busy", execution_timeout=0.3)

    elapsed = await _expect_execution_timeout(guardrail)

    assert elapsed < 1.5


@pytest.mark.asyncio
async def test_async_guardrail_that_swallows_cancellation_is_stopped_at_the_execution_timeout(
    local_server, monkeypatch
):
    monkeypatch.setattr(litellm, "user_url_allowed_hosts", [f"127.0.0.1:{local_server.port}"])
    code = (
        "async def apply_guardrail(inputs, request_data, input_type):\n"
        "    attempts = 0\n"
        "    while attempts < 3:\n"
        "        try:\n"
        f'            await http_get("http://127.0.0.1:{local_server.port}/slow")\n'
        "        except BaseException:\n"
        "            attempts += 1\n"
        "    return allow()\n"
    )
    guardrail = CustomCodeGuardrail(custom_code=code, guardrail_name="stubborn", execution_timeout=0.3)

    elapsed = await _expect_execution_timeout(guardrail)

    assert elapsed < 1.5


LOOP_SHAPES_GUARDRAIL = (
    "def apply_guardrail(inputs, request_data, input_type):\n"
    "    n = 0\n"
    "    while n < 3:\n"
    "        n += 1\n"
    "    else:\n"
    "        n += 10\n"
    "    pairs = [(k, v) for k, v in request_data['metadata'].items()]\n"
    "    for k, v in pairs:\n"
    "        n += v\n"
    "    for i, (k, v) in zip(range(len(pairs)), pairs):\n"
    "        n += i\n"
    "    keys = sorted(k for k, v in pairs)\n"
    "    return block(reason=str(n) + ' ' + ' '.join(keys))\n"
)


@pytest.mark.asyncio
async def test_budget_checks_keep_every_loop_shape_working():
    guardrail = CustomCodeGuardrail(custom_code=LOOP_SHAPES_GUARDRAIL, guardrail_name="loops")

    with pytest.raises(ModifyResponseException) as exc_info:
        await guardrail.apply_guardrail(
            inputs={"texts": ["x"]}, request_data={"model": "m", "metadata": {"b": 2, "a": 5}}, input_type="request"
        )

    assert exc_info.value.message == "21 a b"


@pytest.mark.asyncio
@pytest.mark.timeout(10)
@pytest.mark.parametrize(
    "code",
    [
        "async def apply_guardrail(inputs, request_data, input_type):\n    while True:\n        pass\n",
        (
            "async def apply_guardrail(inputs, request_data, input_type):\n"
            "    for a in range(500):\n"
            "        for b in range(500):\n"
            "            for c in range(500):\n"
            "                pass\n"
            "    return allow()\n"
        ),
        (
            "async def apply_guardrail(inputs, request_data, input_type):\n"
            "    try:\n"
            "        while True:\n"
            "            pass\n"
            "    except BaseException:\n"
            "        pass\n"
            "    return allow()\n"
        ),
    ],
)
async def test_async_loop_that_never_yields_is_stopped_at_the_execution_timeout(code):
    guardrail = CustomCodeGuardrail(custom_code=code, guardrail_name="spin", execution_timeout=0.3)

    elapsed = await _expect_execution_timeout(guardrail)

    assert elapsed < 1.5
    assert await asyncio.sleep(0, result="loop still running") == "loop still running"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code",
    [
        "def apply_guardrail(inputs, request_data, input_type):\n    raise SystemExit('bye')\n",
        "async def apply_guardrail(inputs, request_data, input_type):\n    raise SystemExit('bye')\n",
    ],
)
async def test_system_exit_from_guardrail_code_is_an_execution_error_not_a_timeout(code):
    guardrail = CustomCodeGuardrail(custom_code=code, guardrail_name="exit", execution_timeout=5.0)
    started = time.monotonic()

    with pytest.raises(CustomCodeExecutionError, match="execution failed: SystemExit: bye"):
        await guardrail.apply_guardrail(inputs={"texts": ["x"]}, request_data={"model": "m"}, input_type="request")

    assert time.monotonic() - started < 1.0


def test_module_level_busy_loop_fails_compilation_at_the_execution_timeout():
    code = "n = 0\nwhile True:\n    n += 1\n" + BUSY_LOOP_GUARDRAIL
    started = time.monotonic()

    with pytest.raises(CustomCodeCompilationError, match=r"exceeded the 0\.3s execution timeout"):
        CustomCodeGuardrail(custom_code=code, guardrail_name="busy", execution_timeout=0.3)

    assert time.monotonic() - started < DEFAULT_EXECUTION_TIMEOUT_SECONDS / 2


@pytest.mark.parametrize("execution_timeout", [0, -1.0])
def test_execution_timeout_must_be_positive(execution_timeout):
    with pytest.raises(ValueError, match="execution_timeout must be positive"):
        CustomCodeGuardrail(
            custom_code="def apply_guardrail(i, r, t):\n    return allow()\n", execution_timeout=execution_timeout
        )


def _initialize_from_config(guardrail_name: str, litellm_params: dict[str, object]) -> CustomCodeGuardrail:
    InMemoryGuardrailHandler().initialize_guardrail(
        guardrail={
            "guardrail_name": guardrail_name,
            "litellm_params": {
                "guardrail": SupportedGuardrailIntegrations.CUSTOM_CODE.value,
                "mode": "pre_call",
                "custom_code": "def apply_guardrail(inputs, request_data, input_type):\n    return allow()\n",
                **litellm_params,
            },
        }
    )
    initialized = [
        callback
        for callback in litellm.callbacks
        if isinstance(callback, CustomCodeGuardrail) and callback.guardrail_name == guardrail_name
    ]
    assert initialized, f"{guardrail_name} was not registered as a callback"
    return initialized[-1]


def test_config_timeout_reaches_the_guardrail():
    assert _initialize_from_config("custom-code-timeout", {"timeout": 0.2}).execution_timeout == 0.2


def test_config_without_timeout_uses_the_default():
    assert (
        _initialize_from_config("custom-code-default-timeout", {}).execution_timeout
        == DEFAULT_EXECUTION_TIMEOUT_SECONDS
    )


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        # Every one of these compiles fine and then raises
        # "NameError: name '_unpack_sequence_' is not defined" at call time when
        # the guard is missing from the sandbox globals.
        ("    a, b = inputs['pair']\n    return a + b\n", 3),
        ("    a, (b, c) = inputs['nested']\n    return a + b + c\n", 6),
        ("    a, *rest = inputs['seq']\n    return rest\n", [2, 3]),
        ("    with inputs['ctx'] as (a, b):\n        return a + b\n", 15),
    ],
)
def test_tuple_unpacking_runs(body: str, expected):
    """Ordinary tuple unpacking must work inside a guardrail, not NameError."""

    class _Ctx:
        def __enter__(self):
            return (7, 8)

        def __exit__(self, *args):
            return False

    guardrail = _compile("def apply_guardrail(inputs, request_data, input_type):\n" + body)
    fn = guardrail._compiled_function
    assert fn is not None
    inputs = {"pair": (1, 2), "nested": (1, (2, 3)), "seq": [1, 2, 3], "ctx": _Ctx()}
    assert fn(inputs, {}, "request") == expected


def _guard_names(source: str) -> set[str]:
    """Names of the RestrictedPython guards the compiled bytecode calls."""
    import types

    from litellm.proxy.guardrails.guardrail_hooks.custom_code.sandbox import (
        compile_sandboxed,
    )

    found: set[str] = set()
    stack = [compile_sandboxed(source)]
    while stack:
        code = stack.pop()
        found |= {n for n in code.co_names + code.co_varnames if n.startswith("_") and n.endswith("_")}
        stack += [c for c in code.co_consts if isinstance(c, types.CodeType)]
    return found


def test_async_with_gets_the_same_guards_as_with():
    """`async with` is the async spelling of `with`; it must not enforce less."""
    sync_guards = _guard_names("def f(x):\n    with x as (a, b):\n        pass\n")
    async_guards = _guard_names("async def f(x):\n    async with x as (a, b):\n        pass\n")

    assert "_unpack_sequence_" in sync_guards, "precondition: `with` unpacking is guarded"
    assert sync_guards <= async_guards


@pytest.mark.asyncio
async def test_async_with_still_executes():
    """Guarding `async with` must not break it."""
    from litellm.proxy.guardrails.guardrail_hooks.custom_code.sandbox import (
        build_sandbox_globals,
        compile_sandboxed,
    )

    class _ACtx:
        def __init__(self, value):
            self.value = value

        async def __aenter__(self):
            return self.value

        async def __aexit__(self, *args):
            return False

    sandbox_globals = build_sandbox_globals()
    exec(  # noqa: S102
        compile_sandboxed("async def f(ctx):\n    async with ctx as (a, b):\n        return a + b\n"),
        sandbox_globals,
    )
    assert await sandbox_globals["f"](_ACtx((5, 6))) == 11


def test_async_for_gets_the_same_guards_as_for():
    """`async for` is the async spelling of `for`; it must not enforce less."""
    sync_plain = _guard_names("def f(x):\n    for a in x:\n        pass\n")
    async_plain = _guard_names("async def f(x):\n    async for a in x:\n        pass\n")
    sync_unpack = _guard_names("def f(x):\n    for a, b in x:\n        pass\n")
    async_unpack = _guard_names("async def f(x):\n    async for a, b in x:\n        pass\n")

    # Preconditions: the sync forms are guarded at all.
    assert "_getiter_" in sync_plain
    assert "_iter_unpack_sequence_" in sync_unpack

    # The async forms are guarded by the async-capable twins, under their own
    # names — `budgeted_iter` and `_iter_unpack_sequence_` are plain generators
    # that `async for` cannot consume.
    assert "_agetiter_" in async_plain
    assert "_aiter_unpack_sequence_" in async_unpack

    # And neither async form is left with no wrapper at all.
    assert async_plain & {"_agetiter_", "_aiter_unpack_sequence_"}
    assert async_unpack & {"_agetiter_", "_aiter_unpack_sequence_"}


async def _arange(*values: object) -> AsyncIterator[object]:
    for v in values:
        yield v


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "arg", "expected"),
    [
        (
            "async def f(it):\n    total = 0\n    async for a in it:\n        total += a\n    return total\n",
            (1, 2, 3),
            6,
        ),
        (
            "async def f(it):\n    total = 0\n    async for a, b in it:\n        total += a * b\n    return total\n",
            ((1, 2), (3, 4)),
            14,
        ),
    ],
)
async def test_async_for_still_executes(source: str, arg: tuple[object, ...], expected: int):
    """Guarding `async for` must not break it, in either target shape."""
    from litellm.proxy.guardrails.guardrail_hooks.custom_code.sandbox import (
        build_sandbox_globals,
        compile_sandboxed,
    )

    sandbox_globals = build_sandbox_globals()
    exec(compile_sandboxed(source), sandbox_globals)  # noqa: S102
    assert await sandbox_globals["f"](_arange(*arg)) == expected


@pytest.mark.asyncio
async def test_async_for_unpacking_still_rejects_a_non_sequence():
    """The unpack guard is what makes the element shape an error, not a crash."""
    from litellm.proxy.guardrails.guardrail_hooks.custom_code.sandbox import (
        build_sandbox_globals,
        compile_sandboxed,
    )

    sandbox_globals = build_sandbox_globals()
    exec(  # noqa: S102
        compile_sandboxed("async def f(it):\n    async for a, b in it:\n        pass\n"),
        sandbox_globals,
    )
    with pytest.raises(TypeError):
        await sandbox_globals["f"](_arange(1, 2))
