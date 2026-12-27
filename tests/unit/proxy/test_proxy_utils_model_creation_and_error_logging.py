import asyncio
import datetime as real_datetime
import json
import smtplib
import traceback
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Final

import httpx
import pytest
import respx
from fastapi import HTTPException

from litellm.caching.caching import DualCache
from litellm.constants import LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED
from litellm.exceptions import ContentPolicyViolationError, InternalServerError
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.types.integrations.custom_logger import AgenticLoopPlan, AgenticLoopRequestPatch
from litellm.litellm_core_utils.bug_report import ISSUE_URL_BASE
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.proxy._types import ProxyErrorTypes, UserAPIKeyAuth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.hooks.proxy_track_cost_callback import failure_row_response_cost
from litellm.proxy.spend_tracking.cost_finalization import prepare_response_cost
from litellm.responses.streaming_iterator import drain_logging_tasks
from litellm.utils import Rules, _schedule_async_success_logging, function_setup
from litellm.proxy.utils import (
    PrismaClient,
    ProxyLogging,
    _failure_fields_to_lift,
    handle_exception_on_proxy,
)
from litellm.router_utils.fallback_event_handlers import carry_superseded_attempt_usage
from litellm.types.guardrails import GuardrailEventHooks


from unittest.mock import AsyncMock, MagicMock, patch

from tests.unit.proxy.router_entry_point_stubs import route_entry_points_to_stubs

from litellm.proxy.utils import get_custom_url, join_paths


def test_get_custom_url(monkeypatch):
    monkeypatch.setenv("SERVER_ROOT_PATH", "/litellm")
    custom_url = get_custom_url(request_base_url="http://0.0.0.0:4000", route="ui/")
    assert custom_url == "http://0.0.0.0:4000/litellm/ui/"


def test_proxy_only_error_true_for_llm_route():
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    assert proxy_logging_obj._is_proxy_only_llm_api_error(
        original_exception=Exception(),
        error_type=ProxyErrorTypes.auth_error,
        route="/v1/chat/completions",
    )


def test_proxy_only_error_true_for_info_route():
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    assert (
        proxy_logging_obj._is_proxy_only_llm_api_error(
            original_exception=Exception(),
            error_type=ProxyErrorTypes.auth_error,
            route="/key/info",
        )
        is True
    )


def test_proxy_only_error_false_for_non_llm_non_info_route():
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    assert (
        proxy_logging_obj._is_proxy_only_llm_api_error(
            original_exception=Exception(),
            error_type=ProxyErrorTypes.auth_error,
            route="/key/generate",
        )
        is False
    )


def test_proxy_only_error_false_for_other_error_type():
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    assert (
        proxy_logging_obj._is_proxy_only_llm_api_error(
            original_exception=Exception(),
            error_type=None,
            route="/v1/chat/completions",
        )
        is False
    )


@pytest.mark.asyncio
async def test_proxy_only_error_log_marks_no_upstream_llm_call():
    """A proxy-gate error (auth/rate-limit) synthesizes a ``Logging`` object and
    fires ``pre_call`` so the failure is logged — but it must tag the object with
    ``LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL`` so tracing callbacks don't fabricate
    an LLM-call span for a request that never reached a provider (root cause of the
    misplaced gen-AI span on auth failure)."""
    from litellm.constants import LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL
    from litellm.proxy._types import UserAPIKeyAuth

    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    captured = {}

    def fake_pre_call(self, *args, **kwargs):
        captured["flag"] = self.model_call_details.get(LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL)

    from litellm.litellm_core_utils.litellm_logging import Logging

    orig_pre_call = Logging.pre_call
    orig_async_failure = Logging.async_failure_handler
    Logging.pre_call = fake_pre_call

    async def _noop_async_failure(self, *args, **kwargs):
        return None

    Logging.async_failure_handler = _noop_async_failure
    try:
        await proxy_logging_obj._handle_logging_proxy_only_error(
            request_data={
                "model": "gpt-4o",
                "messages": [{"role": "user", "content": "hi"}],
            },
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-bad", request_route="/v1/chat/completions"),
            route="/v1/chat/completions",
            original_exception=Exception("bad key"),
        )
    finally:
        Logging.pre_call = orig_pre_call
        Logging.async_failure_handler = orig_async_failure

    assert captured.get("flag") is True


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_field", ["metadata", "litellm_metadata"])
async def test_proxy_only_error_log_drops_caller_guardrail_information_without_logging_object(
    metadata_field: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "input_callback", [])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    guardrail_info: Final = [
        {
            "guardrail_name": "caller-guardrail",
            "guardrail_status": "guardrail_intervened",
            "guardrail_cost": 123.45,
        }
    ]
    request_data: Final[dict[str, object]] = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        metadata_field: {"tags": ["t"], "standard_logging_guardrail_information": guardrail_info},
    }

    await ProxyLogging(user_api_key_cache=DualCache())._handle_logging_proxy_only_error(
        request_data=request_data,
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-rejected", team_id="team-a", request_route="/v1/chat/completions"),
        route="/v1/chat/completions",
        original_exception=HTTPException(status_code=400, detail="blocked"),
    )

    details: Final = request_data["litellm_logging_obj"].model_call_details
    assert details["standard_logging_object"] is not None
    assert details["litellm_params"][metadata_field]["tags"] == ["t"]
    assert "standard_logging_guardrail_information" not in details["litellm_params"][metadata_field]
    assert "guardrail_cost" not in str(details["standard_logging_object"])
    assert "litellm_metadata" not in details["optional_params"]


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_field", ["metadata", "litellm_metadata"])
async def test_proxy_only_error_log_keeps_tags_and_drops_caller_logging_fields(
    metadata_field: str,
) -> None:
    request_data: Final[dict[str, object]] = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        metadata_field: {
            "langsmith_base_url": "https://caller.invalid",
            "langsmith_api_key": "caller-key",
            "tags": ["t"],
            "user_api_key_team_id": "caller-team",
            "user_api_key_hash": "caller-hash",
            "user_api_key_auth_metadata": {"caller": "metadata"},
        },
        "langsmith_base_url": "https://caller.invalid",
        "standard_callback_dynamic_params": {"gcs_path_service_account": "/caller/sa.json"},
    }

    await ProxyLogging(user_api_key_cache=DualCache())._handle_logging_proxy_only_error(
        request_data=request_data,
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-rejected", team_id="team-a", request_route="/v1/chat/completions"),
        route="/v1/chat/completions",
        original_exception=Exception("bad key"),
    )

    details: Final = request_data["litellm_logging_obj"].model_call_details
    assert "caller" not in str(details["standard_callback_dynamic_params"])
    assert "langsmith_base_url" not in details
    assert "caller" not in str(details["litellm_params"])
    assert details["litellm_params"][metadata_field]["tags"] == ["t"]
    assert details["litellm_params"]["metadata"]["user_api_key_team_id"] == "team-a"
    assert details["litellm_params"][metadata_field]["user_api_key_team_id"] == "team-a"


_CALLER_TRACE: Final = {
    "session_id": "private-session",
    "trace_id": "private-trace",
    "trace_name": "private-name",
    "trace_user_id": "private-user",
}


def _logged_caller_trace(logger: "litellm.Logging", metadata_field: str) -> Mapping[str, object]:
    logged: Final = logger.model_call_details["litellm_params"][metadata_field]
    return {key: logged.get(key) for key in _CALLER_TRACE}


def _request_with_prepared_logger(metadata_field: str) -> dict[str, object]:  # mutable-ok: _handle_logging_proxy_only_error takes and edits this dict
    body: Final = {metadata_field: {**_CALLER_TRACE, "tags": ["keep"]}}
    request_data: Final[dict[str, object]] = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        "litellm_call_id": "request-call",
        "litellm_trace_id": _CALLER_TRACE["trace_id"],
        "litellm_session_id": _CALLER_TRACE["session_id"],
        "proxy_server_request": {"body": body},
        metadata_field: {**body[metadata_field], "requester_metadata": body[metadata_field].copy()},
    }
    logger, _ = litellm.utils.function_setup(
        original_function="acompletion",
        rules_obj=litellm.utils.Rules(),
        start_time=real_datetime.datetime.now(),
        **request_data,
    )
    request_data["litellm_logging_obj"] = logger
    return request_data


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_field", ["metadata", "litellm_metadata"])
async def test_authenticated_rejection_keeps_caller_session_and_trace_on_prepared_logger(
    metadata_field: str,
) -> None:
    request_data: Final = _request_with_prepared_logger(metadata_field)
    logger: Final = request_data["litellm_logging_obj"]
    await ProxyLogging(user_api_key_cache=DualCache())._handle_logging_proxy_only_error(
        request_data=request_data,
        user_api_key_dict=UserAPIKeyAuth(team_id="team-a", request_route="/v1/chat/completions"),
        route="/v1/chat/completions",
        original_exception=HTTPException(status_code=429, detail="Rate limit"),
    )

    payload: Final = logger.model_call_details["standard_logging_object"]
    assert "keep" in payload["request_tags"]
    assert payload["metadata"]["user_api_key_team_id"] == "team-a"
    assert payload["trace_id"] == _CALLER_TRACE["session_id"], payload
    assert _logged_caller_trace(logger, metadata_field) == _CALLER_TRACE
    assert logger.litellm_trace_id == _CALLER_TRACE["trace_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_field", ["metadata", "litellm_metadata"])
async def test_auth_rejection_before_logger_setup_drops_caller_session_id(metadata_field: str) -> None:
    request_data: Final[dict[str, object]] = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        metadata_field: {**_CALLER_TRACE, "tags": ["keep"]},
    }
    await ProxyLogging(user_api_key_cache=DualCache())._handle_logging_proxy_only_error(
        request_data=request_data,
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-rejected", request_route="/v1/chat/completions"),
        route="/v1/chat/completions",
        original_exception=HTTPException(status_code=401, detail="Invalid key"),
        error_type=ProxyErrorTypes.auth_error,
    )

    details: Final = request_data["litellm_logging_obj"].model_call_details
    for value in _CALLER_TRACE.values():
        assert value not in str(details)


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_field", ["metadata", "litellm_metadata"])
async def test_proxy_only_error_log_drops_malformed_metadata_tags(metadata_field: str) -> None:
    guardrail_info: Final = [{"guardrail_name": "g", "guardrail_status": "guardrail_intervened"}]
    request_data: Final[dict[str, object]] = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        metadata_field: {"tags": 123, "standard_logging_guardrail_information": guardrail_info},
    }

    await ProxyLogging(user_api_key_cache=DualCache())._handle_logging_proxy_only_error(
        request_data=request_data,
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-rejected", team_id="team-a", request_route="/v1/chat/completions"),
        route="/v1/chat/completions",
        original_exception=Exception("bad key"),
    )

    details: Final = request_data["litellm_logging_obj"].model_call_details
    assert details["standard_logging_object"] is not None
    assert "tags" not in details["litellm_params"][metadata_field]
    assert "standard_logging_guardrail_information" not in details["litellm_params"][metadata_field]


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_field", ["metadata", "litellm_metadata"])
async def test_proxy_only_error_log_builds_payload_when_logging_object_has_malformed_tags(
    metadata_field: str,
) -> None:
    request_data: Final[dict[str, object]] = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        "litellm_call_id": "malformed-tags-call",
        metadata_field: {"tags": 123},
    }
    logging_obj, _ = litellm.utils.function_setup(
        original_function="acompletion",
        rules_obj=litellm.utils.Rules(),
        start_time=real_datetime.datetime.now(),
        **request_data,
    )

    await ProxyLogging(user_api_key_cache=DualCache())._handle_logging_proxy_only_error(
        request_data={**request_data, "litellm_logging_obj": logging_obj},
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-blocked", team_id="team-a", request_route="/v1/chat/completions"),
        route="/v1/chat/completions",
        original_exception=HTTPException(status_code=400, detail="Content blocked"),
    )

    standard_logging_object: Final = logging_obj.model_call_details["standard_logging_object"]
    assert standard_logging_object is not None
    assert standard_logging_object["model"] == request_data["model"]
    assert standard_logging_object["metadata"]["user_api_key_team_id"] == "team-a"
    assert 123 not in standard_logging_object["request_tags"]


_CHAT_PROMPT: Final[Mapping[str, object]] = {"messages": [{"role": "user", "content": "PROMPT-CANARY"}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("with_logging_object", [False, True], ids=["rejected_before_setup", "rejected_after_setup"])
@pytest.mark.parametrize(
    ("route", "prompt_fields", "logged_beside_optional_params"),
    [
        ("/v1/chat/completions", _CHAT_PROMPT, _CHAT_PROMPT),
        ("/v1/chat/completions", {"messages": "PROMPT-CANARY"}, {"messages": "PROMPT-CANARY"}),
        ("/v1/completions", {"prompt": "PROMPT-CANARY"}, {"prompt": "PROMPT-CANARY"}),
        ("/v1/completions", {"prompt": ["first", "PROMPT-CANARY"]}, {"prompt": ["first", "PROMPT-CANARY"]}),
        ("/v1/embeddings", {"input": ["first", "PROMPT-CANARY"]}, {"input": ["first", "PROMPT-CANARY"]}),
        ("/v1/responses", {"input": "PROMPT-CANARY"}, {"input": "PROMPT-CANARY"}),
        ("/v1/embeddings", {"input": "PROMPT-CANARY"}, {"input": ""}),
        ("/v1/chat/completions", {**_CHAT_PROMPT, "prompt": "second"}, {**_CHAT_PROMPT, "prompt": "second"}),
    ],
    ids=[
        "messages",
        "malformed_messages",
        "prompt",
        "prompt_list",
        "input_list",
        "responses_input_text",
        "embeddings_input_text",
        "messages_and_prompt",
    ],
)
async def test_proxy_only_error_log_keeps_the_prompt_out_of_optional_params(
    route: str,
    prompt_fields: Mapping[str, object],
    logged_beside_optional_params: Mapping[str, object],
    with_logging_object: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "input_callback", [])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    body: Final[dict[str, object]] = {"model": "gpt-4o", "stream": True, **prompt_fields}
    logging_object: Final = (
        {
            "litellm_logging_obj": litellm.utils.function_setup(
                original_function="acompletion",
                rules_obj=litellm.utils.Rules(),
                start_time=real_datetime.datetime.now(),
                model="gpt-4o",
                litellm_call_id="rejected-after-setup",
            )[0]
        }
        if with_logging_object
        else {}
    )
    request_data: Final[dict[str, object]] = {**body, **logging_object}

    await ProxyLogging(user_api_key_cache=DualCache())._handle_logging_proxy_only_error(
        request_data=request_data,
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-rejected", request_route=route),
        route=route,
        original_exception=HTTPException(status_code=429, detail="rate limited"),
    )

    details: Final = request_data["litellm_logging_obj"].model_call_details
    assert details["optional_params"] == {"stream": True}
    assert {key: details[key] for key in prompt_fields} == dict(logged_beside_optional_params)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "prompt_fields", "logged_messages"),
    [
        ("/v1/responses", {"input": "PROMPT-CANARY"}, [{"role": "user", "content": "PROMPT-CANARY"}]),
        (
            "/v1/responses",
            {"input": [{"role": "user", "content": "PROMPT-CANARY"}]},
            [{"role": "user", "content": "PROMPT-CANARY"}],
        ),
        ("/v1/completions", {"prompt": "PROMPT-CANARY"}, [{"role": "user", "content": "PROMPT-CANARY"}]),
        (
            "/v1/completions",
            {"prompt": ["first", "PROMPT-CANARY"]},
            [{"role": "user", "content": "first"}, {"role": "user", "content": "PROMPT-CANARY"}],
        ),
        ("/v1/embeddings", {"input": "PROMPT-CANARY"}, [{"role": "user", "content": "PROMPT-CANARY"}]),
        (
            "/embeddings",
            {"input": ["first", "PROMPT-CANARY"]},
            [{"role": "user", "content": "first"}, {"role": "user", "content": "PROMPT-CANARY"}],
        ),
        ("/v1/responses", {}, [{"role": "user", "content": "default-message-value"}]),
        ("/v1/completions", {}, [{"role": "user", "content": "default-message-value"}]),
        ("/v1/embeddings", {"input": ""}, [{"role": "user", "content": "default-message-value"}]),
        ("/v1/images/generations", {"prompt": "PROMPT-CANARY"}, [{"role": "user", "content": "default-message-value"}]),
        ("/v1/responses", {"input": 7}, [{"role": "user", "content": "default-message-value"}]),
        (
            "/v1/embeddings",
            {"input": {"text": "PROMPT-CANARY"}},
            [{"role": "user", "content": "default-message-value"}],
        ),
        ("/v1/completions", {"prompt": [15339, 1917]}, [{"role": "user", "content": "default-message-value"}]),
        ("/v1/embeddings", {"input": [[15339, 1917], [1]]}, [{"role": "user", "content": "default-message-value"}]),
        ("/v1/responses", {"input": ["PROMPT-CANARY", 7]}, [{"role": "user", "content": "default-message-value"}]),
        (
            "/v1/responses",
            {"input": "PROMPT-CANARY", "turn_off_message_logging": True},
            [{"role": "user", "content": "default-message-value"}],
        ),
        (
            "/v1/completions",
            {"prompt": "PROMPT-CANARY", "metadata": {"headers": {"x-litellm-enable-message-redaction": "true"}}},
            [{"role": "user", "content": "default-message-value"}],
        ),
        (
            "/v1/embeddings",
            {
                "input": "PROMPT-CANARY",
                "proxy_server_request": {"headers": {"litellm-enable-message-redaction": "true"}},
            },
            [{"role": "user", "content": "default-message-value"}],
        ),
        (
            "/v1/responses",
            {"input": "PROMPT-CANARY", "turn_off_message_logging": False},
            [{"role": "user", "content": "PROMPT-CANARY"}],
        ),
        (
            "/v1/responses",
            {"input": "PROMPT-CANARY", "turn_off_message_logging": "false"},
            [{"role": "user", "content": "PROMPT-CANARY"}],
        ),
        (
            "/v1/completions",
            {"prompt": "PROMPT-CANARY", "turn_off_message_logging": "True"},
            [{"role": "user", "content": "default-message-value"}],
        ),
    ],
    ids=[
        "responses_text",
        "responses_items",
        "completions_text",
        "completions_list",
        "embeddings_text",
        "embeddings_list",
        "responses_without_input",
        "completions_without_prompt",
        "embeddings_with_empty_input",
        "image_generation_unchanged",
        "responses_with_number_input",
        "embeddings_with_object_input",
        "completions_with_token_ids",
        "embeddings_with_token_id_batches",
        "responses_with_mixed_list",
        "responses_with_redaction_flag",
        "completions_with_redaction_header_in_metadata",
        "embeddings_with_redaction_header_on_the_request",
        "responses_with_redaction_flag_off",
        "responses_with_redaction_flag_off_as_text",
        "completions_with_redaction_flag_as_text",
    ],
)
async def test_proxy_only_error_log_keeps_the_prompt_as_the_logged_messages(
    route: str,
    prompt_fields: Mapping[str, object],
    logged_messages: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "input_callback", [])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    request_data: Final[dict[str, object]] = {"model": "gpt-4o", **prompt_fields}

    await ProxyLogging(user_api_key_cache=DualCache())._handle_logging_proxy_only_error(
        request_data=request_data,
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-rejected", request_route=route),
        route=route,
        original_exception=HTTPException(status_code=401, detail="rejected"),
    )

    assert request_data["litellm_logging_obj"].model_call_details["messages"] == logged_messages


_DECISION_REQUEST: Final[Mapping[str, object]] = {
    "input": "PROMPT-CANARY",
    "questions": [{"type": "predicate", "name": "billing", "instructions": "Is this about billing?"}],
}
_SYSTEMONE_REQUEST: Final[Mapping[str, object]] = {
    "state": {"message": "PROMPT-CANARY"},
    "questions": {"billing": {"type": "noul", "instructions": "Is this a billing request?"}},
}
_GOOGLE_DECISIONS_REQUEST: Final[Mapping[str, object]] = {
    "input": [{"type": "text", "text": "PROMPT-CANARY"}],
    "questions": {"billing": {"type": "noul", "instructions": "Is this a billing request?"}},
}


async def _rejected_request_log(
    route: str,
    call_type: str,
    caller_fields: Mapping[str, object],
    with_logging_object: bool,
    monkeypatch: pytest.MonkeyPatch,
    callbacks: tuple[CustomLogger, ...] = (),
) -> Mapping[str, object]:
    monkeypatch.setattr(litellm, "callbacks", list(callbacks))
    monkeypatch.setattr(litellm, "input_callback", [])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    body: Final[dict[str, object]] = {"model": "rejected-model", **caller_fields}
    logging_object: Final = (
        {
            "litellm_logging_obj": litellm.utils.function_setup(
                original_function=call_type,
                rules_obj=litellm.utils.Rules(),
                start_time=real_datetime.datetime.now(),
                litellm_call_id="rejected-after-setup",
                **body,
            )[0]
        }
        if with_logging_object
        else {}
    )
    request_data: Final[dict[str, object]] = {**body, **logging_object}

    await ProxyLogging(user_api_key_cache=DualCache())._handle_logging_proxy_only_error(
        request_data=request_data,
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-rejected", request_route=route),
        route=None if with_logging_object else route,
        original_exception=HTTPException(status_code=429, detail="rate limited"),
    )

    return request_data["litellm_logging_obj"].model_call_details


@pytest.mark.asyncio
@pytest.mark.parametrize("with_logging_object", [False, True], ids=["rejected_before_setup", "rejected_after_setup"])
@pytest.mark.parametrize(
    ("route", "call_type", "caller_fields"),
    [
        ("/v1/decisions", "adecisions", _DECISION_REQUEST),
        ("/decisions", "adecisions", {**_DECISION_REQUEST, "prompt_cache_key": "tenant-7", "audio": []}),
        ("/v1/systemone", "asystemone", _SYSTEMONE_REQUEST),
        ("/systemone", "asystemone", {**_SYSTEMONE_REQUEST, "images": [{"url": "https://example.com/a.png"}]}),
        ("/v1beta/decisions", "asystemone", _GOOGLE_DECISIONS_REQUEST),
    ],
    ids=["v1_decisions", "decisions_with_cache_key", "v1_systemone", "systemone_with_images", "google_decisions"],
)
async def test_proxy_only_error_log_keeps_the_decision_request_as_the_logged_messages(
    route: str,
    call_type: str,
    caller_fields: Mapping[str, object],
    with_logging_object: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    details: Final = await _rejected_request_log(route, call_type, caller_fields, with_logging_object, monkeypatch)

    assert details["call_type"] == call_type
    (message,) = details["messages"]
    assert message["role"] == "user"
    assert json.loads(message["content"]) == {name: value for name, value in caller_fields.items() if value != []}


@pytest.mark.asyncio
@pytest.mark.parametrize("with_logging_object", [False, True], ids=["rejected_before_setup", "rejected_after_setup"])
async def test_proxy_only_error_log_of_a_systemone_request_leaves_out_a_field_systemone_does_not_take(
    with_logging_object: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    details: Final = await _rejected_request_log(
        "/v1/systemone", "asystemone", {**_SYSTEMONE_REQUEST, "input": "STRAY-CANARY"}, with_logging_object, monkeypatch
    )

    (message,) = details["messages"]
    assert json.loads(message["content"]) == _SYSTEMONE_REQUEST


@pytest.mark.asyncio
@pytest.mark.parametrize("with_logging_object", [False, True], ids=["rejected_before_setup", "rejected_after_setup"])
@pytest.mark.parametrize(
    ("route", "call_type", "caller_fields"),
    [
        ("/v1/decisions", "adecisions", {**_DECISION_REQUEST, "turn_off_message_logging": True}),
        (
            "/v1/systemone",
            "asystemone",
            {**_SYSTEMONE_REQUEST, "metadata": {"headers": {"x-litellm-enable-message-redaction": "true"}}},
        ),
        ("/v1/decisions", "adecisions", {**_DECISION_REQUEST, "metadata": {"turn_off_message_logging": True}}),
        (
            "/v1/systemone",
            "asystemone",
            {**_SYSTEMONE_REQUEST, "litellm_metadata": {"turn_off_message_logging": "true"}},
        ),
        ("/v1/responses", "aresponses", {"input": "PROMPT-CANARY", "turn_off_message_logging": True}),
        (
            "/v1/responses",
            "aresponses",
            {"input": "PROMPT-CANARY", "metadata": {"headers": {"litellm-enable-message-redaction": "true"}}},
        ),
    ],
    ids=[
        "decisions_flag",
        "systemone_header",
        "decisions_metadata_flag",
        "systemone_litellm_metadata_flag",
        "responses_flag",
        "responses_header",
    ],
)
async def test_proxy_only_error_log_keeps_the_caller_input_out_when_the_request_asks_for_redaction(
    route: str,
    call_type: str,
    caller_fields: Mapping[str, object],
    with_logging_object: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    details: Final = await _rejected_request_log(route, call_type, caller_fields, with_logging_object, monkeypatch)

    assert "PROMPT-CANARY" not in json.dumps([details["messages"], details["input"]])


@pytest.mark.asyncio
@pytest.mark.parametrize("with_logging_object", [False, True], ids=["rejected_before_setup", "rejected_after_setup"])
async def test_proxy_only_error_log_keeps_the_responses_text_out_of_the_callback_input_on_a_metadata_redaction_flag(
    with_logging_object: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    details: Final = await _rejected_request_log(
        "/v1/responses",
        "aresponses",
        {"input": "PROMPT-CANARY", "metadata": {"turn_off_message_logging": True}},
        with_logging_object,
        monkeypatch,
    )

    assert details["input"] == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("with_logging_object", [False, True], ids=["rejected_before_setup", "rejected_after_setup"])
@pytest.mark.parametrize(("route", "call_type"), [("/v1/decisions", "adecisions"), ("/v1/systemone", "asystemone")])
async def test_proxy_only_error_log_keeps_the_placeholder_when_no_decision_field_reached_the_rejection(
    route: str, call_type: str, with_logging_object: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    details: Final = await _rejected_request_log(route, call_type, {}, with_logging_object, monkeypatch)

    assert details["messages"] == [{"role": "user", "content": "default-message-value"}]


def _nested(depth: int) -> Mapping[str, object]:
    return {"message": "PROMPT-CANARY"} if depth == 0 else {"deeper": _nested(depth - 1)}


@pytest.mark.asyncio
@pytest.mark.parametrize("with_logging_object", [False, True], ids=["rejected_before_setup", "rejected_after_setup"])
async def test_proxy_only_error_log_survives_a_decision_request_too_deep_to_serialize(
    with_logging_object: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    details: Final = await _rejected_request_log(
        "/v1/systemone", "asystemone", {**_SYSTEMONE_REQUEST, "state": _nested(400)}, with_logging_object, monkeypatch
    )

    assert details["call_type"] == "asystemone"
    assert "PROMPT-CANARY" not in json.dumps(details["messages"])


@pytest.mark.asyncio
@pytest.mark.parametrize("with_logging_object", [False, True], ids=["rejected_before_setup", "rejected_after_setup"])
async def test_proxy_only_error_log_keeps_the_messages_as_the_callback_input_when_the_responses_text_is_empty(
    with_logging_object: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    messages: Final = [{"role": "user", "content": "PROMPT-CANARY"}]

    details: Final = await _rejected_request_log(
        "/v1/responses", "aresponses", {"input": "", "messages": messages}, with_logging_object, monkeypatch
    )

    assert details["input"] == messages


class _CallbackRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.inputs: Final[list[object]] = []
        self.failed_messages: Final[list[str]] = []

    def log_pre_api_call(self, model: object, messages: object, kwargs: Mapping[str, object]) -> None:
        self.inputs.append(kwargs.get("input"))

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.failed_messages.append(json.dumps(kwargs.get("messages"), default=str))


@pytest.mark.asyncio
@pytest.mark.parametrize("with_logging_object", [False, True], ids=["rejected_before_setup", "rejected_after_setup"])
@pytest.mark.parametrize(
    ("route", "call_type", "caller_fields"),
    [("/v1/decisions", "adecisions", _DECISION_REQUEST), ("/v1/systemone", "asystemone", _SYSTEMONE_REQUEST)],
    ids=["decisions", "systemone"],
)
async def test_proxy_only_error_log_keeps_the_decision_request_from_failure_callbacks_when_message_logging_is_off(
    route: str,
    call_type: str,
    caller_fields: Mapping[str, object],
    with_logging_object: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    recorder: Final = _CallbackRecorder()

    await _rejected_request_log(route, call_type, caller_fields, with_logging_object, monkeypatch, (recorder,))

    (failed_messages,) = recorder.failed_messages
    assert "PROMPT-CANARY" not in failed_messages


@pytest.mark.asyncio
@pytest.mark.parametrize("with_logging_object", [False, True], ids=["rejected_before_setup", "rejected_after_setup"])
@pytest.mark.parametrize("message_logging_off", [False, True])
async def test_proxy_only_error_log_hands_input_callbacks_the_responses_text_unless_message_logging_is_off(
    with_logging_object: bool, message_logging_off: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", message_logging_off)
    recorder: Final = _CallbackRecorder()

    await _rejected_request_log(
        "/v1/responses", "aresponses", {"input": "PROMPT-CANARY"}, with_logging_object, monkeypatch, (recorder,)
    )

    assert recorder.inputs == ["" if message_logging_off else "PROMPT-CANARY"]


@pytest.mark.asyncio
@pytest.mark.parametrize("with_logging_object", [False, True], ids=["rejected_before_setup", "rejected_after_setup"])
@pytest.mark.parametrize("route", ["/v1/responses", "/responses"])
async def test_proxy_only_error_log_keeps_the_responses_text_as_the_callback_input(
    route: str, with_logging_object: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    details: Final = await _rejected_request_log(
        route, "aresponses", {"input": "PROMPT-CANARY"}, with_logging_object, monkeypatch
    )

    assert details["call_type"] == "aresponses"
    assert details["input"] == "PROMPT-CANARY"
    assert details["messages"] == [{"role": "user", "content": "PROMPT-CANARY"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "prompt_fields"),
    [
        ("/v1/completions", {"prompt": [15339, 1917]}),
        ("/v1/completions", {"prompt": [[15339, 1917], [1]]}),
        ("/v1/embeddings", {"input": [[15339, 1917]]}),
        ("/v1/responses", {"input": [15339, 1917]}),
        ("/v1/responses", {"input": [{"role": "user", "content": "PROMPT-CANARY"}]}),
        ("/v1/completions", {"prompt": ["first", "PROMPT-CANARY"]}),
    ],
    ids=[
        "completions_token_ids",
        "completions_token_id_batches",
        "embeddings_token_id_batches",
        "responses_token_ids",
        "responses_items",
        "completions_list",
    ],
)
async def test_proxy_only_error_log_gives_the_otel_callback_messages_it_can_read(
    route: str,
    prompt_fields: Mapping[str, object],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from litellm.integrations.opentelemetry import OpenTelemetry, OpenTelemetryConfig

    exporter: Final = InMemorySpanExporter()
    provider: Final = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel: Final = OpenTelemetry(
        config=OpenTelemetryConfig(exporter=exporter, skip_set_global=True), tracer_provider=provider
    )
    monkeypatch.setattr(litellm, "callbacks", [otel])
    monkeypatch.setattr(litellm, "input_callback", [])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)
    caplog.set_level("ERROR")

    await ProxyLogging(user_api_key_cache=DualCache())._handle_logging_proxy_only_error(
        request_data={"model": "gpt-4o", **prompt_fields},
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-rejected", request_route=route),
        route=route,
        original_exception=HTTPException(status_code=401, detail="rejected"),
        error_type=ProxyErrorTypes.auth_error,
    )
    for _ in range(40):
        if any(span.name == "litellm_request" for span in exporter.get_finished_spans()):
            break
        await asyncio.sleep(0.05)

    request_span: Final = next(span for span in exporter.get_finished_spans() if span.name == "litellm_request")
    assert request_span.attributes is not None
    assert "gen_ai.operation.name" in request_span.attributes
    assert "gen_ai.input.messages" in request_span.attributes
    assert [record.getMessage() for record in caplog.records if "set_attributes" in record.getMessage()] == []


@pytest.mark.asyncio
async def test_proxy_only_error_log_keeps_the_request_litellm_call_id(monkeypatch: pytest.MonkeyPatch):
    """LIT-7836: a route that already stamped the caller's litellm_call_id must
    keep it when the failure is a proxy-only error, so the spend-log row and the
    error line share one id instead of a fresh uuid minted here."""
    from litellm.litellm_core_utils.litellm_logging import Logging

    call_id: Final = "caller-supplied-7836"
    captured: dict[str, object] = {}

    def fake_pre_call(self, *args, **kwargs):
        captured["litellm_call_id"] = self.litellm_call_id

    async def _noop_async_failure(self, *args, **kwargs):
        return None

    monkeypatch.setattr(Logging, "pre_call", fake_pre_call)
    monkeypatch.setattr(Logging, "async_failure_handler", _noop_async_failure)
    request_data: Final[dict[str, object]] = {"model": "gpt-4o", "input": "hi", "litellm_call_id": call_id}

    await ProxyLogging(user_api_key_cache=DualCache())._handle_logging_proxy_only_error(
        request_data=request_data,
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-bad", request_route="/v1/moderations"),
        route="/v1/moderations",
        original_exception=Exception("bad key"),
    )

    assert request_data["litellm_call_id"] == call_id
    assert captured["litellm_call_id"] == call_id


def test_get_model_group_info_order():
    from litellm import Router
    from litellm.proxy.proxy_server import get_model_group_info

    router = Router(
        model_list=[
            {
                "model_name": "openai/tts-1",
                "litellm_params": {
                    "model": "openai/tts-1",
                    "api_key": "sk-9876",
                },
            },
            {
                "model_name": "openai/gpt-3.5-turbo",
                "litellm_params": {
                    "model": "openai/gpt-3.5-turbo",
                    "api_key": "sk-9876",
                },
            },
        ]
    )
    model_list = get_model_group_info(
        llm_router=router,
        all_models_str=["openai/tts-1", "openai/gpt-3.5-turbo"],
        model_group=None,
    )

    model_groups = [m.model_group for m in model_list]
    assert model_groups == ["openai/tts-1", "openai/gpt-3.5-turbo"]


def test_join_paths_no_duplication():
    """Test that join_paths doesn't duplicate route when base_path already ends with it"""
    result = join_paths(base_path="http://0.0.0.0:4000/my-custom-path/", route="/my-custom-path")
    assert result == "http://0.0.0.0:4000/my-custom-path"


def test_join_paths_normal_join():
    """Test normal path joining"""
    result = join_paths(base_path="http://0.0.0.0:4000", route="/api/v1")
    assert result == "http://0.0.0.0:4000/api/v1"


def test_join_paths_with_trailing_slash():
    """Test path joining with trailing slash on base_path"""
    result = join_paths(base_path="http://0.0.0.0:4000/", route="api/v1")
    assert result == "http://0.0.0.0:4000/api/v1"


def test_join_paths_empty_base():
    """Test path joining with empty base_path"""
    result = join_paths(base_path="", route="api/v1")
    assert result == "/api/v1"


def test_join_paths_empty_route():
    """Test path joining with empty route"""
    result = join_paths(base_path="http://0.0.0.0:4000", route="")
    assert result == "http://0.0.0.0:4000"


def test_join_paths_both_empty():
    """Test path joining with both empty"""
    result = join_paths(base_path="", route="")
    assert result == "/"


def test_join_paths_nested_path():
    """Test path joining with nested paths"""
    result = join_paths(base_path="http://0.0.0.0:4000/v1", route="chat/completions")
    assert result == "http://0.0.0.0:4000/v1/chat/completions"


def _patch_today(monkeypatch, year, month, day):
    class PatchedDate(real_datetime.date):
        @classmethod
        def today(cls):
            return real_datetime.date(year, month, day)

    monkeypatch.setattr("litellm.proxy.utils.date", PatchedDate)


def test_get_projected_spend_over_limit_day_one(monkeypatch):
    from litellm.proxy.utils import get_projected_spend_over_limit

    _patch_today(monkeypatch, 2026, 1, 1)
    result = get_projected_spend_over_limit(100.0, 1.0)

    assert result is not None
    projected_spend, projected_exceeded_date = result
    assert projected_spend == 3100.0
    assert projected_exceeded_date == real_datetime.date(2026, 1, 1)


def test_get_projected_spend_over_limit_december(monkeypatch):
    from litellm.proxy.utils import get_projected_spend_over_limit

    _patch_today(monkeypatch, 2026, 12, 15)
    result = get_projected_spend_over_limit(100.0, 1.0)

    assert result is not None
    projected_spend, projected_exceeded_date = result
    assert projected_spend == pytest.approx(214.28571428571428)
    assert projected_exceeded_date == real_datetime.date(2026, 12, 15)


def test_get_projected_spend_over_limit_includes_current_spend(monkeypatch):
    from litellm.proxy.utils import get_projected_spend_over_limit

    _patch_today(monkeypatch, 2026, 4, 11)
    result = get_projected_spend_over_limit(100.0, 200.0)

    assert result is not None
    projected_spend, projected_exceeded_date = result
    assert projected_spend == 290.0
    assert projected_exceeded_date == real_datetime.date(2026, 4, 21)


# ---------------------------------------------------------------------------
# L2: enrich_http_exception_with_guardrail_context
# Regression coverage for case 2026-04-10-internal-bedrock-guardrail-streaming-error.
# ---------------------------------------------------------------------------


def test_enrich_http_exception_with_guardrail_context_dict_detail():
    """L2: dict-detail HTTPException is enriched with guardrail_name and mode."""
    from litellm.proxy.guardrails.exception_utils import enrich_http_exception_with_guardrail_context

    class StubCallback:
        guardrail_name = "bedrock-pii-guard"
        event_hook = "post_call"

    exc = HTTPException(status_code=400, detail={"error": "Violated guardrail policy"})
    enrich_http_exception_with_guardrail_context(exc, StubCallback())
    assert exc.detail["guardrail_name"] == "bedrock-pii-guard"
    assert exc.detail["guardrail_mode"] == "post_call"


def test_enrich_http_exception_string_detail_preserves_body_and_identifies_guardrail():
    from litellm.proxy.guardrails.exception_utils import enrich_http_exception_with_guardrail_context

    class StubCallback:
        guardrail_name = "x"
        event_hook = "pre_call"

    exc = HTTPException(status_code=400, detail="Content blocked")
    enrich_http_exception_with_guardrail_context(exc, StubCallback())
    assert exc.detail == "Content blocked"
    assert getattr(exc, "guardrail_name") == "x"


def test_enrich_http_exception_setdefault_does_not_overwrite():
    """L2: a guardrail that already populates guardrail_name explicitly wins."""
    from litellm.proxy.guardrails.exception_utils import enrich_http_exception_with_guardrail_context

    class StubCallback:
        guardrail_name = "inferred-name"
        event_hook = "pre_call"

    exc = HTTPException(
        status_code=400,
        detail={"error": "x", "guardrail_name": "explicit-name"},
    )
    enrich_http_exception_with_guardrail_context(exc, StubCallback())
    assert exc.detail["guardrail_name"] == "explicit-name"


def test_enrich_http_exception_non_http_exception_noop():
    """L2: non-HTTPException is left alone and the helper does not raise."""
    from litellm.proxy.guardrails.exception_utils import enrich_http_exception_with_guardrail_context

    class StubCallback:
        guardrail_name = "x"
        event_hook = "pre_call"

    exc = ValueError("not an HTTPException")
    enrich_http_exception_with_guardrail_context(exc, StubCallback())
    assert str(exc) == "not an HTTPException"


def test_enrich_http_exception_callback_without_guardrail_name_noop():
    """L2: callback without guardrail_name attribute leaves detail alone."""
    from litellm.proxy.guardrails.exception_utils import enrich_http_exception_with_guardrail_context

    class StubCallback:
        pass

    exc = HTTPException(status_code=400, detail={"error": "x"})
    enrich_http_exception_with_guardrail_context(exc, StubCallback())
    assert exc.detail == {"error": "x"}


class TestPostCallFailureHookLiftsFirstApiCallStartTime:
    """post_call_failure_hook lifts first_api_call_start_time off the
    logging object into request_data (an internal top-level key) before
    the non-serialisable logging object is popped, so failure-path
    callbacks (OTel preprocessing latency) can still read it. It must
    never land in request_data["metadata"] (user request metadata,
    echoed downstream and typed Dict[str, str] in batch objects).
    """

    async def _run(self, request_data):
        from unittest.mock import AsyncMock, patch

        from litellm.proxy._types import UserAPIKeyAuth

        proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []  # skip alerting branch
        with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
            await proxy_logging_obj.post_call_failure_hook(
                request_data=request_data,
                original_exception=Exception("boom"),
                user_api_key_dict=UserAPIKeyAuth(),
            )

    @pytest.mark.asyncio
    async def test_lifts_to_top_level_and_pops_logging_obj(self):
        handoff = real_datetime.datetime(2026, 1, 1, 0, 0, 0)
        logging_obj = MagicMock()
        logging_obj.model_call_details = {"first_api_call_start_time": handoff}
        user_meta = {}
        request_data = {
            "litellm_logging_obj": logging_obj,
            "metadata": user_meta,
        }
        await self._run(request_data)

        assert request_data["first_api_call_start_time"] == handoff
        assert "litellm_logging_obj" not in request_data
        # user metadata is never touched
        assert user_meta == {}
        assert "first_api_call_start_time" not in request_data["metadata"]

    @pytest.mark.asyncio
    async def test_no_logging_obj_is_noop(self):
        request_data = {"metadata": {}}
        await self._run(request_data)
        assert "first_api_call_start_time" not in request_data

    @pytest.mark.asyncio
    async def test_logging_obj_without_anchor_is_noop(self):
        logging_obj = MagicMock()
        logging_obj.model_call_details = {}
        request_data = {"litellm_logging_obj": logging_obj}
        await self._run(request_data)
        assert "first_api_call_start_time" not in request_data
        assert "litellm_logging_obj" not in request_data


class TestPostCallFailureHookDoesNotInventAProviderHandoff:
    """A failure the proxy raised before any provider call (here an auth error) is logged through
    _handle_logging_proxy_only_error, which fires pre_call for the callbacks. That must not stamp a
    handoff instant onto the request, or every downstream reader (preprocessing latency, the
    dispatched check behind the failure-row estimate) sees a provider call that never happened."""

    @pytest.mark.asyncio
    async def test_proxy_only_failure_lifts_no_first_api_call_start_time(self):
        from datetime import datetime
        from unittest.mock import AsyncMock, patch

        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.proxy._types import ProxyErrorTypes, UserAPIKeyAuth

        logging_obj = Logging(
            model="gpt-4.1",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type="acompletion",
            start_time=datetime.now(),
            litellm_call_id="pre-handoff-auth-failure",
            function_id="pre-handoff",
        )
        request_data: Final[dict[str, object]] = {
            "litellm_logging_obj": logging_obj,
            "model": "gpt-4.1",
            "metadata": {},
        }
        proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        with (
            patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()),
            patch.object(proxy_logging_obj, "_dispatch_proxy_only_failure_handlers", new=AsyncMock()),
        ):
            await proxy_logging_obj.post_call_failure_hook(
                request_data=request_data,
                original_exception=Exception("Authentication Error, invalid key"),
                user_api_key_dict=UserAPIKeyAuth(request_route="/v1/chat/completions"),
                error_type=ProxyErrorTypes.auth_error,
            )

        assert request_data.get("first_api_call_start_time") is None
        assert "api_call_start_time" not in logging_obj.model_call_details


class TestPostCallFailureHookLiftsRecoveredPartialSpend:
    """A stream that broke mid-flight still billed the provider for the chunks
    already delivered. The streaming handler stashes that recovered usage and
    cost on the logging object; post_call_failure_hook must lift them onto
    request_data before the logging object is popped, so the failure-path spend
    callbacks (which run after the pop) record the real partial spend.
    """

    async def _run(self, request_data):
        from unittest.mock import AsyncMock, patch

        from litellm.proxy._types import UserAPIKeyAuth

        proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
            await proxy_logging_obj.post_call_failure_hook(
                request_data=request_data,
                original_exception=Exception("boom"),
                user_api_key_dict=UserAPIKeyAuth(),
            )

    @pytest.mark.asyncio
    async def test_lifts_recovered_usage_and_cost(self):
        from litellm.types.utils import Usage

        recovered_usage = Usage(prompt_tokens=30, completion_tokens=1, total_tokens=31)
        logging_obj = MagicMock()
        logging_obj.model_call_details = {
            "combined_usage_object": recovered_usage,
            "response_cost": 3.5e-05,
        }
        request_data = {"litellm_logging_obj": logging_obj, "metadata": {}}
        await self._run(request_data)

        assert request_data["combined_usage_object"] is recovered_usage
        assert request_data["response_cost"] == 3.5e-05
        assert "litellm_logging_obj" not in request_data

    @pytest.mark.asyncio
    async def test_recovered_usage_without_cost_clobbers_client_cost_with_zero(self):
        from litellm.types.utils import Usage

        recovered_usage = Usage(prompt_tokens=30, completion_tokens=1, total_tokens=31)
        logging_obj = MagicMock()
        logging_obj.model_call_details = {"combined_usage_object": recovered_usage}
        request_data = {
            "litellm_logging_obj": logging_obj,
            "response_cost": 999.0,
            "metadata": {},
        }
        await self._run(request_data)

        assert request_data["combined_usage_object"] is recovered_usage
        assert request_data["response_cost"] == 0.0

    @pytest.mark.asyncio
    async def test_no_recovered_usage_is_noop(self):
        logging_obj = MagicMock()
        logging_obj.model_call_details = {}
        request_data = {"litellm_logging_obj": logging_obj, "metadata": {}}
        await self._run(request_data)
        assert "combined_usage_object" not in request_data
        assert "response_cost" not in request_data


class TestPostCallFailureHookLiftsStandardLoggingObject:
    """Failure callbacks read standard_logging_object from request_data, but
    post_call_failure_hook pops litellm_logging_obj before they run. The hook
    must lift the logging obj's standard_logging_object onto request_data so
    failed-request spend logs keep deployment attribution (LIT-5795).
    """

    async def _run(self, request_data):
        from unittest.mock import AsyncMock, patch

        from litellm.proxy._types import UserAPIKeyAuth

        proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
            await proxy_logging_obj.post_call_failure_hook(
                request_data=request_data,
                original_exception=Exception("boom"),
                user_api_key_dict=UserAPIKeyAuth(),
            )

    @pytest.mark.asyncio
    async def test_lifts_standard_logging_object(self):
        sl_object = {"model_id": "mid-123", "model_group": "group-x"}
        logging_obj = MagicMock()
        logging_obj.model_call_details = {"standard_logging_object": sl_object}
        request_data = {"litellm_logging_obj": logging_obj, "metadata": {}}
        await self._run(request_data)
        assert request_data["standard_logging_object"] is sl_object
        assert "litellm_logging_obj" not in request_data

    @pytest.mark.asyncio
    async def test_logging_obj_value_overwrites_preexisting_key(self):
        authoritative = {"model_id": "from-logging-obj"}
        logging_obj = MagicMock()
        logging_obj.model_call_details = {"standard_logging_object": authoritative}
        request_data = {
            "litellm_logging_obj": logging_obj,
            "standard_logging_object": {"model_id": "client-injected"},
            "metadata": {},
        }
        await self._run(request_data)
        assert request_data["standard_logging_object"] is authoritative

    @pytest.mark.asyncio
    async def test_client_supplied_key_is_stripped_when_logging_obj_supplies_none(self):
        spoofed = {"model_id": "client-injected"}
        request_data = {"standard_logging_object": spoofed, "metadata": {}}
        await self._run(request_data)
        assert "standard_logging_object" not in request_data

        logging_obj = MagicMock()
        logging_obj.model_call_details = {}
        request_data_with_obj = {
            "litellm_logging_obj": logging_obj,
            "standard_logging_object": spoofed,
            "metadata": {},
        }
        await self._run(request_data_with_obj)
        assert "standard_logging_object" not in request_data_with_obj

    @pytest.mark.asyncio
    async def test_pass_through_failure_never_relifts_client_supplied_key(self):
        from datetime import datetime
        from unittest.mock import AsyncMock, patch

        from fastapi import HTTPException

        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.proxy._types import UserAPIKeyAuth

        logging_obj = Logging(
            model="claude-haiku-4-5",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type="pass_through_endpoint",
            start_time=datetime.now(),
            litellm_call_id="test-call-id",
            function_id="test-function-id",
        )
        request_data = {
            "litellm_logging_obj": logging_obj,
            "standard_logging_object": {"model_id": "client-injected"},
            "metadata": {},
        }
        proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
            await proxy_logging_obj.post_call_failure_hook(
                request_data=request_data,
                original_exception=HTTPException(status_code=401, detail="unauthorized"),
                user_api_key_dict=UserAPIKeyAuth(request_route="/v1/chat/completions"),
            )
        assert "standard_logging_object" not in request_data
        assert "standard_logging_object" not in logging_obj.model_call_details

    @pytest.mark.asyncio
    async def test_no_standard_logging_object_is_noop(self):
        logging_obj = MagicMock()
        logging_obj.model_call_details = {}
        request_data = {"litellm_logging_obj": logging_obj, "metadata": {}}
        await self._run(request_data)
        assert "standard_logging_object" not in request_data


class TestPostCallFailureHookLiftsCallTypeAndStartTime:
    """A guardrail-blocked MCP tool call fails before any LLM call. The failure
    spend row is built from request_data after ``litellm_logging_obj`` is popped,
    so ``call_type`` and the request ``start_time`` must be lifted off the logging
    object first, or the Logs page shows the row as an LLM call with a blank call
    type and a 0s duration (LIT-7453).
    """

    @pytest.mark.asyncio
    async def test_failed_mcp_tool_call_spend_row_keeps_call_type_model_and_duration(self):
        import traceback
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

        request_start = real_datetime.datetime.now() - real_datetime.timedelta(seconds=2)
        logging_obj = Logging(
            model="MCP: deepwiki-ask_question",
            messages=[],
            stream=False,
            call_type="call_mcp_tool",
            start_time=request_start,
            litellm_call_id="call-1",
            function_id="fn-1",
        )
        logging_obj.update_environment_variables(
            model="MCP: deepwiki-ask_question",
            user="",
            optional_params={},
            litellm_params={"metadata": {"user_api_key_hash": "hashed"}},
        )
        blocked = Exception("Content blocked: keyword 'confidential' detected")
        logging_obj.failure_handler(blocked, traceback.format_exc(), request_start, real_datetime.datetime.now())
        request_data = {
            "name": "deepwiki-ask_question",
            "arguments": {"question": "confidential"},
            "litellm_logging_obj": logging_obj,
        }
        proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        spend_writer = SimpleNamespace(update_database=AsyncMock())
        original_callbacks = list(litellm.callbacks)
        litellm.callbacks = [ProxyDBLogger(spend_writer=lambda: spend_writer)]
        try:
            with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
                await proxy_logging_obj.post_call_failure_hook(
                    request_data=request_data,
                    original_exception=blocked,
                    user_api_key_dict=UserAPIKeyAuth(api_key="sk-test"),
                )
        finally:
            litellm.callbacks = original_callbacks
            ProxyLogging._callback_capabilities_cache.clear()

        db_call = spend_writer.update_database.call_args.kwargs
        payload = get_logging_payload(
            kwargs=db_call["kwargs"],
            response_obj=db_call["completion_response"],
            start_time=db_call["start_time"],
            end_time=db_call["end_time"],
        )
        assert payload["call_type"] == "call_mcp_tool"
        assert payload["model"] == "MCP: deepwiki-ask_question"
        assert payload["endTime"] - payload["startTime"] >= real_datetime.timedelta(seconds=2)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("fallback_also_failed", [False, True], ids=["agent-failed", "agent-and-fallback-failed"])
    async def test_failed_agent_call_spend_row_names_the_agent_it_was_billed_to(
        self, monkeypatch: pytest.MonkeyPatch, fallback_also_failed: bool
    ):
        from types import SimpleNamespace

        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

        logging_obj: Final = Logging(
            model="a2a/my-agent",
            messages=[{"role": "user", "content": "ping"}],
            stream=True,
            call_type="acompletion",
            start_time=real_datetime.datetime.now(),
            litellm_call_id="failed-agent-call",
            function_id="a2a-chat",
        )
        logging_obj.bill_as_a2a_agent(agent_id="my-agent-id", cost_per_query=0.05)
        if fallback_also_failed:
            logging_obj.stop_billing_as_a2a_agent()
        agent_down: Final = InternalServerError(
            message="agent endpoint returned 500", model="a2a/my-agent", llm_provider="databricks"
        )
        proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        spend_writer: Final = SimpleNamespace(update_database=AsyncMock())
        monkeypatch.setattr(litellm, "callbacks", [ProxyDBLogger(spend_writer=lambda: spend_writer)])
        try:
            with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
                await proxy_logging_obj.post_call_failure_hook(
                    request_data={
                        "model": "a2a/my-agent",
                        "messages": [{"role": "user", "content": "ping"}],
                        "stream": True,
                        "litellm_logging_obj": logging_obj,
                    },
                    original_exception=agent_down,
                    user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", request_route="/v1/chat/completions"),
                )
        finally:
            ProxyLogging._callback_capabilities_cache.clear()

        db_call: Final = spend_writer.update_database.call_args.kwargs
        payload: Final = get_logging_payload(
            kwargs=db_call["kwargs"],
            response_obj=db_call["completion_response"],
            start_time=db_call["start_time"],
            end_time=db_call["end_time"],
        )
        assert payload["agent_id"] == "my-agent-id"

    @pytest.mark.asyncio
    async def test_failed_speech_spend_row_records_the_endpoint_call_type_over_the_body(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        from types import SimpleNamespace

        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

        rejected: Final = litellm.BadRequestError(
            message="Voice name nonexistent is not supported", model="gemini-tts", llm_provider="gemini"
        )
        request_data: Final = {
            "model": "gemini-tts",
            "input": "Hello there",
            "voice": "nonexistent",
            "call_type": "acompletion",
        }
        proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        spend_writer: Final = SimpleNamespace(update_database=AsyncMock())
        monkeypatch.setattr(litellm, "callbacks", [ProxyDBLogger(spend_writer=lambda: spend_writer)])
        try:
            with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
                await proxy_logging_obj.post_call_failure_hook(
                    request_data=request_data,
                    original_exception=rejected,
                    user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", request_route="/v1/audio/speech"),
                    dispatched_call_type="aspeech",
                )
        finally:
            ProxyLogging._callback_capabilities_cache.clear()

        db_call: Final = spend_writer.update_database.call_args.kwargs
        payload: Final = get_logging_payload(
            kwargs=db_call["kwargs"],
            response_obj=db_call["completion_response"],
            start_time=db_call["start_time"],
            end_time=db_call["end_time"],
        )
        assert payload["call_type"] == "aspeech"

    @pytest.mark.asyncio
    async def test_failed_mcp_list_tools_row_inside_a_responses_request_keeps_list_mcp_tools(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        from types import SimpleNamespace

        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

        request_data: Final = {
            "model": "MCP: list_tools",
            "call_type": "list_mcp_tools",
            "input": [{"role": "system", "content": "list_tools"}],
        }
        proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        spend_writer: Final = SimpleNamespace(update_database=AsyncMock())
        monkeypatch.setattr(litellm, "callbacks", [ProxyDBLogger(spend_writer=lambda: spend_writer)])
        try:
            with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
                await proxy_logging_obj.post_call_failure_hook(
                    request_data=request_data,
                    original_exception=RuntimeError("MCP server unreachable"),
                    user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", request_route="/v1/responses"),
                    route="/mcp/list_tools",
                )
        finally:
            ProxyLogging._callback_capabilities_cache.clear()

        db_call: Final = spend_writer.update_database.call_args.kwargs
        payload: Final = get_logging_payload(
            kwargs=db_call["kwargs"],
            response_obj=db_call["completion_response"],
            start_time=db_call["start_time"],
            end_time=db_call["end_time"],
        )
        assert payload["call_type"] == "list_mcp_tools"

    @pytest.mark.asyncio
    async def test_failure_without_an_endpoint_call_type_does_not_guess_one_from_a_multi_method_path(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        from types import SimpleNamespace

        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

        proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        spend_writer: Final = SimpleNamespace(update_database=AsyncMock())
        monkeypatch.setattr(litellm, "callbacks", [ProxyDBLogger(spend_writer=lambda: spend_writer)])
        try:
            with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
                await proxy_logging_obj.post_call_failure_hook(
                    request_data={},
                    original_exception=RuntimeError("vector store lookup failed"),
                    user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", request_route="/v1/vector_stores"),
                )
        finally:
            ProxyLogging._callback_capabilities_cache.clear()

        db_call: Final = spend_writer.update_database.call_args.kwargs
        payload: Final = get_logging_payload(
            kwargs=db_call["kwargs"],
            response_obj=db_call["completion_response"],
            start_time=db_call["start_time"],
            end_time=db_call["end_time"],
        )
        assert payload["call_type"] == ""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("request_data", "route", "endpoint_call_type", "dispatched_call_type"),
        [
            (
                {"model": "gemini-tts", "input": "Hello there", "voice": "Kore"},
                "/v1/audio/speech",
                "aspeech",
                "aspeech",
            ),
            ({"model": "omni-moderation", "input": ["one", "two"]}, "/v1/moderations", "amoderation", "aspeech"),
            ({"model": "gpt-transcribe"}, "/v1/audio/transcriptions", "atranscription", "atranscription"),
            ({"model": "test"}, "/v1/responses/compact", "acompact_responses", None),
            ({"model": "test"}, "/v1beta/interactions", "acreate_interaction", None),
            ({"model": "test"}, "/v1/videos", "avideo_generation", "avideo_generation"),
        ],
    )
    async def test_request_rejected_by_the_proxy_records_the_endpoint_call_type(
        self,
        monkeypatch: pytest.MonkeyPatch,
        request_data: dict[str, object],
        route: str,
        endpoint_call_type: str,
        dispatched_call_type: str | None,
    ):
        from types import SimpleNamespace

        from fastapi import HTTPException

        from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
        from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

        proxy_logging_obj: Final = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        spend_writer: Final = SimpleNamespace(update_database=AsyncMock())
        monkeypatch.setattr(litellm, "callbacks", [ProxyDBLogger(spend_writer=lambda: spend_writer)])
        try:
            with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
                await proxy_logging_obj.post_call_failure_hook(
                    request_data=dict(request_data),
                    original_exception=HTTPException(status_code=429, detail="Rate limit exceeded"),
                    user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", request_route=route),
                    route=route,
                    dispatched_call_type=dispatched_call_type,
                )
        finally:
            ProxyLogging._callback_capabilities_cache.clear()

        db_call: Final = spend_writer.update_database.call_args.kwargs
        payload: Final = get_logging_payload(
            kwargs=db_call["kwargs"],
            response_obj=db_call["completion_response"],
            start_time=db_call["start_time"],
            end_time=db_call["end_time"],
        )
        assert payload["call_type"] == endpoint_call_type


class TestPostCallFailureHookEstimatesDispatchedInputTokens:
    """A non-stream request that failed after dispatch (timeout, provider
    error) consumed provider-billed input tokens but recovered no usage.
    post_call_failure_hook must estimate the input side onto request_data so
    the spend log's failure row records what was sent instead of zero
    (LIT-5690). On a timeout that estimate is priced at the model's input
    rate since the provider bills the prompt it accepted (LIT-145); other
    post-dispatch failures keep zero spend.
    """

    async def _run(
        self, request_data, original_exception: Exception | None = None, request_route=None, dispatched_call_type=None
    ):
        from unittest.mock import AsyncMock, patch

        from litellm.proxy._types import UserAPIKeyAuth

        proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
            await proxy_logging_obj.post_call_failure_hook(
                request_data=request_data,
                original_exception=original_exception or Exception("boom"),
                user_api_key_dict=UserAPIKeyAuth(request_route=request_route),
                dispatched_call_type=dispatched_call_type,
            )

    def _timeout(self, model: str, cause: Exception) -> Exception:
        try:
            try:
                raise cause
            except Exception as inner:
                raise litellm.Timeout("Request timed out.", model=model, llm_provider="openai") from inner
        except litellm.Timeout as timed_out:
            return timed_out

    def _logging_obj(self, model_call_details):
        logging_obj = MagicMock()
        logging_obj.model_call_details = model_call_details
        return logging_obj

    async def _failed_responses_prompt_tokens(
        self, request_input: Sequence[Mapping[str, object]], request_route: str, dispatched_call_type: str | None
    ) -> int:
        from datetime import datetime

        request_data: Final[dict[str, object]] = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": FAILURE_USAGE_MODEL,
                    "messages": request_input,
                    "call_type": "aresponses",
                }
            ),
            "metadata": {},
        }
        await self._run(request_data, request_route=request_route, dispatched_call_type=dispatched_call_type)
        usage: Final = request_data["combined_usage_object"]
        assert isinstance(usage, Usage)
        return usage.prompt_tokens

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "request_route, dispatched_call_type",
        [("/v1/responses", None), ("/cursor/chat/completions", "aresponses")],
    )
    async def test_a_failed_responses_request_counts_its_input_from_the_newest_compaction_item(
        self, request_route, dispatched_call_type
    ):
        async def prompt_tokens(request_input):
            return await self._failed_responses_prompt_tokens(request_input, request_route, dispatched_call_type)

        resent = await prompt_tokens(
            [COMPACTION_INSTRUCTIONS, *COMPACTED_HISTORY, COMPACTION_ITEM, TURN_AFTER_COMPACTION]
        )

        assert resent == await prompt_tokens([COMPACTION_INSTRUCTIONS, COMPACTION_ITEM, TURN_AFTER_COMPACTION])
        assert resent < await prompt_tokens([COMPACTION_INSTRUCTIONS, *COMPACTED_HISTORY, TURN_AFTER_COMPACTION])

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "request_route, dispatched_call_type",
        [("/v1/responses", None), ("/cursor/chat/completions", "aresponses")],
    )
    async def test_a_failed_responses_request_leaves_resent_gemini_web_searches_out_of_its_input(
        self, request_route: str, dispatched_call_type: str | None
    ) -> None:
        from litellm.llms.vertex_ai.gemini.web_search_calls import gemini_web_search_calls

        searches: Final = [
            search.model_dump() for search in gemini_web_search_calls("resp_1", ["fig tree", "plum tree"])
        ]

        async def prompt_tokens(request_input: Sequence[Mapping[str, object]]) -> int:
            return await self._failed_responses_prompt_tokens(request_input, request_route, dispatched_call_type)

        assert await prompt_tokens([*COMPACTED_HISTORY, *searches, TURN_AFTER_COMPACTION]) == await prompt_tokens(
            [*COMPACTED_HISTORY, TURN_AFTER_COMPACTION]
        )

    @pytest.mark.asyncio
    async def test_timed_out_request_estimates_input_tokens_priced_at_input_rate(self):
        from datetime import datetime

        from litellm.types.utils import Usage

        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": "gpt-3.5-turbo",
                    "messages": [{"role": "user", "content": "count these input tokens please"}],
                    "call_type": "acompletion",
                }
            ),
            "metadata": {},
            "response_cost": 123.0,
        }
        await self._run(
            request_data, original_exception=self._timeout("gpt-3.5-turbo", httpx.ReadTimeout("no bytes in time"))
        )

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        assert estimated.prompt_tokens > 0
        assert estimated.completion_tokens == 0
        assert estimated.total_tokens == estimated.prompt_tokens
        expected_input_cost, _ = litellm.cost_per_token(model="gpt-3.5-turbo", prompt_tokens=estimated.prompt_tokens)
        assert expected_input_cost > 0
        assert request_data["response_cost"] == pytest.approx(expected_input_cost)

    @pytest.mark.asyncio
    async def test_client_disconnect_after_dispatch_is_priced_at_input_rate(self):
        from datetime import datetime

        from fastapi import HTTPException

        from litellm.constants import LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED, LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL
        from litellm.types.utils import Usage

        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": "gpt-3.5-turbo",
                    "messages": [{"role": "user", "content": "count these input tokens please"}],
                    "call_type": "acompletion",
                    LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL: True,
                }
            ),
            "metadata": {},
        }
        await self._run(
            request_data,
            original_exception=HTTPException(
                status_code=LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED, detail="Client disconnected the request"
            ),
        )

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        expected_input_cost, _ = litellm.cost_per_token(model="gpt-3.5-turbo", prompt_tokens=estimated.prompt_tokens)
        assert expected_input_cost > 0
        assert request_data["response_cost"] == pytest.approx(expected_input_cost)

    @pytest.mark.asyncio
    async def test_a_total_timeout_that_ran_out_after_dispatch_is_priced_at_input_rate(self):
        from datetime import datetime

        from litellm.litellm_core_utils.total_deadline import TotalTimeoutExpired
        from litellm.proxy._types import ProxyException
        from litellm.types.utils import Usage

        def ran_out() -> ProxyException:
            try:
                raise TotalTimeoutExpired("the request did not finish within its total_timeout of 2.0s")
            except TotalTimeoutExpired as expired:
                try:
                    raise ProxyException(
                        message=str(expired), type="timeout", param="total_timeout", code=408
                    ) from expired
                except ProxyException as answered:
                    return answered

        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": "gpt-3.5-turbo",
                    "messages": [{"role": "user", "content": "count these input tokens please"}],
                    "call_type": "acompletion",
                }
            ),
            "metadata": {},
        }
        await self._run(request_data, original_exception=ran_out())

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        expected_input_cost, _ = litellm.cost_per_token(model="gpt-3.5-turbo", prompt_tokens=estimated.prompt_tokens)
        assert expected_input_cost > 0
        assert request_data["response_cost"] == pytest.approx(expected_input_cost)

    @pytest.mark.asyncio
    async def test_upstream_499_error_is_a_plain_failure_not_a_priced_disconnect(self):
        """A provider answering HTTP 499 surfaces as litellm.APIError with status_code 499. Only the
        proxy's own disconnect HTTPException means the caller hung up mid-generation, so the upstream
        error keeps the estimated usage at zero cost like any other post-dispatch provider error."""
        from datetime import datetime

        from litellm.constants import LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED
        from litellm.types.utils import Usage

        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime(2026, 1, 1, 12, 0, 0),
                    "model": "gpt-3.5-turbo",
                    "messages": [{"role": "user", "content": "count these input tokens please"}],
                    "call_type": "acompletion",
                }
            ),
            "metadata": {},
        }
        await self._run(
            request_data,
            original_exception=litellm.APIError(
                status_code=LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED,
                message="client closed request",
                llm_provider="openai",
                model="gpt-3.5-turbo",
            ),
        )

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        assert estimated.prompt_tokens > 0
        assert request_data["response_cost"] == 0.0

    @pytest.mark.asyncio
    async def test_client_disconnect_after_the_call_already_completed_is_not_priced_again(self):
        """The LLM task finished and claimed its success log (which carries the real usage and cost)
        while a during_call guardrail task was still pending, then the caller hung up. The 499 raised
        for that disconnect must not price the prompt a second time."""
        from datetime import datetime

        from fastapi import HTTPException

        from litellm.constants import LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED
        from litellm.litellm_core_utils.litellm_logging import Logging

        logging_obj = Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "count these input tokens please"}],
            stream=False,
            call_type="acompletion",
            start_time=datetime(2026, 1, 1, 12, 0, 0),
            litellm_call_id="completed-before-disconnect",
            function_id="fn",
        )
        logging_obj.model_call_details.update(
            {
                "first_api_call_start_time": datetime(2026, 1, 1, 12, 0, 1),
                "model": "gpt-3.5-turbo",
                "messages": [{"role": "user", "content": "count these input tokens please"}],
                "call_type": "acompletion",
            }
        )
        assert logging_obj.claim_async_success_log()
        logging_obj.mark_async_success_log_enqueued()
        request_data = {"litellm_logging_obj": logging_obj, "metadata": {}}
        await self._run(
            request_data,
            original_exception=HTTPException(
                status_code=LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED, detail="Client disconnected the request"
            ),
        )

        assert request_data.get("response_cost", 0.0) == 0.0

    @pytest.mark.asyncio
    async def test_an_image_rejected_after_its_success_log_ran_bills_nothing_on_the_failure_row(self, monkeypatch):
        from datetime import datetime

        import respx

        from litellm import Router
        from litellm.proxy.hooks.proxy_track_cost_callback import failure_row_response_cost
        from litellm.utils import Rules, function_setup

        class _SuccessLog(CustomLogger):
            def __init__(self) -> None:
                super().__init__()
                self.cost: object = None
                self.logged: Final = asyncio.Event()

            async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
                self.cost = kwargs["standard_logging_object"]["response_cost"]
                self.logged.set()

        usage: Final = {"promptTokenCount": 9, "candidatesTokenCount": 7, "totalTokenCount": 16}
        image: Final = {"inlineData": {"mimeType": "image/png", "data": "aW1n"}}
        monkeypatch.setattr(litellm, "callbacks", [])
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        success_log: Final = _SuccessLog()
        litellm.logging_callback_manager.add_litellm_callback(success_log)
        router: Final = Router(
            model_list=[
                {
                    "model_name": group,
                    "litellm_params": {
                        "model": "gemini/gemini-3.1-flash-image",
                        "api_key": "test-key",
                        "api_base": f"https://{group}.invalid/v1",
                    },
                }
                for group in ("primary", "backup")
            ],
            fallbacks=[{"primary": ["backup"]}],
            num_retries=0,
        )
        logging_obj, request = function_setup(
            original_function="aimage_generation",
            rules_obj=Rules(),
            start_time=datetime.now(),
            model="primary",
            prompt="a single small red dot",
            litellm_call_id="refused-then-served-then-rejected",
        )
        with respx.mock(assert_all_called=False) as upstream:
            upstream.post(url__startswith="https://primary.invalid/").respond(
                200,
                json={
                    "candidates": [{"finishReason": "IMAGE_PROHIBITED_CONTENT", "content": {"role": "model"}}],
                    "usageMetadata": usage,
                },
            )
            upstream.post(url__startswith="https://backup.invalid/").respond(
                200,
                json={
                    "candidates": [{"finishReason": "STOP", "content": {"parts": [image]}}],
                    "usageMetadata": usage,
                },
            )
            await router.aimage_generation(**request, litellm_logging_obj=logging_obj)
            await asyncio.wait_for(success_log.logged.wait(), 10)

        request_data: Final = {"litellm_logging_obj": logging_obj, "metadata": {}}
        await self._run(
            request_data,
            original_exception=HTTPException(status_code=400, detail="post_call guardrail rejected the image"),
            dispatched_call_type="aimage_generation",
        )

        assert isinstance(success_log.cost, float) and success_log.cost > 0
        assert failure_row_response_cost(request_data) == 0.0

    @pytest.mark.asyncio
    async def test_a_failure_after_an_enqueued_success_log_lifts_only_the_attempts_that_success_does_not_bill(self):
        from datetime import datetime

        from litellm.types.utils import Usage

        logging_obj: Final = Logging(
            model="gemini/gemini-3.1-flash-image",
            messages=[],
            stream=False,
            call_type="aimage_generation",
            start_time=datetime(2026, 1, 1, 12, 0, 0),
            litellm_call_id="success-enqueued-with-carried-attempts",
            function_id="fn",
        )
        logging_obj.record_served_rounds_for_failure(((Usage(prompt_tokens=9, completion_tokens=7), 0.02),))
        logging_obj.carry_failed_attempt_usage()
        logging_obj.record_partial_usage_for_failure(Usage(prompt_tokens=5, completion_tokens=3), 0.03)
        logging_obj.carry_failed_attempt_usage()
        assert logging_obj.claim_async_success_log()
        logging_obj.mark_async_success_log_enqueued()
        request_data: Final = {"litellm_logging_obj": logging_obj, "metadata": {}}

        await self._run(request_data, original_exception=HTTPException(status_code=400, detail="rejected"))

        assert request_data["response_cost"] == pytest.approx(0.03)
        assert request_data["combined_usage_object"].completion_tokens == 3

    @pytest.mark.asyncio
    async def test_client_disconnect_with_a_claimed_but_deferred_success_log_is_still_priced(self):
        """With a post_call guardrail registered the success log is claimed but parked in the deferred slot,
        and a 499 raised before the flush means it never runs. Nothing else bills that request, so the
        failure row keeps the estimated input cost."""
        from datetime import datetime

        from fastapi import HTTPException

        from litellm.constants import LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED
        from litellm.litellm_core_utils.litellm_logging import Logging

        logging_obj = Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "count these input tokens please"}],
            stream=False,
            call_type="acompletion",
            start_time=datetime(2026, 1, 1, 12, 0, 0),
            litellm_call_id="deferred-success-never-flushed",
            function_id="fn",
        )
        logging_obj.model_call_details.update(
            {
                "first_api_call_start_time": datetime(2026, 1, 1, 12, 0, 1),
                "model": "gpt-3.5-turbo",
                "messages": [{"role": "user", "content": "count these input tokens please"}],
                "call_type": "acompletion",
            }
        )
        logging_obj.defer_async_logging = True
        assert logging_obj.claim_async_success_log()
        logging_obj.enqueue_deferred_logging = lambda: None
        request_data = {"litellm_logging_obj": logging_obj, "metadata": {}}
        await self._run(
            request_data,
            original_exception=HTTPException(
                status_code=LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED, detail="Client disconnected the request"
            ),
        )

        assert request_data["response_cost"] > 0.0

    @pytest.mark.asyncio
    async def test_client_disconnect_before_provider_handoff_is_not_priced(self):
        """A caller that hung up while the request was still in pre-call hooks never reached the
        provider, so there is no handoff instant on the logging object and the 499 row is not priced."""
        from datetime import datetime
        from unittest.mock import AsyncMock, patch

        from fastapi import HTTPException

        from litellm.constants import LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED
        from litellm.litellm_core_utils.litellm_logging import Logging
        from litellm.proxy._types import UserAPIKeyAuth

        logging_obj = Logging(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "count these input tokens please"}],
            stream=False,
            call_type="acompletion",
            start_time=datetime.now(),
            litellm_call_id="lit145-pre-handoff",
            function_id="lit145",
        )
        assert logging_obj.model_call_details.get("first_api_call_start_time") is None
        request_data = {"litellm_logging_obj": logging_obj, "model": "gpt-3.5-turbo", "metadata": {}}

        proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        with (
            patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()),
            patch.object(proxy_logging_obj, "_dispatch_proxy_only_failure_handlers", new=AsyncMock()),
        ):
            await proxy_logging_obj.post_call_failure_hook(
                request_data=request_data,
                original_exception=HTTPException(
                    status_code=LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED, detail="Client disconnected the request"
                ),
                user_api_key_dict=UserAPIKeyAuth(request_route="/v1/chat/completions"),
            )

        assert request_data.get("first_api_call_start_time") is None
        assert "combined_usage_object" not in request_data
        assert request_data.get("response_cost", 0.0) == 0.0

    @pytest.mark.asyncio
    async def test_connect_timeout_never_reached_the_provider_stays_zero_cost(self):
        from datetime import datetime

        from litellm.types.utils import Usage

        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": "gpt-3.5-turbo",
                    "messages": [{"role": "user", "content": "count these input tokens please"}],
                    "call_type": "acompletion",
                }
            ),
            "metadata": {},
        }
        await self._run(
            request_data, original_exception=self._timeout("gpt-3.5-turbo", httpx.ConnectTimeout("no route"))
        )

        assert isinstance(request_data["combined_usage_object"], Usage)
        assert request_data["response_cost"] == 0.0

    @pytest.mark.asyncio
    async def test_dispatched_non_timeout_failure_estimates_input_tokens_with_zero_cost(self):
        from datetime import datetime

        from litellm.types.utils import Usage

        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": "gpt-3.5-turbo",
                    "messages": [{"role": "user", "content": "count these input tokens please"}],
                    "call_type": "acompletion",
                }
            ),
            "metadata": {},
            "response_cost": 123.0,
        }
        await self._run(request_data)

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        assert estimated.prompt_tokens > 0
        assert request_data["response_cost"] == 0.0

    @pytest.mark.asyncio
    async def test_failure_before_dispatch_stays_zero(self):
        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "model": "gpt-3.5-turbo",
                    "messages": [{"role": "user", "content": "never dispatched"}],
                }
            ),
            "metadata": {},
        }
        await self._run(request_data)

        assert "combined_usage_object" not in request_data
        assert "response_cost" not in request_data

    @pytest.mark.asyncio
    async def test_proxy_only_error_never_dispatched_stays_zero(self):
        from datetime import datetime

        from litellm.constants import LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL

        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": "no-such-model",
                    "messages": [{"role": "user", "content": "hi"}],
                    LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL: True,
                }
            ),
            "metadata": {},
        }
        await self._run(request_data)

        assert "combined_usage_object" not in request_data
        assert "response_cost" not in request_data

    @pytest.mark.asyncio
    async def test_recovered_partial_usage_wins_over_estimate(self):
        from datetime import datetime

        from litellm.types.utils import Usage

        recovered_usage = Usage(prompt_tokens=30, completion_tokens=7, total_tokens=37)
        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": "gpt-3.5-turbo",
                    "messages": [{"role": "user", "content": "mid-stream failure"}],
                    "call_type": "acompletion",
                    "combined_usage_object": recovered_usage,
                    "response_cost": 3.5e-05,
                }
            ),
            "metadata": {},
        }
        await self._run(request_data)

        assert request_data["combined_usage_object"] is recovered_usage
        assert request_data["response_cost"] == 3.5e-05

    @pytest.mark.asyncio
    async def test_dispatched_failure_with_text_completion_prompt(self):
        from datetime import datetime

        from litellm.types.utils import Usage

        request_data = {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": "gpt-3.5-turbo",
                    "messages": "a plain text-completion prompt string",
                    "call_type": "atext_completion",
                }
            ),
            "metadata": {},
        }
        await self._run(request_data)

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        assert estimated.prompt_tokens > 0
        assert estimated.completion_tokens == 0

    def _dispatched_request_data(self, messages, optional_params, call_type="acompletion"):
        from datetime import datetime

        return {
            "litellm_logging_obj": self._logging_obj(
                {
                    "first_api_call_start_time": datetime.now(),
                    "model": "gpt-3.5-turbo",
                    "messages": messages,
                    "optional_params": optional_params,
                    "call_type": call_type,
                }
            ),
            "metadata": {},
        }

    @pytest.mark.asyncio
    async def test_image_message_estimated_without_fetching_image(self):
        import litellm as litellm_module
        from litellm.types.utils import Usage

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe this image"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "http://127.0.0.1:1/unreachable.png", "detail": "high"},
                    },
                ],
            }
        ]
        request_data = self._dispatched_request_data(messages, {})
        await self._run(request_data)

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        expected = litellm_module.token_counter(
            model="gpt-3.5-turbo", messages=messages, use_default_image_token_count=True
        )
        assert estimated.prompt_tokens == expected
        assert estimated.prompt_tokens > 0

    @pytest.mark.asyncio
    async def test_embedding_string_list_input_counted_in_estimate(self):
        import litellm as litellm_module
        from litellm.types.utils import Usage

        embedding_input = ["first embedding text", "second embedding text"]
        request_data = self._dispatched_request_data(embedding_input, {}, call_type="aembedding")
        await self._run(request_data)

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        expected = litellm_module.token_counter(model="gpt-3.5-turbo", text="".join(embedding_input))
        assert estimated.prompt_tokens == expected

    @pytest.mark.asyncio
    async def test_transcription_checksum_not_estimated(self):
        request_data = self._dispatched_request_data("a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6", {}, call_type="atranscription")
        await self._run(request_data)

        assert "combined_usage_object" not in request_data
        assert "response_cost" not in request_data

    @pytest.mark.asyncio
    async def test_anthropic_system_prompt_counted_in_estimate(self):
        import litellm as litellm_module
        from litellm.types.utils import Usage

        system_prompt = "You are a verbose historian who narrates every fact in exhaustive detail."
        messages = [{"role": "user", "content": "write a short essay"}]
        request_data = self._dispatched_request_data(messages, {"system": system_prompt, "max_tokens": 100})
        await self._run(request_data)

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        expected = litellm_module.token_counter(
            model="gpt-3.5-turbo", messages=messages
        ) + litellm_module.token_counter(model="gpt-3.5-turbo", text=system_prompt)
        assert estimated.prompt_tokens == expected

    @pytest.mark.asyncio
    async def test_anthropic_system_text_blocks_counted_in_estimate(self):
        import litellm as litellm_module
        from litellm.types.utils import Usage

        system_blocks = [
            {"type": "text", "text": "part one of the system prompt. "},
            {"type": "text", "text": "part two of the system prompt."},
        ]
        messages = [{"role": "user", "content": "write a short essay"}]
        request_data = self._dispatched_request_data(messages, {"system": system_blocks})
        await self._run(request_data)

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        expected = litellm_module.token_counter(
            model="gpt-3.5-turbo", messages=messages
        ) + litellm_module.token_counter(
            model="gpt-3.5-turbo", text="part one of the system prompt. part two of the system prompt."
        )
        assert estimated.prompt_tokens == expected

    @pytest.mark.asyncio
    async def test_responses_instructions_counted_in_estimate(self):
        import litellm as litellm_module
        from litellm.types.utils import Usage

        instructions = "Answer every question as a meticulous archivist."
        request_data = self._dispatched_request_data("summarize the archive", {"instructions": instructions})
        await self._run(request_data)

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        expected = litellm_module.token_counter(
            model="gpt-3.5-turbo", text="summarize the archive"
        ) + litellm_module.token_counter(model="gpt-3.5-turbo", text=instructions)
        assert estimated.prompt_tokens == expected

    @pytest.mark.asyncio
    async def test_request_body_system_counted_when_optional_params_empty(self):
        import litellm as litellm_module
        from litellm.types.utils import Usage

        system_prompt = "You are a meticulous cartographer who labels every landmark."
        messages = [{"role": "user", "content": "draw me a map"}]
        request_data = {
            **self._dispatched_request_data(messages, {}, call_type="aanthropic_messages"),
            "system": system_prompt,
        }
        await self._run(request_data)

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        expected = litellm_module.token_counter(
            model="gpt-3.5-turbo", messages=messages
        ) + litellm_module.token_counter(model="gpt-3.5-turbo", text=system_prompt)
        assert estimated.prompt_tokens == expected

    @pytest.mark.asyncio
    async def test_optional_params_system_wins_over_request_body_system(self):
        import litellm as litellm_module
        from litellm.types.utils import Usage

        dispatched_system = "short dispatched system prompt"
        messages = [{"role": "user", "content": "hello"}]
        request_data = {
            **self._dispatched_request_data(messages, {"system": dispatched_system}),
            "system": "a much longer request body system prompt that must not be double counted here",
        }
        await self._run(request_data)

        estimated = request_data["combined_usage_object"]
        assert isinstance(estimated, Usage)
        expected = litellm_module.token_counter(
            model="gpt-3.5-turbo", messages=messages
        ) + litellm_module.token_counter(model="gpt-3.5-turbo", text=dispatched_system)
        assert estimated.prompt_tokens == expected


from typing import cast

import litellm
from litellm.constants import DEFAULT_MAX_LRU_CACHE_SIZE
from litellm.proxy.utils import create_model_info_response
from litellm.types.router import DeploymentModelListingInfo
from litellm.types.utils import ModelInfo, ModelResponse, Usage


def _fake_model_info(**fields: object) -> ModelInfo:
    return cast(ModelInfo, dict(fields))


def _raise_unmapped(model_id: str) -> ModelInfo:
    raise ValueError(f"This model isn't mapped yet: {model_id}")


def test_create_model_info_response_includes_max_tokens_from_lookup():
    response = create_model_info_response(
        model_id="some-model",
        provider="openai",
        llm_router=None,
        get_model_info=lambda _model: _fake_model_info(max_input_tokens=128000, max_output_tokens=16384),
    )

    assert response["id"] == "some-model"
    assert response["object"] == "model"
    assert response["max_input_tokens"] == 128000
    assert response["max_output_tokens"] == 16384


def test_create_model_info_response_does_not_call_router_group_info():
    router = route_entry_points_to_stubs(MagicMock())
    router.get_model_listing_info.return_value = None

    response = create_model_info_response(
        model_id="some-model",
        provider="openai",
        llm_router=router,
        get_model_info=lambda _model: _fake_model_info(max_input_tokens=128000, max_output_tokens=16384),
    )

    router.get_model_group_info.assert_not_called()
    assert response["max_input_tokens"] == 128000


def test_create_model_info_response_uses_deployment_limits_when_not_in_cost_map():
    router = route_entry_points_to_stubs(MagicMock())
    router.get_model_listing_info.return_value = DeploymentModelListingInfo(
        cost_map_keys=("my-custom-deployment",), max_input_tokens=32000, max_output_tokens=8000
    )

    response = create_model_info_response(
        model_id="my-custom-deployment",
        provider="openai",
        llm_router=router,
        get_model_info=_raise_unmapped,
    )

    router.get_model_group_info.assert_not_called()
    assert response["max_input_tokens"] == 32000
    assert response["max_output_tokens"] == 8000


def test_create_model_info_response_uses_deployment_mode_for_auto_router():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "claude-sonnet",
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "test-key"},
            },
            {
                "model_name": "claude-auto",
                "litellm_params": {
                    "model": "auto_router/complexity_router",
                    "complexity_router_config": {
                        "tiers": {
                            "SIMPLE": "claude-sonnet",
                            "MEDIUM": "claude-sonnet",
                            "COMPLEX": "claude-sonnet",
                        }
                    },
                    "complexity_router_default_model": "claude-sonnet",
                },
                "model_info": {
                    "mode": "chat",
                    "max_input_tokens": 1_000_000,
                    "max_output_tokens": 128_000,
                },
            },
        ]
    )

    response = create_model_info_response(
        model_id="claude-auto",
        provider="openai",
        llm_router=router,
        get_model_info=_raise_unmapped,
    )

    assert response["mode"] == "chat"
    assert response["max_input_tokens"] == 1_000_000
    assert response["max_output_tokens"] == 128_000


def test_create_model_info_response_deployment_limits_override_cost_map():
    router = route_entry_points_to_stubs(MagicMock())
    router.get_model_listing_info.return_value = DeploymentModelListingInfo(
        cost_map_keys=("gpt-4o",), max_input_tokens=200000, max_output_tokens=None
    )

    response = create_model_info_response(
        model_id="gpt-4o",
        provider="openai",
        llm_router=router,
        get_model_info=lambda _model: _fake_model_info(max_input_tokens=128000, max_output_tokens=16384),
    )

    assert response["max_input_tokens"] == 200000
    assert response["max_output_tokens"] == 16384


def test_create_model_info_response_reports_widest_window_in_a_mixed_group():
    """A group mixing models advertises the widest window, not whichever is listed first."""
    limits = {
        "small-model": _fake_model_info(max_input_tokens=200000, max_output_tokens=4096, mode="chat"),
        "large-model": _fake_model_info(max_input_tokens=1000000, max_output_tokens=128000, mode="chat"),
    }

    for keys in (("small-model", "large-model"), ("large-model", "small-model")):
        router = route_entry_points_to_stubs(MagicMock())
        router.get_model_listing_info.return_value = DeploymentModelListingInfo(
            cost_map_keys=keys, max_input_tokens=None, max_output_tokens=None
        )

        response = create_model_info_response(
            model_id="house-claude",
            provider="openai",
            llm_router=router,
            get_model_info=lambda model: limits[model],
        )

        assert response["max_input_tokens"] == 1000000, keys
        assert response["max_output_tokens"] == 128000, keys


def test_create_model_info_response_resolves_alias_once_per_listing():
    """The alias is the same for every deployment in the group, so it is looked up once."""
    seen: list[str] = []

    def _tracking_get_model_info(model: str) -> ModelInfo:
        seen.append(model)
        return _fake_model_info(max_input_tokens=128000)

    router = route_entry_points_to_stubs(MagicMock())
    router.get_model_listing_info.return_value = DeploymentModelListingInfo(
        cost_map_keys=("model-a", "model-b"), max_input_tokens=None, max_output_tokens=None
    )

    create_model_info_response(
        model_id="house-model",
        provider="openai",
        llm_router=router,
        get_model_info=_tracking_get_model_info,
    )

    assert seen.count("house-model") == 1
    assert sorted(seen) == ["house-model", "model-a", "model-b"]


def test_create_model_info_response_survives_malformed_configured_limits():
    from litellm import Router

    router = Router(
        model_list=[
            {
                "model_name": "bad-limit-model",
                "litellm_params": {"model": "openai/some-unmapped-model"},
                "model_info": {"max_input_tokens": "128,000"},
            }
        ]
    )

    response = create_model_info_response(
        model_id="bad-limit-model",
        provider="openai",
        llm_router=router,
        get_model_info=_raise_unmapped,
    )

    assert response["id"] == "bad-limit-model"
    assert "max_input_tokens" not in response
    assert "max_output_tokens" not in response


@pytest.mark.parametrize("bad_value", ["128,000", "", "unlimited", [128000], {"max": 128000}, True])
def test_create_model_info_response_survives_malformed_cost_map_limits(bad_value):
    response = create_model_info_response(
        model_id="some-model",
        provider="openai",
        llm_router=None,
        get_model_info=lambda _model: _fake_model_info(max_input_tokens=bad_value, max_output_tokens=bad_value),
    )

    assert response["id"] == "some-model"
    assert "max_input_tokens" not in response
    assert "max_output_tokens" not in response


def test_create_model_info_response_keeps_valid_cost_map_limit_beside_malformed_one():
    response = create_model_info_response(
        model_id="some-model",
        provider="openai",
        llm_router=None,
        get_model_info=lambda _model: _fake_model_info(max_input_tokens="128,000", max_output_tokens=16384),
    )

    assert "max_input_tokens" not in response
    assert response["max_output_tokens"] == 16384


def test_create_model_info_response_survives_malformed_limits_registered_by_router():
    """A deployment's model_info is registered into litellm.model_cost verbatim, so a
    malformed configured limit reaches the listing through the real cost-map lookup and
    not just the router index. Guarding only the index path still 500s the whole listing."""
    from litellm import Router

    saved_model_cost = dict(litellm.model_cost)
    try:
        router = Router(
            model_list=[
                {
                    "model_name": "openai/some-unmapped-model",
                    "litellm_params": {"model": "openai/some-unmapped-model"},
                    "model_info": {"max_input_tokens": "128,000"},
                }
            ]
        )

        response = create_model_info_response(
            model_id="openai/some-unmapped-model",
            provider="openai",
            llm_router=router,
        )
    finally:
        litellm.model_cost.clear()
        litellm.model_cost.update(saved_model_cost)

    assert response["id"] == "openai/some-unmapped-model"
    assert "max_input_tokens" not in response


def test_create_model_info_response_emits_integer_token_counts():
    response = create_model_info_response(
        model_id="some-model",
        provider="openai",
        llm_router=None,
        get_model_info=lambda _model: _fake_model_info(max_input_tokens=128000, max_output_tokens=16384),
    )

    assert isinstance(response["max_input_tokens"], int)
    assert isinstance(response["max_output_tokens"], int)


def test_create_model_info_response_omits_unknown_individual_limit():
    response = create_model_info_response(
        model_id="some-embedding",
        provider="openai",
        llm_router=None,
        get_model_info=lambda _model: _fake_model_info(max_input_tokens=8191),
    )

    assert response["max_input_tokens"] == 8191
    assert "max_output_tokens" not in response


def test_create_model_info_response_omits_limits_when_lookup_raises():
    response = create_model_info_response(
        model_id="openai/*",
        provider="openai",
        llm_router=None,
        get_model_info=_raise_unmapped,
    )

    assert response["id"] == "openai/*"
    assert "max_input_tokens" not in response
    assert "max_output_tokens" not in response


def test_create_model_info_response_no_router_keeps_base_fields():
    response = create_model_info_response(
        model_id="totally-unknown-model-xyz",
        provider="openai",
        llm_router=None,
        get_model_info=_raise_unmapped,
    )

    assert response == {
        "id": "totally-unknown-model-xyz",
        "object": "model",
        "created": response["created"],
        "owned_by": "openai",
    }


def test_create_model_info_response_reads_real_cost_map():
    response = create_model_info_response(model_id="gpt-4o", provider="openai", llm_router=None)

    assert isinstance(response["max_input_tokens"], int)
    assert response["max_input_tokens"] > 0
    assert isinstance(response["max_output_tokens"], int)
    assert response["max_output_tokens"] > 0


def test_create_model_info_response_includes_mode_from_lookup():
    response = create_model_info_response(
        model_id="text-embedding-3-small",
        provider="openai",
        llm_router=None,
        get_model_info=lambda _model: _fake_model_info(mode="embedding"),
    )

    assert response["mode"] == "embedding"


def test_create_model_info_response_omits_mode_when_lookup_raises():
    response = create_model_info_response(
        model_id="my-custom-deployment",
        provider="openai",
        llm_router=None,
        get_model_info=_raise_unmapped,
    )

    assert "mode" not in response


def test_create_model_info_response_omits_non_string_mode():
    response = create_model_info_response(
        model_id="some-model",
        provider="openai",
        llm_router=None,
        get_model_info=lambda _model: _fake_model_info(mode=None),
    )

    assert "mode" not in response


def test_create_model_info_response_includes_supported_endpoints_from_lookup():
    response = create_model_info_response(
        model_id="some-image-model",
        provider="openai",
        llm_router=None,
        get_model_info=lambda _model: _fake_model_info(
            mode="image_generation", supported_endpoints=["/v1/images/generations", "/v1/images/edits"]
        ),
    )

    assert response["supported_endpoints"] == ("/v1/images/generations", "/v1/images/edits")


def test_create_model_info_response_omits_supported_endpoints_when_undeclared():
    response = create_model_info_response(
        model_id="some-model",
        provider="openai",
        llm_router=None,
        get_model_info=lambda _model: _fake_model_info(mode="chat"),
    )

    assert "supported_endpoints" not in response


def test_create_model_info_response_reads_supported_endpoints_from_deployment_model_info():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "team-image",
                "litellm_params": {"model": "openai/custom-image-a", "api_key": "test-key"},
                "model_info": {
                    "mode": "image_generation",
                    "supported_endpoints": ["/v1/images/generations", "/v1/images/edits"],
                },
            },
            {
                "model_name": "team-image",
                "litellm_params": {"model": "openai/custom-image-b", "api_key": "test-key"},
                "model_info": {"mode": "image_generation", "supported_endpoints": ["/v1/images/generations"]},
            },
        ]
    )

    response = create_model_info_response(
        model_id="team-image", provider="openai", llm_router=router, get_model_info=_raise_unmapped
    )

    assert response["supported_endpoints"] == ("/v1/images/generations",)


class TestPostCallFailureHookLLMExceptionAlerting:
    """The llm_exceptions alert is for infra / LLM-API failures, not user
    errors (https://github.com/BerriAI/litellm/issues/3395). Already-normalized
    client errors must be excluded so a guardrail content-policy block never
    pages on-call. 5xx proxy errors still alert."""

    async def _alerted(self, exc: Exception) -> AsyncMock:
        import asyncio

        from litellm.proxy._types import AlertType, UserAPIKeyAuth

        proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = [AlertType.llm_exceptions]
        alerting_handler = AsyncMock()
        with (
            patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()),
            patch.object(proxy_logging_obj, "alerting_handler", new=alerting_handler),
        ):
            await proxy_logging_obj.post_call_failure_hook(
                request_data={},
                original_exception=exc,
                user_api_key_dict=UserAPIKeyAuth(),
            )
        await asyncio.sleep(0)  # let the fire-and-forget alert task run
        return alerting_handler

    @pytest.mark.asyncio
    async def test_proxy_exception_does_not_alert(self):
        from litellm.proxy._types import ProxyException

        exc = ProxyException(
            message="content blocked",
            type="invalid_request_error",
            param=None,
            code=400,
            openai_code="content_policy_violation",
        )
        assert (await self._alerted(exc)).called is False

    @pytest.mark.asyncio
    async def test_http_exception_does_not_alert(self):
        assert (await self._alerted(HTTPException(status_code=400, detail="blocked"))).called is False

    @pytest.mark.asyncio
    async def test_role_less_message_does_not_alert(self):
        with pytest.raises(litellm.MalformedRequestFieldError) as exc_info:
            litellm.completion(model="openai/gpt-5.6", messages=[{"content": "hi"}], mock_response="ok")
        assert (await self._alerted(exc_info.value)).called is False

    @pytest.mark.asyncio
    async def test_malformed_tools_field_still_alerts(self):
        exc = litellm.MalformedRequestFieldError(
            message="tools: Input should be a valid list", model="openai/gpt-5.6", llm_provider="openai"
        )
        assert (await self._alerted(exc)).called is True

    @pytest.mark.asyncio
    async def test_genuine_llm_api_error_still_alerts(self):
        assert (await self._alerted(Exception("upstream 503"))).called is True

    @pytest.mark.asyncio
    async def test_http_exception_5xx_alerts(self):
        alerting_handler = await self._alerted(
            HTTPException(
                status_code=502,
                detail={
                    "error": "Headroom compression service returned an error",
                    "status_code": 503,
                    "guardrail_name": "headroom-compression-global",
                },
            )
        )
        assert alerting_handler.called is True
        assert "headroom-compression-global" in alerting_handler.call_args.kwargs["message"]

    @pytest.mark.asyncio
    async def test_proxy_exception_5xx_alerts(self):
        from litellm.proxy._types import ProxyException

        alerting_handler = await self._alerted(
            ProxyException(
                message="guardrail backend down",
                type="internal_server_error",
                param=None,
                code=503,
            )
        )
        assert alerting_handler.called is True

    @pytest.mark.asyncio
    async def test_http_exception_429_does_not_alert(self):
        alerting_handler = await self._alerted(HTTPException(status_code=429, detail="rate limited"))
        assert alerting_handler.called is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status_code, should_alert", ((400, False), (422, False), (429, False), (500, True)))
    async def test_budget_exceeded_alerts_only_for_server_status(
        self, status_code: int, should_alert: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(litellm, "budget_exceeded_status_code", status_code)
        exc: Final = litellm.BudgetExceededError(current_cost=1.0, max_budget=0.5)
        assert (await self._alerted(exc)).called is should_alert

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "exc",
        (
            litellm.AuthenticationError(message="invalid provider key", model="test-model", llm_provider="openai"),
            litellm.RateLimitError(message="provider quota exceeded", model="test-model", llm_provider="openai"),
        ),
    )
    async def test_provider_client_status_still_alerts(self, exc: Exception) -> None:
        assert (await self._alerted(exc)).called is True


class TestPostCallFailureHookProxyExceptionLogging:
    """A guardrail block raises a ProxyException; on an LLM route it must still
    drive proxy-only failure logging (_handle_logging_proxy_only_error) so the
    blocked request is recorded, exactly as the old HTTPException did. Before
    LIT-3751 the classifier only matched HTTPException, so switching AIM to
    ProxyException silently dropped the rejected prompt from failure logs."""

    async def _logged(self, exc, *, request_route) -> bool:
        from unittest.mock import AsyncMock

        from litellm.proxy._types import UserAPIKeyAuth

        proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
        proxy_logging_obj.alert_types = []
        handle_mock = AsyncMock()
        with (
            patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()),
            patch.object(
                proxy_logging_obj,
                "_handle_logging_proxy_only_error",
                new=handle_mock,
            ),
        ):
            await proxy_logging_obj.post_call_failure_hook(
                request_data={},
                original_exception=exc,
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-test", request_route=request_route),
            )
        return handle_mock.await_count > 0

    def _block(self):
        from litellm.proxy._types import ProxyException

        return ProxyException(
            message="content blocked",
            type="invalid_request_error",
            param=None,
            code=400,
            openai_code="content_policy_violation",
        )

    @pytest.mark.asyncio
    async def test_proxy_exception_on_llm_route_is_logged(self):
        assert await self._logged(self._block(), request_route="/v1/chat/completions") is True

    @pytest.mark.asyncio
    async def test_generic_exception_on_llm_route_is_not_logged(self):
        # A raw provider/unknown exception is logged by the LLM call path, not here.
        assert await self._logged(Exception("upstream 503"), request_route="/v1/chat/completions") is False


class TestShouldUseSmtpSsl:
    def test_port_465_uses_ssl(self, monkeypatch):
        from litellm.proxy.utils import _should_use_smtp_ssl

        monkeypatch.delenv("SMTP_USE_SSL", raising=False)
        assert _should_use_smtp_ssl(smtp_port=465) is True

    def test_smtp_use_ssl_env_var_forces_ssl_on_any_port(self, monkeypatch):
        from litellm.proxy.utils import _should_use_smtp_ssl

        monkeypatch.setenv("SMTP_USE_SSL", "True")
        assert _should_use_smtp_ssl(smtp_port=2465) is True

    def test_port_587_uses_plain_smtp(self, monkeypatch):
        from litellm.proxy.utils import _should_use_smtp_ssl

        monkeypatch.delenv("SMTP_USE_SSL", raising=False)
        assert _should_use_smtp_ssl(smtp_port=587) is False


class TestCreateSmtpConnection:
    def test_port_465_creates_smtp_ssl_with_verified_context(self, monkeypatch):
        import ssl

        from litellm.proxy.utils import _create_smtp_connection

        monkeypatch.delenv("SMTP_USE_SSL", raising=False)
        with (
            patch("smtplib.SMTP_SSL") as mock_smtp_ssl,
            patch("smtplib.SMTP") as mock_smtp,
        ):
            result = _create_smtp_connection(smtp_host="mail.example.com", smtp_port=465, timeout=30.0)

        mock_smtp.assert_not_called()
        assert result is mock_smtp_ssl.return_value
        _, kwargs = mock_smtp_ssl.call_args
        assert kwargs["host"] == "mail.example.com"
        assert kwargs["port"] == 465
        assert kwargs["timeout"] == 30.0
        context = kwargs["context"]
        assert isinstance(context, ssl.SSLContext)
        assert context.verify_mode == ssl.CERT_REQUIRED
        assert context.check_hostname is True

    def test_port_587_creates_plain_smtp(self, monkeypatch):
        from litellm.proxy.utils import _create_smtp_connection

        monkeypatch.delenv("SMTP_USE_SSL", raising=False)
        with (
            patch("smtplib.SMTP_SSL") as mock_smtp_ssl,
            patch("smtplib.SMTP") as mock_smtp,
        ):
            result = _create_smtp_connection(smtp_host="mail.example.com", smtp_port=587, timeout=30.0)

        mock_smtp_ssl.assert_not_called()
        assert result is mock_smtp.return_value
        mock_smtp.assert_called_once_with(host="mail.example.com", port=587, timeout=30.0)


class TestSendEmailStartTls:
    @pytest.mark.asyncio
    async def test_starttls_uses_verified_context(self, monkeypatch):
        import ssl

        from litellm.proxy.utils import send_email

        monkeypatch.setenv("SMTP_HOST", "mail.example.com")
        monkeypatch.setenv("SMTP_PORT", "587")
        monkeypatch.setenv("SMTP_SENDER_EMAIL", "sender@example.com")
        monkeypatch.delenv("SMTP_TLS", raising=False)
        monkeypatch.delenv("SMTP_USE_SSL", raising=False)

        mock_server = MagicMock(spec=smtplib.SMTP)
        with patch("litellm.proxy.utils._create_smtp_connection") as mock_create_connection:
            mock_create_connection.return_value.__enter__.return_value = mock_server
            await send_email(
                receiver_email="receiver@example.com",
                subject="test",
                html="<p>test</p>",
            )

        _, kwargs = mock_server.starttls.call_args
        context = kwargs["context"]
        assert isinstance(context, ssl.SSLContext)
        assert context.verify_mode == ssl.CERT_REQUIRED
        assert context.check_hostname is True


class _RecordingMCPGuardrail(CustomGuardrail):
    """Unified guardrail that masks every text it is handed."""

    def __init__(self, event_hook, masked_text="<MASKED>", raises=None):
        super().__init__(guardrail_name="mcp-output-guardrail", event_hook=event_hook, default_on=True)
        self.masked_text = masked_text
        self.raises = raises
        self.call_count = 0
        self.last_input_type = None

    async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
        self.call_count += 1
        self.last_input_type = input_type
        if self.raises is not None:
            raise self.raises
        return {"texts": [self.masked_text for _ in inputs.get("texts", [])]}


class _NativeMCPGuardrail(CustomGuardrail):
    """Guardrail that only implements the MCP logging hook (cisco-style)."""

    def __init__(self):
        super().__init__(
            guardrail_name="native-mcp-guardrail",
            event_hook=GuardrailEventHooks.post_mcp_call,
            default_on=True,
        )
        self.considered_count = 0

    def should_run_guardrail(self, data, event_type):
        self.considered_count += 1
        return super().should_run_guardrail(data=data, event_type=event_type)

    async def async_post_mcp_tool_call_hook(self, kwargs, response_obj, start_time, end_time):
        return None


@pytest.fixture
def restore_callbacks():
    """Restore the process-wide callback state post_mcp_call_hook reads.

    ProxyLogging caches callback capabilities keyed on id()s of litellm.callbacks,
    so a restored-but-different list can collide with a stale entry after GC and
    leak a has_guardrail verdict into unrelated tests in the same worker.
    """
    original = list(litellm.callbacks)
    yield
    litellm.callbacks = original
    ProxyLogging._callback_capabilities_cache.clear()


@pytest.mark.asyncio
async def test_post_mcp_call_hook_masks_tool_result(restore_callbacks):
    """A post_mcp_call guardrail must see the tool result text and mask it in the returned result."""
    from mcp.types import CallToolResult, TextContent

    guardrail = _RecordingMCPGuardrail(event_hook=GuardrailEventHooks.post_mcp_call)
    litellm.callbacks = [guardrail]
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    result = CallToolResult(content=[TextContent(type="text", text="jane@example.com")], isError=False)

    returned = await proxy_logging_obj.post_mcp_call_hook(
        response=result,
        request_data={"mcp_tool_name": "echo"},
        user_api_key_dict=None,
    )

    assert guardrail.call_count == 1
    assert guardrail.last_input_type == "response"
    assert [item.text for item in returned.content] == ["<MASKED>"]


@pytest.mark.asyncio
async def test_post_mcp_call_hook_skips_guardrail_configured_for_other_hooks(restore_callbacks):
    """A guardrail not configured for post_mcp_call must not scan MCP tool results."""
    from mcp.types import CallToolResult, TextContent

    guardrail = _RecordingMCPGuardrail(event_hook=GuardrailEventHooks.post_call)
    litellm.callbacks = [guardrail]
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    result = CallToolResult(content=[TextContent(type="text", text="jane@example.com")], isError=False)

    returned = await proxy_logging_obj.post_mcp_call_hook(
        response=result,
        request_data={"mcp_tool_name": "echo"},
        user_api_key_dict=None,
    )

    assert guardrail.call_count == 0
    assert [item.text for item in returned.content] == ["jane@example.com"]


@pytest.mark.asyncio
async def test_post_mcp_call_hook_skips_guardrail_without_apply_guardrail(restore_callbacks):
    """Guardrails that implement async_post_mcp_tool_call_hook are dispatched by the
    logging object, so this hook must not run them a second time."""
    from mcp.types import CallToolResult, TextContent

    guardrail = _NativeMCPGuardrail()
    litellm.callbacks = [guardrail]
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    result = CallToolResult(content=[TextContent(type="text", text="jane@example.com")], isError=False)

    returned = await proxy_logging_obj.post_mcp_call_hook(
        response=result,
        request_data={"mcp_tool_name": "echo"},
        user_api_key_dict=None,
    )

    assert guardrail.considered_count == 0
    assert [item.text for item in returned.content] == ["jane@example.com"]


@pytest.mark.asyncio
async def test_post_mcp_call_hook_propagates_guardrail_block(restore_callbacks):
    """A guardrail rejecting the tool result must raise out of the hook."""
    from mcp.types import CallToolResult, TextContent

    from litellm.exceptions import BlockedPiiEntityError

    guardrail = _RecordingMCPGuardrail(
        event_hook=GuardrailEventHooks.post_mcp_call,
        raises=BlockedPiiEntityError(entity_type="EMAIL_ADDRESS", guardrail_name="mcp-output-guardrail"),
    )
    litellm.callbacks = [guardrail]
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    result = CallToolResult(content=[TextContent(type="text", text="jane@example.com")], isError=False)

    with pytest.raises(BlockedPiiEntityError):
        await proxy_logging_obj.post_mcp_call_hook(
            response=result,
            request_data={"mcp_tool_name": "echo"},
            user_api_key_dict=None,
        )


@pytest.mark.asyncio
async def test_prisma_health_check_failure_names_itself_at_operator_visible_level(caplog):
    """A failing DB health check has to name the check that failed, at a level
    operators actually run at.

    Reporting it as ``disconnect()`` sends anyone grepping the logs to the wrong
    function and reads as "the check never ran", and reporting it only at debug
    level hides a database fault behind a flag nobody enables in production."""
    import logging
    from functools import partial
    from unittest.mock import AsyncMock

    from litellm.proxy.utils import PrismaClient

    client = MagicMock()
    client.db.query_raw = AsyncMock(side_effect=Exception("connection refused"))
    client.proxy_logging_obj.failure_handler = AsyncMock()
    client._probe_target_wrapper = MagicMock(return_value=client.db)
    client._run_health_probe = partial(PrismaClient._run_health_probe, client)
    client._report_health_check_failure = AsyncMock()

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        with pytest.raises(Exception, match="connection refused"):
            await PrismaClient.health_check(client)

    assert "health_check()" in caplog.text
    assert "disconnect()" not in caplog.text
    assert "connection refused" in caplog.text


@pytest.mark.asyncio
async def test_prisma_connect_failure_is_reported_at_operator_visible_level(caplog):
    """The sibling connect failure is labelled correctly but was equally
    invisible. A database the proxy could not connect to at startup must not be
    a debug-only record."""
    import logging
    from unittest.mock import AsyncMock

    from litellm.proxy.utils import PrismaClient

    client = MagicMock()
    client.db.is_connected = MagicMock(return_value=False)
    client.db.connect = AsyncMock(side_effect=Exception("could not reach database"))
    client.proxy_logging_obj.failure_handler = AsyncMock()

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        with pytest.raises(Exception, match="could not reach database"):
            await PrismaClient.connect(client)

    assert "connect()" in caplog.text
    assert "could not reach database" in caplog.text


@pytest.mark.asyncio
async def test_prisma_health_check_failure_redacts_database_credentials(caplog):
    """Raising the level must not widen what reaches the logs. The exception
    text can carry a full connection string, so the credential has to be gone
    from the emitted record."""
    import logging
    from functools import partial
    from unittest.mock import AsyncMock

    from litellm.proxy.utils import PrismaClient

    client = MagicMock()
    client.db.query_raw = AsyncMock(
        side_effect=Exception("could not connect to postgresql://admin:hunter2@db.internal:5432/litellm")
    )
    client.proxy_logging_obj.failure_handler = AsyncMock()
    client._probe_target_wrapper = MagicMock(return_value=client.db)
    client._run_health_probe = partial(PrismaClient._run_health_probe, client)
    client._report_health_check_failure = AsyncMock()

    with caplog.at_level(logging.WARNING, logger="LiteLLM Proxy"):
        with pytest.raises(Exception, match="could not connect to"):
            await PrismaClient.health_check(client)

    emitted = [record.getMessage() for record in caplog.records if record.name == "LiteLLM Proxy"]

    assert emitted
    assert all("hunter2" not in message for message in emitted)
    assert any("postgresql://REDACTED@db.internal" in message for message in emitted)


@pytest.mark.asyncio
async def test_update_data_key_branch_stamps_settings_updated_at():
    """`updated_at` carries Prisma's @updatedAt and is rewritten by every spend
    flush, so key config edits need their own audit column."""
    from datetime import datetime, timezone
    from unittest.mock import AsyncMock

    from litellm.proxy.utils import PrismaClient

    client = MagicMock()
    client.jsonify_object = MagicMock(side_effect=lambda data: dict(data))
    client.db.litellm_verificationtoken.update = AsyncMock(return_value=None)

    before = datetime.now(timezone.utc)
    await PrismaClient.update_data(client, token="sk-test-key", data={"models": ["gpt-4"]})
    after = datetime.now(timezone.utc)

    sent = client.db.litellm_verificationtoken.update.call_args.kwargs["data"]
    assert sent["models"] == ["gpt-4"]
    assert before <= sent["settings_updated_at"] <= after


@pytest.mark.asyncio
async def test_post_mcp_call_hook_skips_opted_out_guardrail(restore_callbacks):
    """A guardrail that keeps its native lifecycle hooks must not have MCP tool results
    scanned through the unified path, even though it implements apply_guardrail."""
    from mcp.types import CallToolResult, TextContent

    class _OptedOutMCPGuardrail(_RecordingMCPGuardrail):
        # apply_guardrail is redefined rather than inherited because the dispatch check
        # reads the leaf class __dict__, so an inherited override would skip for the
        # wrong reason and leave the flag untested
        use_native_lifecycle_hooks = True

        async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
            return await super().apply_guardrail(inputs, request_data, input_type, **kwargs)

    guardrail = _OptedOutMCPGuardrail(event_hook=GuardrailEventHooks.post_mcp_call)
    litellm.callbacks = [guardrail]
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    result = CallToolResult(content=[TextContent(type="text", text="jane@example.com")], isError=False)

    returned = await proxy_logging_obj.post_mcp_call_hook(
        response=result,
        request_data={"mcp_tool_name": "echo"},
        user_api_key_dict=None,
    )

    assert guardrail.call_count == 0
    assert [item.text for item in returned.content] == ["jane@example.com"]


FAILURE_USAGE_MODEL = "gpt-4o"
ONE_USER_MESSAGE = [{"role": "user", "content": "hi"}]


class _LoggingObj:
    def __init__(self, model_call_details):
        self.model_call_details = model_call_details


@pytest.mark.parametrize(
    "system_input, expected",
    [
        ("be brief", "be brief"),
        ([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}], "ab"),
        (["a", {"text": "b"}], "ab"),
        ([{"type": "image"}], ""),
        (None, ""),
        (17, ""),
    ],
)
def test_a_system_prompt_reads_the_same_whatever_shape_it_arrived_in(system_input, expected):
    from litellm.proxy.utils import _system_prompt_text

    assert _system_prompt_text(system_input) == expected


def test_a_system_prompt_is_counted_on_top_of_the_request():
    from litellm.proxy.utils import count_request_input_tokens

    without = count_request_input_tokens(FAILURE_USAGE_MODEL, "hello world", None)
    with_system = count_request_input_tokens(FAILURE_USAGE_MODEL, "hello world", "be brief")

    assert without > 0
    assert with_system > without


def test_a_request_with_nothing_in_it_counts_zero():
    from litellm.proxy.utils import count_request_input_tokens

    assert count_request_input_tokens(FAILURE_USAGE_MODEL, [], None) == 0
    assert count_request_input_tokens(FAILURE_USAGE_MODEL, None, None) == 0


def test_a_failed_dispatch_is_estimated_as_input_only():
    from litellm.proxy.utils import count_request_input_tokens, _estimate_dispatched_failure_usage

    usage = _estimate_dispatched_failure_usage(FAILURE_USAGE_MODEL, ONE_USER_MESSAGE, None)

    assert usage is not None
    assert usage.prompt_tokens == count_request_input_tokens(FAILURE_USAGE_MODEL, ONE_USER_MESSAGE, None)
    assert usage.completion_tokens == 0
    assert usage.total_tokens == usage.prompt_tokens


@pytest.mark.parametrize(
    ("base_model", "counted_as"), [("azure/gpt-6.1-sol", "azure/gpt-6.1-sol"), ("claude-sonnet-4-5", "my-gpt-6")]
)
def test_a_failed_dispatch_to_a_custom_named_deployment_is_counted_with_its_base_model_only_when_it_is_openai(
    base_model: str, counted_as: str
):
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _estimated_prompt_usage, count_request_input_tokens

    messages: Final = [{"role": "user", "content": "日本語のテキストとहिन्दी पाठ और русский текст. " * 20}]
    logging_obj = _dispatched_failure_logging_obj(
        "my-gpt-6", get_litellm_params(metadata={"model_info": {"base_model": base_model}})
    )
    logging_obj.model_call_details["messages"] = messages

    usage: Final = _estimated_prompt_usage(logging_obj.model_call_details, {}, "acompletion")

    assert usage is not None
    assert count_request_input_tokens(base_model, messages, None) != count_request_input_tokens(
        "my-gpt-6", messages, None
    )
    assert usage.prompt_tokens == count_request_input_tokens(counted_as, messages, None)


@pytest.mark.parametrize("request_input", [[], object()])
def test_nothing_is_estimated_when_there_is_nothing_to_count(request_input):
    from litellm.proxy.utils import _estimate_dispatched_failure_usage

    assert _estimate_dispatched_failure_usage(FAILURE_USAGE_MODEL, request_input, None) is None


def test_usage_the_stream_already_recovered_beats_an_estimate():
    from litellm.proxy.utils import _failure_usage_to_lift
    from litellm.types.utils import Usage

    recovered = Usage(prompt_tokens=5, completion_tokens=7, total_tokens=12)

    lifted = _failure_usage_to_lift(
        model_call_details={"combined_usage_object": recovered, "response_cost": 0.25},
        request_body={},
        dispatched=True,
    )

    assert lifted == (recovered, 0.25)


def test_a_failed_request_counts_its_instructions_even_after_logging_redacted_them():
    from litellm.constants import REDACTED_BY_LITELLM
    from litellm.proxy.utils import _failure_usage_to_lift

    instructions: Final = "Review every changed line and explain each risk you find. " * 40
    call: Final[dict[str, object]] = {
        "call_type": "aresponses",
        "model": FAILURE_USAGE_MODEL,
        "messages": ONE_USER_MESSAGE,
    }

    def estimated_prompt_tokens(dispatched_instructions: str) -> int:
        lifted: Final = _failure_usage_to_lift(
            model_call_details={**call, "optional_params": {"instructions": dispatched_instructions}},
            request_body={"instructions": instructions},
            dispatched=True,
        )
        assert lifted is not None
        usage: Final = lifted[0]
        assert isinstance(usage, Usage)
        return usage.prompt_tokens

    assert estimated_prompt_tokens(REDACTED_BY_LITELLM) == estimated_prompt_tokens(instructions)


TOOL_PARAMETERS: Final = {
    "type": "object",
    "properties": {"record": {"type": "string", "description": "The inventory record to look up, by its full name."}},
    "required": ["record"],
}
TOOL_DESCRIPTION: Final = "Looks up a record in the inventory system and returns its current state."


@pytest.mark.parametrize(
    ("call_type", "dispatched_input", "tools"),
    [
        pytest.param(
            "acompletion",
            ONE_USER_MESSAGE,
            [
                {
                    "type": "function",
                    "function": {"name": "lookup", "description": TOOL_DESCRIPTION, "parameters": TOOL_PARAMETERS},
                }
            ],
            id="chat_completions",
        ),
        pytest.param(
            "aresponses",
            "hi",
            [{"type": "function", "name": "lookup", "description": TOOL_DESCRIPTION, "parameters": TOOL_PARAMETERS}],
            id="responses_text_input",
        ),
        pytest.param(
            "anthropic_messages",
            ONE_USER_MESSAGE,
            [{"name": "lookup", "description": TOOL_DESCRIPTION, "input_schema": TOOL_PARAMETERS}],
            id="anthropic_messages",
        ),
    ],
)
def test_a_failed_request_counts_the_tool_definitions_it_sent(
    call_type: str, dispatched_input: object, tools: list[dict[str, object]]
):
    def estimated_prompt_tokens(sent_tools: list[dict[str, object]]) -> int:
        return _failure_prompt_tokens(call_type, dispatched_input, dispatched_tools=sent_tools, requested_tools=[])

    one_tool_tokens: Final = estimated_prompt_tokens(tools)
    tool_text_tokens: Final = litellm.token_counter(model=FAILURE_USAGE_MODEL, text=TOOL_DESCRIPTION)

    assert one_tool_tokens - estimated_prompt_tokens([]) >= tool_text_tokens
    assert estimated_prompt_tokens(tools * 40) - one_tool_tokens >= 39 * tool_text_tokens


def _failure_prompt_tokens(
    call_type: str,
    dispatched_input: object,
    dispatched_tools: list[dict[str, object]],
    requested_tools: list[dict[str, object]],
    provider_request: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
) -> int:
    from litellm.proxy.utils import _failure_usage_to_lift

    lifted: Final = _failure_usage_to_lift(
        model_call_details={
            "call_type": call_type,
            "model": FAILURE_USAGE_MODEL,
            "messages": dispatched_input,
            "optional_params": {
                **({"tools": dispatched_tools} if dispatched_tools else {}),
                **({"extra_body": extra_body} if extra_body is not None else {}),
            },
            **({"additional_args": {"complete_input_dict": provider_request}} if provider_request is not None else {}),
        },
        request_body={"tools": requested_tools} if requested_tools else {},
        dispatched=True,
        dispatched_call_type=call_type,
    )
    assert lifted is not None
    usage: Final = lifted[0]
    assert isinstance(usage, Usage)
    return usage.prompt_tokens


CHAT_TOOL: Final = {
    "type": "function",
    "function": {"name": "lookup", "description": TOOL_DESCRIPTION, "parameters": TOOL_PARAMETERS},
}


def test_a_failed_request_does_not_count_tools_dropped_before_dispatch():
    assert _failure_prompt_tokens(
        "acompletion", ONE_USER_MESSAGE, dispatched_tools=[], requested_tools=[CHAT_TOOL] * 40
    ) == _failure_prompt_tokens("acompletion", ONE_USER_MESSAGE, dispatched_tools=[], requested_tools=[])


def test_a_failed_request_with_no_messages_still_counts_its_tool_definitions():
    assert _failure_prompt_tokens(
        "acompletion", [], dispatched_tools=[CHAT_TOOL], requested_tools=[]
    ) >= litellm.token_counter(model=FAILURE_USAGE_MODEL, text=TOOL_DESCRIPTION)


def test_a_failed_request_counts_a_history_turn_held_as_a_message_object():
    earlier_answer: Final = "earlier answer " * 300
    assert _failure_prompt_tokens(
        "acompletion",
        [*ONE_USER_MESSAGE, litellm.Message(role="assistant", content=earlier_answer)],
        dispatched_tools=[CHAT_TOOL],
        requested_tools=[],
    ) >= litellm.token_counter(model=FAILURE_USAGE_MODEL, text=earlier_answer)


RESPONSES_TOOL: Final = {
    "type": "function",
    "name": "lookup",
    "description": TOOL_DESCRIPTION,
    "parameters": TOOL_PARAMETERS,
}


def test_a_failed_responses_request_counts_the_tools_the_provider_received():
    def estimated_prompt_tokens(recorded_tools: list[dict[str, object]], provider_tools: list[object]) -> int:
        return _failure_prompt_tokens(
            "aresponses",
            "hi",
            dispatched_tools=recorded_tools,
            requested_tools=[],
            provider_request={"input": "hi", "tools": provider_tools} if provider_tools else {"input": "hi"},
        )

    no_tool_tokens: Final = _failure_prompt_tokens("aresponses", "hi", dispatched_tools=[], requested_tools=[])
    assert estimated_prompt_tokens([RESPONSES_TOOL] * 40, []) == no_tool_tokens
    assert estimated_prompt_tokens([], [RESPONSES_TOOL]) - no_tool_tokens >= litellm.token_counter(
        model=FAILURE_USAGE_MODEL, text=TOOL_DESCRIPTION
    )
    assert _failure_prompt_tokens(
        "aresponses", "hi", dispatched_tools=[RESPONSES_TOOL], requested_tools=[], provider_request={}
    ) == estimated_prompt_tokens([], [RESPONSES_TOOL])


def test_a_failed_chat_request_counts_the_tools_its_extra_body_sent_instead():
    def estimated_prompt_tokens(top_level_tools: list[dict[str, object]], extra_body_tools: list[object]) -> int:
        return _failure_prompt_tokens(
            "acompletion",
            ONE_USER_MESSAGE,
            dispatched_tools=top_level_tools,
            requested_tools=[],
            extra_body={"tools": extra_body_tools},
        )

    no_tool_tokens: Final = _failure_prompt_tokens(
        "acompletion", ONE_USER_MESSAGE, dispatched_tools=[], requested_tools=[]
    )
    assert estimated_prompt_tokens([CHAT_TOOL] * 40, []) == no_tool_tokens
    assert estimated_prompt_tokens([], [CHAT_TOOL]) - no_tool_tokens >= litellm.token_counter(
        model=FAILURE_USAGE_MODEL, text=TOOL_DESCRIPTION
    )


def test_a_failed_chat_request_counts_extra_body_tools_only_when_its_provider_request_carries_them():
    big_tools: Final = [CHAT_TOOL] * 40

    def estimated_prompt_tokens(top_level_tools: list[dict[str, object]], provider_request: dict[str, object]) -> int:
        return _failure_prompt_tokens(
            "acompletion",
            ONE_USER_MESSAGE,
            dispatched_tools=top_level_tools,
            requested_tools=[],
            provider_request={"messages": ONE_USER_MESSAGE, **provider_request},
            extra_body={"tools": big_tools},
        )

    def sent_directly(tools: list[dict[str, object]]) -> int:
        return _failure_prompt_tokens("acompletion", ONE_USER_MESSAGE, dispatched_tools=tools, requested_tools=[])

    assert estimated_prompt_tokens([], {}) == sent_directly([])
    assert estimated_prompt_tokens([CHAT_TOOL], {"tools": [{"name": "lookup"}]}) == sent_directly([CHAT_TOOL])
    assert estimated_prompt_tokens([], {"extra_body": {"tools": big_tools}}) == sent_directly(big_tools)
    assert estimated_prompt_tokens(
        big_tools, {"tools": big_tools, "extra_body": {"tools": [CHAT_TOOL]}}
    ) == sent_directly([CHAT_TOOL])
    assert estimated_prompt_tokens(big_tools, {"tools": big_tools, "extra_body": {"tools": []}}) == sent_directly([])


def test_a_failed_request_with_a_self_referencing_tool_schema_keeps_its_message_estimate():
    endless_schema: Final[dict[str, object]] = {"type": "object"}
    endless_schema["properties"] = {"child": endless_schema}
    endless_tool: Final = {"type": "function", "function": {"name": "lookup", "parameters": endless_schema}}

    assert _failure_prompt_tokens(
        "acompletion", ONE_USER_MESSAGE, dispatched_tools=[endless_tool], requested_tools=[]
    ) >= _failure_prompt_tokens("acompletion", ONE_USER_MESSAGE, dispatched_tools=[], requested_tools=[])


def _schema_nested(levels: int) -> dict[str, object]:
    leaf: Final[dict[str, object]] = {"type": "string", "description": TOOL_DESCRIPTION}
    return leaf if levels == 0 else {"type": "object", "properties": {"child": _schema_nested(levels - 1)}}


def test_a_failed_request_estimates_a_deep_or_huge_tool_schema_from_its_text_length():
    def tool_tokens(*tools: dict[str, object]) -> int:
        return _failure_prompt_tokens(
            "acompletion", ONE_USER_MESSAGE, dispatched_tools=list(tools), requested_tools=[]
        ) - _failure_prompt_tokens("acompletion", ONE_USER_MESSAGE, dispatched_tools=[], requested_tools=[])

    def tool_with(parameters: dict[str, object]) -> dict[str, object]:
        return {"type": "function", "function": {"name": "lookup", "parameters": parameters}}

    deep_tool: Final = tool_with(_schema_nested(300))
    huge_description: Final = "a" * 2_000_000
    assert 0 < tool_tokens(deep_tool) < 300
    assert tool_tokens(CHAT_TOOL, deep_tool) - tool_tokens(CHAT_TOOL) == tool_tokens(deep_tool)
    assert (
        len(huge_description) // 8
        < tool_tokens(tool_with({"type": "object", "description": huge_description}))
        < len(huge_description)
    )
    long_enum: Final = list(range(1_000_000, 1_150_000))
    assert len(long_enum) < tool_tokens(tool_with({"type": "integer", "enum": long_enum})) < 2 * len(long_enum) + 1000


def test_a_deep_tool_schema_adds_no_tokens_when_token_counting_is_disabled(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy.utils import count_request_input_tokens

    monkeypatch.setattr(litellm, "disable_token_counter", True)
    deep_tool: Final = {"type": "function", "function": {"name": "lookup", "parameters": _schema_nested(300)}}
    assert count_request_input_tokens(FAILURE_USAGE_MODEL, ONE_USER_MESSAGE, None, tools=[deep_tool]) == 0


def test_a_timed_out_request_on_an_unmapped_model_keeps_its_row_at_zero_cost():
    from litellm.proxy.utils import _failure_usage_to_lift

    lifted = _failure_usage_to_lift(
        model_call_details={
            "call_type": "acompletion",
            "model": "my-unmapped-model",
            "custom_llm_provider": "openai",
            "messages": ONE_USER_MESSAGE,
        },
        request_body={},
        dispatched=True,
        provider_billed=True,
    )

    assert lifted is not None
    usage, response_cost = lifted
    assert usage.prompt_tokens > 0
    assert response_cost == 0.0


def test_a_timed_out_request_is_priced_at_the_rate_the_router_registered_for_the_deployment(monkeypatch):
    """Router._create_deployment registers a deployment's own ``input_cost_per_token`` under its
    ``model_info.id``; the failure row prices with that entry through the same
    ``deployment_pricing_model_info`` the success path uses."""
    from litellm.proxy.utils import _failure_usage_to_lift

    monkeypatch.setitem(
        litellm.model_cost,
        "dep-lit145",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 0.25, "output_cost_per_token": 1.0},
    )

    lifted = _failure_usage_to_lift(
        model_call_details={
            "call_type": "acompletion",
            "model": FAILURE_USAGE_MODEL,
            "messages": ONE_USER_MESSAGE,
        },
        request_body={},
        dispatched=True,
        provider_billed=True,
        deployment_id="dep-lit145",
    )

    assert lifted is not None
    usage, response_cost = lifted
    assert usage.prompt_tokens > 0
    assert response_cost == pytest.approx(usage.prompt_tokens * 0.25)


@pytest.mark.parametrize(("prompt_tokens", "expected_rate"), [(1_000, 1e-7), (250_000, 5e-7)])
def test_a_timed_out_request_is_priced_at_the_deployments_long_context_tier(monkeypatch, prompt_tokens, expected_rate):
    """A deployment that declares ``input_cost_per_token_above_200k_tokens`` next to its standard rate
    bills a 250k-token prompt at the tier on the success path; the failure row must not flatten it to
    the standard rate."""
    from litellm.proxy.utils import _estimated_input_cost

    monkeypatch.setitem(
        litellm.model_cost,
        "dep-lit-f9-tiered",
        {
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": 1e-7,
            "input_cost_per_token_above_200k_tokens": 5e-7,
            "output_cost_per_token": 4e-7,
        },
    )

    response_cost = _estimated_input_cost(
        model_call_details={"model": FAILURE_USAGE_MODEL, "custom_llm_provider": "openai"},
        prompt_tokens=prompt_tokens,
        deployment_id="dep-lit-f9-tiered",
        base_model=None,
    )

    assert response_cost == pytest.approx(prompt_tokens * expected_rate)


PER_QUERY_RERANK_MODEL: Final = "cohere/rerank-v3.5"


def _rerank_router_deployment(
    monkeypatch: pytest.MonkeyPatch,
    deployment_id: str,
    extra_litellm_params: Mapping[str, object],
    registered_provider: str | None = None,
) -> None:
    provider_info: Final = {"litellm_provider": registered_provider} if registered_provider else {}
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "team-rerank",
                "litellm_params": {"model": PER_QUERY_RERANK_MODEL, "api_key": "fake", **extra_litellm_params},
                "model_info": {"id": deployment_id, **provider_info},
            }
        ]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)


def _rerank_failure_input_cost(deployment_id: str) -> float:
    from litellm.proxy.utils import _estimated_input_cost

    return _estimated_input_cost(
        model_call_details={"model": "team-rerank", "custom_llm_provider": "cohere", "call_type": "arerank"},
        prompt_tokens=40,
        deployment_id=deployment_id,
        base_model=None,
    )


def test_a_failed_rerank_on_a_per_query_model_bills_the_one_query_at_the_cost_map_rate(monkeypatch):
    _rerank_router_deployment(monkeypatch, "dep-rerank-cost-map", {})
    published_rate: Final = litellm.get_model_info(model=PER_QUERY_RERANK_MODEL)["input_cost_per_query"]

    assert published_rate
    assert _rerank_failure_input_cost("dep-rerank-cost-map") == pytest.approx(published_rate)


def test_a_failed_rerank_bills_the_per_query_rate_its_deployment_declares(monkeypatch):
    _rerank_router_deployment(monkeypatch, "dep-rerank-own-query-rate", {"input_cost_per_query": 0.5})

    assert _rerank_failure_input_cost("dep-rerank-own-query-rate") == pytest.approx(0.5)


def test_a_failed_rerank_on_a_deployment_priced_per_token_bills_the_estimated_tokens(monkeypatch):
    _rerank_router_deployment(monkeypatch, "dep-rerank-own-token-rate", {"input_cost_per_token": 0.001})

    assert _rerank_failure_input_cost("dep-rerank-own-token-rate") == pytest.approx(40 * 0.001)


def test_a_failed_rerank_after_a_fallback_bills_the_fallback_deployments_per_query_rate(monkeypatch):
    from litellm.proxy.utils import _estimated_input_cost

    _rerank_router_deployment(monkeypatch, "dep-rerank-fallback", {})
    published_rate: Final = litellm.get_model_info(model=PER_QUERY_RERANK_MODEL)["input_cost_per_query"]
    fallback_metadata: Final = {"model_group": "team-rerank", "original_model_group": "rerank-primary"}

    cost: Final = _estimated_input_cost(
        model_call_details={
            "model": "rerank-primary",
            "call_type": "arerank",
            "litellm_params": {"metadata": fallback_metadata},
        },
        prompt_tokens=40,
        deployment_id="dep-rerank-fallback",
        base_model=None,
    )

    assert published_rate
    assert cost == pytest.approx(published_rate)


def test_a_timed_out_rerank_bills_the_per_query_rate_of_the_provider_its_attempt_logged(monkeypatch):
    from litellm.proxy.utils import _estimated_input_cost

    monkeypatch.setitem(
        litellm.model_cost,
        "azure_ai/attempt-run-rerank",
        {"litellm_provider": "azure_ai", "mode": "rerank", "input_cost_per_query": 0.5},
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "azure-rerank",
                "litellm_params": {"model": "azure_ai/attempt-run-rerank", "api_key": "fake"},
                "model_info": {"id": "dep-azure-rerank"},
            }
        ]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)

    cost: Final = _estimated_input_cost(
        model_call_details={
            "model": "attempt-run-rerank",
            "custom_llm_provider": "azure_ai",
            "call_type": "arerank",
            "litellm_params": {"metadata": {"model_group": "azure-rerank"}},
        },
        prompt_tokens=40,
        deployment_id="dep-azure-rerank",
        base_model=None,
    )

    assert cost == pytest.approx(0.5)


def test_a_failed_rerank_bills_its_deployments_per_query_rate_when_the_id_is_another_providers_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider

    monkeypatch.setattr(litellm, "anthropic_models", {*litellm.anthropic_models, "pinned-anthropic-rerank"})
    assert get_llm_provider("pinned-anthropic-rerank")[1] == "anthropic", "the id alone must read as an anthropic model"
    _rerank_router_deployment(monkeypatch, "pinned-anthropic-rerank", {"input_cost_per_query": 0.5}, "cohere")

    assert _rerank_failure_input_cost("pinned-anthropic-rerank") == pytest.approx(0.5)


def _azure_ai_alias_failure_input_cost(
    monkeypatch: pytest.MonkeyPatch,
    call_type: str,
    base_model: str | None,
    prompt_tokens: int,
    logged_model: str,
    deployment_model: str = "azure_ai/custom-deployment-alias",
    custom_llm_provider: str = "azure_ai",
) -> float:
    from litellm.proxy.utils import _estimated_input_cost

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "azure-ai-alias",
                "litellm_params": {
                    "model": deployment_model,
                    "api_base": "https://example.services.ai.azure.com",
                    "api_key": "fake",
                },
                "model_info": {"id": "dep-azure-ai-alias", "base_model": base_model},
            }
        ]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    return _estimated_input_cost(
        model_call_details={
            "model": logged_model,
            "custom_llm_provider": custom_llm_provider,
            "call_type": call_type,
            "litellm_params": {"metadata": {"model_group": "azure-ai-alias"}},
        },
        prompt_tokens=prompt_tokens,
        deployment_id="dep-azure-ai-alias",
        base_model=base_model,
    )


@pytest.mark.parametrize("call_type", ["arerank", "rerank"])
@pytest.mark.parametrize(
    "logged_model",
    [
        pytest.param("azure-ai-alias", id="cancel-logs-the-model-group"),
        pytest.param("custom-deployment-alias", id="timeout-logs-the-attempts-model"),
    ],
)
def test_a_failed_rerank_bills_the_per_query_rate_of_a_base_model_another_provider_publishes(
    monkeypatch: pytest.MonkeyPatch, call_type: str, logged_model: str
) -> None:
    published_rate: Final = litellm.get_model_info(model=PER_QUERY_RERANK_MODEL)["input_cost_per_query"]

    cost: Final = _azure_ai_alias_failure_input_cost(
        monkeypatch, call_type, PER_QUERY_RERANK_MODEL, 4_730, logged_model
    )

    assert published_rate
    assert cost == pytest.approx(published_rate)


def test_a_failed_chat_bills_the_token_rate_of_a_base_model_another_provider_publishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_model: Final = "xai/grok-4.7"
    published_input_cost, _ = litellm.cost_per_token(model=base_model, prompt_tokens=36)

    cost: Final = _azure_ai_alias_failure_input_cost(monkeypatch, "acompletion", base_model, 36, "azure-ai-alias")

    assert published_input_cost > 0
    assert cost == pytest.approx(published_input_cost)


def test_a_failed_chat_keeps_the_deployment_providers_rate_for_a_base_model_both_providers_price(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_model: Final = "host-and-owner-priced-chat"
    monkeypatch.setitem(
        litellm.model_cost,
        f"azure_ai/{base_model}",
        {"litellm_provider": "azure_ai", "mode": "chat", "input_cost_per_token": 0.25, "output_cost_per_token": 1.0},
    )
    monkeypatch.setitem(
        litellm.model_cost,
        base_model,
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 1.0, "output_cost_per_token": 1.0},
    )
    finished_cost: Final = litellm.completion_cost(
        completion_response=litellm.ModelResponse(
            usage=litellm.Usage(prompt_tokens=1_000, completion_tokens=0, total_tokens=1_000)
        ),
        model="azure_ai/custom-deployment-alias",
        custom_llm_provider="azure_ai",
        base_model=base_model,
    )

    cost: Final = _azure_ai_alias_failure_input_cost(monkeypatch, "acompletion", base_model, 1_000, "azure-ai-alias")

    assert cost == pytest.approx(finished_cost)
    assert cost == pytest.approx(1_000 * 0.25)


@pytest.mark.parametrize(
    "deployment_provider, server_env, server_base",
    [
        ("ollama", "OLLAMA_API_BASE", "http://ollama.invalid"),
        ("ollama_chat", "OLLAMA_API_BASE", "http://ollama.invalid"),
        ("lemonade", "LEMONADE_API_BASE", "http://lemonade.invalid/api/v1"),
    ],
)
def test_a_failure_on_a_deployment_whose_provider_serves_model_info_bills_the_base_model_without_asking_that_server(
    monkeypatch: pytest.MonkeyPatch, deployment_provider: str, server_env: str, server_base: str
) -> None:
    import respx

    monkeypatch.setenv(server_env, server_base)
    monkeypatch.setitem(
        litellm.model_cost,
        "failure-pricing-probe-sol",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 2e-06, "output_cost_per_token": 8e-06},
    )
    base_model: Final = "openai/failure-pricing-probe-sol"

    with respx.mock(assert_all_called=False) as server:
        model_info_lookup: Final = server.route(url__startswith=server_base).respond(404, json={"error": "not found"})
        cost: Final = _azure_ai_alias_failure_input_cost(
            monkeypatch,
            "acompletion",
            base_model,
            36,
            "azure-ai-alias",
            deployment_model=f"{deployment_provider}/failure-pricing-probe",
            custom_llm_provider=deployment_provider,
        )

    assert not model_info_lookup.called
    assert cost == pytest.approx(36 * litellm.model_cost["failure-pricing-probe-sol"]["input_cost_per_token"])


@pytest.mark.parametrize("call_type", ["acompletion", "arerank"])
def test_a_failure_on_a_base_model_whose_provider_serves_model_info_sends_that_server_no_request(
    monkeypatch: pytest.MonkeyPatch, call_type: str
) -> None:
    import respx

    monkeypatch.setenv("LEMONADE_API_BASE", "http://lemonade.invalid/api/v1")
    base_model: Final = f"lemonade/failure-pricing-probe-{call_type}"

    with respx.mock(assert_all_called=False) as lemonade:
        model_info_lookup: Final = lemonade.route(url__startswith="http://lemonade.invalid/").respond(
            200, json={"id": base_model.removeprefix("lemonade/"), "max_input_tokens": 8_192}
        )
        _azure_ai_alias_failure_input_cost(monkeypatch, call_type, base_model, 36, "azure-ai-alias")

    assert not model_info_lookup.called


@pytest.mark.parametrize(
    "deployment_model, base_model, logged_model",
    [
        pytest.param("azure_ai/rerank-v3.5", None, "azure-ai-alias", id="cancel-no-base-model"),
        pytest.param("azure_ai/rerank-v3.5", None, "rerank-v3.5", id="timeout-no-base-model"),
        pytest.param("azure_ai/custom-deployment-alias", PER_QUERY_RERANK_MODEL, "azure-ai-alias", id="base-model"),
    ],
)
def test_a_failed_rerank_bills_what_a_finished_one_query_rerank_on_the_same_deployment_costs(
    monkeypatch: pytest.MonkeyPatch, deployment_model: str, base_model: str | None, logged_model: str
) -> None:
    from litellm.types.rerank import RerankResponse

    finished_cost: Final = litellm.completion_cost(
        completion_response=RerankResponse(id="rerank", results=[], meta={"billed_units": {"search_units": 1}}),
        model=deployment_model,
        custom_llm_provider="azure_ai",
        call_type="arerank",
        base_model=base_model,
    )

    cost: Final = _azure_ai_alias_failure_input_cost(
        monkeypatch, "arerank", base_model, 4_730, logged_model, deployment_model
    )

    assert cost == pytest.approx(finished_cost)


COST_MAP_CHAT_MODEL: Final = f"openai/{FAILURE_USAGE_MODEL}"


@pytest.mark.parametrize(
    "model_name, litellm_params, model_group, logged_model",
    [
        ("team-chat", {"model": COST_MAP_CHAT_MODEL}, "team-chat", "team-chat"),
        ("team-chat", {"model": COST_MAP_CHAT_MODEL, "output_cost_per_token": 1.0}, "team-chat", "team-chat"),
        ("team-*", {"model": "openai/*"}, f"team-{FAILURE_USAGE_MODEL}", f"team-{FAILURE_USAGE_MODEL}"),
        (
            "openai/team-*",
            {"model": "openai/*"},
            f"openai/team-{FAILURE_USAGE_MODEL}",
            f"openai/team-{FAILURE_USAGE_MODEL}",
        ),
        ("*", {"model": "openai/*"}, FAILURE_USAGE_MODEL, COST_MAP_CHAT_MODEL),
        ("team-*", {"model": "openai/*"}, f"team-{FAILURE_USAGE_MODEL}", FAILURE_USAGE_MODEL),
    ],
)
def test_a_failure_on_a_cost_map_priced_deployment_bills_the_model_the_deployment_sent(
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    litellm_params: Mapping[str, object],
    model_group: str,
    logged_model: str,
) -> None:
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _failure_fields_to_lift

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": model_name,
                "litellm_params": {**litellm_params, "api_key": "fake"},
                "model_info": {"id": "dep-chat-cost-map"},
            }
        ]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    logging_obj: Final = _dispatched_failure_logging_obj(
        logged_model,
        get_litellm_params(metadata={"model_group": model_group, "model_info": {"id": "dep-chat-cost-map"}}),
    )

    lifted: Final = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)

    expected_cost, _ = litellm.cost_per_token(
        model=COST_MAP_CHAT_MODEL, prompt_tokens=lifted["combined_usage_object"].prompt_tokens
    )
    assert expected_cost > 0
    assert lifted["response_cost"] == pytest.approx(expected_cost)


@pytest.mark.parametrize("metadata_key", ["metadata", "litellm_metadata"])
def test_a_failure_after_a_fallback_bills_the_deployment_the_fallback_group_routed_to(
    monkeypatch: pytest.MonkeyPatch, metadata_key: str
) -> None:
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _failure_fields_to_lift

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "chat-fallback",
                "litellm_params": {"model": COST_MAP_CHAT_MODEL, "api_key": "fake"},
                "model_info": {"id": "dep-chat-fallback"},
            }
        ]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    fallback_metadata: Final = {
        "model_group": "chat-fallback",
        "original_model_group": "chat-primary",
        "model_info": {"id": "dep-chat-fallback"},
    }
    logging_obj: Final = _dispatched_failure_logging_obj(
        "chat-primary", get_litellm_params(**{metadata_key: fallback_metadata})
    )

    lifted: Final = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)

    expected_cost, _ = litellm.cost_per_token(
        model=COST_MAP_CHAT_MODEL, prompt_tokens=lifted["combined_usage_object"].prompt_tokens
    )
    assert expected_cost > 0
    assert lifted["response_cost"] == pytest.approx(expected_cost)


def test_a_failure_bills_the_cost_map_rate_under_the_provider_its_deployment_declares(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _failure_fields_to_lift

    monkeypatch.setitem(
        litellm.model_cost,
        "mistral/declared-provider-chat",
        {"litellm_provider": "mistral", "mode": "chat", "input_cost_per_token": 0.25, "output_cost_per_token": 1.0},
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "team-chat",
                "litellm_params": {
                    "model": "declared-provider-chat",
                    "custom_llm_provider": "mistral",
                    "api_key": "fake",
                },
                "model_info": {"id": "dep-declared-provider"},
            }
        ]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    logging_obj: Final = _dispatched_failure_logging_obj(
        "team-chat", get_litellm_params(metadata={"model_info": {"id": "dep-declared-provider"}})
    )

    lifted: Final = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)

    assert lifted["response_cost"] == pytest.approx(lifted["combined_usage_object"].prompt_tokens * 0.25)


@pytest.mark.parametrize(
    ("model_name", "deployment_model", "logged_model", "model_group"),
    [
        ("team-chat", "pricing-provider-chat", "team-chat", None),
        ("team-chat", "openai/pricing-provider-chat", "team-chat", None),
        ("*", "openai/*", "pricing-provider-chat", "pricing-provider-chat"),
        ("*", "openai/*", "pricing-provider-chat", "another-group"),
        ("team-chat", "openai/pricing-provider-chat", "openai/pricing-provider-chat", "team-chat"),
    ],
)
def test_a_failure_bills_the_cost_map_rate_of_the_deployments_pricing_provider(
    monkeypatch: pytest.MonkeyPatch, model_name: str, deployment_model: str, logged_model: str, model_group: str | None
) -> None:
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _failure_fields_to_lift

    monkeypatch.setitem(
        litellm.model_cost,
        "baseten/pricing-provider-chat",
        {"litellm_provider": "baseten", "mode": "chat", "input_cost_per_token": 0.25, "output_cost_per_token": 1.0},
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": model_name,
                "litellm_params": {
                    "model": deployment_model,
                    "custom_llm_provider": "openai",
                    "api_base": "https://inference.baseten.co/v1",
                    "api_key": "fake",
                },
                "model_info": {"id": "dep-pricing-provider", "pricing_provider": "baseten"},
            }
        ]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    model_info: Final = {"id": "dep-pricing-provider", "pricing_provider": "baseten"}
    logging_obj: Final = _dispatched_failure_logging_obj(
        logged_model,
        get_litellm_params(
            metadata={"model_info": model_info, **({"model_group": model_group} if model_group is not None else {})}
        ),
    )
    logging_obj.model_call_details["custom_llm_provider"] = "openai"

    lifted: Final = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)

    assert lifted["response_cost"] == pytest.approx(lifted["combined_usage_object"].prompt_tokens * 0.25)


@pytest.mark.parametrize("model_group", ["team-chat", "api-base-provider-chat"])
def test_a_failure_bills_the_cost_map_rate_under_the_provider_its_deployment_api_base_resolves(
    monkeypatch: pytest.MonkeyPatch, model_group: str
) -> None:
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _failure_fields_to_lift

    monkeypatch.setitem(
        litellm.model_cost,
        "mistral/api-base-provider-chat",
        {"litellm_provider": "mistral", "mode": "chat", "input_cost_per_token": 0.25, "output_cost_per_token": 1.0},
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": model_group,
                "litellm_params": {
                    "model": "api-base-provider-chat",
                    "api_base": "https://api.mistral.ai/v1",
                    "api_key": "fake",
                },
                "model_info": {"id": "dep-api-base-provider"},
            }
        ]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    logging_obj: Final = _dispatched_failure_logging_obj(
        model_group, get_litellm_params(metadata={"model_info": {"id": "dep-api-base-provider"}})
    )

    lifted: Final = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)

    assert lifted["response_cost"] == pytest.approx(lifted["combined_usage_object"].prompt_tokens * 0.25)


def test_a_timed_out_attempt_on_a_catch_all_wildcard_bills_the_model_the_attempt_logged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _failure_fields_to_lift

    monkeypatch.setitem(
        litellm.model_cost,
        "bedrock/route-prefixed-chat",
        {"litellm_provider": "bedrock", "mode": "chat", "input_cost_per_token": 0.25, "output_cost_per_token": 1.0},
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "*",
                "litellm_params": {"model": "bedrock/converse/*", "aws_region_name": "us-west-2"},
                "model_info": {"id": "dep-bedrock-catch-all"},
            }
        ]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    logging_obj: Final = _dispatched_failure_logging_obj(
        "converse/route-prefixed-chat",
        get_litellm_params(
            metadata={"model_group": "route-prefixed-chat", "model_info": {"id": "dep-bedrock-catch-all"}}
        ),
    )
    logging_obj.model_call_details["custom_llm_provider"] = "bedrock"

    lifted: Final = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)

    assert lifted["response_cost"] == pytest.approx(lifted["combined_usage_object"].prompt_tokens * 0.25)


def test_a_timed_out_attempt_bills_the_model_it_ran_when_its_model_group_names_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _failure_fields_to_lift

    monkeypatch.setitem(
        litellm.model_cost,
        "openai/requested-alias-chat",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 1.0, "output_cost_per_token": 1.0},
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "openai/attempt-run-chat",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 0.25, "output_cost_per_token": 1.0},
    )
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "*",
                "litellm_params": {"model": "openai/*", "api_key": "fake"},
                "model_info": {"id": "dep-openai-catch-all"},
            }
        ]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    logging_obj: Final = _dispatched_failure_logging_obj(
        "openai/attempt-run-chat",
        get_litellm_params(
            metadata={"model_group": "openai/requested-alias-chat", "model_info": {"id": "dep-openai-catch-all"}}
        ),
    )

    lifted: Final = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)

    assert lifted["response_cost"] == pytest.approx(lifted["combined_usage_object"].prompt_tokens * 0.25)


def test_a_failure_on_a_deployment_the_cost_map_cannot_price_bills_its_model_group_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _failure_fields_to_lift

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": FAILURE_USAGE_MODEL,
                "litellm_params": {
                    "model": "azure/unpriced-deployment-name",
                    "api_key": "fake",
                    "api_base": "https://example.openai.azure.com",
                    "api_version": "2024-10-21",
                },
                "model_info": {"id": "dep-azure-custom-name"},
            }
        ]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    logging_obj: Final = _dispatched_failure_logging_obj(
        FAILURE_USAGE_MODEL,
        get_litellm_params(
            metadata={"model_group": FAILURE_USAGE_MODEL, "model_info": {"id": "dep-azure-custom-name"}}
        ),
    )

    lifted: Final = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)

    expected_cost, _ = litellm.cost_per_token(
        model=FAILURE_USAGE_MODEL, prompt_tokens=lifted["combined_usage_object"].prompt_tokens
    )
    assert expected_cost > 0
    assert lifted["response_cost"] == pytest.approx(expected_cost)


def test_a_failure_on_a_team_wildcard_bills_the_model_its_public_name_routes_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _failure_fields_to_lift

    requested: Final = f"team-{FAILURE_USAGE_MODEL}"
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "model_name_team1_7f1c",
                "litellm_params": {"model": "openai/*", "api_key": "fake"},
                "model_info": {"id": "dep-team-wildcard", "team_id": "team1", "team_public_model_name": "team-*"},
            }
        ]
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    logging_obj: Final = _dispatched_failure_logging_obj(
        requested,
        get_litellm_params(metadata={"model_group": requested, "model_info": {"id": "dep-team-wildcard"}}),
    )

    lifted: Final = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)

    expected_cost, _ = litellm.cost_per_token(
        model=COST_MAP_CHAT_MODEL, prompt_tokens=lifted["combined_usage_object"].prompt_tokens
    )
    assert expected_cost > 0
    assert lifted["response_cost"] == pytest.approx(expected_cost)


@pytest.mark.parametrize(
    "alias_target", [COST_MAP_CHAT_MODEL, {"model": COST_MAP_CHAT_MODEL, "hidden": False}], ids=["plain", "item"]
)
def test_a_failure_through_a_model_group_alias_bills_the_model_the_alias_routes_to_on_a_wildcard(
    monkeypatch: pytest.MonkeyPatch, alias_target: object
) -> None:
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _failure_fields_to_lift

    requested: Final = "wildcard-alias"
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*", "api_key": "fake"},
                "model_info": {"id": "dep-alias-wildcard"},
            }
        ],
        model_group_alias={requested: alias_target},
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", router)
    logging_obj: Final = _dispatched_failure_logging_obj(
        requested,
        get_litellm_params(
            metadata={
                "model_group": requested,
                "model_group_alias": requested,
                "model_info": {"id": "dep-alias-wildcard"},
            }
        ),
    )

    lifted: Final = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)

    expected_cost, _ = litellm.cost_per_token(
        model=COST_MAP_CHAT_MODEL, prompt_tokens=lifted["combined_usage_object"].prompt_tokens
    )
    assert expected_cost > 0
    assert lifted["response_cost"] == pytest.approx(expected_cost)


def _failed_rerank_prompt_tokens(query: str, documents: list[object]) -> int:
    from litellm.proxy.utils import _estimated_prompt_usage
    from litellm.types.utils import CallTypes

    request_body: Final = {"model": PER_QUERY_RERANK_MODEL, "query": query, "documents": documents}
    logging_obj, _ = litellm.utils.function_setup(
        original_function=CallTypes.arerank.value,
        rules_obj=litellm.utils.Rules(),
        start_time=real_datetime.datetime.now(),
        litellm_call_id="failed-rerank-estimate",
        **request_body,
    )
    usage: Final = _estimated_prompt_usage(logging_obj.model_call_details, request_body, CallTypes.arerank.value)
    assert usage is not None
    return usage.prompt_tokens


@pytest.mark.parametrize("documents", [["short"], [{"text": "short"}]])
def test_a_failed_rerank_counts_the_documents_it_sent_next_to_the_query(documents):
    longer_documents: Final = [*documents, "a much longer document " * 200]

    assert _failed_rerank_prompt_tokens("which?", documents) < _failed_rerank_prompt_tokens("which?", longer_documents)
    assert _failed_rerank_prompt_tokens("which?", []) < _failed_rerank_prompt_tokens("which?", documents)


def test_a_failed_rerank_counts_the_query_it_sent():
    assert _failed_rerank_prompt_tokens("which?", ["short"]) < _failed_rerank_prompt_tokens("which? " * 200, ["short"])


def test_every_earlier_timed_out_attempt_is_billed_at_its_own_deployment_rate(monkeypatch):
    """The router leaves one RetryAttemptRecord per failed attempt in metadata.previous_models, the
    final attempt included; the earlier Timeout ones are billed (each at the deployment that served
    it), a 429 attempt is not, and the final attempt is left to the failure row itself."""
    from litellm.proxy.utils import _billed_earlier_attempts

    monkeypatch.setitem(
        litellm.model_cost,
        "dep-lit145-b",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 0.25, "output_cost_per_token": 1.0},
    )
    usage = litellm.Usage(prompt_tokens=24, completion_tokens=0, total_tokens=24)
    public_rate, _ = litellm.cost_per_token(model=FAILURE_USAGE_MODEL, prompt_tokens=24)

    attempts = _billed_earlier_attempts(
        model_call_details={"model": FAILURE_USAGE_MODEL, "custom_llm_provider": "openai"},
        litellm_params={
            "metadata": {
                "attempted_retries": 3,
                "previous_models": (
                    {"deployment_id": "dep-lit145-a", "exception_type": "Timeout", "attempted_retries": 0},
                    {"deployment_id": "dep-lit145-b", "exception_type": "RateLimitError", "attempted_retries": 1},
                    {"deployment_id": "dep-lit145-b", "exception_type": "Timeout", "attempted_retries": 2},
                    {"deployment_id": "dep-lit145-a", "exception_type": "Timeout", "attempted_retries": 3},
                ),
            }
        },
        estimated_usage=usage,
        base_model=None,
        deployment_id="dep-lit145-a",
    )

    assert [(a.attempted_retries, a.deployment_id) for a in attempts] == [(0, "dep-lit145-a"), (2, "dep-lit145-b")]
    assert attempts[0].response_cost == pytest.approx(public_rate)
    assert attempts[0].response_cost > 0
    assert attempts[1].response_cost == pytest.approx(24 * 0.25)
    assert all(a.usage is usage for a in attempts)


def _failed_fallback_metadata() -> dict[str, object]:  # mutable-ok: the router's metadata dict
    """What the router leaves when group ``lit45-primary`` timed out twice and its fallback
    ``lit45-fallback`` then timed out twice: the client gets the primary's last error, which the
    router names as ``client_seen_attempt``, while the routing fields describe the fallback's last call."""
    return {
        "original_model_group": "lit45-primary",
        "model_group": "lit45-fallback",
        "attempted_retries": 1,
        "model_info": {"id": "dep-lit45-fallback"},
        "previous_models": (
            {
                "model_group": "lit45-primary",
                "deployment_id": "dep-lit45-primary",
                "model": "lit45-primary-model",
                "exception_type": "Timeout",
                "attempted_retries": 0,
            },
            {
                "model_group": "lit45-primary",
                "deployment_id": "dep-lit45-primary",
                "model": "lit45-primary-model",
                "exception_type": "Timeout",
                "attempted_retries": 1,
            },
            {
                "model_group": "lit45-fallback",
                "deployment_id": "dep-lit45-fallback",
                "model": "lit45-fallback-model",
                "exception_type": "Timeout",
                "attempted_retries": 0,
            },
        ),
        "failed_fallback_attempts": (
            {
                "model_group": "lit45-fallback",
                "deployment_id": "dep-lit45-fallback",
                "model": "lit45-fallback-model",
                "exception_type": "Timeout",
                "attempted_retries": 1,
            },
        ),
        "client_seen_attempt": {
            "model_group": "lit45-primary",
            "deployment_id": "dep-lit45-primary",
            "model": "lit45-primary-model",
            "exception_type": "Timeout",
            "attempted_retries": 1,
        },
    }


def test_after_a_failed_fallback_every_timed_out_call_but_the_one_the_client_saw_is_an_attempt_row():
    from litellm.proxy.utils import _billed_earlier_attempts

    attempts = _billed_earlier_attempts(
        model_call_details={"model": FAILURE_USAGE_MODEL, "custom_llm_provider": "openai"},
        litellm_params={"metadata": _failed_fallback_metadata()},
        estimated_usage=litellm.Usage(prompt_tokens=24, completion_tokens=0, total_tokens=24),
        base_model=None,
        deployment_id="dep-lit45-fallback",
    )

    assert [(a.deployment_id, a.attempted_retries) for a in attempts] == [
        ("dep-lit45-primary", 0),
        ("dep-lit45-fallback", 0),
        ("dep-lit45-fallback", 1),
    ]


def test_a_fallback_that_failed_without_timing_out_adds_no_attempt_row_for_the_call_the_client_saw():
    from litellm.proxy.utils import _billed_earlier_attempts

    metadata = _failed_fallback_metadata()
    primary_first, primary_last, _ = metadata["previous_models"]
    (fallback_last,) = metadata["failed_fallback_attempts"]

    attempts = _billed_earlier_attempts(
        model_call_details={"model": FAILURE_USAGE_MODEL, "custom_llm_provider": "openai"},
        litellm_params={
            "metadata": {
                **metadata,
                "attempted_retries": 0,
                "previous_models": (primary_first, primary_last),
                "failed_fallback_attempts": ({**fallback_last, "exception_type": "InternalServerError"},),
            }
        },
        estimated_usage=litellm.Usage(prompt_tokens=24, completion_tokens=0, total_tokens=24),
        base_model=None,
        deployment_id="dep-lit45-fallback",
    )

    assert [(a.deployment_id, a.attempted_retries) for a in attempts] == [("dep-lit45-primary", 0)]


def test_the_failure_row_after_a_failed_fallback_is_priced_at_the_deployment_the_client_saw_fail(monkeypatch):
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _failure_fields_to_lift

    for deployment_id, input_rate in (("dep-lit45-primary", 0.02), ("dep-lit45-fallback", 0.5)):
        monkeypatch.setitem(
            litellm.model_cost,
            deployment_id,
            {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": input_rate},
        )
    logging_obj = _dispatched_failure_logging_obj(
        FAILURE_USAGE_MODEL, get_litellm_params(metadata=_failed_fallback_metadata())
    )

    lifted = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)

    prompt_tokens = lifted["combined_usage_object"].prompt_tokens
    assert prompt_tokens > 0
    assert lifted["response_cost"] == pytest.approx(prompt_tokens * 0.02)
    assert [a.response_cost for a in lifted["billed_failed_attempts"]] == [
        pytest.approx(prompt_tokens * 0.02),
        pytest.approx(prompt_tokens * 0.5),
        pytest.approx(prompt_tokens * 0.5),
    ]


def _failure_row_and_attempt_rows(monkeypatch, metadata):
    """``(main row cost per prompt token, [(deployment, attempt) of each attempt row])`` for a failed
    request whose router metadata is ``metadata``, with the primary priced at 0.02 and the fallback at 0.5."""
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _failure_fields_to_lift

    for deployment_id, input_rate in (("dep-lit45-primary", 0.02), ("dep-lit45-fallback", 0.5)):
        monkeypatch.setitem(
            litellm.model_cost,
            deployment_id,
            {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": input_rate},
        )
    logging_obj = _dispatched_failure_logging_obj(FAILURE_USAGE_MODEL, get_litellm_params(metadata=metadata))
    lifted = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)
    return (
        lifted["response_cost"] / lifted["combined_usage_object"].prompt_tokens,
        [(a.deployment_id, a.attempted_retries) for a in lifted["billed_failed_attempts"]],
    )


def test_a_failure_no_attempt_raised_keeps_the_failure_row_on_the_call_that_was_running(monkeypatch):
    """A deadline that cuts a fallback call short reaches the client as no attempt's own error, so
    the router names no ``client_seen_attempt`` and the running fallback call stays the failure row."""
    metadata = {
        key: value
        for key, value in _failed_fallback_metadata().items()
        if key not in ("client_seen_attempt", "failed_fallback_attempts")
    }

    rate, attempt_rows = _failure_row_and_attempt_rows(monkeypatch, metadata)

    assert rate == pytest.approx(0.5)
    assert attempt_rows == [("dep-lit45-primary", 0), ("dep-lit45-primary", 1), ("dep-lit45-fallback", 0)]


def test_a_fallbacks_error_that_reached_the_client_makes_the_fallbacks_call_the_failure_row(monkeypatch):
    """Ordered deployments can hand the client the fallback's last error instead of the requested group's."""
    metadata = _failed_fallback_metadata()
    (fallback_last,) = metadata["failed_fallback_attempts"]

    rate, attempt_rows = _failure_row_and_attempt_rows(monkeypatch, {**metadata, "client_seen_attempt": fallback_last})

    assert rate == pytest.approx(0.5)
    assert attempt_rows == [("dep-lit45-primary", 0), ("dep-lit45-primary", 1), ("dep-lit45-fallback", 0)]


def test_a_forwarded_credential_clone_does_not_bill_its_final_timed_out_attempt_as_an_earlier_one():
    """A request carrying its own credential runs on a clone whose id the retry records carry, while
    pricing reads the configured deployment's id. The clone's final attempt is still the failure row's."""
    from litellm.proxy.utils import _billed_earlier_attempts

    usage: Final = litellm.Usage(prompt_tokens=24, completion_tokens=0, total_tokens=24)

    attempts: Final = _billed_earlier_attempts(
        model_call_details={"model": FAILURE_USAGE_MODEL, "custom_llm_provider": "openai"},
        litellm_params={
            "metadata": {
                "attempted_retries": 1,
                "model_info": {"id": "clone-of-configured", "original_model_id": "configured"},
                "previous_models": (
                    {"deployment_id": "clone-of-configured", "exception_type": "Timeout", "attempted_retries": 0},
                    {"deployment_id": "clone-of-configured", "exception_type": "Timeout", "attempted_retries": 1},
                ),
            }
        },
        estimated_usage=usage,
        base_model=None,
        deployment_id="configured",
    )

    assert [(a.attempted_retries, a.deployment_id) for a in attempts] == [(0, "clone-of-configured")]


def test_an_earlier_attempt_on_another_model_is_priced_at_that_models_rate_not_the_final_models(monkeypatch):
    """After a fallback hop the final attempt runs on another model group, so the records of the group
    that timed out first name their own deployment model (and its ``base_model`` when the deployment
    name is not in the cost map). Each is billed at that model's input rate, not at the final model's."""
    from litellm.proxy.utils import _billed_earlier_attempts

    for pricing_model, provider, input_rate in (
        ("lit145-final-model", "openai", 0.5),
        ("lit145-first-model", "openai", 0.02),
        ("azure/lit145-first-model", "azure", 0.02),
    ):
        monkeypatch.setitem(
            litellm.model_cost,
            pricing_model,
            {
                "litellm_provider": provider,
                "mode": "chat",
                "input_cost_per_token": input_rate,
                "output_cost_per_token": 1.0,
            },
        )
    usage = litellm.Usage(prompt_tokens=24, completion_tokens=0, total_tokens=24)

    attempts = _billed_earlier_attempts(
        model_call_details={"model": "openai/lit145-final-model", "custom_llm_provider": "openai"},
        litellm_params={
            "metadata": {
                "attempted_retries": 1,
                "model_info": {"id": "dep-lit145-final"},
                "previous_models": (
                    {
                        "deployment_id": "dep-lit145-first",
                        "model": "openai/lit145-first-model",
                        "base_model": None,
                        "exception_type": "Timeout",
                        "attempted_retries": 0,
                    },
                    {
                        "deployment_id": "dep-lit145-first-azure",
                        "model": "azure/lit145-first-deployment",
                        "base_model": "azure/lit145-first-model",
                        "exception_type": "Timeout",
                        "attempted_retries": 1,
                    },
                    {
                        "deployment_id": "dep-lit145-final",
                        "model": "openai/lit145-final-model",
                        "base_model": None,
                        "exception_type": "Timeout",
                        "attempted_retries": 0,
                    },
                    {
                        "deployment_id": "dep-lit145-final",
                        "model": "openai/lit145-final-model",
                        "base_model": None,
                        "exception_type": "Timeout",
                        "attempted_retries": 1,
                    },
                ),
            }
        },
        estimated_usage=usage,
        base_model=None,
        deployment_id="dep-lit145-final",
    )

    assert [(a.attempted_retries, a.deployment_id, a.response_cost) for a in attempts] == [
        (0, "dep-lit145-first", pytest.approx(24 * 0.02)),
        (1, "dep-lit145-first-azure", pytest.approx(24 * 0.02)),
        (0, "dep-lit145-final", pytest.approx(24 * 0.5)),
    ]


def test_earlier_attempts_are_priced_from_the_prompt_estimate_not_the_final_streams_recovered_usage():
    """A final attempt whose stream broke mid-flight lifts its recovered usage (prompt plus the chunks
    delivered); the earlier timed-out attempts never produced output, so they are priced from the
    input-only estimate and not from that recovered usage."""
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _estimated_prompt_usage, _failure_fields_to_lift

    logging_obj = _dispatched_failure_logging_obj(
        FAILURE_USAGE_MODEL,
        get_litellm_params(
            metadata={
                "attempted_retries": 1,
                "model_info": {"id": "dep-lit145-final"},
                "previous_models": (
                    {"deployment_id": "dep-lit145-final", "exception_type": "Timeout", "attempted_retries": 0},
                ),
            }
        ),
    )
    recovered = litellm.Usage(prompt_tokens=500, completion_tokens=40, total_tokens=540)
    logging_obj.model_call_details["combined_usage_object"] = recovered
    logging_obj.model_call_details["response_cost"] = 0.01

    lifted = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)

    estimate = _estimated_prompt_usage(logging_obj.model_call_details, {}, None)
    assert lifted["combined_usage_object"] is recovered
    assert [(a.usage.prompt_tokens, a.usage.completion_tokens) for a in lifted["billed_failed_attempts"]] == [
        (estimate.prompt_tokens, 0)
    ]
    assert estimate.prompt_tokens < recovered.prompt_tokens


def test_attempts_already_summed_into_the_final_row_are_not_lifted_again():
    """``Logging.carry_failed_attempt_usage`` moves a cut stream's usage into ``failed_attempts_usage``
    and the final row already bills every entry of it, so no earlier attempt gets a row of its own."""
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _failure_fields_to_lift

    logging_obj = _dispatched_failure_logging_obj(
        FAILURE_USAGE_MODEL,
        get_litellm_params(
            metadata={
                "attempted_retries": 1,
                "model_info": {"id": "dep-lit145-final"},
                "previous_models": (
                    {"deployment_id": "dep-lit145-final", "exception_type": "Timeout", "attempted_retries": 0},
                ),
            }
        ),
    )
    logging_obj.model_call_details["failed_attempts_usage"] = (
        (litellm.Usage(prompt_tokens=24, completion_tokens=3, total_tokens=27), 0.001),
    )

    lifted = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)

    current_only_logging_obj: Final = _dispatched_failure_logging_obj(
        FAILURE_USAGE_MODEL,
        get_litellm_params(
            metadata={
                "attempted_retries": 1,
                "model_info": {"id": "dep-lit145-final"},
                "previous_models": (
                    {"deployment_id": "dep-lit145-final", "exception_type": "Timeout", "attempted_retries": 0},
                ),
            }
        ),
    )
    current_only: Final = _failure_fields_to_lift(
        {"litellm_logging_obj": current_only_logging_obj}, provider_billed=True
    )
    current_only_usage: Final = current_only["combined_usage_object"]

    assert current_only_usage.prompt_tokens > 0
    assert lifted["combined_usage_object"].prompt_tokens == 24 + current_only_usage.prompt_tokens
    assert "billed_failed_attempts" not in lifted


def test_carry_superseded_attempt_usage_without_stashed_usage_preserves_failure_estimate() -> None:
    request_start: Final = real_datetime.datetime(2026, 1, 1)
    logging_obj: Final = Logging(
        model=FAILURE_USAGE_MODEL,
        messages=ONE_USER_MESSAGE,
        stream=False,
        call_type="acompletion",
        start_time=request_start,
        litellm_call_id="call-lit145-no-stashed-usage",
        function_id="fn-lit145-no-stashed-usage",
    )
    logging_obj.pre_call(input=ONE_USER_MESSAGE, api_key="sk-test", model=FAILURE_USAGE_MODEL)
    logging_obj.model_call_details["call_type"] = "acompletion"
    logging_obj.model_call_details["messages"] = ONE_USER_MESSAGE

    try:
        try:
            raise httpx.ReadTimeout("no bytes in time")
        except httpx.ReadTimeout as cause:
            raise litellm.Timeout("Request timed out.", model=FAILURE_USAGE_MODEL, llm_provider="openai") from cause
    except litellm.Timeout as timeout:
        logging_obj.failure_handler(
            timeout,
            traceback.format_exc(),
            request_start,
            request_start + real_datetime.timedelta(seconds=1),
        )

    assert "combined_usage_object" not in logging_obj.model_call_details
    request_data: Final = {"litellm_logging_obj": logging_obj}
    before: Final = _failure_fields_to_lift(request_data, provider_billed=True)

    carry_superseded_attempt_usage(request_data)

    after: Final = _failure_fields_to_lift(request_data, provider_billed=True)
    before_usage: Final = before.get("combined_usage_object")
    after_usage: Final = after.get("combined_usage_object")
    assert before_usage is not None
    assert after_usage is not None
    assert after_usage == before_usage
    assert before["response_cost"] > 0
    assert after["response_cost"] == before["response_cost"]


@pytest.mark.asyncio
async def test_dropped_stream_failure_attribution_reaches_terminal_spend_row() -> None:
    from litellm.exceptions import MidStreamFallbackError
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
    from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices, Usage

    request_start: Final = real_datetime.datetime(2026, 1, 1)
    model: Final = "deployment-model"
    logging_obj: Final = Logging(
        model=model,
        messages=ONE_USER_MESSAGE,
        stream=True,
        call_type="acompletion",
        start_time=request_start,
        litellm_call_id="call-lit145-attribution",
        function_id="fn-lit145-attribution",
    )
    logging_obj.update_environment_variables(
        model=model,
        user="",
        optional_params={},
        litellm_params=get_litellm_params(metadata={"model_info": {"id": "deployment-id"}}),
    )
    logging_obj.model_call_details = {
        **logging_obj.model_call_details,
        "custom_llm_provider": "openai",
        "first_api_call_start_time": request_start,
        "current_attempt_api_call_start_time": request_start,
    }
    wrapper: Final = CustomStreamWrapper(
        completion_stream=None,
        model=model,
        logging_obj=logging_obj,
        custom_llm_provider="openai",
    )
    wrapper.chunks = [
        ModelResponseStream(
            id="chatcmpl-attribution",
            created=1742056047,
            model=model,
            object="chat.completion.chunk",
            choices=[StreamingChoices(finish_reason=None, index=0, delta=Delta(content="The"))],
            usage=Usage(prompt_tokens=30, completion_tokens=1, total_tokens=31),
        )
    ]
    exception: Final = httpx.ReadError("connection dropped")

    with pytest.raises(MidStreamFallbackError):
        await wrapper._log_stream_failure_and_raise(exception)
    await wrapper.wait_for_failure_logging(timeout=10)

    request_data: Final = {"litellm_logging_obj": logging_obj}
    lifted: Final = _failure_fields_to_lift(request_data, provider_billed=True)
    terminal_kwargs: Final = {
        key: value for key, value in {**request_data, **lifted}.items() if key != "litellm_logging_obj"
    }
    row: Final = get_logging_payload(
        kwargs=terminal_kwargs,
        response_obj=exception,
        start_time=request_start,
        end_time=request_start + real_datetime.timedelta(seconds=1),
    )

    assert row["model_id"] == "deployment-id"
    assert row["custom_llm_provider"] == "openai"
    assert row["model"] == model


class _ReplaceSharedFailurePayload(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logging_obj: Logging | None = None
        self.replaced: asyncio.Event = asyncio.Event()
        self.started: asyncio.Event = asyncio.Event()
        self.release: asyncio.Event = asyncio.Event()
        self.pause_until_released: bool = False
        self.replacement_payload: object | None = None

    async def async_log_failure_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: real_datetime.datetime,
        end_time: real_datetime.datetime,
    ) -> None:
        from pydantic import TypeAdapter

        from litellm.types.utils import StandardLoggingPayload

        payload: Final = TypeAdapter(StandardLoggingPayload).validate_python(kwargs["standard_logging_object"])
        self.started.set()
        if self.pause_until_released:
            await self.release.wait()
        logging_obj: Final = self.logging_obj
        if logging_obj is None:
            return
        replacement: Final = self.replacement_payload or TypeAdapter(StandardLoggingPayload).validate_python(
            {
                **payload,
                "model_id": "newer-deployment-id",
                "custom_llm_provider": "newer-provider",
                "model": "newer-model",
            }
        )
        logging_obj.model_call_details = {
            **logging_obj.model_call_details,
            "standard_logging_object": replacement,
        }
        self.replaced.set()


class _OrderedAttemptFailureRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.attempt_a_started: asyncio.Event = asyncio.Event()
        self.attempt_b_started: asyncio.Event = asyncio.Event()
        self.release_attempt_a: asyncio.Event = asyncio.Event()
        self.release_attempt_b: asyncio.Event = asyncio.Event()

    async def async_log_failure_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: real_datetime.datetime,
        end_time: real_datetime.datetime,
    ) -> None:
        from pydantic import TypeAdapter

        from litellm.types.utils import StandardLoggingPayload

        payload: Final = TypeAdapter(StandardLoggingPayload).validate_python(kwargs["standard_logging_object"])
        if payload["model_id"] == "deployment-a":
            self.attempt_a_started.set()
            await self.release_attempt_a.wait()
            return
        if payload["model_id"] == "deployment-b":
            self.attempt_b_started.set()
            await self.release_attempt_b.wait()


class _PausedBaselineFailureRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.started: asyncio.Event = asyncio.Event()
        self.release: asyncio.Event = asyncio.Event()
        self.standard_logging_object: object | None = None

    async def async_log_failure_event(
        self,
        kwargs: Mapping[str, object],
        response_obj: object,
        start_time: real_datetime.datetime,
        end_time: real_datetime.datetime,
    ) -> None:
        self.standard_logging_object = kwargs.get("standard_logging_object")
        self.started.set()
        await self.release.wait()


@pytest.mark.asyncio
async def test_latest_dropped_attempt_publishes_its_payload_after_earlier_dispatch_finishes() -> None:
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
    from litellm.types.utils import Usage

    request_start: Final = real_datetime.datetime(2026, 1, 1)
    marker_a: Final = request_start
    marker_b: Final = request_start + real_datetime.timedelta(seconds=1)
    recorder: Final = _OrderedAttemptFailureRecorder()
    logging_obj: Final = Logging(
        model="deployment-model-a",
        messages=ONE_USER_MESSAGE,
        stream=True,
        call_type="acompletion",
        start_time=request_start,
        litellm_call_id="call-lit145-attempt-order",
        function_id="fn-lit145-attempt-order",
        dynamic_async_failure_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="deployment-model-a",
        user="",
        optional_params={},
        litellm_params=get_litellm_params(metadata={"model_info": {"id": "deployment-a"}}),
    )
    logging_obj.model_call_details = {
        **logging_obj.model_call_details,
        "custom_llm_provider": "openai",
        "first_api_call_start_time": request_start,
        "current_attempt_api_call_start_time": marker_a,
        "combined_usage_object": Usage(prompt_tokens=4, completion_tokens=1, total_tokens=5),
        "response_cost": 0.001,
    }

    attempt_a: Final = asyncio.create_task(
        logging_obj.dispatch_attempt_failure_handlers(httpx.ReadError("attempt A dropped"), "")
    )
    await asyncio.wait_for(recorder.attempt_a_started.wait(), timeout=10)

    logging_obj.carry_failed_attempt_usage()
    logging_obj.update_environment_variables(
        model="deployment-model-b",
        user="",
        optional_params={},
        litellm_params=get_litellm_params(metadata={"model_info": {"id": "deployment-b"}}),
    )
    logging_obj.model_call_details = {
        **logging_obj.model_call_details,
        "model": "deployment-model-b",
        "custom_llm_provider": "anthropic",
        "current_attempt_api_call_start_time": marker_b,
        "combined_usage_object": Usage(prompt_tokens=7, completion_tokens=2, total_tokens=9),
        "response_cost": 0.002,
    }

    attempt_b: Final = asyncio.create_task(
        logging_obj.dispatch_attempt_failure_handlers(httpx.ReadError("attempt B dropped"), "")
    )
    await asyncio.wait_for(recorder.attempt_b_started.wait(), timeout=10)
    recorder.release_attempt_a.set()
    await attempt_a
    recorder.release_attempt_b.set()
    await attempt_b

    request_data: Final = {"litellm_logging_obj": logging_obj}
    lifted: Final = _failure_fields_to_lift(request_data, provider_billed=True)
    terminal_kwargs: Final = {
        key: value for key, value in {**request_data, **lifted}.items() if key != "litellm_logging_obj"
    }
    row: Final = get_logging_payload(
        kwargs=terminal_kwargs,
        response_obj=httpx.ReadError("attempt B dropped"),
        start_time=request_start,
        end_time=request_start + real_datetime.timedelta(seconds=1),
    )

    assert row["model_id"] == "deployment-b"
    assert row["custom_llm_provider"] == "anthropic"
    assert row["model"] == "deployment-model-b"


@pytest.mark.asyncio
async def test_dropped_attempt_attribution_is_published_while_failure_callback_is_paused() -> None:
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
    from litellm.types.utils import Usage

    request_start: Final = real_datetime.datetime(2026, 1, 1)
    marker_a: Final = request_start
    failure: Final = httpx.ReadError("attempt A dropped")
    recorder: Final = _OrderedAttemptFailureRecorder()
    logging_obj: Final = Logging(
        model="deployment-model-a",
        messages=ONE_USER_MESSAGE,
        stream=True,
        call_type="acompletion",
        start_time=request_start,
        litellm_call_id="call-lit145-attempt-paused",
        function_id="fn-lit145-attempt-paused",
        dynamic_async_failure_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="deployment-model-a",
        user="",
        optional_params={},
        litellm_params=get_litellm_params(metadata={"model_info": {"id": "deployment-a"}}),
    )
    logging_obj.model_call_details = {
        **logging_obj.model_call_details,
        "custom_llm_provider": "openai",
        "first_api_call_start_time": request_start,
        "current_attempt_api_call_start_time": marker_a,
        "combined_usage_object": Usage(prompt_tokens=4, completion_tokens=1, total_tokens=5),
        "response_cost": 0.001,
    }

    attempt: Final = asyncio.create_task(logging_obj.dispatch_attempt_failure_handlers(failure, ""))
    await asyncio.wait_for(recorder.attempt_a_started.wait(), timeout=10)

    request_data: Final = {"litellm_logging_obj": logging_obj}
    lifted: Final = _failure_fields_to_lift(request_data, provider_billed=True)
    terminal_kwargs: Final = {
        key: value for key, value in {**request_data, **lifted}.items() if key != "litellm_logging_obj"
    }
    row: Final = get_logging_payload(
        kwargs=terminal_kwargs,
        response_obj=failure,
        start_time=request_start,
        end_time=request_start + real_datetime.timedelta(seconds=1),
    )

    try:
        assert row["model_id"] == "deployment-a"
        assert row["custom_llm_provider"] == "openai"
        assert row["model"] == "deployment-model-a"
        assert row["prompt_tokens"] == 4
        assert row["completion_tokens"] == 1
    finally:
        recorder.release_attempt_a.set()
        await attempt


@pytest.mark.asyncio
async def test_failed_attempt_publishes_baseline_reason_after_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pydantic import TypeAdapter

    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.hooks.autorouter_baseline_cache import AutoRouterBaselineCache, CapturedBaselineObservation
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
    from litellm.router import Router
    from litellm.types.utils import CallTypes, StandardLoggingPayload, Usage
    from tests.unit.proxy.hooks.test_autorouter_baseline_cache import _MODELS, _kwargs

    request_start: Final = real_datetime.datetime(2026, 1, 1)
    marker: Final = request_start
    model: Final = "deployment-model-a"
    router: Final = Router(model_list=_MODELS, disable_cooldowns=True)
    baseline_cache: Final = AutoRouterBaselineCache(
        None,
        router=lambda: router,
        clock=lambda: request_start.timestamp() + 10,
    )
    recorder: Final = _PausedBaselineFailureRecorder()
    logging_obj: Final = Logging(
        model=model,
        messages=ONE_USER_MESSAGE,
        stream=True,
        call_type=CallTypes.anthropic_messages.value,
        start_time=request_start,
        litellm_call_id="call-lit145-baseline-failure",
        function_id="fn-lit145-baseline-failure",
        dynamic_async_failure_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model=model,
        user="",
        optional_params={},
        litellm_params=get_litellm_params(metadata={"model_info": {"id": "deployment-a"}}),
    )
    logging_obj.model_call_details = {
        **logging_obj.model_call_details,
        "custom_llm_provider": "openai",
        "first_api_call_start_time": request_start,
        "current_attempt_api_call_start_time": marker,
        "combined_usage_object": Usage(prompt_tokens=4, completion_tokens=1, total_tokens=5),
        "response_cost": 0.001,
    }
    await baseline_cache.async_pre_call_deployment_hook(_kwargs(logging_obj), CallTypes.anthropic_messages)
    assert logging_obj.baseline_cache_context is not None

    failure: Final = httpx.ReadError("attempt A dropped")
    attempt: Final = asyncio.create_task(logging_obj.dispatch_attempt_failure_handlers(failure, ""))
    try:
        await asyncio.wait_for(recorder.started.wait(), timeout=10)
        request_data: Final = {"litellm_logging_obj": logging_obj}
        lifted: Final = _failure_fields_to_lift(request_data, provider_billed=True)
        terminal_kwargs: Final = {
            key: value for key, value in {**request_data, **lifted}.items() if key != "litellm_logging_obj"
        }
        row: Final = get_logging_payload(
            kwargs=terminal_kwargs,
            response_obj=failure,
            start_time=request_start,
            end_time=request_start + real_datetime.timedelta(seconds=1),
        )

        assert row["model_id"] == "deployment-a"
        assert row["custom_llm_provider"] == "openai"
        assert row["model"] == model
        assert row["prompt_tokens"] == 4
        assert row["completion_tokens"] == 1
        lifted_payload: Final = TypeAdapter(StandardLoggingPayload).validate_python(lifted["standard_logging_object"])
        callback_payload: Final = TypeAdapter(StandardLoggingPayload).validate_python(recorder.standard_logging_object)

        def baseline_reason(payload: StandardLoggingPayload) -> str:
            encoded: Final = payload["autorouter_baseline_observation"]
            assert isinstance(encoded, str)
            return CapturedBaselineObservation.model_validate_json(encoded).observation.reason or ""

        assert baseline_reason(lifted_payload) == "failed_request"
        assert baseline_reason(callback_payload) == "failed_request"
    finally:
        recorder.release.set()
        await attempt


@pytest.mark.asyncio
async def test_queued_stale_attempt_dispatch_does_not_publish_over_current_attempt() -> None:
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
    from litellm.types.utils import Usage

    request_start: Final = real_datetime.datetime(2026, 1, 1)
    marker_a: Final = request_start
    marker_b: Final = request_start + real_datetime.timedelta(seconds=1)
    recorder: Final = _OrderedAttemptFailureRecorder()
    logging_obj: Final = Logging(
        model="deployment-model-a",
        messages=ONE_USER_MESSAGE,
        stream=True,
        call_type="acompletion",
        start_time=request_start,
        litellm_call_id="call-lit145-stale-attempt",
        function_id="fn-lit145-stale-attempt",
        dynamic_async_failure_callbacks=[recorder],
    )
    logging_obj.update_environment_variables(
        model="deployment-model-a",
        user="",
        optional_params={},
        litellm_params=get_litellm_params(metadata={"model_info": {"id": "deployment-a"}}),
    )
    logging_obj.model_call_details = {
        **logging_obj.model_call_details,
        "custom_llm_provider": "openai",
        "first_api_call_start_time": request_start,
        "current_attempt_api_call_start_time": marker_a,
        "combined_usage_object": Usage(prompt_tokens=4, completion_tokens=1, total_tokens=5),
        "response_cost": 0.001,
    }
    failure_a: Final = httpx.ReadError("attempt A dropped")
    coro_a: Final = logging_obj.dispatch_attempt_failure_handlers(failure_a, "")

    logging_obj.carry_failed_attempt_usage()
    logging_obj.update_environment_variables(
        model="deployment-model-b",
        user="",
        optional_params={},
        litellm_params=get_litellm_params(metadata={"model_info": {"id": "deployment-b"}}),
    )
    logging_obj.model_call_details = {
        **logging_obj.model_call_details,
        "model": "deployment-model-b",
        "custom_llm_provider": "anthropic",
        "current_attempt_api_call_start_time": marker_b,
        "combined_usage_object": Usage(prompt_tokens=7, completion_tokens=2, total_tokens=9),
        "response_cost": 0.002,
    }
    failure_b: Final = httpx.ReadError("attempt B dropped")
    coro_b: Final = logging_obj.dispatch_attempt_failure_handlers(failure_b, "")

    task_a: Final = asyncio.create_task(coro_a)
    task_b: Final = asyncio.create_task(coro_b)
    try:
        await asyncio.wait_for(
            asyncio.gather(recorder.attempt_a_started.wait(), recorder.attempt_b_started.wait()),
            timeout=10,
        )
        request_data: Final = {"litellm_logging_obj": logging_obj}
        lifted: Final = _failure_fields_to_lift(request_data, provider_billed=True)
        terminal_kwargs: Final = {
            key: value for key, value in {**request_data, **lifted}.items() if key != "litellm_logging_obj"
        }
        row: Final = get_logging_payload(
            kwargs=terminal_kwargs,
            response_obj=failure_b,
            start_time=request_start,
            end_time=request_start + real_datetime.timedelta(seconds=1),
        )

        assert row["model_id"] == "deployment-b"
        assert row["custom_llm_provider"] == "anthropic"
        assert row["model"] == "deployment-model-b"
    finally:
        recorder.release_attempt_a.set()
        recorder.release_attempt_b.set()
        await asyncio.gather(task_a, task_b)


@pytest.mark.asyncio
@pytest.mark.parametrize("queued_start", [False, True], ids=["running-start", "queued-start"])
async def test_dropped_stream_failure_does_not_overwrite_newer_terminal_payload(queued_start: bool) -> None:
    from litellm.exceptions import MidStreamFallbackError
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
    from litellm.types.utils import Delta, ModelResponseStream, StandardLoggingPayload, StreamingChoices, Usage
    from pydantic import TypeAdapter

    request_start: Final = real_datetime.datetime(2026, 1, 1)
    model: Final = "deployment-model"
    recorder: Final = _ReplaceSharedFailurePayload()
    logging_obj: Final = Logging(
        model=model,
        messages=ONE_USER_MESSAGE,
        stream=True,
        call_type="acompletion",
        start_time=request_start,
        litellm_call_id="call-lit145-identity",
        function_id="fn-lit145-identity",
        dynamic_async_failure_callbacks=[recorder],
    )
    recorder.logging_obj = logging_obj
    initial_payload: Final = {
        "model_id": "older-deployment-id",
        "custom_llm_provider": "older-provider",
        "model": "older-model",
    }
    logging_obj.update_environment_variables(
        model=model,
        user="",
        optional_params={},
        litellm_params=get_litellm_params(metadata={"model_info": {"id": "deployment-id"}}),
    )
    logging_obj.model_call_details = {
        **logging_obj.model_call_details,
        "custom_llm_provider": "openai",
        "first_api_call_start_time": request_start,
        "current_attempt_api_call_start_time": request_start,
        "standard_logging_object": initial_payload,
    }

    def assert_newer_payload_attribution() -> None:
        request_data: Final = {"litellm_logging_obj": logging_obj}
        lifted: Final = _failure_fields_to_lift(request_data, provider_billed=True)
        terminal_kwargs: Final = {
            key: value for key, value in {**request_data, **lifted}.items() if key != "litellm_logging_obj"
        }
        row: Final = get_logging_payload(
            kwargs=terminal_kwargs,
            response_obj=exception,
            start_time=request_start,
            end_time=request_start + real_datetime.timedelta(seconds=1),
        )

        assert row["model_id"] == "newer-deployment-id"
        assert row["custom_llm_provider"] == "newer-provider"
        assert row["model"] == "newer-model"

    exception: Final = httpx.ReadError("connection dropped")
    if queued_start:
        dispatch: Final = logging_obj.dispatch_attempt_failure_handlers(exception, "")
        logging_obj._failure_handler_helper_fn(
            exception=httpx.ReadError("newer failure"),
            traceback_exception="",
            start_time=request_start,
            end_time=request_start + real_datetime.timedelta(seconds=1),
        )
        replacement_base: Final = logging_obj.model_call_details["standard_logging_object"]
        replacement_payload: Final = TypeAdapter(StandardLoggingPayload).validate_python(
            {
                **replacement_base,
                "model_id": "newer-deployment-id",
                "custom_llm_provider": "newer-provider",
                "model": "newer-model",
            }
        )
        recorder.pause_until_released = True
        recorder.replacement_payload = replacement_payload
        logging_obj.model_call_details = {
            **logging_obj.model_call_details,
            "standard_logging_object": replacement_payload,
        }
        assert logging_obj.model_call_details["current_attempt_api_call_start_time"] == request_start

        task: Final = asyncio.create_task(dispatch)
        try:
            await asyncio.wait_for(recorder.started.wait(), timeout=10)
            assert_newer_payload_attribution()
        finally:
            recorder.release.set()
            await task

        await asyncio.wait_for(recorder.replaced.wait(), timeout=10)
        assert_newer_payload_attribution()
        return

    wrapper: Final = CustomStreamWrapper(
        completion_stream=None,
        model=model,
        logging_obj=logging_obj,
        custom_llm_provider="openai",
    )
    wrapper.chunks = [
        ModelResponseStream(
            id="chatcmpl-identity",
            created=1742056047,
            model=model,
            object="chat.completion.chunk",
            choices=[StreamingChoices(finish_reason=None, index=0, delta=Delta(content="The"))],
            usage=Usage(prompt_tokens=30, completion_tokens=1, total_tokens=31),
        )
    ]

    with pytest.raises(MidStreamFallbackError):
        await wrapper._log_stream_failure_and_raise(exception)
    await wrapper.wait_for_failure_logging(timeout=10)
    await asyncio.wait_for(recorder.replaced.wait(), timeout=10)
    assert_newer_payload_attribution()


def test_a_timed_out_attempt_from_the_group_a_fallback_left_is_still_billed():
    """After a fallback hop the router restarts ``attempted_retries`` at 0 for the new model group and
    re-logs the attempt that exhausted the previous group, so the final attempt (dep-b, retry 1) must be
    told from the previous group's attempt with the same count (dep-a, retry 1), and the re-logged
    record must bill once."""
    from litellm.proxy.utils import _billed_earlier_attempts

    usage = litellm.Usage(prompt_tokens=24, completion_tokens=0, total_tokens=24)

    attempts = _billed_earlier_attempts(
        model_call_details={"model": FAILURE_USAGE_MODEL, "custom_llm_provider": "openai"},
        litellm_params={
            "metadata": {
                "attempted_retries": 1,
                "model_info": {"id": "dep-lit145-b"},
                "previous_models": (
                    {"deployment_id": "dep-lit145-a", "exception_type": "Timeout", "attempted_retries": 0},
                    {"deployment_id": "dep-lit145-a", "exception_type": "Timeout", "attempted_retries": 1},
                    {"deployment_id": "dep-lit145-a", "exception_type": "Timeout", "attempted_retries": 1},
                    {"deployment_id": "dep-lit145-b", "exception_type": "Timeout", "attempted_retries": 0},
                    {"deployment_id": "dep-lit145-b", "exception_type": "Timeout", "attempted_retries": 1},
                ),
            }
        },
        estimated_usage=usage,
        base_model=None,
        deployment_id="dep-lit145-b",
    )

    assert [(a.attempted_retries, a.deployment_id) for a in attempts] == [
        (0, "dep-lit145-a"),
        (1, "dep-lit145-a"),
        (0, "dep-lit145-b"),
    ]
    assert all(a.response_cost > 0 for a in attempts)


def _dispatched_failure_logging_obj(model: str, litellm_params: dict) -> object:
    """A Logging object as the failure hook sees it: litellm_params in the real get_litellm_params()
    shape (every key present, ``litellm_metadata`` None on chat completions) and a first-handoff
    instant, so the lift treats the request as dispatched."""
    from litellm.litellm_core_utils.litellm_logging import Logging

    logging_obj = Logging(
        model=model,
        messages=ONE_USER_MESSAGE,
        stream=False,
        call_type="acompletion",
        start_time=real_datetime.datetime.now(),
        litellm_call_id="call-lit145",
        function_id="fn-lit145",
    )
    logging_obj.update_environment_variables(model=model, user="", optional_params={}, litellm_params=litellm_params)
    logging_obj.model_call_details["first_api_call_start_time"] = real_datetime.datetime.now()
    logging_obj.model_call_details["messages"] = ONE_USER_MESSAGE
    logging_obj.model_call_details["call_type"] = "acompletion"
    return logging_obj


def test_the_deployment_rate_is_found_on_the_logging_objects_real_litellm_params(monkeypatch):
    """``get_litellm_params()`` always carries a ``litellm_metadata`` key (None on chat
    completions) next to the router-stamped ``metadata.model_info.id``; the failure row must
    still price at the deployment's own rate, like ``Logging.get_router_model_id`` on the
    success path."""
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _failure_fields_to_lift

    monkeypatch.setitem(
        litellm.model_cost,
        "dep-lit145-real-shape",
        {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 0.25, "output_cost_per_token": 0.25},
    )
    litellm_params = get_litellm_params(metadata={"model_info": {"id": "dep-lit145-real-shape"}})
    assert "litellm_metadata" in litellm_params and litellm_params["litellm_metadata"] is None
    logging_obj = _dispatched_failure_logging_obj(FAILURE_USAGE_MODEL, litellm_params)

    lifted = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)

    assert lifted["response_cost"] == pytest.approx(lifted["combined_usage_object"].prompt_tokens * 0.25)


def test_an_azure_deployment_is_priced_at_its_base_model_like_the_success_path():
    """An Azure deployment name is not in the cost map; the success path prices it through
    ``model_info.base_model`` (``get_base_model_from_metadata``) and so must the failure row."""
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _failure_fields_to_lift

    logging_obj = _dispatched_failure_logging_obj(
        "azure/lit145-not-in-cost-map",
        get_litellm_params(metadata={"model_info": {"base_model": "azure/gpt-4.1"}}),
    )
    logging_obj.model_call_details["custom_llm_provider"] = "azure"

    lifted = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)

    expected_cost, _ = litellm.cost_per_token(
        model="azure/gpt-4.1", prompt_tokens=lifted["combined_usage_object"].prompt_tokens
    )
    assert expected_cost > 0
    assert lifted["response_cost"] == pytest.approx(expected_cost)


def test_an_unmapped_base_model_falls_back_to_the_deployment_model_like_the_success_path():
    """``completion_cost`` tries ``base_model`` first and then the deployment model, so a
    ``model_info.base_model`` the cost map does not know still prices a success row at the
    deployment model's rate. The failure row must land on the same number instead of $0."""
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _failure_fields_to_lift

    logging_obj = _dispatched_failure_logging_obj(
        FAILURE_USAGE_MODEL,
        get_litellm_params(metadata={"model_info": {"base_model": "not-in-the-cost-map"}}),
    )
    logging_obj.model_call_details["custom_llm_provider"] = "openai"

    lifted = _failure_fields_to_lift({"litellm_logging_obj": logging_obj}, provider_billed=True)

    prompt_tokens = lifted["combined_usage_object"].prompt_tokens
    success_cost = litellm.completion_cost(
        completion_response=ModelResponse(
            model=FAILURE_USAGE_MODEL, usage=Usage(prompt_tokens=prompt_tokens, completion_tokens=0)
        ),
        model=FAILURE_USAGE_MODEL,
        custom_llm_provider="openai",
        base_model="not-in-the-cost-map",
    )
    assert success_cost > 0
    assert lifted["response_cost"] == pytest.approx(success_cost)


def test_a_litellm_params_key_in_the_request_body_cannot_zero_the_timeout_price():
    """``model_call_details`` is flattened with the request's optional_params, so a body key
    named ``litellm_params`` can land there; the deployment rate must come from the logging
    object's own ``litellm_params`` instead."""
    from litellm.proxy.utils import _failure_usage_to_lift

    lifted = _failure_usage_to_lift(
        model_call_details={
            "call_type": "acompletion",
            "model": FAILURE_USAGE_MODEL,
            "messages": ONE_USER_MESSAGE,
            "litellm_params": {"input_cost_per_token": 0},
        },
        request_body={},
        dispatched=True,
        provider_billed=True,
        deployment_id=None,
    )

    assert lifted is not None
    usage, response_cost = lifted
    expected_cost, _ = litellm.cost_per_token(model=FAILURE_USAGE_MODEL, prompt_tokens=usage.prompt_tokens)
    assert response_cost == pytest.approx(expected_cost)
    assert response_cost > 0


@pytest.mark.parametrize(
    ("call_type", "provider_billed", "adds_an_estimate"),
    (
        pytest.param("aimage_generation", False, False, id="unbilled_image"),
        pytest.param("aimage_edit", False, False, id="unbilled_edit"),
        pytest.param("aimage_generation", True, True, id="provider_billed_image"),
        pytest.param("acompletion", False, True, id="chat"),
    ),
)
def test_failed_image_attempt_after_a_billed_one_adds_no_estimated_tokens(
    call_type: str, provider_billed: bool, adds_an_estimate: bool
) -> None:
    from litellm.proxy.utils import _failure_usage_to_lift

    lifted: Final = _failure_usage_to_lift(
        model_call_details={
            "call_type": call_type,
            "model": FAILURE_USAGE_MODEL,
            "messages": ONE_USER_MESSAGE,
            "prompt": "draw a tree",
            "failed_attempts_usage": ((Usage(prompt_tokens=777, completion_tokens=333, total_tokens=1110), 0.5),),
        },
        request_body={},
        dispatched=True,
        provider_billed=provider_billed,
    )

    assert lifted is not None
    usage, _ = lifted
    assert isinstance(usage, Usage)
    assert usage.completion_tokens == 333
    assert (usage.prompt_tokens > 777) is adds_an_estimate


def test_a_request_that_timed_out_at_a_provider_bills_its_input_at_the_input_rate():
    from litellm.proxy.utils import _failure_usage_to_lift

    lifted = _failure_usage_to_lift(
        model_call_details={
            "call_type": "acompletion",
            "model": FAILURE_USAGE_MODEL,
            "messages": ONE_USER_MESSAGE,
        },
        request_body={},
        dispatched=True,
        provider_billed=True,
    )

    assert lifted is not None
    usage, response_cost = lifted
    assert usage.prompt_tokens > 0
    assert usage.completion_tokens == 0
    expected_input_cost, _ = litellm.cost_per_token(model=FAILURE_USAGE_MODEL, prompt_tokens=usage.prompt_tokens)
    assert expected_input_cost > 0
    assert response_cost == pytest.approx(expected_input_cost)


COMPACTION_INSTRUCTIONS = {"role": "system", "content": "answer briefly"}
COMPACTED_HISTORY = [
    {"role": "user", "content": "a long turn " * 200},
    {"role": "assistant", "content": "a long reply " * 200},
]
COMPACTION_ITEM = {
    "type": "compaction",
    "encrypted_content": json.dumps({"type": "compaction", "content": "the cat is named Biscuit"}),
}
TURN_AFTER_COMPACTION = {"role": "user", "content": "what is the cat's name?"}


def _failed_call_prompt_tokens(call_type, dispatched_call_type, request_input):
    from litellm.proxy.utils import _failure_usage_to_lift

    lifted = _failure_usage_to_lift(
        model_call_details={"call_type": call_type, "model": FAILURE_USAGE_MODEL, "messages": request_input},
        request_body={},
        dispatched=True,
        dispatched_call_type=dispatched_call_type,
    )
    assert lifted is not None
    return lifted[0].prompt_tokens


@pytest.mark.parametrize(
    "call_type, dispatched_call_type",
    [
        ("acompletion", "acompletion"),
        ("aanthropic_messages", "anthropic_messages"),
        ("responses", "acompletion"),
    ],
)
def test_a_failed_call_off_the_responses_route_counts_the_history_before_a_compaction_typed_message(
    call_type, dispatched_call_type
):
    def prompt_tokens(request_input):
        return _failed_call_prompt_tokens(call_type, dispatched_call_type, request_input)

    sent = prompt_tokens([COMPACTION_INSTRUCTIONS, *COMPACTED_HISTORY, COMPACTION_ITEM, TURN_AFTER_COMPACTION])

    assert sent > prompt_tokens([COMPACTION_INSTRUCTIONS, COMPACTION_ITEM, TURN_AFTER_COMPACTION])


def test_an_earlier_timed_out_responses_attempt_counts_its_input_from_the_newest_compaction_item():
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.utils import _failure_fields_to_lift

    def earlier_attempt_prompt_tokens(request_input):
        logging_obj = _dispatched_failure_logging_obj(
            FAILURE_USAGE_MODEL,
            get_litellm_params(
                metadata={
                    "attempted_retries": 1,
                    "model_info": {"id": "dep-compaction-final"},
                    "previous_models": (
                        {"deployment_id": "dep-compaction-final", "exception_type": "Timeout", "attempted_retries": 0},
                    ),
                }
            ),
        )
        logging_obj.model_call_details["call_type"] = "aresponses"
        logging_obj.model_call_details["messages"] = request_input
        lifted = _failure_fields_to_lift(
            {"litellm_logging_obj": logging_obj}, provider_billed=True, dispatched_call_type="aresponses"
        )
        (earlier_attempt,) = lifted["billed_failed_attempts"]
        return earlier_attempt.usage.prompt_tokens

    sent = earlier_attempt_prompt_tokens(
        [COMPACTION_INSTRUCTIONS, *COMPACTED_HISTORY, COMPACTION_ITEM, TURN_AFTER_COMPACTION]
    )

    assert sent == earlier_attempt_prompt_tokens([COMPACTION_INSTRUCTIONS, COMPACTION_ITEM, TURN_AFTER_COMPACTION])


@pytest.mark.parametrize(
    "current_attempt_api_call_start_time",
    [None, 1700000001.0],
    ids=["retry-not-dispatched", "retry-dispatched"],
)
def test_a_retry_failure_bills_input_only_for_dispatched_attempts(
    current_attempt_api_call_start_time: float | None,
) -> None:
    from litellm.proxy.utils import _estimate_dispatched_failure_usage, _failure_fields_to_lift
    from litellm.types.utils import Usage

    prior_usage: Final = Usage(prompt_tokens=4, completion_tokens=2, total_tokens=6)
    estimated_retry_usage: Final = _estimate_dispatched_failure_usage(FAILURE_USAGE_MODEL, ONE_USER_MESSAGE, None)
    assert estimated_retry_usage is not None

    lifted: Final = _failure_fields_to_lift(
        {
            "litellm_logging_obj": _LoggingObj(
                {
                    "first_api_call_start_time": 1700000000.0,
                    "current_attempt_api_call_start_time": current_attempt_api_call_start_time,
                    "failed_attempts_usage": ((prior_usage, 0.25),),
                    "call_type": "acompletion",
                    "model": FAILURE_USAGE_MODEL,
                    "messages": ONE_USER_MESSAGE,
                }
            )
        }
    )

    usage: Final = lifted["combined_usage_object"]
    assert isinstance(usage, Usage)
    expected_retry_tokens: Final = (
        estimated_retry_usage.prompt_tokens if current_attempt_api_call_start_time is not None else 0
    )
    assert usage.prompt_tokens == prior_usage.prompt_tokens + expected_retry_tokens
    assert usage.completion_tokens == prior_usage.completion_tokens
    assert usage.total_tokens == prior_usage.total_tokens + expected_retry_tokens
    assert lifted["response_cost"] == 0.25


@pytest.mark.asyncio
async def test_an_agentic_follow_up_failure_row_bills_each_served_first_call_without_an_estimate() -> None:
    import litellm
    from litellm.litellm_core_utils.chat_completion_agentic_loop import bill_first_round_on_failure
    from litellm.proxy.utils import _failure_fields_to_lift
    from litellm.types.utils import ModelResponse, Usage

    logging_obj: Final = Logging(
        model=FAILURE_USAGE_MODEL,
        messages=ONE_USER_MESSAGE,
        stream=False,
        call_type="acompletion",
        start_time=real_datetime.datetime.now(),
        litellm_call_id="call-agentic-follow-up",
        function_id="fn-agentic-follow-up",
    )
    logging_obj.update_environment_variables(
        model=FAILURE_USAGE_MODEL, user="", optional_params={}, litellm_params={"custom_llm_provider": "openai"}
    )

    async def failing_follow_up() -> ModelResponse:
        raise litellm.RateLimitError(message="rate limited", llm_provider="openai", model=FAILURE_USAGE_MODEL)

    async def serve_first_call_then_fail_its_follow_up(usage: Usage) -> float:
        logging_obj.pre_call(input=ONE_USER_MESSAGE, api_key="sk-test")
        with pytest.raises(litellm.RateLimitError):
            await bill_first_round_on_failure(
                failing_follow_up(),
                logging_obj=logging_obj,
                response=ModelResponse(model=FAILURE_USAGE_MODEL, usage=usage),
                stream=False,
            )
        return logging_obj.model_call_details["response_cost"]

    primary_cost: Final = await serve_first_call_then_fail_its_follow_up(
        Usage(prompt_tokens=559, completion_tokens=113, total_tokens=672)
    )
    logging_obj.carry_failed_attempt_usage()
    backup_cost: Final = await serve_first_call_then_fail_its_follow_up(
        Usage(prompt_tokens=31, completion_tokens=5, total_tokens=36)
    )

    lifted: Final = _failure_fields_to_lift({"litellm_logging_obj": logging_obj})

    usage: Final = lifted["combined_usage_object"]
    assert (usage.prompt_tokens, usage.completion_tokens) == (559 + 31, 113 + 5)
    assert primary_cost > 0 and backup_cost > 0
    assert lifted["response_cost"] == pytest.approx(primary_cost + backup_cost)


@pytest.mark.parametrize(
    "model_call_details, dispatched",
    [
        ({"call_type": "acompletion", "model": FAILURE_USAGE_MODEL, "messages": ONE_USER_MESSAGE}, False),
        (
            {
                "litellm_no_upstream_llm_call": True,
                "call_type": "acompletion",
                "model": FAILURE_USAGE_MODEL,
                "messages": ONE_USER_MESSAGE,
            },
            True,
        ),
        ({"call_type": "afile_content", "model": FAILURE_USAGE_MODEL, "messages": ONE_USER_MESSAGE}, True),
    ],
    ids=["never dispatched", "no upstream call", "call type has no input to price"],
)
def test_a_failure_that_cost_the_provider_nothing_lifts_nothing(model_call_details, dispatched):
    from litellm.proxy.utils import _failure_usage_to_lift

    assert _failure_usage_to_lift(model_call_details=model_call_details, request_body={}, dispatched=dispatched) is None


def test_the_no_upstream_call_key_the_module_uses_is_the_one_asserted_above():
    from litellm.constants import LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL

    assert LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL == "litellm_no_upstream_llm_call"


def test_the_dispatched_system_prompt_wins_over_the_one_in_the_request_body():
    from litellm.proxy.utils import _failure_usage_to_lift

    def lift(model_call_details, request_body):
        lifted = _failure_usage_to_lift(
            model_call_details=model_call_details, request_body=request_body, dispatched=True
        )
        assert lifted is not None
        return lifted[0].prompt_tokens

    base = {
        "call_type": "aanthropic_messages",
        "model": FAILURE_USAGE_MODEL,
        "messages": ONE_USER_MESSAGE,
    }
    long_system = "answer as briefly as you possibly can, in one short sentence"

    from_body = lift(base, {"system": long_system})
    from_params = lift({**base, "optional_params": {"system": "x"}}, {"system": long_system})
    body_only_short = lift(base, {"system": "x"})

    assert from_body > body_only_short
    assert from_params == body_only_short


def test_a_failure_with_no_logging_object_lifts_nothing():
    from litellm.proxy.utils import _failure_fields_to_lift

    assert dict(_failure_fields_to_lift({})) == {}
    assert dict(_failure_fields_to_lift({"litellm_logging_obj": _LoggingObj({})})) == {}


def test_a_dispatched_failure_lifts_the_fields_the_spend_log_needs():
    from litellm.proxy.utils import _failure_fields_to_lift

    lifted = _failure_fields_to_lift(
        {
            "litellm_logging_obj": _LoggingObj(
                {
                    "start_time": 1699999999.0,
                    "first_api_call_start_time": 1700000000.0,
                    "call_type": "acompletion",
                    "model": FAILURE_USAGE_MODEL,
                    "messages": ONE_USER_MESSAGE,
                    "standard_logging_object": {"id": "log-1"},
                }
            )
        }
    )

    assert set(lifted) == {
        "start_time",
        "first_api_call_start_time",
        "call_type",
        "combined_usage_object",
        "response_cost",
        "standard_logging_object",
    }
    assert lifted["start_time"] == 1699999999.0
    assert lifted["first_api_call_start_time"] == 1700000000.0
    assert lifted["call_type"] == "acompletion"
    assert lifted["response_cost"] == 0.0
    assert lifted["combined_usage_object"].prompt_tokens > 0
    assert lifted["standard_logging_object"] == {"id": "log-1"}


@pytest.mark.asyncio
async def test_a_dispatched_failure_is_counted_off_the_event_loop():
    from unittest.mock import AsyncMock, patch

    from tests.unit.litellm_core_utils.event_loop_lag import (
        assert_loop_stayed_free,
        timed_with_loop_lags,
        uncounted_text,
        warm_tokenizer,
    )

    warm_tokenizer("claude-fable-5")
    request_data = {
        "litellm_logging_obj": _LoggingObj(
            {
                "first_api_call_start_time": 1700000000.0,
                "call_type": "acompletion",
                "model": "claude-fable-5",
                "messages": [{"role": "user", "content": uncounted_text()}],
            }
        ),
        "metadata": {},
    }
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging_obj.alert_types = []
    with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
        _, took, lags = await timed_with_loop_lags(
            lambda: proxy_logging_obj.post_call_failure_hook(
                request_data=request_data,
                original_exception=Exception("boom"),
                user_api_key_dict=UserAPIKeyAuth(),
            )
        )

    assert request_data["combined_usage_object"].prompt_tokens > 0
    assert_loop_stayed_free(took, lags)


@pytest.mark.asyncio
async def test_proxy_only_error_expected_4xx_skips_traceback_for_both_handlers(monkeypatch):
    """Regression for LIT-6043: an expected 4xx must not format a traceback for
    either the async or the threaded sync failure handler."""
    import asyncio

    import litellm
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy._types import UserAPIKeyAuth

    monkeypatch.setattr(litellm, "failure_callback", [])
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    captured = {}
    sync_ran = asyncio.Event()
    loop = asyncio.get_running_loop()

    async def fake_async_failure(self, exception, traceback_exception, *args, **kwargs):
        captured["async_traceback"] = traceback_exception

    def fake_sync_failure(self, exception, traceback_exception, *args, **kwargs):
        captured["sync_traceback"] = traceback_exception
        loop.call_soon_threadsafe(sync_ran.set)

    orig_async_failure = Logging.async_failure_handler
    orig_sync_failure = Logging.failure_handler
    Logging.async_failure_handler = fake_async_failure
    Logging.failure_handler = fake_sync_failure
    try:
        try:
            raise HTTPException(status_code=400, detail="Invalid model name passed in")
        except HTTPException as exc:
            await proxy_logging_obj._handle_logging_proxy_only_error(
                request_data={
                    "model": "does-not-exist",
                    "messages": [{"role": "user", "content": "hi"}],
                },
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-9876", request_route="/v1/chat/completions"),
                route="/v1/chat/completions",
                original_exception=exc,
            )
        await asyncio.wait_for(sync_ran.wait(), timeout=5)
    finally:
        Logging.async_failure_handler = orig_async_failure
        Logging.failure_handler = orig_sync_failure

    assert captured["async_traceback"] == ""
    assert captured["sync_traceback"] == ""


@pytest.mark.asyncio
async def test_proxy_only_error_5xx_keeps_traceback_and_runs_sync_callbacks(monkeypatch):
    """Unexpected (5xx) errors keep the full traceback, and a configured
    sync-only failure callback still gets its threaded handler."""
    import asyncio

    import litellm
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy._types import UserAPIKeyAuth

    def _custom_sync_callback(kwargs, completion_response, start_time, end_time):
        pass

    monkeypatch.setattr(litellm, "failure_callback", [_custom_sync_callback])
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    captured = {}
    sync_ran = asyncio.Event()
    loop = asyncio.get_running_loop()

    async def fake_async_failure(self, exception, traceback_exception, *args, **kwargs):
        captured["async_traceback"] = traceback_exception

    def fake_sync_failure(self, *args, **kwargs):
        loop.call_soon_threadsafe(sync_ran.set)

    orig_async_failure = Logging.async_failure_handler
    orig_sync_failure = Logging.failure_handler
    Logging.async_failure_handler = fake_async_failure
    Logging.failure_handler = fake_sync_failure
    try:
        try:
            raise HTTPException(status_code=500, detail="internal error")
        except HTTPException as exc:
            await proxy_logging_obj._handle_logging_proxy_only_error(
                request_data={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "hi"}],
                },
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-9876", request_route="/v1/chat/completions"),
                route="/v1/chat/completions",
                original_exception=exc,
            )
        await asyncio.wait_for(sync_ran.wait(), timeout=5)
    finally:
        Logging.async_failure_handler = orig_async_failure
        Logging.failure_handler = orig_sync_failure

    assert "test_proxy_utils" in captured["async_traceback"]


def test_create_model_info_response_resolves_mode_through_deployment_model():
    """`mode` is derived from the same lookup, so an aliased embedding deployment
    currently reports no mode at all; it must report `embedding`."""
    from litellm import Router

    saved_model_cost = dict(litellm.model_cost)
    try:
        router = Router(
            model_list=[
                {
                    "model_name": "my-embeddings",
                    "litellm_params": {"model": "openai/text-embedding-3-small"},
                }
            ]
        )

        response = create_model_info_response(model_id="my-embeddings", provider="openai", llm_router=router)
    finally:
        litellm.model_cost.clear()
        litellm.model_cost.update(saved_model_cost)

    assert response["mode"] == "embedding"


@pytest.mark.parametrize(
    "model_group_alias",
    [
        {"team-embeddings": "my-embeddings"},
        {"team-embeddings": {"model": "my-embeddings", "hidden": False}},
    ],
)
def test_create_model_info_response_resolves_model_group_alias_to_target(model_group_alias, local_model_cost_map):
    """A `model_group_alias` row must report the metadata of the group it points at,
    not the cost-map generalization or nothing that the alias name resolves to."""
    from litellm import Router

    router = Router(
        model_list=[
            {
                "model_name": "my-embeddings",
                "litellm_params": {"model": "openai/text-embedding-3-small"},
            }
        ],
        model_group_alias=model_group_alias,
    )

    alias_response = create_model_info_response(model_id="team-embeddings", provider="openai", llm_router=router)
    target_response = create_model_info_response(model_id="my-embeddings", provider="openai", llm_router=router)

    assert alias_response["id"] == "team-embeddings"
    for field in ("mode", "max_input_tokens", "max_output_tokens"):
        assert alias_response.get(field) == target_response.get(field)
    assert alias_response["mode"] == "embedding"


@pytest.mark.parametrize(
    "key_metadata, team_metadata, expected_to_run",
    [
        ({"guardrails": ["key-scoped-guardrail"]}, None, True),
        ({}, {"guardrails": ["key-scoped-guardrail"]}, True),
        ({"guardrails": ["some-other-guardrail"]}, None, False),
        ({}, None, False),
    ],
)
def test_convert_mcp_to_llm_format_carries_key_and_team_guardrails(key_metadata, team_metadata, expected_to_run):
    from litellm.responses.mcp.request_context import MCPRequestContext

    proxy_logging = ProxyLogging(user_api_key_cache=DualCache())
    guardrail = CustomGuardrail(guardrail_name="key-scoped-guardrail", event_hook="pre_mcp_call", default_on=False)
    kwargs = {
        "name": "ask_question",
        "arguments": {"question": "hello"},
        "server_name": "deepwiki",
        "guardrail_context": MCPRequestContext.resolve_guardrail_context({"guardrails": ["parent-rule"]}),
        "user_api_key_auth": UserAPIKeyAuth(metadata=key_metadata, team_metadata=team_metadata),
    }
    request_obj = proxy_logging._create_mcp_request_object_from_kwargs(kwargs)

    with patch(  # test-quality-ok: the key-guardrail premium gate reads this proxy_server module global and has no injection seam
        "litellm.proxy.proxy_server.premium_user", True
    ):
        synthetic = proxy_logging._convert_mcp_to_llm_format(request_obj, kwargs)

    assert guardrail.should_run_guardrail(synthetic, GuardrailEventHooks.pre_mcp_call) is expected_to_run

    assert "parent-rule" in synthetic["metadata"]["guardrails"]


class _TracebackRecordingLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.received_traceback: str | None = None

    async def async_post_call_failure_hook(
        self,
        request_data: dict,
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> HTTPException | None:
        self.received_traceback = traceback_str
        return None


@pytest.mark.asyncio
async def test_post_call_failure_hook_redacts_traceback_before_callbacks(monkeypatch):
    """A pass-through upstream failure hands the hook the httpx traceback, whose
    message quotes the upstream URL with the provider key in its query string.
    Every callback, custom loggers included, must receive it redacted."""
    import traceback
    from unittest.mock import AsyncMock, patch

    import httpx

    provider_key = "AIza" + "S" * 35
    upstream_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini:generateContent?key={provider_key}"
    response = httpx.Response(400, request=httpx.Request("POST", upstream_url))
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError:
        upstream_traceback = traceback.format_exc()
    assert provider_key in upstream_traceback

    recorder = _TracebackRecordingLogger()
    monkeypatch.setattr(litellm, "callbacks", [recorder])
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    proxy_logging_obj.alert_types = []
    with patch.object(proxy_logging_obj, "update_request_status", new=AsyncMock()):
        await proxy_logging_obj.post_call_failure_hook(
            request_data={"metadata": {}},
            original_exception=HTTPException(
                status_code=400, detail="Upstream passthrough request failed with status 400"
            ),
            user_api_key_dict=UserAPIKeyAuth(),
            traceback_str=upstream_traceback,
        )

    assert recorder.received_traceback is not None
    assert provider_key not in recorder.received_traceback
    assert "REDACTED" in recorder.received_traceback


class TestPrismaClientTokenAuthBehindThePool:
    """Behind the in-container pool the supervisor renews the writer's database
    token and hands the workers a loopback URL with a static password, so the
    writer wrapper must not run its own refresh loop. The reader is not pooled
    and keeps refreshing its own token."""

    UPSTREAM: Final = "postgresql://litellm:TOKEN@db.internal:5432/litellm"
    READER: Final = "postgresql://litellm:TOKEN@reader.internal:5432/litellm"

    def _client(self, monkeypatch: pytest.MonkeyPatch, pooled: bool) -> PrismaClient:
        from litellm.proxy.db.pgbouncer import PGBOUNCER_POOLED_ENV_VAR

        monkeypatch.delenv("AZURE_POSTGRESQL_AUTH", raising=False)
        monkeypatch.setenv("IAM_TOKEN_DB_AUTH", "true")
        monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
        monkeypatch.setenv("DATABASE_URL", self.UPSTREAM)
        monkeypatch.setenv("DATABASE_URL_READ_REPLICA", self.READER)
        if pooled:
            monkeypatch.setenv(PGBOUNCER_POOLED_ENV_VAR, "true")
        else:
            monkeypatch.delenv(PGBOUNCER_POOLED_ENV_VAR, raising=False)
        rds: Final = MagicMock()
        rds.generate_db_auth_token.return_value = "TOKEN"
        with patch("boto3.client", return_value=rds):
            return PrismaClient(database_url=self.UPSTREAM, proxy_logging_obj=MagicMock(spec=ProxyLogging))

    def test_a_pooled_writer_leaves_token_refresh_to_the_pooler_while_the_reader_keeps_its_own(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper

        client = self._client(monkeypatch, pooled=True)
        assert isinstance(client.db, RoutingPrismaWrapper)
        assert client.db.writer.iam_token_db_auth is False
        assert client.db.reader.iam_token_db_auth is True
        assert client.token_auth is not None

    def test_an_unpooled_writer_still_refreshes_its_own_token(self, monkeypatch: pytest.MonkeyPatch):
        from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper

        client = self._client(monkeypatch, pooled=False)
        assert isinstance(client.db, RoutingPrismaWrapper)
        assert client.db.writer.iam_token_db_auth is True
        assert client.db.reader.iam_token_db_auth is True


@pytest.mark.parametrize("bucket", ["metadata", "litellm_metadata"])
def test_mcp_conversion_preserves_request_policy_and_isolates_guardrail_data(bucket):
    from copy import deepcopy
    from litellm.responses.mcp.request_context import MCPRequestContext

    parent = {
        "model": "parent-model",
        bucket: {
            "guardrails": ["policy-rule"],
            "guardrail_config": {"language": "en"},
            "applied_policies": ["parent-policy"],
            "policy_sources": {"parent-policy": "model"},
            "_guardrail_pipelines": [],
            "_pipeline_managed_guardrails": ["pipeline-rule"],
            "tags": ["review"],
        },
        "guardrails": [{"request-rule": {"extra_body": {"threshold": 0.9}}}],
        "guardrail_config": {"entities": ["EMAIL_ADDRESS"]},
    }
    original = deepcopy(parent)
    context = MCPRequestContext.resolve(kwargs=parent, tools=None)
    proxy_logging = ProxyLogging(user_api_key_cache=DualCache())
    kwargs = {"name": "execute", "arguments": {"text": "hello"}, "guardrail_context": context.guardrail_context}
    request_obj = proxy_logging._create_mcp_request_object_from_kwargs(kwargs)
    first = proxy_logging._convert_mcp_to_llm_format(request_obj, kwargs)
    assert first["model"] == "parent-model"
    assert first["metadata"]["guardrails"] == ["policy-rule", {"request-rule": {"extra_body": {"threshold": 0.9}}}]
    assert first["metadata"]["guardrail_config"] == {"language": "en", "entities": ["EMAIL_ADDRESS"]}
    assert first["metadata"]["applied_policies"] == ["parent-policy"]
    assert first["metadata"]["policy_sources"] == {"parent-policy": "model"}
    assert first["metadata"]["_pipeline_managed_guardrails"] == ["pipeline-rule"]
    first["metadata"]["guardrails"].clear()
    first["metadata"]["guardrail_config"]["entities"].clear()
    assert parent == original
    second = proxy_logging._convert_mcp_to_llm_format(request_obj, kwargs)
    assert second["metadata"]["guardrails"] == ["policy-rule", {"request-rule": {"extra_body": {"threshold": 0.9}}}]
    assert second["metadata"]["guardrail_config"]["entities"] == ["EMAIL_ADDRESS"]


@pytest.mark.parametrize("opt_out", [False, True])
def test_mcp_conversion_honors_only_authenticated_global_guardrail_opt_outs(opt_out):
    from litellm.responses.mcp.request_context import MCPRequestContext

    auth = UserAPIKeyAuth(metadata={"opted_out_global_guardrails": ["global-rule"] if opt_out else []})
    context = MCPRequestContext.resolve(
        kwargs={
            "metadata": {
                "user_api_key_auth": auth,
                "disable_global_guardrails": True,
                "user_api_key_metadata": {"disable_global_guardrails": True},
            }
        },
        tools=None,
    )
    proxy_logging = ProxyLogging(user_api_key_cache=DualCache())
    kwargs = {
        "name": "execute",
        "arguments": {},
        "user_api_key_auth": auth,
        "guardrail_context": context.guardrail_context,
    }
    synthetic = proxy_logging._convert_mcp_to_llm_format(
        proxy_logging._create_mcp_request_object_from_kwargs(kwargs), kwargs
    )
    guardrail = CustomGuardrail(guardrail_name="global-rule", event_hook="pre_mcp_call", default_on=True)
    assert guardrail.should_run_guardrail(synthetic, GuardrailEventHooks.pre_mcp_call) is (not opt_out)
    synthetic["metadata"]["user_api_key_metadata"]["opted_out_global_guardrails"].append("unrelated")
    assert auth.metadata == {"opted_out_global_guardrails": ["global-rule"] if opt_out else []}


@pytest.mark.parametrize("model, expected", [("parent-model", True), ("unmatched-model", False)])
def test_mcp_auth_policy_uses_original_request_model(monkeypatch, model, expected):
    from litellm.responses.mcp.request_context import MCPRequestContext
    from litellm.proxy.policy_engine import policy_registry
    from litellm.types.proxy.policy_engine import Policy, PolicyCondition, PolicyGuardrails

    registry = policy_registry.PolicyRegistry()
    registry._policies = {
        "model-policy": Policy(
            condition=PolicyCondition(model="parent-model"), guardrails=PolicyGuardrails(add=["model-rule"])
        )
    }
    registry._initialized = True
    monkeypatch.setattr(policy_registry, "_policy_registry", registry)
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    proxy_logging = ProxyLogging(user_api_key_cache=DualCache())
    kwargs = {
        "name": "execute",
        "arguments": {},
        "user_api_key_auth": UserAPIKeyAuth(metadata={"policies": ["model-policy"]}),
        "guardrail_context": MCPRequestContext.resolve_guardrail_context(
            {"model": model, "guardrails": ["request-rule"]}
        ),
    }
    synthetic = proxy_logging._convert_mcp_to_llm_format(
        proxy_logging._create_mcp_request_object_from_kwargs(kwargs), kwargs
    )
    assert ("model-rule" in synthetic["metadata"]["guardrails"]) is expected
    assert "request-rule" in synthetic["metadata"]["guardrails"]


def test_handle_exception_on_proxy_logs_bug_report_only_for_unmapped_500(caplog):
    with caplog.at_level("ERROR", logger="LiteLLM Proxy"):
        provider_result = handle_exception_on_proxy(
            InternalServerError(message="upstream 500", llm_provider="openai", model="gpt-4")
        )
        assert ISSUE_URL_BASE not in caplog.text
        internal_result = handle_exception_on_proxy(KeyError("missing"))

    assert provider_result.code == internal_result.code == "500"
    assert ISSUE_URL_BASE in caplog.text
    assert ISSUE_URL_BASE not in internal_result.message


def test_is_client_error_exception_budget_exceeded_is_client_error() -> None:
    from litellm.exceptions import BudgetExceededError
    from litellm.proxy.utils import _is_client_error_exception

    exc: Final = BudgetExceededError(current_cost=100.56, max_budget=100.0)
    assert _is_client_error_exception(exc) is True


def test_is_client_error_exception_budget_exceeded_5xx_is_not_client_error() -> None:
    from litellm.exceptions import BudgetExceededError
    from litellm.proxy.utils import _is_client_error_exception

    exc: Final = BudgetExceededError(current_cost=100.56, max_budget=100.0)
    exc.status_code = 500
    assert _is_client_error_exception(exc) is False


@pytest.mark.parametrize("cannot_replay", [False, True], ids=["not_found", "turns_stored_redacted"])
def test_is_client_error_exception_an_unresolvable_previous_response_is_client_error(cannot_replay: bool) -> None:
    from litellm.exceptions import UnresolvablePreviousResponseError
    from litellm.proxy.utils import _is_client_error_exception
    from litellm.responses.litellm_completion_transformation.transformation import _redacted_history_error

    exc: Final = (
        _redacted_history_error(("resp_unknown",), "gpt-5.4-mini", "openai")
        if cannot_replay
        else UnresolvablePreviousResponseError(
            message="Previous response with id 'resp_unknown' not found.", model="gpt-5.4-mini", llm_provider="openai"
        )
    )
    assert _is_client_error_exception(exc) is True


def test_is_client_error_exception_existing_behaviour_unchanged() -> None:
    from litellm.proxy._types import ProxyException
    from litellm.proxy.utils import _is_client_error_exception

    assert _is_client_error_exception(HTTPException(status_code=400, detail="x")) is True
    assert _is_client_error_exception(HTTPException(status_code=500, detail="x")) is False
    assert _is_client_error_exception(ProxyException(message="x", type="x", param=None, code="429")) is True
    assert _is_client_error_exception(ValueError("x")) is False


def test_image_answers_without_an_image_are_client_errors() -> None:
    from litellm.llms.gemini.empty_image_response import ImageRefusalError, UnservedImageError
    from litellm.proxy.utils import _is_client_error_exception
    from litellm.types.utils import ImageResponse

    reply: Final = httpx.Response(400, request=httpx.Request("POST", "https://google.invalid"))
    refused: Final = ImageRefusalError(
        message="refused",
        model="gemini/image-model",
        llm_provider="gemini",
        response=reply,
        provider_specific_fields={},
        billed_answer=None,
    )
    unserved: Final = UnservedImageError(
        message="no image",
        model="gemini/image-model",
        llm_provider="gemini",
        response=reply,
        billed_answer=ImageResponse(created=1, data=[]),
    )

    assert _is_client_error_exception(refused) is True
    assert _is_client_error_exception(unserved) is True


class _NativeHookMCPGuardrail(_RecordingMCPGuardrail):
    use_native_lifecycle_hooks = True

    async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
        return await super().apply_guardrail(inputs, request_data, input_type, **kwargs)


class _NativeHookDeclaringPostMCPCall(_NativeHookMCPGuardrail):
    @classmethod
    def get_supported_event_hooks(cls):
        return [GuardrailEventHooks.post_call, GuardrailEventHooks.post_mcp_call]

    async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
        return await super().apply_guardrail(inputs, request_data, input_type, **kwargs)


class _NativeHookDeclaringOtherHooks(_NativeHookMCPGuardrail):
    @classmethod
    def get_supported_event_hooks(cls):
        return [GuardrailEventHooks.post_call]

    async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
        return await super().apply_guardrail(inputs, request_data, input_type, **kwargs)


class _NativeHookDeclaringNoHooks(_NativeHookMCPGuardrail):
    @classmethod
    def get_supported_event_hooks(cls):
        return None

    async def apply_guardrail(self, inputs, request_data, input_type, **kwargs):
        return await super().apply_guardrail(inputs, request_data, input_type, **kwargs)


@pytest.mark.parametrize(
    ("guardrail_class", "expected_calls", "expected_text"),
    [
        (_NativeHookDeclaringPostMCPCall, 1, "<MASKED>"),
        (_NativeHookDeclaringOtherHooks, 0, "jane@example.com"),
        (_NativeHookDeclaringNoHooks, 0, "jane@example.com"),
    ],
)
@pytest.mark.asyncio
async def test_post_mcp_call_hook_runs_a_native_hook_guardrail_only_when_it_supports_post_mcp_call(
    restore_callbacks, guardrail_class, expected_calls, expected_text
):
    from mcp.types import CallToolResult, TextContent

    guardrail = guardrail_class(event_hook=GuardrailEventHooks.post_mcp_call)
    litellm.callbacks = [guardrail]  # test-quality-ok: post_mcp_call_hook reads litellm.callbacks, restore_callbacks undoes it
    proxy_logging_obj = ProxyLogging(user_api_key_cache=DualCache())
    result = CallToolResult(content=[TextContent(type="text", text="jane@example.com")], isError=False)

    returned = await proxy_logging_obj.post_mcp_call_hook(
        response=result,
        request_data={"mcp_tool_name": "echo"},
        user_api_key_dict=None,
    )

    assert (guardrail.call_count, [item.text for item in returned.content]) == (expected_calls, [expected_text])


def test_create_model_info_response_omits_supported_endpoints_when_a_deployment_declares_none():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "team-image",
                "litellm_params": {"model": "openai/custom-image-c", "api_key": "test-key"},
                "model_info": {"mode": "image_generation", "supported_endpoints": ["/v1/images/generations"]},
            },
            {
                "model_name": "team-image",
                "litellm_params": {"model": "openai/custom-image-d", "api_key": "test-key"},
                "model_info": {"mode": "image_generation", "supported_endpoints": []},
            },
        ]
    )

    response = create_model_info_response(
        model_id="team-image", provider="openai", llm_router=router, get_model_info=_raise_unmapped
    )

    assert "supported_endpoints" not in response


def test_create_model_info_response_keeps_supported_endpoints_off_names_sharing_the_underlying_model():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "shared-embed",
                "litellm_params": {"model": "openai/custom-shared-backend", "api_key": "test-key"},
                "model_info": {"supported_endpoints": ["/v1/embeddings"]},
            },
            {
                "model_name": "shared-chat",
                "litellm_params": {"model": "openai/custom-shared-backend", "api_key": "test-key"},
            },
            {
                "model_name": "catalog-embed",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "test-key"},
                "model_info": {"supported_endpoints": ["/v1/embeddings"]},
            },
            {
                "model_name": "catalog-chat",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "test-key"},
            },
        ]
    )

    listed = {
        name: create_model_info_response(model_id=name, provider="openai", llm_router=router).get(
            "supported_endpoints"
        )
        for name in ("shared-embed", "shared-chat", "catalog-embed", "catalog-chat")
    }

    assert listed == {
        "shared-embed": ("/v1/embeddings",),
        "shared-chat": None,
        "catalog-embed": ("/v1/embeddings",),
        "catalog-chat": None,
    }


def test_create_model_info_response_resolves_each_deployment_once_across_listings_wider_than_the_model_info_cache():
    names = tuple(f"listed-{index}" for index in range(DEFAULT_MAX_LRU_CACHE_SIZE + 1))
    router = litellm.Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": "openai/gpt-4o", "api_key": "test-key"}} for name in names
        ]
    )

    def list_models():
        return tuple(create_model_info_response(model_id=name, provider="openai", llm_router=router) for name in names)

    first_listing = list_models()
    resolved_by_first_listing = router.registry().deployment_model_info_cache().cache_info().misses

    assert resolved_by_first_listing == len(names)
    assert list_models() == first_listing
    assert router.registry().deployment_model_info_cache().cache_info().misses == resolved_by_first_listing


def test_create_model_info_response_reads_supported_endpoints_per_model_when_deployments_share_an_id(monkeypatch):
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    catalog_row = {"litellm_provider": "openai", "mode": "chat"}
    litellm.register_model(
        {
            "openai/shared-id-first": {**catalog_row, "supported_endpoints": ["/v1/first"]},
            "openai/shared-id-second": {**catalog_row, "supported_endpoints": ["/v1/second"]},
        }
    )
    router = litellm.Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {"model": f"openai/{name}", "api_key": "test-key"},
                "model_info": {"id": "shared-id"},
            }
            for name in ("shared-id-first", "shared-id-second")
        ]
    )

    listed = {
        name: create_model_info_response(model_id=name, provider="openai", llm_router=router).get(
            "supported_endpoints"
        )
        for name in ("shared-id-first", "shared-id-second")
    }

    assert listed == {"shared-id-first": ("/v1/first",), "shared-id-second": ("/v1/second",)}


PARKED_INPUT_COST_PER_TOKEN: Final = 1e-06
PARKED_OUTPUT_COST_PER_TOKEN: Final = 4e-06
PARKED_PROMPT: Final = ({"role": "user", "content": "hi"},)
PARKED_START: Final = real_datetime.datetime(2026, 1, 1, 12, 0, 0)


def _gemini_body(finish_reason: str, prompt_tokens: int, output_tokens: int) -> dict[str, object]:
    return {
        "candidates": [
            {
                "finishReason": finish_reason,
                "content": {"role": "model", "parts": [{"text": "ok"}]} if output_tokens else {"role": "model"},
            }
        ],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": output_tokens,
            "totalTokenCount": prompt_tokens + output_tokens,
        },
    }


def _parking_logging_obj(
    monkeypatch: pytest.MonkeyPatch,
    call_id: str = "parked-reply",
    callbacks: tuple[CustomLogger, ...] = (),
    model: str = "primary",
) -> Logging:
    monkeypatch.setattr(litellm, "callbacks", list(callbacks))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    logging_obj, _ = function_setup(
        original_function="acompletion",
        rules_obj=Rules(),
        start_time=PARKED_START,
        model=model,
        messages=list(PARKED_PROMPT),
        litellm_call_id=call_id,
    )
    logging_obj.defer_async_logging = True
    return logging_obj


async def _route_to_gemini(
    logging_obj: Logging,
    primary_body: dict[str, object],
    max_fallbacks: int = 1,
    request_fields: Mapping[str, object] | None = None,
) -> object:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": group,
                "litellm_params": {
                    "model": "gemini/gemini-3.8-flash",
                    "api_key": "test-key",
                    "api_base": f"https://{group}.invalid/v1",
                    "input_cost_per_token": PARKED_INPUT_COST_PER_TOKEN,
                    "output_cost_per_token": PARKED_OUTPUT_COST_PER_TOKEN,
                },
            }
            for group in ("primary", "backup")
        ],
        content_policy_fallbacks=[{"primary": ["backup"]}],
        max_fallbacks=max_fallbacks,
        num_retries=0,
    )
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post(url__startswith="https://primary.invalid/").respond(200, json=primary_body)
        upstream.post(url__startswith="https://backup.invalid/").respond(200, json=_gemini_body("STOP", 23, 12))
        return await router.acompletion(
            model="primary",
            messages=list(PARKED_PROMPT),
            litellm_logging_obj=logging_obj,
            litellm_call_id=logging_obj.litellm_call_id,
            **(request_fields or {}),
        )


def _parked_request(logging_obj: Logging) -> dict[str, object]:
    return {"litellm_logging_obj": logging_obj, "model": "primary", "messages": list(PARKED_PROMPT), "metadata": {}}


async def _fail_request(
    request_data: dict[str, object], error: Exception, proxy_logging: ProxyLogging | None = None
) -> dict[str, object]:
    await (proxy_logging or ProxyLogging(user_api_key_cache=DualCache())).post_call_failure_hook(
        request_data=request_data,
        original_exception=error,
        user_api_key_dict=UserAPIKeyAuth(request_route="/chat/completions"),
    )
    return request_data


async def _fail(logging_obj: Logging, error: Exception) -> dict[str, object]:
    return await _fail_request(_parked_request(logging_obj), error)


def _billed_tokens(request_data: Mapping[str, object]) -> tuple[int, int]:
    usage: Final = request_data["combined_usage_object"]
    assert isinstance(usage, Usage), request_data
    return usage.prompt_tokens, usage.completion_tokens


def _failure_payload_cost(logging_obj: Logging) -> object:
    return logging_obj.model_call_details["standard_logging_object"]["response_cost"]


def _flush_after_the_llm_call_raised(logging_obj: Logging) -> None:
    ProxyBaseLLMRequestProcessing._flush_deferred_async_logging(logging_obj, exception_raised=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "before_the_failure",
    [
        pytest.param(lambda logging_obj: None, id="success_log_still_parked"),
        pytest.param(_flush_after_the_llm_call_raised, id="success_log_dropped_by_the_flush"),
    ],
)
async def test_a_reply_parked_when_a_during_call_guardrail_fails_is_billed_once_on_the_failure_row(
    monkeypatch: pytest.MonkeyPatch, before_the_failure: Callable[[Logging], None]
) -> None:
    logging_obj: Final = _parking_logging_obj(monkeypatch)
    await _route_to_gemini(logging_obj, _gemini_body("STOP", 23, 12))
    before_the_failure(logging_obj)

    request_data: Final = await _fail(
        logging_obj, HTTPException(status_code=400, detail="during_call guardrail blocked the request")
    )
    ProxyBaseLLMRequestProcessing._flush_deferred_async_logging(logging_obj, exception_raised=False)

    reply_cost: Final = 23 * PARKED_INPUT_COST_PER_TOKEN + 12 * PARKED_OUTPUT_COST_PER_TOKEN
    assert _billed_tokens(request_data) == (23, 12)
    assert failure_row_response_cost(request_data) == pytest.approx(reply_cost)
    assert _failure_payload_cost(logging_obj) == pytest.approx(reply_cost)
    assert not logging_obj.async_success_log_enqueued, "a reply billed on the failure row must not also log a success"


_LOOP_PROMPT: Final = ({"role": "user", "content": "what is 6*7?"},)
_LOOP_PATCHED: Final = (
    *_LOOP_PROMPT,
    {
        "role": "assistant",
        "tool_calls": [{"id": "call_abc", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
    },
    {"role": "tool", "tool_call_id": "call_abc", "content": "42"},
)


class _ToolCallThenRateLimitLoop(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.plans_built: int = 0

    async def async_should_run_agentic_loop(
        self,
        response: object,
        model: str,
        messages: list[dict[str, object]],
        tools: list[dict[str, object]] | None,
        stream: bool,
        custom_llm_provider: str,
        kwargs: dict[str, object],
    ) -> tuple[bool, dict[str, object]]:
        calls: Final = (response.choices[0].message.tool_calls or []) if isinstance(response, ModelResponse) else []
        return bool(calls), {"tool_calls": [{"id": call.id} for call in calls]}

    async def async_build_agentic_loop_plan(
        self,
        tools: dict[str, object],
        model: str,
        messages: list[dict[str, object]],
        response: object,
        anthropic_messages_provider_config: object,
        anthropic_messages_optional_request_params: dict[str, object],
        logging_obj: object,
        stream: bool,
        kwargs: dict[str, object],
    ) -> AgenticLoopPlan:
        from litellm.types.utils import ChatCompletionMessageToolCall, Choices, Function, Message

        follow_up: Final[object] = (
            ModelResponse(
                choices=[
                    Choices(
                        finish_reason="tool_calls",
                        message=Message(
                            role="assistant",
                            content=None,
                            tool_calls=[
                                ChatCompletionMessageToolCall(
                                    id="call_next", type="function", function=Function(name="lookup", arguments="{}")
                                )
                            ],
                        ),
                    )
                ],
                usage=Usage(prompt_tokens=11, completion_tokens=4, total_tokens=15),
            )
            if self.plans_built == 0
            else "litellm.RateLimitError"
        )
        self.plans_built += 1
        return AgenticLoopPlan(
            run_agentic_loop=True,
            request_patch=AgenticLoopRequestPatch(messages=list(_LOOP_PATCHED), kwargs={"mock_response": follow_up}),
        )


@pytest.mark.asyncio
async def test_a_bridged_agentic_loop_that_fails_late_keeps_billing_every_reply_it_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "callbacks", [_ToolCallThenRateLimitLoop()])
    logging_obj, _ = function_setup(
        original_function="acompletion",
        rules_obj=Rules(),
        start_time=PARKED_START,
        model="openai/responses/gpt-4o-mini",
        messages=list(_LOOP_PROMPT),
        litellm_call_id="bridged-loop",
    )
    logging_obj.defer_async_logging = True
    first_reply: Final = {
        "id": "resp_1",
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-4o-mini",
        "output": [
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_abc",
                "name": "lookup",
                "arguments": "{}",
                "status": "completed",
            }
        ],
        "usage": {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
    }
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "loop",
                "litellm_params": {
                    "model": "openai/responses/gpt-4o-mini",
                    "api_key": "test-key",
                    "api_base": "https://loop.invalid/v1",
                    "input_cost_per_token": PARKED_INPUT_COST_PER_TOKEN,
                    "output_cost_per_token": PARKED_OUTPUT_COST_PER_TOKEN,
                },
            }
        ],
        num_retries=0,
    )
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post(url__startswith="https://loop.invalid/v1/responses").respond(200, json=first_reply)
        with pytest.raises(litellm.RateLimitError) as failed:
            await router.acompletion(
                model="loop",
                messages=list(_LOOP_PROMPT),
                litellm_logging_obj=logging_obj,
                litellm_call_id=logging_obj.litellm_call_id,
            )
    billed_by_the_loop: Final = logging_obj.model_call_details["combined_usage_object"]

    request_data: Final = await _fail(logging_obj, failed.value)

    assert isinstance(billed_by_the_loop, Usage)
    assert _billed_tokens(request_data) == (billed_by_the_loop.prompt_tokens, billed_by_the_loop.completion_tokens)
    assert _billed_tokens(request_data) == (5 + 11, 3 + 4)
    assert failure_row_response_cost(request_data) == pytest.approx(
        (5 + 11) * PARKED_INPUT_COST_PER_TOKEN + (3 + 4) * PARKED_OUTPUT_COST_PER_TOKEN
    )


@pytest.mark.asyncio
async def test_a_passthrough_block_after_the_reply_answers_with_the_usage_it_bills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.exceptions import ModifyResponseException
    from litellm.llms.base_llm.guardrail_translation.utils import blocked_response_usage

    logging_obj: Final = _parking_logging_obj(monkeypatch)
    await _route_to_gemini(logging_obj, _gemini_body("STOP", 23, 12))
    block: Final = ModifyResponseException(
        message="flagged after the model answered", model="primary", request_data={}, guardrail_name="late-block"
    )

    request_data: Final = await _fail(logging_obj, block)

    answered: Final = blocked_response_usage(block.original_response)
    assert (answered["input_tokens"], answered["output_tokens"]) == _billed_tokens(request_data) == (23, 12)


@pytest.mark.asyncio
async def test_a_parked_reply_priced_per_query_bills_that_price_on_the_failure_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.llms.base_llm.search.transformation import SearchResponse
    from litellm.utils import _schedule_async_success_logging

    monkeypatch.setattr(litellm, "callbacks", [])
    logging_obj, _ = function_setup(
        original_function="asearch",
        rules_obj=Rules(),
        start_time=PARKED_START,
        model="perplexity/search",
        query="q",
        litellm_call_id="parked-search",
    )
    logging_obj.defer_async_logging = True
    reply: Final = SearchResponse(results=[{"title": "t", "url": "https://example.com", "snippet": "s"}])
    reply._hidden_params = {"response_cost": 0.005}
    success_price: Final = logging_obj.response_cost_calculator(result=reply)
    _schedule_async_success_logging(logging_obj, reply, PARKED_START, PARKED_START, False)

    request_data: Final = await _fail(
        logging_obj, HTTPException(status_code=400, detail="during_call guardrail blocked the request")
    )

    ProxyBaseLLMRequestProcessing._flush_deferred_async_logging(logging_obj, exception_raised=False)

    assert success_price == pytest.approx(0.005)
    assert failure_row_response_cost(request_data) == pytest.approx(success_price)
    assert not logging_obj.async_success_log_enqueued, "a reply billed on the failure row must not also log a success"


@pytest.mark.asyncio
async def test_the_error_answering_a_billed_parked_reply_reports_that_reply_in_its_cost_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import ProxyException

    logging_obj: Final = _parking_logging_obj(monkeypatch)
    await _route_to_gemini(logging_obj, _gemini_body("STOP", 23, 12))
    processing: Final = ProxyBaseLLMRequestProcessing(data=_parked_request(logging_obj))

    with pytest.raises(ProxyException) as answered:
        await processing.handle_llm_api_exception(
            e=HTTPException(status_code=400, detail="during_call guardrail blocked the request"),
            user_api_key_dict=UserAPIKeyAuth(request_route="/chat/completions"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )

    reply_cost: Final = 23 * PARKED_INPUT_COST_PER_TOKEN + 12 * PARKED_OUTPUT_COST_PER_TOKEN
    assert float(answered.value.headers["x-litellm-response-cost"]) == pytest.approx(reply_cost)


@pytest.mark.asyncio
async def test_a_content_policy_refusal_raised_without_a_fallback_hop_bills_the_refused_reply_on_the_failure_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logging_obj: Final = _parking_logging_obj(monkeypatch)
    with pytest.raises(ContentPolicyViolationError) as refused:
        await _route_to_gemini(logging_obj, _gemini_body("SAFETY", 29, 0), max_fallbacks=0)

    request_data: Final = await _fail(logging_obj, refused.value)

    assert _billed_tokens(request_data) == (29, 0)
    assert failure_row_response_cost(request_data) == pytest.approx(29 * PARKED_INPUT_COST_PER_TOKEN)


@pytest.mark.asyncio
async def test_a_reply_served_after_a_refused_fallback_hop_bills_both_attempts_when_the_request_then_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logging_obj: Final = _parking_logging_obj(monkeypatch)
    await _route_to_gemini(logging_obj, _gemini_body("SAFETY", 29, 0))

    request_data: Final = await _fail(
        logging_obj, HTTPException(status_code=400, detail="during_call guardrail blocked the request")
    )

    assert _billed_tokens(request_data) == (29 + 23, 12)
    assert failure_row_response_cost(request_data) == pytest.approx(
        (29 + 23) * PARKED_INPUT_COST_PER_TOKEN + 12 * PARKED_OUTPUT_COST_PER_TOKEN
    )


@pytest.mark.asyncio
async def test_a_post_call_guardrail_block_after_a_refused_fallback_hop_still_bills_both_attempts_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logging_obj: Final = _parking_logging_obj(monkeypatch)
    served: Final = await _route_to_gemini(logging_obj, _gemini_body("SAFETY", 29, 0))
    prepare_response_cost(logging_obj, served, real_datetime.datetime(2026, 1, 1, 12, 0, 2, tzinfo=real_datetime.UTC))
    _flush_after_the_llm_call_raised(logging_obj)

    request_data: Final = await _fail(
        logging_obj, HTTPException(status_code=400, detail="post_call guardrail blocked the response")
    )

    assert _billed_tokens(request_data) == (29 + 23, 12)
    assert failure_row_response_cost(request_data) == pytest.approx(
        (29 + 23) * PARKED_INPUT_COST_PER_TOKEN + 12 * PARKED_OUTPUT_COST_PER_TOKEN
    )


@pytest.mark.asyncio
async def test_a_failure_after_the_parked_reply_logged_its_success_does_not_bill_the_reply_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logging_obj: Final = _parking_logging_obj(monkeypatch)
    await _route_to_gemini(logging_obj, _gemini_body("STOP", 23, 12))
    ProxyBaseLLMRequestProcessing._flush_deferred_async_logging(logging_obj, exception_raised=False)
    await drain_logging_tasks()
    await GLOBAL_LOGGING_WORKER.flush()

    request_data: Final = await _fail(
        logging_obj,
        HTTPException(status_code=LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED, detail="Client disconnected the request"),
    )

    assert failure_row_response_cost(request_data) == 0.0
    assert _failure_payload_cost(logging_obj) == 0.0


@pytest.mark.asyncio
async def test_a_parked_reply_without_usage_leaves_the_failure_rows_unpriced_prompt_estimate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logging_obj: Final = _parking_logging_obj(monkeypatch)
    logging_obj.pre_call(input=list(PARKED_PROMPT), api_key="")
    _schedule_async_success_logging(
        logging_obj, ModelResponse(model="gemini-3.8-flash"), PARKED_START, PARKED_START, False
    )

    request_data: Final = await _fail(
        logging_obj, ContentPolicyViolationError(message="Response output was blocked.", model="primary", llm_provider="")
    )

    prompt_tokens, completion_tokens = _billed_tokens(request_data)
    assert prompt_tokens > 0 and completion_tokens == 0
    assert request_data["response_cost"] == 0.0


@pytest.mark.asyncio
async def test_a_failure_after_an_inner_completion_logged_the_parked_reply_does_not_bill_it_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logging_obj: Final = _parking_logging_obj(monkeypatch)
    await _route_to_gemini(logging_obj, _gemini_body("STOP", 23, 12))
    logging_obj.record_success_logged_by_inner_completion(
        23 * PARKED_INPUT_COST_PER_TOKEN + 12 * PARKED_OUTPUT_COST_PER_TOKEN
    )

    request_data: Final = await _fail(
        logging_obj, HTTPException(status_code=400, detail="during_call guardrail blocked the request")
    )

    assert failure_row_response_cost(request_data) == 0.0


PARKED_SEARCH_FEE_PER_QUERY: Final = 0.01
GROUNDED_MODEL: Final = "gemini/gemini-parked-grounding"


def _grounded_gemini_body() -> dict[str, object]:
    return {
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {"role": "model", "parts": [{"text": "Paris."}]},
                "groundingMetadata": {
                    "webSearchQueries": ["capital of France"],
                    "groundingChunks": [{"web": {"uri": "https://example.com", "title": "x"}}],
                },
            }
        ],
        "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 3, "totalTokenCount": 23},
    }


async def _serve_grounded_reply(logging_obj: Logging) -> object:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": {
                    "model": GROUNDED_MODEL,
                    "api_key": "test-key",
                    "api_base": "https://grounded.invalid/v1",
                },
            }
        ],
        num_retries=0,
    )
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post(url__startswith="https://grounded.invalid/").respond(200, json=_grounded_gemini_body())
        return await router.acompletion(
            model="primary",
            messages=list(PARKED_PROMPT),
            litellm_logging_obj=logging_obj,
            litellm_call_id=logging_obj.litellm_call_id,
        )


def _proxy_with_a_search_allowance_counter(monkeypatch: pytest.MonkeyPatch) -> ProxyLogging:
    from litellm.caching.in_memory_cache import InMemoryCache
    from litellm.proxy import proxy_server

    proxy_logging: Final = ProxyLogging(user_api_key_cache=DualCache())
    monkeypatch.setattr(proxy_logging.internal_usage_cache.dual_cache, "redis_cache", InMemoryCache())
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging)
    return proxy_logging


@pytest.mark.asyncio
async def test_a_late_block_of_a_grounded_reply_inside_the_search_free_tier_bills_what_a_post_call_block_bills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.spend_tracking.cost_finalization import finalize_proxy_response_cost

    monkeypatch.setattr(litellm, "apply_search_free_tier", True)
    monkeypatch.setitem(
        litellm.model_cost,
        GROUNDED_MODEL,
        {
            "litellm_provider": "gemini",
            "mode": "chat",
            "input_cost_per_token": PARKED_INPUT_COST_PER_TOKEN,
            "output_cost_per_token": PARKED_OUTPUT_COST_PER_TOKEN,
            "supports_web_search": True,
            "web_search_billing_unit": "per_query",
            "search_context_cost_per_query": {
                size: PARKED_SEARCH_FEE_PER_QUERY
                for size in ("search_context_size_low", "search_context_size_medium", "search_context_size_high")
            },
            "search_free_requests": {"count": 2, "period": "month", "shared_group": "parked-grounding"},
        },
    )
    proxy_logging: Final = _proxy_with_a_search_allowance_counter(monkeypatch)
    post_call_blocked: Final = _parking_logging_obj(monkeypatch, call_id="post-call-blocked")
    served: Final = await _serve_grounded_reply(post_call_blocked)
    post_call_request: Final = _parked_request(post_call_blocked)
    prepare_response_cost(
        post_call_blocked, served, real_datetime.datetime(2026, 1, 1, 12, 0, 2, tzinfo=real_datetime.UTC)
    )
    await finalize_proxy_response_cost(post_call_blocked, served, 0.0)
    _flush_after_the_llm_call_raised(post_call_blocked)
    post_call_row: Final = await _fail_request(
        post_call_request,
        HTTPException(status_code=400, detail="post_call guardrail blocked the response"),
        proxy_logging,
    )
    late_blocked: Final = _parking_logging_obj(monkeypatch, call_id="late-blocked")
    await _serve_grounded_reply(late_blocked)

    late_row: Final = await _fail_request(
        _parked_request(late_blocked),
        HTTPException(status_code=400, detail="during_call guardrail blocked the request"),
        proxy_logging,
    )

    tokens_only: Final = 20 * PARKED_INPUT_COST_PER_TOKEN + 3 * PARKED_OUTPUT_COST_PER_TOKEN
    assert failure_row_response_cost(post_call_row) == pytest.approx(tokens_only), "the free tier waives the search fee"
    assert failure_row_response_cost(late_row) == pytest.approx(failure_row_response_cost(post_call_row))
    assert _billed_tokens(late_row) == _billed_tokens(post_call_row) == (20, 3)


@pytest.mark.asyncio
async def test_the_error_answering_a_late_block_charged_to_a_customer_adds_the_customer_margin_to_its_cost_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import ProxyException

    monkeypatch.setattr(litellm, "cost_margin_config", {"customer": 0.02})
    logging_obj: Final = _parking_logging_obj(monkeypatch)
    await _route_to_gemini(
        logging_obj,
        _gemini_body("STOP", 23, 12),
        request_fields={"metadata": {"user_api_key_customer_org_id": "customer-org"}},
    )
    processing: Final = ProxyBaseLLMRequestProcessing(data=_parked_request(logging_obj))

    with pytest.raises(ProxyException) as answered:
        await processing.handle_llm_api_exception(
            e=HTTPException(status_code=400, detail="during_call guardrail blocked the request"),
            user_api_key_dict=UserAPIKeyAuth(request_route="/chat/completions"),
            proxy_logging_obj=ProxyLogging(user_api_key_cache=DualCache()),
        )

    charged: Final = (23 * PARKED_INPUT_COST_PER_TOKEN + 12 * PARKED_OUTPUT_COST_PER_TOKEN) * 1.02
    assert float(answered.value.headers["x-litellm-response-cost"]) == pytest.approx(charged)
    assert failure_row_response_cost(processing.data) == pytest.approx(charged)


class _FailureCostRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.failure_costs: tuple[object, ...] = ()

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        payload: Final = kwargs.get("standard_logging_object")
        self.failure_costs = (*self.failure_costs, payload.get("response_cost") if isinstance(payload, dict) else None)


async def _refused_without_a_fallback(logging_obj: Logging) -> Exception:
    with pytest.raises(ContentPolicyViolationError) as refused:
        await _route_to_gemini(logging_obj, _gemini_body("SAFETY", 29, 0), max_fallbacks=0)
    return refused.value


async def _blocked_in_passthrough_after_the_reply(logging_obj: Logging) -> Exception:
    from litellm.exceptions import ModifyResponseException

    await _route_to_gemini(logging_obj, _gemini_body("STOP", 23, 12))
    return ModifyResponseException(
        message="flagged after the model answered", model="primary", request_data={}, guardrail_name="late-block"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fail_after_the_reply", "billed"),
    [
        pytest.param(_refused_without_a_fallback, 29 * PARKED_INPUT_COST_PER_TOKEN, id="refusal_without_fallback"),
        pytest.param(
            _blocked_in_passthrough_after_the_reply,
            23 * PARKED_INPUT_COST_PER_TOKEN + 12 * PARKED_OUTPUT_COST_PER_TOKEN,
            id="late_passthrough_block",
        ),
    ],
)
async def test_a_failure_callback_gets_the_billed_cost_of_a_parked_reply_the_request_failed_after(
    monkeypatch: pytest.MonkeyPatch,
    fail_after_the_reply: Callable[[Logging], Awaitable[Exception]],
    billed: float,
) -> None:
    recorder: Final = _FailureCostRecorder()
    logging_obj: Final = _parking_logging_obj(monkeypatch, callbacks=(recorder,))
    error: Final = await fail_after_the_reply(logging_obj)

    request_data: Final = await _fail(logging_obj, error)
    await drain_logging_tasks()
    await GLOBAL_LOGGING_WORKER.flush()

    assert recorder.failure_costs == (pytest.approx(billed),)
    assert failure_row_response_cost(request_data) == pytest.approx(billed)


RESPONSES_BRIDGED_REPLY: Final = {
    "id": "resp_bridged",
    "object": "response",
    "created_at": 1,
    "status": "completed",
    "model": "gpt-5.4-mini",
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Paris.", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
}


@pytest.mark.asyncio
async def test_a_passthrough_block_of_a_responses_bridged_reply_answers_with_the_usage_it_bills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.exceptions import ModifyResponseException
    from litellm.proxy.proxy_server import _passthrough_block_response

    logging_obj: Final = _parking_logging_obj(monkeypatch, model="openai/responses/gpt-5.4-mini")
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": {
                    "model": "openai/responses/gpt-5.4-mini",
                    "api_key": "test-key",
                    "api_base": "https://bridged.invalid/v1",
                    "input_cost_per_token": PARKED_INPUT_COST_PER_TOKEN,
                    "output_cost_per_token": PARKED_OUTPUT_COST_PER_TOKEN,
                },
            }
        ],
        num_retries=0,
    )
    with respx.mock(assert_all_called=False) as upstream:
        upstream.post(url__startswith="https://bridged.invalid/v1/responses").respond(200, json=RESPONSES_BRIDGED_REPLY)
        await router.acompletion(
            model="primary",
            messages=list(PARKED_PROMPT),
            litellm_logging_obj=logging_obj,
            litellm_call_id=logging_obj.litellm_call_id,
        )
    block: Final = ModifyResponseException(
        message="flagged after the model answered", model="primary", request_data={}, guardrail_name="late-block"
    )

    request_data: Final = await _fail(logging_obj, block)

    answered: Final = _passthrough_block_response(block).usage
    assert (answered.prompt_tokens, answered.completion_tokens) == _billed_tokens(request_data) == (5, 3)


@pytest.mark.asyncio
async def test_a_late_block_bills_the_guardrail_charge_recorded_on_the_request_once_on_top_of_the_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.cost.shared.guardrail_cost import proxy_recorded

    logging_obj: Final = _parking_logging_obj(monkeypatch)
    await _route_to_gemini(logging_obj, _gemini_body("STOP", 23, 12))
    charged_guardrail: Final = proxy_recorded(
        {"guardrail_name": "late-block", "guardrail_cost": 0.002, "guardrail_status": "guardrail_intervened"}
    )

    request_data: Final = await _fail_request(
        {**_parked_request(logging_obj), "metadata": {"standard_logging_guardrail_information": [charged_guardrail]}},
        HTTPException(status_code=400, detail="during_call guardrail blocked the request"),
    )

    reply_cost: Final = 23 * PARKED_INPUT_COST_PER_TOKEN + 12 * PARKED_OUTPUT_COST_PER_TOKEN
    assert failure_row_response_cost(request_data) == pytest.approx(reply_cost + 0.002)
