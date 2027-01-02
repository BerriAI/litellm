"""Pin ``ProxyLogging.post_call_failure_hook``, ``_is_proxy_only_llm_api_error``,
and ``_handle_logging_proxy_only_error``."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping
from datetime import datetime
from types import MappingProxyType
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from starlette.requests import Request

import litellm
from litellm.constants import PROXY_REJECTED_BEFORE_ROUTING_KEY
from litellm.cost.shared.guardrail_cost import proxy_recorded
from litellm.exceptions import BlockedPiiEntityError, GuardrailRaisedException, ModifyResponseException
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.proxy._types import ProxyErrorTypes, ProxyException, UserAPIKeyAuth
from litellm.proxy.db.db_spend_update_writer import DBSpendUpdateWriter
from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request
from litellm.proxy.utils import REJECTED_BEFORE_REQUEST_SETUP, REJECTED_BEFORE_REQUEST_SETUP_KEY, ProxyLogging
from litellm.types.utils import CachingDetails, StandardLoggingGuardrailInformation
from litellm.utils import Rules, function_setup


@pytest.fixture(autouse=True)
def _clear_caps_cache():
    ProxyLogging._callback_capabilities_cache.clear()
    yield
    ProxyLogging._callback_capabilities_cache.clear()


def _reply_block(*, log_as_failure: bool) -> ModifyResponseException:
    """A guardrail's block of the prompt, answered as a 200 reply: the LLM was never called."""
    return ModifyResponseException(
        message="blocked by guardrail",
        model="internal-model",
        request_data={},
        guardrail_name="deny-list",
        log_as_failure=log_as_failure,
    )


# ---------------------------------------------------------------------------
# _is_proxy_only_llm_api_error
# ---------------------------------------------------------------------------


def test_is_proxy_only_llm_api_truth_table(proxy_logging):
    """Pin the truth table of ``_is_proxy_only_llm_api_error`` in a single
    snapshot. Covers no-route, non-LLM route, HTTPException on LLM route,
    and auth-error short-circuit."""
    snapshot = {
        "no_route": proxy_logging._is_proxy_only_llm_api_error(original_exception=Exception(), route=None),
        "non_llm_route": proxy_logging._is_proxy_only_llm_api_error(
            original_exception=HTTPException(status_code=429, detail="rate"),
            route="/random/path",
        ),
        "http_on_llm_route": proxy_logging._is_proxy_only_llm_api_error(
            original_exception=HTTPException(status_code=429, detail="rate"),
            route="/chat/completions",
        ),
        "auth_short_circuit": proxy_logging._is_proxy_only_llm_api_error(
            original_exception=Exception("auth"),
            error_type=ProxyErrorTypes.auth_error,
            route="/chat/completions",
        ),
        "auth_short_circuit_on_queued_route": proxy_logging._is_proxy_only_llm_api_error(
            original_exception=Exception("auth"),
            error_type=ProxyErrorTypes.auth_error,
            route="/queue/chat/completions",
        ),
        "guardrail_raised_on_llm_route": proxy_logging._is_proxy_only_llm_api_error(
            original_exception=GuardrailRaisedException(guardrail_name="g", message="blocked"),
            route="/chat/completions",
        ),
        "presidio_block_on_llm_route": proxy_logging._is_proxy_only_llm_api_error(
            original_exception=BlockedPiiEntityError(entity_type="PHONE_NUMBER", guardrail_name="g"),
            route="/v1/messages",
        ),
        "presidio_block_of_a_refused_stream": proxy_logging._is_proxy_only_llm_api_error(
            original_exception=BlockedPiiEntityError(entity_type="PHONE_NUMBER", guardrail_name="g"),
            route="/v1/messages",
            stream_refused=True,
        ),
        "reply_block_on_llm_route": proxy_logging._is_proxy_only_llm_api_error(
            original_exception=_reply_block(log_as_failure=False),
            route="/chat/completions",
        ),
        "reply_block_asking_to_be_logged_on_llm_route": proxy_logging._is_proxy_only_llm_api_error(
            original_exception=_reply_block(log_as_failure=True),
            route="/chat/completions",
        ),
        "reply_block_asking_to_be_logged_on_non_llm_route": proxy_logging._is_proxy_only_llm_api_error(
            original_exception=_reply_block(log_as_failure=True),
            route="/random/path",
        ),
    }
    assert snapshot == {
        "no_route": False,
        "non_llm_route": False,
        "http_on_llm_route": True,
        "auth_short_circuit": True,
        "auth_short_circuit_on_queued_route": True,
        "guardrail_raised_on_llm_route": True,
        "presidio_block_on_llm_route": False,
        "presidio_block_of_a_refused_stream": True,
        "reply_block_on_llm_route": False,
        "reply_block_asking_to_be_logged_on_llm_route": True,
        "reply_block_asking_to_be_logged_on_non_llm_route": False,
    }


def test_is_proxy_only_llm_api_skips_dashboard_session_info_route_failures(proxy_logging):
    """An expired Admin UI session key refetching dashboard info routes must not
    write Request Log failure rows, while its LLM calls and other keys still do."""

    def decide(route: str, team_id: str | None) -> bool:
        return proxy_logging._is_proxy_only_llm_api_error(
            original_exception=Exception("Authentication Error - Expired Key"),
            error_type=ProxyErrorTypes.auth_error,
            route=route,
            team_id=team_id,
        )

    assert {
        "dashboard_key_list": decide("/key/list", "litellm-dashboard"),
        "dashboard_user_info": decide("/v2/user/info", "litellm-dashboard"),
        "dashboard_model_info": decide("/v2/model/info", "litellm-dashboard"),
        "dashboard_chat": decide("/chat/completions", "litellm-dashboard"),
        "team_key_list": decide("/key/list", "team-1"),
        "teamless_key_list": decide("/key/list", None),
    } == {
        "dashboard_key_list": False,
        "dashboard_user_info": False,
        "dashboard_model_info": False,
        "dashboard_chat": True,
        "team_key_list": True,
        "teamless_key_list": True,
    }


@pytest.mark.asyncio
async def test_post_call_failure_hook_skips_logging_for_dashboard_session_info_route(proxy_logging):
    proxy_logging._handle_logging_proxy_only_error = AsyncMock()
    await proxy_logging.post_call_failure_hook(
        request_data={},
        original_exception=Exception("Authentication Error - Expired Key"),
        user_api_key_dict=UserAPIKeyAuth(team_id="litellm-dashboard", request_route="/key/list"),
        error_type=ProxyErrorTypes.auth_error,
        route="/key/list",
    )
    proxy_logging._handle_logging_proxy_only_error.assert_not_awaited()


# ---------------------------------------------------------------------------
# post_call_failure_hook
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("log_as_failure", "reply_logs_success", "failure_events"),
    [(True, False, 1), (False, False, 0), (True, True, 0)],
    ids=["asks-to-be-logged", "does-not-ask", "its-reply-stream-logs-a-success"],
)
async def test_a_reply_style_block_of_the_prompt_reaches_the_failure_callbacks_once_and_only_when_it_asks(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    log_as_failure: bool,
    reply_logs_success: bool,
    failure_events: int,
) -> None:
    recorded: Final[list[dict[str, object]]] = []

    class _RecordingLogger(CustomLogger):
        async def async_log_failure_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
        ) -> None:
            recorded.append(kwargs)

    monkeypatch.setattr(litellm, "callbacks", [_RecordingLogger()])
    proxy_logging.alert_types = []

    await proxy_logging.post_call_failure_hook(
        request_data={"model": "internal-model", "messages": [{"role": "user", "content": "hi"}]},
        original_exception=_reply_block(log_as_failure=log_as_failure),
        user_api_key_dict=make_user_api_key_auth(request_route="/chat/completions"),
        route="/chat/completions",
        reply_logs_success=reply_logs_success,
    )

    assert len(recorded) == failure_events
    assert all(isinstance(kwargs["exception"], ModifyResponseException) for kwargs in recorded)


@pytest.mark.asyncio
async def test_a_failed_request_keeps_no_token_map_values(
    proxy_logging: ProxyLogging, make_user_api_key_auth: Callable[..., UserAPIKeyAuth], mock_callbacks_disabled: object
) -> None:
    proxy_logging.alert_types = []
    logging_obj: Final = Logging(
        model="gpt-4o",
        messages=[],
        stream=False,
        call_type="acompletion",
        start_time=datetime(2026, 1, 1),
        litellm_call_id="failed-call",
        function_id="failed-call",
    )
    logging_obj.guardrail_token_maps.open_slot("pii")
    logging_obj.guardrail_token_maps.keep("pii", {"<EMAIL_k7f>": "jane.doe@example.com"})
    request: Final[dict[str, object]] = {
        "litellm_call_id": "failed-call",
        "model": "gpt-4o",
        "litellm_logging_obj": logging_obj,
    }

    await proxy_logging.post_call_failure_hook(
        request_data=request,
        original_exception=ValueError("a later guardrail blocked the reply"),
        user_api_key_dict=make_user_api_key_auth(),
    )

    assert not logging_obj.guardrail_token_maps.restores_reply()


@pytest.mark.asyncio
async def test_post_call_failure_hook_no_callbacks_returns_none(
    proxy_logging, make_user_api_key_auth, mock_callbacks_disabled
):
    proxy_logging.alert_types = []
    request_data = {"litellm_call_id": "abc", "model": "m", "messages": []}
    out = await proxy_logging.post_call_failure_hook(
        request_data=request_data,
        original_exception=ValueError("oops"),
        user_api_key_dict=make_user_api_key_auth(),
    )
    snapshot = {
        "out_is_none": out is None,
        "litellm_logging_obj_popped": "litellm_logging_obj" not in request_data,
        "call_id_preserved": request_data["litellm_call_id"] == "abc",
        "first_api_call_start_time_present": "first_api_call_start_time" in request_data,
    }
    assert snapshot == {
        "out_is_none": True,
        "litellm_logging_obj_popped": True,
        "call_id_preserved": True,
        "first_api_call_start_time_present": False,
    }


@pytest.mark.asyncio
async def test_post_call_failure_hook_attributes_single_router_deployment(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    from litellm.proxy import proxy_server

    recorded: list[dict] = []

    class _RecordingLogger(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            recorded.append(kwargs)

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "internal-model",
                    "litellm_params": {"model": "openai/gpt-4.1", "api_key": "sk-test"},
                    "model_info": {"provider": "acme"},
                }
            ]
        ),
    )
    monkeypatch.setattr(litellm, "callbacks", [_RecordingLogger()])
    proxy_logging.alert_types = []

    await proxy_logging.post_call_failure_hook(
        request_data={"model": "internal-model", "messages": [{"role": "user", "content": "hi"}]},
        original_exception=HTTPException(status_code=403, detail="blocked"),
        user_api_key_dict=make_user_api_key_auth(request_route="/chat/completions"),
        route="/chat/completions",
    )

    assert len(recorded) == 1
    kwargs = recorded[0]
    assert kwargs["custom_llm_provider"] == "openai"
    assert kwargs["litellm_params"]["custom_llm_provider"] == "openai"
    assert kwargs["litellm_params"]["metadata"]["model_info"]["provider"] == "acme"
    assert kwargs["litellm_params"]["metadata"]["deployment"] == "openai/gpt-4.1"
    assert kwargs["litellm_params"][PROXY_REJECTED_BEFORE_ROUTING_KEY] is True
    assert kwargs["standard_logging_object"]["custom_llm_provider"] == "openai"
    assert (
        kwargs["standard_logging_object"]["model_id"] == proxy_server.llm_router.get_model_list()[0]["model_info"]["id"]
    )


@pytest.mark.asyncio
async def test_post_call_failure_hook_attributes_no_deployment_to_a_model_name_holding_a_newline(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    from litellm.proxy import proxy_server

    recorded: list[dict] = []

    class _RecordingLogger(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            recorded.append(kwargs)

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(model_list=[{"model_name": "openai/*", "litellm_params": {"model": "openai/*", "api_key": "k"}}]),
    )
    monkeypatch.setattr(litellm, "callbacks", [_RecordingLogger()])
    proxy_logging.alert_types = []

    async def reject(model: str) -> None:
        await proxy_logging.post_call_failure_hook(
            request_data={"model": model, "messages": [{"role": "user", "content": "hi"}]},
            original_exception=HTTPException(status_code=400, detail="rejected"),
            user_api_key_dict=make_user_api_key_auth(request_route="/chat/completions"),
            route="/chat/completions",
        )

    await reject("openai/gpt-4.1")
    await reject("openai/gpt-4.1\nfoo")

    assert [(kwargs["litellm_params"].get("metadata") or {}).get("deployment") for kwargs in recorded] == [
        "openai/gpt-4.1",
        None,
    ]


@pytest.mark.asyncio
async def test_pre_routing_reject_spend_log_keeps_public_model_group(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    from litellm.proxy import proxy_server
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

    recorded: list[dict] = []

    class _RecordingLogger(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            recorded.append(kwargs)

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "internal-model",
                    "litellm_params": {"model": "openai/gpt-4.1", "api_key": "sk-test"},
                }
            ]
        ),
    )
    monkeypatch.setattr(litellm, "callbacks", [_RecordingLogger()])
    proxy_logging.alert_types = []

    await proxy_logging.post_call_failure_hook(
        request_data={"model": "internal-model", "messages": [{"role": "user", "content": "hi"}]},
        original_exception=HTTPException(status_code=401, detail="blocked key"),
        user_api_key_dict=make_user_api_key_auth(request_route="/chat/completions"),
        route="/chat/completions",
    )

    assert len(recorded) == 1
    assert recorded[0]["standard_logging_object"]["model_group"] == "internal-model"
    now: Final = datetime.now()
    payload = get_logging_payload(
        kwargs={**recorded[0], "completion_start_time": now}, response_obj=None, start_time=now, end_time=now
    )
    assert payload["model"] == "openai/gpt-4.1"
    assert payload["model_group"] == "internal-model"


@pytest.mark.asyncio
async def test_post_call_failure_hook_keeps_router_stamped_metadata_for_post_call_failures(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """A post-call guardrail block arrives after the provider handoff with the router's own
    ``model_info`` in the request metadata. The pre-routing flag must stay off so deployment
    metrics keep attributing the failure to the deployment that actually served the call."""
    from litellm.proxy import proxy_server

    recorded: list[dict] = []

    class _RecordingLogger(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            recorded.append(kwargs)

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "internal-model",
                    "litellm_params": {"model": "openai/gpt-4.1", "api_key": "sk-test"},
                    "model_info": {"id": "routed-deployment"},
                }
            ]
        ),
    )
    monkeypatch.setattr(litellm, "callbacks", [_RecordingLogger()])
    proxy_logging.alert_types = []

    request_data = {
        "litellm_call_id": "post-call-guardrail",
        "model": "internal-model",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {"model_info": {"id": "routed-deployment", "served": True}},
    }
    logging_obj, request_data = litellm.utils.function_setup(
        original_function="acompletion", rules_obj=litellm.utils.Rules(), start_time=datetime.now(), **request_data
    )
    logging_obj.model_call_details["first_api_call_start_time"] = datetime.now()
    request_data["litellm_logging_obj"] = logging_obj

    await proxy_logging.post_call_failure_hook(
        request_data=request_data,
        original_exception=GuardrailRaisedException(guardrail_name="g", message="response blocked"),
        user_api_key_dict=make_user_api_key_auth(request_route="/chat/completions"),
        route="/chat/completions",
    )

    assert len(recorded) == 1
    kwargs = recorded[0]
    assert kwargs["litellm_params"]["metadata"]["model_info"] == {"id": "routed-deployment", "served": True}
    assert PROXY_REJECTED_BEFORE_ROUTING_KEY not in kwargs["litellm_params"]
    assert kwargs["standard_logging_object"]["model_id"] == "routed-deployment"


@pytest.mark.asyncio
async def test_post_call_failure_hook_keeps_deployment_attribution_for_cache_hit_post_call_failures(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """A post-call guardrail blocks a response served from the litellm cache. No provider call was made,
    so ``first_api_call_start_time`` is unset, but the router did pick the deployment: the pre-routing
    flag must stay off so ``litellm_deployment_failure_responses`` keeps its model_id and provider labels."""
    from litellm.proxy import proxy_server

    recorded: list[dict] = []

    class _RecordingLogger(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            recorded.append(kwargs)

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "internal-model",
                    "litellm_params": {"model": "openai/gpt-4.1", "api_key": "sk-test"},
                    "model_info": {"id": "routed-deployment"},
                }
            ]
        ),
    )
    monkeypatch.setattr(litellm, "callbacks", [_RecordingLogger()])
    proxy_logging.alert_types = []

    request_data = {
        "litellm_call_id": "cache-hit-post-call-guardrail",
        "model": "internal-model",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {"model_info": {"id": "routed-deployment"}},
    }
    logging_obj, request_data = litellm.utils.function_setup(
        original_function="acompletion", rules_obj=litellm.utils.Rules(), start_time=datetime.now(), **request_data
    )
    logging_obj.caching_details = CachingDetails(cache_hit=True, cache_duration_ms=1.0)
    request_data["litellm_logging_obj"] = logging_obj

    await proxy_logging.post_call_failure_hook(
        request_data=request_data,
        original_exception=GuardrailRaisedException(guardrail_name="g", message="response blocked"),
        user_api_key_dict=make_user_api_key_auth(request_route="/chat/completions"),
        route="/chat/completions",
    )

    assert len(recorded) == 1
    kwargs = recorded[0]
    assert PROXY_REJECTED_BEFORE_ROUTING_KEY not in kwargs["litellm_params"], kwargs["litellm_params"]
    assert kwargs["standard_logging_object"]["model_id"] == "routed-deployment"
    assert kwargs["standard_logging_object"]["custom_llm_provider"] == "openai"
    assert kwargs["model"] == "internal-model"
    assert kwargs["litellm_params"]["custom_llm_provider"] == "openai"


@pytest.mark.asyncio
async def test_post_call_failure_hook_flags_pre_routing_reject_despite_caller_model_info(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """A key allowed to override pricing keeps caller-supplied ``metadata.model_info``. A reject
    before any provider handoff must still carry the pre-routing flag so deployment metrics do
    not record an outage for a deployment the request never reached."""
    from litellm.proxy import proxy_server

    recorded: list[dict] = []

    class _RecordingLogger(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            recorded.append(kwargs)

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "internal-model",
                    "litellm_params": {"model": "openai/gpt-4.1", "api_key": "sk-test"},
                    "model_info": {"id": "real-deployment"},
                }
            ]
        ),
    )
    monkeypatch.setattr(litellm, "callbacks", [_RecordingLogger()])
    proxy_logging.alert_types = []

    await proxy_logging.post_call_failure_hook(
        request_data={
            "model": "internal-model",
            "messages": [{"role": "user", "content": "hi"}],
            "metadata": {"model_info": {"id": "spoofed-deployment"}},
        },
        original_exception=HTTPException(status_code=429, detail="key over limit"),
        user_api_key_dict=make_user_api_key_auth(request_route="/chat/completions"),
        route="/chat/completions",
    )

    assert len(recorded) == 1
    kwargs = recorded[0]
    assert kwargs["litellm_params"][PROXY_REJECTED_BEFORE_ROUTING_KEY] is True
    assert kwargs["litellm_params"]["custom_llm_provider"] == "openai"


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_field", ["metadata", "litellm_metadata"])
async def test_pre_routing_reject_logs_the_configured_deployment_over_caller_metadata(
    proxy_logging, make_user_api_key_auth, monkeypatch, metadata_field: str
):
    from litellm.proxy import proxy_server
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

    recorded: list[dict] = []

    class _RecordingLogger(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            recorded.append(kwargs)

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "internal-model",
                    "litellm_params": {"model": "openai/gpt-4.1", "api_key": "sk-test"},
                }
            ]
        ),
    )
    monkeypatch.setattr(litellm, "callbacks", [_RecordingLogger()])
    proxy_logging.alert_types = []
    request_data: Final[dict[str, object]] = {
        "model": "internal-model",
        "messages": [{"role": "user", "content": "hi"}],
        "litellm_call_id": "caller-routing-metadata",
        metadata_field: {"deployment": "openai/caller-chosen", "model_group": "caller-group"},
    }
    logging_obj, _ = litellm.utils.function_setup(
        original_function="acompletion", rules_obj=litellm.utils.Rules(), start_time=datetime.now(), **request_data
    )

    await proxy_logging.post_call_failure_hook(
        request_data={**request_data, "litellm_logging_obj": logging_obj},
        original_exception=HTTPException(status_code=400, detail="Content blocked"),
        user_api_key_dict=make_user_api_key_auth(request_route="/chat/completions"),
        route="/chat/completions",
    )

    assert len(recorded) == 1
    now: Final = datetime.now()
    payload: Final = get_logging_payload(
        kwargs={**recorded[0], "completion_start_time": now}, response_obj=None, start_time=now, end_time=now
    )
    standard_logging_object: Final = recorded[0]["standard_logging_object"]
    assert {
        "logged_model": standard_logging_object["model"],
        "logged_model_group": standard_logging_object["model_group"],
        "spend_model": payload["model"],
        "spend_model_group": payload["model_group"],
    } == {
        "logged_model": "openai/gpt-4.1",
        "logged_model_group": "internal-model",
        "spend_model": "openai/gpt-4.1",
        "spend_model_group": "internal-model",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(("error_type", "logged_tags"), [(ProxyErrorTypes.auth_error, []), (None, ["checkout"])])
async def test_proxy_only_failure_log_keeps_caller_tags_only_after_auth(
    proxy_logging, monkeypatch, error_type: ProxyErrorTypes | None, logged_tags: list[str]
):
    from litellm.proxy import proxy_server

    recorded: list[dict] = []

    class _RecordingLogger(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            recorded.append(kwargs)

    monkeypatch.setattr(proxy_server, "llm_router", None)
    monkeypatch.setattr(litellm, "callbacks", [_RecordingLogger()])
    proxy_logging.alert_types = []

    await proxy_logging.post_call_failure_hook(
        request_data={
            "model": "internal-model",
            "messages": [{"role": "user", "content": "hi"}],
            "metadata": {"tags": ["checkout"]},
        },
        original_exception=HTTPException(status_code=401, detail="Invalid proxy server token passed"),
        user_api_key_dict=UserAPIKeyAuth(request_route="/chat/completions"),
        error_type=error_type,
        route="/chat/completions",
    )

    assert len(recorded) == 1
    assert recorded[0]["standard_logging_object"]["request_tags"] == logged_tags


@pytest.mark.asyncio
async def test_post_call_failure_hook_attribution_does_not_count_against_the_deployment(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """The router's failure callbacks run on this path too. A proxy-side reject must not
    bump the deployment's failure or rpm counters, or a key hitting its own limit
    could cool down the only deployment for everyone."""
    from litellm.proxy import proxy_server

    router = litellm.Router(
        model_list=[
            {
                "model_name": "internal-model",
                "litellm_params": {"model": "openai/gpt-4.1", "api_key": "sk-test", "rpm": 100},
            }
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    proxy_logging.alert_types = []
    deployment_id = router.get_model_list()[0]["model_info"]["id"]

    for status in (403, 429):
        await proxy_logging.post_call_failure_hook(
            request_data={"model": "internal-model", "messages": [{"role": "user", "content": "hi"}]},
            original_exception=HTTPException(status_code=status, detail="blocked"),
            user_api_key_dict=make_user_api_key_auth(request_route="/chat/completions"),
            route="/chat/completions",
        )
    pending = asyncio.all_tasks() - {asyncio.current_task()}
    await asyncio.gather(*pending, return_exceptions=True)

    deployment_keys = [key for key in router.cache.in_memory_cache.cache_dict if deployment_id in key]
    assert deployment_keys == [], f"proxy reject was counted against the deployment: {deployment_keys}"


@pytest.mark.asyncio
async def test_post_call_failure_hook_attributes_the_keys_team_deployment_over_the_global_group(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """A team key requesting its team public model name must be attributed to the team's
    deployment, not to a global group that happens to share the public name."""
    from litellm.proxy import proxy_server

    recorded: list[dict] = []

    class _RecordingLogger(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            recorded.append(kwargs)

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "shared-name",
                    "litellm_params": {"model": "openai/gpt-4.1", "api_key": "sk-test"},
                    "model_info": {"id": "global-deployment"},
                },
                {
                    "model_name": "shared-name_test-team_deadbeef",
                    "litellm_params": {"model": "anthropic/claude-sonnet-4-5", "api_key": "sk-test"},
                    "model_info": {
                        "id": "team-deployment",
                        "team_id": "test-team",
                        "team_public_model_name": "shared-name",
                    },
                },
            ]
        ),
    )
    monkeypatch.setattr(litellm, "callbacks", [_RecordingLogger()])
    proxy_logging.alert_types = []

    await proxy_logging.post_call_failure_hook(
        request_data={"model": "shared-name", "messages": [{"role": "user", "content": "hi"}]},
        original_exception=HTTPException(status_code=429, detail="rate limited"),
        user_api_key_dict=make_user_api_key_auth(team_id="test-team", request_route="/chat/completions"),
        route="/chat/completions",
    )

    assert len(recorded) == 1
    kwargs = recorded[0]
    assert kwargs["custom_llm_provider"] == "anthropic"
    assert kwargs["litellm_params"]["metadata"]["deployment"] == "anthropic/claude-sonnet-4-5"
    assert kwargs["standard_logging_object"]["model_id"] == "team-deployment"


@pytest.mark.asyncio
async def test_post_call_failure_hook_omits_provider_for_mixed_router_deployments(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    from litellm.proxy import proxy_server

    recorded: list[dict] = []

    class _RecordingLogger(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            recorded.append(kwargs)

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "internal-model",
                    "litellm_params": {"model": "openai/gpt-4.1", "api_key": "sk-test"},
                },
                {
                    "model_name": "internal-model",
                    "litellm_params": {"model": "anthropic/claude-sonnet-4-5", "api_key": "sk-test"},
                },
            ]
        ),
    )
    monkeypatch.setattr(litellm, "callbacks", [_RecordingLogger()])
    proxy_logging.alert_types = []

    await proxy_logging.post_call_failure_hook(
        request_data={"model": "internal-model", "messages": [{"role": "user", "content": "hi"}]},
        original_exception=HTTPException(status_code=403, detail="blocked"),
        user_api_key_dict=make_user_api_key_auth(request_route="/chat/completions"),
        route="/chat/completions",
    )

    assert len(recorded) == 1
    kwargs = recorded[0]
    assert kwargs.get("custom_llm_provider") is None
    assert "model_info" not in (kwargs["litellm_params"].get("metadata") or {})


@pytest.mark.asyncio
@pytest.mark.parametrize("requested_model", ["internal-model", "internal-alias"])
async def test_pre_routing_reject_logs_the_model_group_of_a_multi_deployment_group(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    monkeypatch: pytest.MonkeyPatch,
    requested_model: str,
) -> None:
    from litellm.proxy import proxy_server

    recorded: Final[list[dict[str, dict[str, object]]]] = []

    class _RecordingLogger(CustomLogger):
        async def async_log_failure_event(
            self, kwargs: dict[str, dict[str, object]], response_obj: object, start_time: object, end_time: object
        ) -> None:
            recorded.append(kwargs)

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "internal-model",
                    "litellm_params": {"model": "openai/gpt-4.1", "api_key": "<API_KEY>"},
                    "model_info": {"id": "first-deployment"},
                },
                {
                    "model_name": "internal-model",
                    "litellm_params": {"model": "anthropic/claude-sonnet-4-5", "api_key": "<API_KEY>"},
                    "model_info": {"id": "second-deployment"},
                },
            ],
            model_group_alias={"internal-alias": "internal-model"},
        ),
    )
    monkeypatch.setattr(litellm, "callbacks", [_RecordingLogger()])
    proxy_logging.alert_types = []

    await proxy_logging.post_call_failure_hook(
        request_data={"model": requested_model, "messages": [{"role": "user", "content": "hi"}]},
        original_exception=HTTPException(status_code=429, detail="Rate limit exceeded for model_per_key"),
        user_api_key_dict=make_user_api_key_auth(request_route="/chat/completions"),
        route="/chat/completions",
    )

    assert len(recorded) == 1
    standard_logging_object: Final = recorded[0]["standard_logging_object"]
    assert {
        "model_group": standard_logging_object["model_group"],
        "model_id": standard_logging_object["model_id"],
    } == {"model_group": requested_model, "model_id": ""}


@pytest.mark.asyncio
async def test_post_call_failure_hook_omits_provider_when_a_deployment_does_not_resolve(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """One deployment resolves to openai and its sibling resolves to nothing: the group
    is not known to be single-provider, so no provider is stamped on the failure."""
    from litellm.proxy import proxy_server

    recorded: list[dict] = []

    class _RecordingLogger(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            recorded.append(kwargs)

    router = MagicMock()
    router.get_model_list.return_value = [
        {"model_name": "internal-model", "litellm_params": {"model": "openai/gpt-4.1"}},
        {"model_name": "internal-model", "litellm_params": {"model": "unmapped-model-with-no-provider"}},
    ]
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "callbacks", [_RecordingLogger()])
    proxy_logging.alert_types = []

    await proxy_logging.post_call_failure_hook(
        request_data={"model": "internal-model", "messages": [{"role": "user", "content": "hi"}]},
        original_exception=HTTPException(status_code=403, detail="blocked"),
        user_api_key_dict=make_user_api_key_auth(request_route="/chat/completions"),
        route="/chat/completions",
    )

    assert len(recorded) == 1
    kwargs = recorded[0]
    assert kwargs.get("custom_llm_provider") is None
    assert kwargs["litellm_params"].get("custom_llm_provider") is None


@pytest.mark.asyncio
async def test_handle_logging_proxy_only_path_attributes_with_read_only_metadata(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """With a logging object already on the request, allowlisted metadata is kept,
    a read-only mapping must not crash the stamp, and the failure handler receives provider attribution."""
    from litellm.proxy import proxy_server

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "internal-model",
                    "litellm_params": {"model": "openai/gpt-4.1", "api_key": "sk-test"},
                    "model_info": {"provider": "acme"},
                }
            ]
        ),
    )
    logging_obj = MagicMock()
    logging_obj.call_type = "acompletion"
    logging_obj.model_call_details = {}
    logging_obj.litellm_params = {"metadata": {"preexisting": "logged"}}
    logging_obj.async_failure_handler = AsyncMock()
    guardrail_info: Final = [
        {
            "guardrail_name": "local-block",
            "guardrail_status": "guardrail_intervened",
            "guardrail_cost": 0.25,
        }
    ]

    await proxy_logging._handle_logging_proxy_only_error(
        request_data={
            "litellm_logging_obj": logging_obj,
            "model": "internal-model",
            "messages": [{"role": "user", "content": "hi"}],
            "metadata": MappingProxyType(
                {"tags": ["checkout"], "standard_logging_guardrail_information": guardrail_info}
            ),
        },
        user_api_key_dict=make_user_api_key_auth(request_route="/chat/completions", key_alias="frozen"),
        route="/chat/completions",
        original_exception=HTTPException(status_code=403, detail="blocked"),
    )

    assert logging_obj.async_failure_handler.called
    update_kwargs = logging_obj.update_environment_variables.call_args.kwargs
    assert update_kwargs["custom_llm_provider"] == "openai"
    assert update_kwargs["litellm_params"]["custom_llm_provider"] == "openai"
    assert {key: update_kwargs["litellm_params"]["metadata"][key] for key in ("preexisting", "user_api_key_alias")} == {
        "preexisting": "logged",
        "user_api_key_alias": "frozen",
    }
    assert update_kwargs["litellm_params"]["metadata"]["tags"] == ["checkout"]
    assert update_kwargs["litellm_params"]["metadata"]["standard_logging_guardrail_information"] == guardrail_info


@pytest.mark.asyncio
async def test_post_call_failure_hook_fires_without_router_attribution(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    from litellm.proxy import proxy_server

    recorded: list[dict] = []

    class _RecordingLogger(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            recorded.append(kwargs)

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "different-model",
                    "litellm_params": {"model": "openai/gpt-4.1", "api_key": "sk-test"},
                }
            ]
        ),
    )
    monkeypatch.setattr(litellm, "callbacks", [_RecordingLogger()])
    proxy_logging.alert_types = []

    await proxy_logging.post_call_failure_hook(
        request_data={"model": "internal-model", "messages": [{"role": "user", "content": "hi"}]},
        original_exception=HTTPException(status_code=403, detail="blocked"),
        user_api_key_dict=make_user_api_key_auth(request_route="/chat/completions"),
        route="/chat/completions",
    )

    assert len(recorded) == 1
    kwargs = recorded[0]
    assert kwargs.get("custom_llm_provider") is None
    assert "model_info" not in (kwargs["litellm_params"].get("metadata") or {})


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [123, ["internal-model"], {"name": "internal-model"}, None])
async def test_post_call_failure_hook_fires_for_non_string_model(
    proxy_logging, make_user_api_key_auth, monkeypatch, model: object
):
    """A body whose ``model`` is not a string is rejected by the proxy before routing; its
    failure callback must still fire, unattributed, instead of a TypeError escaping the hook."""
    from litellm.proxy import proxy_server

    recorded: list[dict] = []

    class _RecordingLogger(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            recorded.append(kwargs)

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "internal-model",
                    "litellm_params": {"model": "openai/gpt-4.1", "api_key": "sk-test"},
                }
            ]
        ),
    )
    monkeypatch.setattr(litellm, "callbacks", [_RecordingLogger()])
    proxy_logging.alert_types = []

    await proxy_logging.post_call_failure_hook(
        request_data={"model": model, "messages": [{"role": "user", "content": "hi"}]},
        original_exception=HTTPException(status_code=400, detail="'model' must be a string."),
        user_api_key_dict=make_user_api_key_auth(request_route="/chat/completions"),
        route="/chat/completions",
    )

    assert len(recorded) == 1
    kwargs = recorded[0]
    assert kwargs.get("custom_llm_provider") is None
    assert "model_info" not in (kwargs["litellm_params"].get("metadata") or {})


@pytest.mark.asyncio
async def test_post_call_failure_hook_callback_returns_http_exception(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    transformed = HTTPException(status_code=418, detail="teapot")

    class _Cb(CustomLogger):
        async def async_post_call_failure_hook(self, **kwargs):  # type: ignore[override]
            return transformed

    monkeypatch.setattr(litellm, "callbacks", [_Cb()])
    proxy_logging.alert_types = []
    out = await proxy_logging.post_call_failure_hook(
        request_data={"litellm_call_id": "abc"},
        original_exception=ValueError("oops"),
        user_api_key_dict=make_user_api_key_auth(),
    )
    assert out is transformed


@pytest.mark.asyncio
async def test_post_call_failure_hook_callback_raises_http_exception_first_wins(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    err = HTTPException(status_code=418, detail="raised teapot")

    class _Cb(CustomLogger):
        async def async_post_call_failure_hook(self, **kwargs):  # type: ignore[override]
            raise err

    monkeypatch.setattr(litellm, "callbacks", [_Cb()])
    proxy_logging.alert_types = []
    out = await proxy_logging.post_call_failure_hook(
        request_data={"litellm_call_id": "abc"},
        original_exception=ValueError("oops"),
        user_api_key_dict=make_user_api_key_auth(),
    )
    assert out is err


@pytest.mark.asyncio
async def test_post_call_failure_hook_non_http_exception_in_callback_swallowed(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    class _Cb(CustomLogger):
        async def async_post_call_failure_hook(self, **kwargs):  # type: ignore[override]
            raise RuntimeError("non-http inside cb")

    monkeypatch.setattr(litellm, "callbacks", [_Cb()])
    proxy_logging.alert_types = []
    out = await proxy_logging.post_call_failure_hook(
        request_data={"litellm_call_id": "abc"},
        original_exception=ValueError("oops"),
        user_api_key_dict=make_user_api_key_auth(),
    )
    assert out is None


@pytest.mark.asyncio
@pytest.mark.parametrize("logging_value", (None, "caller-controlled", {"baseline_cache_context": "untrusted"}))
async def test_terminal_baseline_cleanup_ignores_missing_or_untrusted_logging(
    proxy_logging: ProxyLogging, monkeypatch: pytest.MonkeyPatch, logging_value: object
) -> None:
    monkeypatch.setattr(litellm, "callbacks", ())
    proxy_logging.alert_types = []  # rebind-ok: isolate the fixture-owned alert configuration
    request_data: Final = {"litellm_call_id": "untrusted-logging", "litellm_logging_obj": logging_value}
    result: Final = await proxy_logging.post_call_failure_hook(  # pyright: ignore[reportUnknownMemberType]  # exercise the existing proxy terminal owner with its legacy request dictionary contract
        request_data=request_data,
        original_exception=ValueError("original provider failure"),
        user_api_key_dict=UserAPIKeyAuth(request_route="/v1/messages"),
    )
    assert result is None
    assert "litellm_logging_obj" not in request_data


# ---------------------------------------------------------------------------
# _handle_logging_proxy_only_error
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_handle_logging_proxy_only_path_uses_existing_logging_obj(proxy_logging, make_user_api_key_auth):
    logging_obj = MagicMock()
    logging_obj.call_type = "acompletion"
    logging_obj.model_call_details = {}
    logging_obj.async_failure_handler = AsyncMock()

    request_data = {
        "litellm_logging_obj": logging_obj,
        "messages": [{"role": "user", "content": "x"}],
        "model": "m",
        "metadata": {},
    }
    await proxy_logging._handle_logging_proxy_only_error(
        request_data=request_data,
        user_api_key_dict=make_user_api_key_auth(),
        route="/chat/completions",
        original_exception=HTTPException(status_code=429, detail="rate"),
    )
    from litellm.constants import LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL

    snapshot = {
        "input_logged": "messages" in logging_obj.model_call_details,
        "call_type_normalized": logging_obj.call_type,
        "marker_present": logging_obj.model_call_details.get(LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL) is True,
        "async_failure_called": logging_obj.async_failure_handler.called,
    }
    assert snapshot == {
        "input_logged": True,
        "call_type_normalized": "acompletion",
        "marker_present": True,
        "async_failure_called": True,
    }


@pytest.mark.asyncio
async def test_handle_logging_proxy_only_path_skips_for_pass_through(proxy_logging, make_user_api_key_auth):
    from litellm.types.utils import CallTypes

    logging_obj = MagicMock()
    logging_obj.call_type = CallTypes.pass_through.value
    logging_obj.model_call_details = {}
    logging_obj.async_failure_handler = AsyncMock()
    logging_obj.pre_call = MagicMock()
    request_data = {
        "litellm_logging_obj": logging_obj,
        "messages": [{"role": "user"}],
        "model": "m",
    }
    await proxy_logging._handle_logging_proxy_only_error(
        request_data=request_data,
        user_api_key_dict=make_user_api_key_auth(),
        route="/chat/completions",
        original_exception=HTTPException(status_code=429, detail="rate"),
    )
    logging_obj.pre_call.assert_not_called()
    logging_obj.async_failure_handler.assert_not_called()


@pytest.mark.asyncio
async def test_handle_logging_proxy_only_path_no_logging_obj_creates_one(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    fake_logging_obj = MagicMock()
    fake_logging_obj.call_type = "acompletion"
    fake_logging_obj.model_call_details = {}
    fake_logging_obj.async_failure_handler = AsyncMock()

    def fake_function_setup(**kwargs):
        return fake_logging_obj, {}

    monkeypatch.setattr(litellm.utils, "function_setup", fake_function_setup)
    request_data = {"messages": [{"role": "user"}], "model": "m"}
    await proxy_logging._handle_logging_proxy_only_error(
        request_data=request_data,
        user_api_key_dict=make_user_api_key_auth(),
        route="/chat/completions",
        original_exception=HTTPException(status_code=429, detail="rate"),
    )
    assert "litellm_call_id" in request_data
    fake_logging_obj.async_failure_handler.assert_called_once()


@pytest.mark.asyncio
async def test_handle_logging_proxy_only_path_propagates_async_failure_raises(proxy_logging, make_user_api_key_auth):
    logging_obj = MagicMock()
    logging_obj.call_type = "acompletion"
    logging_obj.model_call_details = {}
    logging_obj.async_failure_handler = AsyncMock(side_effect=RuntimeError("boom"))
    request_data = {
        "litellm_logging_obj": logging_obj,
        "messages": [{"role": "user"}],
        "model": "m",
    }
    with pytest.raises(RuntimeError):
        await proxy_logging._handle_logging_proxy_only_error(
            request_data=request_data,
            user_api_key_dict=make_user_api_key_auth(),
            route="/chat/completions",
            original_exception=Exception("x"),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route, request_data, expected_call_type",
    [
        ("/v1/chat/completions", {}, "acompletion"),
        ("/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]}, "acompletion"),
        ("/v1/messages", {"model": "m", "messages": [{"role": "user", "content": "hi"}]}, "anthropic_messages"),
        ("/v1/responses", {"model": "m", "input": "hi"}, "aresponses"),
        ("/v1/embeddings", {"model": "m", "input": ["hi"]}, "aembedding"),
        ("/model/info", {}, "/model/info"),
    ],
)
async def test_post_call_failure_hook_lifts_route_call_type_for_gate_rejections(
    proxy_logging, make_user_api_key_auth, route, request_data, expected_call_type
):
    """Regression for LIT-5884: the matched route, not the body shape, sets the
    spend-log call_type for requests rejected before dispatch."""
    proxy_logging.alert_types = []
    await proxy_logging.post_call_failure_hook(
        request_data=request_data,
        original_exception=Exception("Authentication Error, No api key passed in."),
        user_api_key_dict=make_user_api_key_auth(request_route=route),
        error_type=ProxyErrorTypes.auth_error,
        route=route,
    )
    assert request_data["call_type"] == expected_call_type
    assert "start_time" in request_data


@pytest.mark.asyncio
async def test_post_call_failure_hook_falls_back_to_body_shape_without_a_route(proxy_logging, make_user_api_key_auth):
    proxy_logging.alert_types = []
    request_data = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    await proxy_logging.post_call_failure_hook(
        request_data=request_data,
        original_exception=Exception("Authentication Error, No api key passed in."),
        user_api_key_dict=make_user_api_key_auth(request_route="/chat/completions"),
        error_type=ProxyErrorTypes.auth_error,
    )
    assert request_data["call_type"] == "acompletion"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call_type, body",
    [
        ("anthropic_messages", {"model": "m", "messages": [{"role": "user", "content": "hi"}]}),
        ("aresponses", {"model": "m", "input": [{"role": "user", "content": "hi"}]}),
        ("acompact_responses", {"model": "m", "input": [{"role": "user", "content": "hi"}]}),
    ],
)
async def test_post_call_failure_hook_keeps_the_call_type_request_setup_logged(
    proxy_logging: ProxyLogging,
    make_user_api_key_auth: Callable[..., UserAPIKeyAuth],
    call_type: str,
    body: dict[str, object],
) -> None:
    """A request rejected after request setup already carries its endpoint's call type, so the body
    shape must not relabel a /v1/messages rejection as a chat completion or a list-input /v1/responses
    rejection as an embedding."""
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

    proxy_logging.alert_types = []
    request_data: Final = {
        **body,
        "litellm_logging_obj": LiteLLMLoggingObj(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type=call_type,
            start_time=datetime.now(),
            litellm_call_id=f"test_keeps_{call_type}",
            function_id=f"test_keeps_{call_type}",
        ),
        "metadata": {},
    }
    await proxy_logging.post_call_failure_hook(
        request_data=request_data,
        original_exception=HTTPException(status_code=400, detail="tools must be a list"),
        user_api_key_dict=make_user_api_key_auth(request_route="/v1/messages"),
    )
    assert request_data["call_type"] == call_type


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["/v1/files", "/files/file-abc", "/v1/containers"])
async def test_post_call_failure_hook_keeps_the_route_for_multi_operation_routes(
    proxy_logging, make_user_api_key_auth, route
):
    """Routes shared by several operations (POST create vs GET list) cannot be attributed without the
    method, so a rejected request there is filed under its route, not under whichever operation the
    mapping lists first."""
    proxy_logging.alert_types = []
    request_data: dict = {}
    await proxy_logging.post_call_failure_hook(
        request_data=request_data,
        original_exception=Exception("Authentication Error, No api key passed in."),
        user_api_key_dict=make_user_api_key_auth(request_route=route),
        error_type=ProxyErrorTypes.auth_error,
        route=route,
    )
    assert request_data["call_type"] == route


@pytest.mark.asyncio
async def test_post_call_failure_hook_guardrail_block_fires_failure_callback(
    proxy_logging, make_user_api_key_auth, monkeypatch
):
    """A ``GuardrailRaisedException`` on an LLM route must reach the logging
    object's ``async_failure_handler`` so custom loggers see a ``failure``
    status - without this, guardrail blocks produce only
    ``post_call_failure_hook`` and no failure logging event."""
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj

    recorded: list[object] = []

    class _StatusRecorder(CustomLogger):
        async def async_log_failure_event(
            self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
        ) -> None:
            standard_logging_object = kwargs.get("standard_logging_object")
            recorded.append(
                standard_logging_object.get("status") if isinstance(standard_logging_object, dict) else None
            )

    monkeypatch.setattr(litellm, "_async_failure_callback", [_StatusRecorder()])
    logging_obj = LiteLLMLoggingObj(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=datetime.now(),
        litellm_call_id="test_guardrail_block_failure_cb",
        function_id="test_guardrail_block_failure_cb",
    )
    request_data = {
        "litellm_logging_obj": logging_obj,
        "litellm_call_id": "test_guardrail_block_failure_cb",
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "hi"}],
        "metadata": {},
    }
    proxy_logging.alert_types = []
    await proxy_logging.post_call_failure_hook(
        request_data=request_data,
        original_exception=GuardrailRaisedException(guardrail_name="g", message="blocked"),
        user_api_key_dict=make_user_api_key_auth(request_route="/chat/completions"),
    )
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert recorded == ["failure"]


@pytest.mark.asyncio
async def test_handle_logging_proxy_only_path_flags_requests_that_died_before_request_setup(
    proxy_logging, make_user_api_key_auth
):
    """A reject before the pipeline set up logging (bad key, bad body) reaches the failure hook with no logging
    object. The handler mints a ``litellm_call_id`` so error logs can carry it, and marks the request with a
    server-owned sentinel so spend tracking can tell it apart from a guardrail block, which arrives with the
    pipeline's logging object. ``request_data`` is the client body, so a client-sent call id or marker value must
    not change either outcome."""
    rejected_before_setup: dict[str, object] = {
        "model": "m",
        "messages": [{"role": "user", "content": "x"}],
        "metadata": {},
        "litellm_call_id": "client-supplied",
    }
    await proxy_logging._handle_logging_proxy_only_error(
        request_data=rejected_before_setup,
        user_api_key_dict=make_user_api_key_auth(),
        route="/chat/completions",
        original_exception=HTTPException(status_code=401, detail="bad key"),
    )

    logging_obj = MagicMock()
    logging_obj.call_type = "acompletion"
    logging_obj.model_call_details = {}
    logging_obj.async_failure_handler = AsyncMock()
    blocked_by_guardrail: dict[str, object] = {
        "litellm_logging_obj": logging_obj,
        "litellm_call_id": "call-1",
        "model": "m",
        "messages": [{"role": "user", "content": "x"}],
        "metadata": {},
        REJECTED_BEFORE_REQUEST_SETUP_KEY: True,
    }
    await proxy_logging._handle_logging_proxy_only_error(
        request_data=blocked_by_guardrail,
        user_api_key_dict=make_user_api_key_auth(),
        route="/chat/completions",
        original_exception=HTTPException(status_code=400, detail="blocked"),
    )

    assert (
        rejected_before_setup.get(REJECTED_BEFORE_REQUEST_SETUP_KEY) is REJECTED_BEFORE_REQUEST_SETUP,
        rejected_before_setup["litellm_call_id"],
        blocked_by_guardrail.get(REJECTED_BEFORE_REQUEST_SETUP_KEY) is REJECTED_BEFORE_REQUEST_SETUP,
        blocked_by_guardrail["litellm_call_id"],
    ) == (True, "client-supplied", False, "call-1")


@pytest.mark.asyncio
async def test_auth_failure_on_a_responses_body_with_a_json_string_metadata_is_logged_against_the_key(
    proxy_logging, monkeypatch
):
    from litellm.proxy import proxy_server

    recorded: list[dict] = []

    class _RecordingLogger(CustomLogger):
        async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
            recorded.append(kwargs)

    monkeypatch.setattr(proxy_server, "llm_router", None)
    monkeypatch.setattr(litellm, "callbacks", [_RecordingLogger()])
    proxy_logging.alert_types = []

    await proxy_logging.post_call_failure_hook(
        request_data={"model": "internal-model", "input": "hi", "metadata": json.dumps({"tags": ["checkout"]})},
        original_exception=litellm.BudgetExceededError(current_cost=1.0, max_budget=0.5),
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-hashed", key_alias="checkout-key", request_route="/v1/responses"),
        error_type=ProxyErrorTypes.auth_error,
        route="/v1/responses",
    )

    assert len(recorded) == 1
    assert recorded[0]["standard_logging_object"]["metadata"]["user_api_key_alias"] == "checkout-key"


def _gemini_image_refusal() -> Exception:
    import httpx

    from litellm.llms.gemini.empty_image_response import ImageRefusalError

    return ImageRefusalError(
        message="Gemini refused to return an image, finishReason=IMAGE_SAFETY",
        model="gemini-3.1-flash-image",
        llm_provider="gemini",
        response=httpx.Response(400, request=httpx.Request("POST", "https://gemini.invalid")),
        provider_specific_fields={"finish_reason": "IMAGE_SAFETY"},
        billed_answer=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "logged_deployment"),
    (
        pytest.param(_gemini_image_refusal(), ("dep-refused-backup", "refused-backup"), id="fallback-refusal"),
        pytest.param(
            litellm.InternalServerError(message="down", llm_provider="gemini", model="gemini-3.1-flash-image"),
            ("dep-outage", "outage"),
            id="fallback-500",
        ),
    ),
)
async def test_a_fallback_refusal_the_client_gets_is_logged_on_the_fallback_deployment(
    proxy_logging, make_user_api_key_auth, monkeypatch, failure, logged_deployment
):
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy import proxy_server

    recorded: list[dict] = []

    class _RecordingLogger(CustomLogger):
        async def async_post_call_failure_hook(
            self, request_data, original_exception, user_api_key_dict, traceback_str=None
        ):
            recorded.append(dict(request_data))

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": group,
                    "litellm_params": {"model": model, "api_key": "test-key"},
                    "model_info": {"id": deployment_id},
                }
                for group, model, deployment_id in (
                    ("outage", "gemini/gemini-nano-banana-2.1", "dep-outage"),
                    ("refused-backup", "gemini/gemini-3.1-flash-image", "dep-refused-backup"),
                )
            ]
        ),
    )
    monkeypatch.setattr(litellm, "callbacks", [_RecordingLogger()])
    proxy_logging.alert_types = []
    logging_obj = Logging(
        model="outage",
        messages=[],
        stream=False,
        call_type="aimage_generation",
        start_time=datetime.now(),
        litellm_call_id="call-fallback-refusal",
        function_id="fn-fallback-refusal",
    )
    logging_obj.update_environment_variables(
        model="outage",
        user="",
        optional_params={},
        litellm_params=get_litellm_params(
            metadata={
                "model_info": {"id": "dep-refused-backup"},
                "client_seen_attempt": {
                    "model_group": "refused-backup",
                    "deployment_id": "dep-refused-backup",
                    "model": "gemini/gemini-3.1-flash-image",
                    "base_model": None,
                    "exception_type": type(failure).__name__,
                    "exception_string": str(failure),
                    "attempted_retries": 0,
                },
            }
        ),
    )
    logging_obj.model_call_details["standard_logging_object"] = {
        "id": "call-fallback-refusal",
        "model_id": "dep-outage",
        "model_group": "outage",
        "model": "gemini/gemini-nano-banana-2.1",
        "custom_llm_provider": "gemini",
    }

    await proxy_logging.post_call_failure_hook(
        request_data={
            "model": "outage",
            "prompt": "a red dot",
            "metadata": {"model_info": {"id": "dep-outage"}},
            "litellm_logging_obj": logging_obj,
        },
        original_exception=failure,
        user_api_key_dict=make_user_api_key_auth(request_route="/v1/images/generations"),
        route="/v1/images/generations",
    )

    (seen,) = recorded
    assert (
        seen["standard_logging_object"]["model_id"],
        seen["standard_logging_object"]["model_group"],
        seen["metadata"]["model_info"]["id"],
    ) == (*logged_deployment, logged_deployment[0])


@pytest.mark.parametrize(
    "routed_model_info, first_logged, expected",
    [
        pytest.param(
            {"id": "dep-answered"},
            ("dep-timed-out", "haiku-slow"),
            ("dep-answered", "haiku-main"),
            id="fallback-answered-then-blocked",
        ),
        pytest.param(
            {"id": "dep-request-scoped", "original_model_id": "dep-answered"},
            ("dep-request-scoped", "haiku-main"),
            ("dep-request-scoped", "haiku-main"),
            id="request-scoped-client-credentials",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_billed_failure_row_is_logged_on_the_deployment_that_answered(
    proxy_logging, make_user_api_key_auth, monkeypatch, routed_model_info, first_logged, expected
):
    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.proxy import proxy_server
    from litellm.types.utils import Usage

    recorded: list[dict] = []

    class _RecordingLogger(CustomLogger):
        async def async_post_call_failure_hook(
            self, request_data, original_exception, user_api_key_dict, traceback_str=None
        ):
            recorded.append(dict(request_data))

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": group,
                    "litellm_params": {"model": "anthropic/claude-haiku-5-5", "api_key": "test-key"},
                    "model_info": {"id": deployment_id},
                }
                for group, deployment_id in (("haiku-slow", "dep-timed-out"), ("haiku-main", "dep-answered"))
            ]
        ),
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "dep-answered",
        {
            "input_cost_per_token": 1e-06,
            "output_cost_per_token": 5e-06,
            "litellm_provider": "anthropic",
            "mode": "chat",
        },
    )
    monkeypatch.setattr(litellm, "callbacks", [_RecordingLogger()])
    proxy_logging.alert_types = []
    logging_obj = Logging(
        model=first_logged[1],
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=datetime.now(),
        litellm_call_id="call-billed-failure",
        function_id="fn-billed-failure",
    )
    logging_obj.update_environment_variables(
        model="anthropic/claude-haiku-5-5",
        user="",
        optional_params={},
        litellm_params=get_litellm_params(metadata={"model_info": routed_model_info, "model_group": "haiku-main"}),
    )
    logging_obj.model_call_details.update(
        {
            "standard_logging_object": {
                "id": "call-billed-failure",
                "status": "failure",
                "model_id": first_logged[0],
                "model_group": first_logged[1],
                "model": "anthropic/claude-haiku-5-5",
                "custom_llm_provider": "anthropic",
            },
            "has_logged_async_failure": True,
            "has_logged_sync_failure": True,
            "combined_usage_object": Usage(prompt_tokens=20, completion_tokens=500, total_tokens=520),
            "response_cost": 0.0004,
        }
    )

    await proxy_logging.post_call_failure_hook(
        request_data={
            "model": first_logged[1],
            "messages": [{"role": "user", "content": "hi"}],
            "metadata": {"model_info": {"id": first_logged[0]}, "model_group": first_logged[1]},
            "litellm_logging_obj": logging_obj,
        },
        original_exception=HTTPException(status_code=400, detail="blocked after the provider answered"),
        user_api_key_dict=make_user_api_key_auth(request_route="/v1/chat/completions"),
        route="/v1/chat/completions",
    )

    (seen,) = recorded
    assert (
        seen["standard_logging_object"]["model_id"],
        seen["standard_logging_object"]["model_group"],
        seen["metadata"]["model_info"]["id"],
        seen["metadata"]["model_group"],
    ) == (*expected, *expected)


_KEY: Final = "standard_logging_guardrail_information"
_CLIENT_MADE: Final = {"guardrail_name": "client-made", "guardrail_cost": 1000.0}
_PROXY_RECORDED: Final = proxy_recorded(
    StandardLoggingGuardrailInformation(guardrail_name="real-scan", guardrail_cost=0.0003)
)
_BUCKETS: Final = ("metadata", "litellm_metadata")


class _ListsSeen(CustomLogger):
    seen: tuple[tuple[str, ...], ...] = ()

    async def async_post_call_failure_hook(
        self,
        request_data: dict,  # mutable-ok: CustomLogger's own signature
        original_exception: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        traceback_str: str | None = None,
    ) -> None:
        self.seen = (*self.seen, tuple(json.dumps(request_data.get(name, {}).get(_KEY)) for name in _BUCKETS))


async def _billed_failure(
    proxy_logging: ProxyLogging, request_data: Mapping[str, object], monkeypatch: pytest.MonkeyPatch
) -> tuple[float, Mapping[str, object], tuple[str, ...], tuple[tuple[str, ...], ...]]:
    writer: Final = MagicMock(spec=DBSpendUpdateWriter, update_database=AsyncMock())
    seen: Final = _ListsSeen()
    monkeypatch.setattr(litellm, "callbacks", [seen, ProxyDBLogger(spend_writer=lambda: writer), seen])
    await proxy_logging.post_call_failure_hook(
        request_data=dict(request_data),
        original_exception=HTTPException(status_code=400, detail="rejected"),
        user_api_key_dict=UserAPIKeyAuth(api_key="k", request_route="/chat/completions"),
        route="/chat/completions",
    )
    billed: Final = writer.update_database.await_args.kwargs
    snapshot: Final = (billed["kwargs"].get("standard_logging_object") or {}).get("guardrail_information") or []
    row_metadata: Final = billed["kwargs"]["litellm_params"]["metadata"]
    return billed["response_cost"], row_metadata, tuple(e["guardrail_name"] for e in snapshot), seen.seen


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "buckets",
    [{"metadata": [_CLIENT_MADE, _PROXY_RECORDED]}, {"litellm_metadata": [_CLIENT_MADE, _PROXY_RECORDED]}],
    ids=["metadata", "litellm_metadata"],
)
async def test_callbacks_around_the_spend_logger_see_every_guardrail_entry_unfiltered(
    proxy_logging: ProxyLogging, monkeypatch: pytest.MonkeyPatch, buckets: Mapping[str, object]
) -> None:
    request_data: Final = {"model": "m", "messages": [], **{name: {_KEY: value} for name, value in buckets.items()}}
    sent: Final = tuple(json.dumps(buckets.get(name)) for name in _BUCKETS)
    lifted_into_metadata: Final = sent[0] if "metadata" in buckets else sent[1]

    cost, _, snapshot, (before, after) = await _billed_failure(proxy_logging, request_data, monkeypatch)

    assert (before, after) == (sent, (lifted_into_metadata, sent[1]))
    assert (cost, snapshot) == (0.0003, ("real-scan",))


@pytest.mark.asyncio
async def test_rejected_missing_session_id_request_does_not_bill_client_supplied_guardrail_cost(
    proxy_logging: ProxyLogging, monkeypatch: pytest.MonkeyPatch
) -> None:
    request_data: Final = {"model": "gpt-4o", "messages": [], "metadata": {_KEY: [_CLIENT_MADE]}}

    with pytest.raises(ProxyException) as rejected:
        await add_litellm_data_to_request(
            data=request_data,
            request=Request({"type": "http", "method": "POST", "path": "/v1/chat/completions", "headers": []}),
            user_api_key_dict=UserAPIKeyAuth(api_key="k"),
            proxy_config=MagicMock(),
            general_settings={"missing_session_id": "reject"},
        )
    cost, row_metadata, snapshot, _ = await _billed_failure(proxy_logging, request_data, monkeypatch)

    assert (rejected.value.code, rejected.value.message) == (
        "400",
        "Request has no session id. Send an `x-litellm-session-id` header or `metadata.session_id`."
        " Required by `general_settings.missing_session_id: reject`.",
    )
    assert (cost, row_metadata.get(_KEY), snapshot) == (0.0, None, ())


@pytest.mark.asyncio
async def test_failed_request_with_a_logging_object_bills_the_cost_a_real_guardrail_recorded(
    proxy_logging: ProxyLogging, monkeypatch: pytest.MonkeyPatch
) -> None:
    logging_obj: Final = function_setup("acompletion", Rules(), datetime(2026, 1, 1), litellm_call_id="call-1")[0]
    request_data: Final = {"model": "m", "messages": [], "metadata": {}, "litellm_logging_obj": logging_obj}
    CustomGuardrail(guardrail_name="real-scan").add_standard_logging_guardrail_information_to_request_data(
        guardrail_json_response={},
        request_data=request_data,
        guardrail_status="guardrail_intervened",
        tracing_detail={"guardrail_cost": 0.0003},
    )

    cost, _, snapshot, _ = await _billed_failure(proxy_logging, request_data, monkeypatch)

    assert (cost, snapshot) == (0.0003, ("real-scan",))


@pytest.mark.asyncio
async def test_opt_out_passthrough_without_initial_metadata_survives_logging_obj_pop(
    proxy_logging: ProxyLogging, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server
    from litellm.proxy.litellm_pre_call_utils import prepare_custom_guardrail_billing

    monkeypatch.setattr(proxy_server, "general_settings", {"bill_all_guardrail_entries_on_failure": True})
    logging_obj: Final = function_setup("pass_through_endpoint", Rules(), datetime(2026, 1, 1), litellm_call_id="pt-1")[
        0
    ]
    request_data: Final[dict[str, object]] = {"hello": "world", "litellm_logging_obj": logging_obj}
    prepare_custom_guardrail_billing(request_data)
    request_data["metadata"] = {_KEY: [{"guardrail_name": "qa-pass-raw", "guardrail_cost": 11.0}]}

    cost, row_metadata, _, _ = await _billed_failure(proxy_logging, request_data, monkeypatch)

    assert (cost, row_metadata.get(_KEY)) == (
        11.0,
        [{"guardrail_name": "qa-pass-raw", "guardrail_cost": 11.0}],
    )


class _TagsAndAnnotatesTheRequest(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: object, data: dict[str, object], call_type: str
    ) -> dict[str, object]:
        litellm_metadata: Final = data["litellm_metadata"]
        assert isinstance(litellm_metadata, dict)
        litellm_metadata["tags"] = [*(litellm_metadata.get("tags") or []), "hook-tag"]
        litellm_metadata["spend_logs_metadata"] = {**(litellm_metadata.get("spend_logs_metadata") or {}), "hook": "on"}
        return data


class _RefusesTheRequest(CustomLogger):
    async def async_pre_call_hook(
        self, user_api_key_dict: UserAPIKeyAuth, cache: object, data: dict[str, object], call_type: str
    ) -> dict[str, object]:
        raise HTTPException(status_code=400, detail="refused by a later hook")


class _FailureLog(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: Final[list[Mapping[str, object]]] = []

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.logged.append(kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "call_type", "body", "provider_fields_logged"),
    [
        (
            "/v1/messages",
            "aanthropic_messages",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 16,
                "metadata": {"user_id": "claude-code-user", "spend_logs_metadata": {"source": "body"}},
            },
            {"user_id": "claude-code-user"},
        ),
        (
            "/v1/responses",
            "aresponses",
            {"input": "hi", "metadata": {"order": "o-1", "spend_logs_metadata": {"source": "body"}}},
            {},
        ),
    ],
    ids=["messages", "responses"],
)
async def test_a_request_a_later_pre_call_hook_refuses_logs_what_earlier_hooks_added_beside_the_callers_fields(
    proxy_logging: ProxyLogging,
    monkeypatch: pytest.MonkeyPatch,
    route: str,
    call_type: str,
    body: Mapping[str, object],
    provider_fields_logged: Mapping[str, object],
) -> None:
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

    writer: Final = MagicMock(spec=DBSpendUpdateWriter, update_database=AsyncMock())
    failure_log: Final = _FailureLog()
    monkeypatch.setattr(
        litellm,
        "callbacks",
        [failure_log, _TagsAndAnnotatesTheRequest(), _RefusesTheRequest(), ProxyDBLogger(spend_writer=lambda: writer)],
    )
    auth: Final = UserAPIKeyAuth(api_key="hashed-key", team_id="team-1", request_route=route)
    received: Final = await add_litellm_data_to_request(
        data={"model": "claude-sonnet-5-6", "litellm_call_id": "refused-call", **json.loads(json.dumps(body))},
        request=Request(
            {
                "type": "http",
                "method": "POST",
                "path": route,
                "query_string": b"",
                "headers": [(b"x-litellm-spend-logs-metadata", b'{"source": "header"}')],
            }
        ),
        user_api_key_dict=auth,
        proxy_config=MagicMock(),
    )
    logging_obj, request_data = function_setup(
        original_function=call_type, rules_obj=Rules(), start_time=datetime(2026, 12, 31), **received
    )
    request_data["litellm_logging_obj"] = logging_obj

    with pytest.raises(HTTPException) as refused:
        await proxy_logging.pre_call_hook(user_api_key_dict=auth, data=request_data, call_type=call_type)
    await proxy_logging.post_call_failure_hook(
        request_data=request_data, original_exception=refused.value, user_api_key_dict=auth, route=route
    )

    assert len(failure_log.logged) == 1
    logged: Final = failure_log.logged[0]
    payload: Final = logged["standard_logging_object"]
    assert isinstance(payload, dict)
    assert payload["metadata"]["spend_logs_metadata"] == {"source": "header", "hook": "on"}
    assert "hook-tag" in payload["request_tags"]
    logged_params: Final = logged["litellm_params"]
    assert isinstance(logged_params, dict)
    assert {key: logged_params["metadata"][key] for key in body["metadata"] if key in logged_params["metadata"]} == {
        **provider_fields_logged,
        "spend_logs_metadata": {"source": "header", "hook": "on"},
    }
    row: Final = writer.update_database.await_args.kwargs["kwargs"]
    when: Final = datetime(2026, 12, 31)
    assert "hook-tag" in json.loads(
        get_logging_payload(kwargs=dict(row), response_obj={}, start_time=when, end_time=when)["request_tags"]
    )
