# Test the following scenarios:
# 1. Generate a Key, and use it to make a call


import asyncio
import base64
import hashlib
import itertools
import json
import logging
import socket
import threading
import traceback
import uuid
from collections.abc import Callable, Coroutine, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Final, NoReturn
from unittest.mock import AsyncMock, MagicMock, patch

import anyio
import httpx
import pytest
import respx
import tiktoken
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

load_dotenv()

# this file is to test litellm/proxy


from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.types import Message

import litellm
from litellm import Router
from litellm._logging import JsonFormatter, verbose_logger, verbose_proxy_logger
from litellm.constants import DEFAULT_MAX_LRU_CACHE_SIZE
from litellm.litellm_core_utils.get_model_cost_map import (
    GetModelCostMap,
    ModelCostMapReloaded,
    install_model_cost_map,
)
from litellm.litellm_core_utils.reasoning_effort_utils import requests_persistent_reasoning
from litellm.litellm_core_utils.token_counter import REPLY_PRIMER_TOKENS
from litellm.litellm_core_utils.tokenizer import HuggingFace
from litellm.llms.anthropic.count_tokens import handler as anthropic_count_tokens_handler
from litellm.llms.anthropic.messages.adapters.transformation import LiteLLMAnthropicMessagesAdapter
from litellm.llms.anthropic.messages.responses_adapters.transformation import LiteLLMAnthropicToResponsesAPIAdapter
from litellm.llms.azure_ai.anthropic.count_tokens import handler as azure_ai_count_tokens_http
from litellm.llms.base_llm.base_utils import BaseTokenCounter
from litellm.llms.bedrock.common_utils import BedrockError
from litellm.llms.bedrock.count_tokens import handler as bedrock_count_tokens_http
from litellm.llms.bedrock.count_tokens import mantle_handler as bedrock_mantle_count_tokens_http
from litellm.llms.bedrock.count_tokens.bedrock_token_counter import BedrockTokenCounter
from litellm.llms.bedrock.count_tokens.handler import BedrockCountTokensHandler
from litellm.llms.bedrock.count_tokens.kimi_k3 import (
    KIMI_K3_RANKS_SHA256,
    KimiK3Encodings,
    KimiK3TokenizerSource,
    kimi_k3_template_tokens,
    kimi_k3_tokens,
    load_kimi_k3_encoding,
)
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.gemini.count_tokens import handler as gemini_count_tokens_handler
from litellm.llms.mistral.count_tokens import handler as mistral_count_tokens_http
from litellm.llms.mistral.count_tokens.token_counter import MistralTokenCounter
from litellm.llms.openai.responses.count_tokens import handler as openai_count_tokens_http
from litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens.handler import VertexAIPartnerModelsTokenCounter
from litellm.proxy._types import LitellmUserRoles, ProxyException, TokenCountRequest, UserAPIKeyAuth
from litellm.proxy.anthropic_endpoints.endpoints import (
    count_tokens as anthropic_count_tokens,
)
from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup
from litellm.proxy.common_utils.token_count_capability_drops import DroppingCompletionTarget, pdf_free_messages
from litellm.proxy.common_utils.token_count_settings import (
    ALL_THINKING_SWITCHES,
    CUSTOM_TOKENIZER_LOAD_MAX_RUNNING,
    CUSTOM_TOKENIZER_RETRY_SECONDS,
    DEFAULT_RESPONSES_THINKING_SWITCHES,
    ProviderCountFailure,
    ThinkingFraming,
    TokenCountModel,
    TokenCountSettings,
    cost_map_entry,
    resolve_token_count_settings,
)
from litellm.proxy.common_utils.token_count_thinking import ChatCount, CountedDeployment
from litellm.proxy.google_endpoints.endpoints import _google_count_tokens_request
from litellm.proxy.proxy_server import (
    _counter_with_sent_effort,
    _estimate_or_provider_error,
    _provider_token_count,
    _thinks_when_counted,
    _try_provider_token_count,
    count_request_tokens,
    token_counter,
)
from litellm.responses.instructions_length import RESPONSES_INSTRUCTIONS_MAX_LENGTH
from litellm.responses.litellm_completion_transformation.session_handler import ResponsesSessionHandler
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.rust_bridge.fork_guard import ForkedAfterRustRuntimeStarted
from litellm.types.llms.anthropic import ANTHROPIC_BETA_HEADER_VALUES, AnthropicMessagesRequest
from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem
from litellm.types.utils import (
    ADDRESSED_RESPONSE_ID_FIELD,
    SelectTokenizerResponse,
    SpecialEnums,
    TokenCountMessagesFormat,
    TokenCountResponse,
)
from litellm.utils import _HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES

from tests.unit.proxy.router_entry_point_stubs import route_entry_points_to_stubs


def _hugging_face_offline() -> NoReturn:
    raise OSError("unit tests never download the Kimi K3 tokenizer")


@pytest.fixture(autouse=True)
def _kimi_k3_tokenizer_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "_KIMI_K3_ENCODINGS",
        KimiK3Encodings(
            source=KimiK3TokenizerSource(ranks_path=_hugging_face_offline, sha256=KIMI_K3_RANKS_SHA256),
            retry_after_seconds=60,
        ),
    )


@pytest.mark.asyncio
async def test_vLLM_token_counting():
    """
    Test Token counter for vLLM models
    - User passes model="special-alias"
    - token_counter should infer that special_alias -> maps to wolfram/miquliz-120b-v2.0
    -> token counter should use hugging face tokenizer
    """

    llm_router = Router(
        model_list=[
            {
                "model_name": "special-alias",
                "litellm_params": {
                    "model": "openai/wolfram/miquliz-120b-v2.0",
                    "api_base": "https://exampleopenaiendpoint-production.up.railway.app/",
                },
            }
        ]
    )

    setattr(litellm.proxy.proxy_server, "llm_router", llm_router)

    response = await count_request_tokens(
        request=TokenCountRequest(
            model="special-alias",
            messages=[{"role": "user", "content": "hello"}],
        )
    )

    print("response: ", response)

    assert response.tokenizer_type == "openai_tokenizer"  # SHOULD use the default tokenizer
    assert response.model_used == "wolfram/miquliz-120b-v2.0"


@pytest.mark.asyncio
async def test_token_counting_model_not_in_model_list():
    """
    Test Token counter - when a model is not in model_list
    -> should use the default OpenAI tokenizer
    """

    llm_router = Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4",
                },
            }
        ]
    )

    setattr(litellm.proxy.proxy_server, "llm_router", llm_router)

    response = await count_request_tokens(
        request=TokenCountRequest(
            model="special-alias",
            messages=[{"role": "user", "content": "hello"}],
        )
    )

    print("response: ", response)

    assert response.tokenizer_type == "openai_tokenizer"  # SHOULD use the OpenAI tokenizer
    assert response.model_used == "special-alias"


@pytest.mark.asyncio
async def test_token_counting_runs_a_model_name_holding_a_newline_on_no_deployment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(model_list=[{"model_name": "openai/*", "litellm_params": {"model": "openai/*", "api_key": "k"}}]),
    )
    messages: Final = [{"role": "user", "content": "hello"}]

    routed: Final = await count_request_tokens(request=TokenCountRequest(model="openai/gpt-4o", messages=messages))
    newline: Final = await count_request_tokens(
        request=TokenCountRequest(model="openai/gpt-4o\nfoo", messages=messages)
    )

    assert routed.model_used == "gpt-4o"
    assert newline.model_used == "openai/gpt-4o\nfoo"


def _team_scoped_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "shared-model",
                "litellm_params": {"model": "groq/global-backend", "api_key": "sk-test"},
                "model_info": {"id": "global-deployment"},
            },
            {
                "model_name": "model_name_team-a_1",
                "litellm_params": {"model": "groq/team-a-backend", "api_key": "sk-test"},
                "model_info": {"id": "team-a-deployment", "team_id": "team-a", "team_public_model_name": "shared-model"},
            },
            {
                "model_name": "model_name_team-b_2",
                "litellm_params": {"model": "groq/team-b-backend", "api_key": "sk-test"},
                "model_info": {"id": "team-b-deployment", "team_id": "team-b", "team_public_model_name": "team-only-model"},
            },
            {
                "model_name": "model_name_team-c_3",
                "litellm_params": {"model": "groq/team-c-backend", "api_key": "sk-test"},
                "model_info": {"id": "team-c-deployment", "team_id": "team-c", "team_public_model_name": "shared-model"},
            },
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller", "model", "expected_model_used"),
    [
        (UserAPIKeyAuth(team_id="team-a"), "shared-model", "team-a-backend"),
        (UserAPIKeyAuth(team_id="team-c"), "shared-model", "team-c-backend"),
        (UserAPIKeyAuth(team_id="team-b"), "team-only-model", "team-b-backend"),
        (UserAPIKeyAuth(team_id="team-b"), "shared-model", "global-backend"),
        (UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN), "team-only-model", "team-b-backend"),
        (UserAPIKeyAuth(team_id="team-b", aliases={"opus": "team-only-model"}), "opus", "team-b-backend"),
        (UserAPIKeyAuth(team_id="team-b", team_model_aliases={"fast": "team-only-model"}), "fast", "team-b-backend"),
        (
            UserAPIKeyAuth(team_id="team-b", router_settings={"model_group_alias": {"big": "team-only-model"}}),
            "big",
            "team-b-backend",
        ),
        (UserAPIKeyAuth(team_id="team-a"), "legacy-name", "team-a-backend"),
        (None, "shared-model", "global-backend"),
    ],
)
async def test_count_runs_on_the_deployment_the_callers_team_routes_to(
    monkeypatch: pytest.MonkeyPatch, caller: UserAPIKeyAuth | None, model: str, expected_model_used: str
):
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _team_scoped_router())
    monkeypatch.setattr(litellm, "model_alias_map", {"legacy-name": "shared-model"})

    response = await count_request_tokens(
        request=TokenCountRequest(model=model, messages=[{"role": "user", "content": "hello"}]), caller=caller
    )

    assert response.model_used == expected_model_used


@pytest.mark.asyncio
async def test_count_refuses_a_saved_alias_target_the_key_may_not_call(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _team_scoped_router())

    with pytest.raises(ProxyException) as refused:
        await count_request_tokens(
            request=TokenCountRequest(model="public-model", messages=[{"role": "user", "content": "hello"}]),
            caller=UserAPIKeyAuth(
                models=["public-model"], router_settings={"model_group_alias": {"public-model": "shared-model"}}
            ),
        )

    assert str(refused.value.code) == "403"


def _tag_routed_router(tag_routing_prefix: str, model_name: str = "tagged-model") -> Router:
    return Router(
        model_list=[
            {
                "model_name": model_name,
                "litellm_params": {"model": "groq/default-backend", "api_key": "sk-test", "tags": ["default"]},
                "model_info": {"id": "default-deployment"},
            },
            {
                "model_name": model_name,
                "litellm_params": {"model": "groq/team-x-backend", "api_key": "sk-test", "tags": ["team-x"]},
                "model_info": {"id": "team-x-deployment"},
            },
            {
                "model_name": model_name,
                "litellm_params": {
                    "model": "groq/claude-code-backend",
                    "api_key": "sk-test",
                    "tag_regex": ["^User-Agent: claude-cli/"],
                },
                "model_info": {"id": "claude-code-deployment"},
            },
        ],
        enable_tag_filtering=True,
        tag_routing_prefix=tag_routing_prefix,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("tag_routing_prefix", ["", "route:"])
@pytest.mark.parametrize(
    ("caller", "expected_model_used"),
    [
        (UserAPIKeyAuth(metadata={"tags": ["team-x"]}), "team-x-backend"),
        (UserAPIKeyAuth(team_id="team-x", team_metadata={"tags": ["team-x"]}), "team-x-backend"),
        (UserAPIKeyAuth(project_metadata={"tags": ["team-x"]}), "team-x-backend"),
        (UserAPIKeyAuth(), "default-backend"),
    ],
)
async def test_count_runs_on_the_deployment_the_callers_inherited_tags_route_to(
    monkeypatch: pytest.MonkeyPatch, tag_routing_prefix: str, caller: UserAPIKeyAuth, expected_model_used: str
):
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _tag_routed_router(tag_routing_prefix))

    response = await count_request_tokens(
        request=TokenCountRequest(model="tagged-model", messages=[{"role": "user", "content": "hello"}]),
        caller=caller,
    )

    assert response.model_used == expected_model_used


def _router_settings_scoped_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "scoped-model",
                "litellm_params": {
                    "model": "groq/default-backend",
                    "api_key": "sk-test",
                    "tags": ["default"],
                    "order": 1,
                    "weight": 100,
                },
                "model_info": {"id": "default-deployment"},
            },
            {
                "model_name": "scoped-model",
                "litellm_params": {
                    "model": "groq/team-x-backend",
                    "api_key": "sk-test",
                    "tags": ["team-x"],
                    "order": 1,
                    "weight": 0,
                },
                "model_info": {"id": "team-x-deployment"},
            },
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caller", "expected_model_used"),
    [
        (UserAPIKeyAuth(metadata={"tags": ["team-x"]}), "default-backend"),
        (
            UserAPIKeyAuth(metadata={"tags": ["team-x"]}, router_settings={"enable_tag_filtering": True}),
            "team-x-backend",
        ),
        (
            UserAPIKeyAuth(
                router_settings={"weights": {"scoped-model": {"default-deployment": 0, "team-x-deployment": 100}}}
            ),
            "team-x-backend",
        ),
    ],
    ids=("no-settings", "key-enables-tag-filtering", "key-weights"),
)
async def test_count_routes_with_the_callers_router_settings(
    monkeypatch: pytest.MonkeyPatch, caller: UserAPIKeyAuth, expected_model_used: str
):
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _router_settings_scoped_router())

    response = await count_request_tokens(
        request=TokenCountRequest(model="scoped-model", messages=[{"role": "user", "content": "hello"}]),
        caller=caller,
    )

    assert response.model_used == expected_model_used



def _rpm_capped_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "capped-model",
                "litellm_params": {"model": "groq/capped-backend", "api_key": "sk-test", "rpm": 1},
                "model_info": {"id": "capped-deployment"},
            }
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["capped-model", "capped-deployment"], ids=("model-group", "deployment-id"))
async def test_a_count_under_the_callers_usage_based_strategy_leaves_the_deployments_rpm_to_inference(
    monkeypatch: pytest.MonkeyPatch, model: str
):
    router: Final = _rpm_capped_router()
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)

    response: Final = await count_request_tokens(
        request=TokenCountRequest(model=model, messages=[{"role": "user", "content": "hello"}]),
        caller=UserAPIKeyAuth(router_settings={"routing_strategy": "usage-based-routing-v2"}),
    )
    picked: Final = await router.select(model, {"routing_strategy": "usage-based-routing-v2"})

    assert response.model_used == "capped-backend"
    assert picked["model_info"]["id"] == "capped-deployment"


async def _count_on_utils_route(
    caller: UserAPIKeyAuth, headers: Mapping[str, str] = MappingProxyType({})
) -> object:
    return await token_counter(
        request=TokenCountRequest(model="shared-model", messages=[{"role": "user", "content": "hello"}]),
        http_request=_json_request({}, "python-httpx/0.28.1", headers),
        fastapi_response=Response(),
        user_api_key_dict=caller,
    )


async def _count_on_messages_route(
    caller: UserAPIKeyAuth, headers: Mapping[str, str] = MappingProxyType({})
) -> object:
    body: Final = {"model": "shared-model", "messages": [{"role": "user", "content": "hello"}]}
    return await anthropic_count_tokens(_json_request(body, "python-httpx/0.28.1", headers), Response(), caller)


async def _count_on_responses_route(
    caller: UserAPIKeyAuth, headers: Mapping[str, str] = MappingProxyType({})
) -> object:
    from litellm.proxy.response_api_endpoints.endpoints import responses_input_tokens

    return await responses_input_tokens(
        request=_json_request({"model": "shared-model", "input": "hello"}, "python-httpx/0.28.1", headers),
        fastapi_response=Response(),
        general_settings=MappingProxyType({}),
        token_counter=count_request_tokens,
        llm_router=litellm.proxy.proxy_server.llm_router,
        user_api_key_dict=caller,
        response_id_security=None,
        managed_files=None,
    )


async def _count_on_google_route(
    caller: UserAPIKeyAuth, headers: Mapping[str, str] = MappingProxyType({})
) -> object:
    from litellm.proxy.google_endpoints.endpoints import google_count_tokens

    body: Final = {"contents": [{"role": "user", "parts": [{"text": "hello"}]}]}
    return await google_count_tokens(
        _json_request(body, "python-httpx/0.28.1", headers), "shared-model", Response(), caller
    )


_ROLELESS_QUESTION: Final = {"content": "What is the weather in SF?"}
_WEATHER_TOOL: Final = {
    "type": "function",
    "name": "get_weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend_params",
    [
        {"model": "groq/llama-3.3-70b-versatile"},
        {"model": "anthropic/claude-haiku-5-5"},
        {"model": "openai/chat_completions/gpt-5.6"},
        {"model": "openai/gpt-5.6", "use_chat_completions_api": True},
    ],
    ids=["no-token-counter", "token-counter", "forced-chat-by-model-prefix", "forced-chat-by-flag"],
)
@pytest.mark.parametrize(
    ("request_input", "param"),
    [
        pytest.param([_ROLELESS_QUESTION], "input[0].role", id="first-item"),
        pytest.param(
            [{"type": "additional_tools", "tools": [_WEATHER_TOOL]}, _ROLELESS_QUESTION],
            "input[1].role",
            id="after-additional-tools",
        ),
    ],
)
async def test_responses_count_refuses_a_message_without_a_role_on_a_bridged_model_like_inference(
    monkeypatch: pytest.MonkeyPatch,
    backend_params: Mapping[str, JsonValue],
    request_input: list[JsonValue],
    param: str,
):
    from litellm.proxy.response_api_endpoints.endpoints import responses_input_tokens

    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[{"model_name": "bridged-model", "litellm_params": {**backend_params, "api_key": "<API_KEY>"}}]
        ),
    )

    with pytest.raises(ProxyException) as refused:
        await responses_input_tokens(
            request=_json_request({"model": "bridged-model", "input": request_input}, "python-httpx/0.28.1"),
            fastapi_response=Response(),
            general_settings=MappingProxyType({}),
            token_counter=count_request_tokens,
            llm_router=litellm.proxy.proxy_server.llm_router,
            user_api_key_dict=UserAPIKeyAuth(),
            response_id_security=None,
            managed_files=None,
        )

    assert (refused.value.code, refused.value.param) == ("400", param)


_EVERY_COUNT_ROUTE: Final = pytest.mark.parametrize(
    "count_on_route",
    [_count_on_utils_route, _count_on_messages_route, _count_on_responses_route, _count_on_google_route],
    ids=["utils", "messages", "responses", "google"],
)


@pytest.mark.asyncio
@_EVERY_COUNT_ROUTE
async def test_every_count_route_counts_on_the_callers_team_deployment(
    monkeypatch: pytest.MonkeyPatch,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
    count_on_route: Callable[[UserAPIKeyAuth], Coroutine[None, None, object]],
):
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _team_scoped_router())

    await count_on_route(UserAPIKeyAuth(team_id="team-a"))

    assert tuple(line["model_id"] for line in token_count_log_lines()) == ("team-a-deployment",)


@pytest.mark.asyncio
@_EVERY_COUNT_ROUTE
async def test_every_count_route_counts_on_the_deployment_the_request_tags_header_routes_to(
    monkeypatch: pytest.MonkeyPatch,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
    count_on_route: Callable[[UserAPIKeyAuth, Mapping[str, str]], Coroutine[None, None, object]],
):
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _tag_routed_router("", model_name="shared-model"))

    await count_on_route(UserAPIKeyAuth(), {"x-litellm-tags": "team-x"})

    assert tuple(line["model_id"] for line in token_count_log_lines()) == ("team-x-deployment",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_agent", "expected_model_id"),
    [("claude-cli/2.1.299 (external, cli)", "claude-code-deployment"), ("python-httpx/0.28.1", "default-deployment")],
)
async def test_messages_count_tokens_counts_on_the_deployment_the_user_agent_tag_regex_routes_to(
    monkeypatch: pytest.MonkeyPatch,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
    user_agent: str,
    expected_model_id: str,
):
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _tag_routed_router("", model_name="shared-model"))
    body: Final = {"model": "shared-model", "messages": [{"role": "user", "content": "hello"}]}

    await anthropic_count_tokens(_json_request(body, user_agent), Response(), UserAPIKeyAuth())

    assert tuple(line["model_id"] for line in token_count_log_lines()) == (expected_model_id,)


def _affinity_router(pre_call_check: str) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "pinned-model",
                "litellm_params": {"model": f"groq/backend-{deployment_id}", "api_key": "sk-test"},
                "model_info": {"id": deployment_id},
            }
            for deployment_id in ("deployment-1", "deployment-2", "deployment-3", "deployment-4")
        ],
        optional_pre_call_checks=[pre_call_check],
    )


_PINNED_SESSION: Final = "2f1c9d4e-7b3a-4c61-9e0f-5d8a2b6c4e17"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pre_call_check", "session_id", "session_headers", "session_body"),
    [
        ("deployment_affinity", None, {}, {}),
        ("session_affinity", _PINNED_SESSION, {"x-claude-code-session-id": _PINNED_SESSION}, {}),
        ("session_affinity", _PINNED_SESSION, {"baggage": f"user.id=42,session.id={_PINNED_SESSION}"}, {}),
        ("session_affinity", _PINNED_SESSION, {}, {"litellm_session_id": _PINNED_SESSION}),
        ("session_affinity", _PINNED_SESSION, {}, {"metadata": {"user_id": f"user_abc_account__session_{_PINNED_SESSION}"}}),
    ],
)
async def test_messages_count_tokens_counts_on_the_deployment_inference_pinned_for_the_caller(
    monkeypatch: pytest.MonkeyPatch,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
    pre_call_check: str,
    session_id: str | None,
    session_headers: Mapping[str, str],
    session_body: Mapping[str, object],
):
    router: Final = _affinity_router(pre_call_check)
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    caller: Final = UserAPIKeyAuth(api_key="sk-pinned-caller", user_id="pinned-user")
    inference: Final = await router.acompletion(
        model="pinned-model",
        messages=[{"role": "user", "content": "hello"}],
        mock_response="ok",
        metadata={
            "user_api_key_hash": LiteLLMProxyRequestSetup.get_logged_api_key(caller),
            **({"session_id": session_id} if session_id else {}),
        },
    )
    body: Final = {"model": "pinned-model", "messages": [{"role": "user", "content": "hello"}], **session_body}

    for _ in range(8):
        await anthropic_count_tokens(_json_request(body, "claude-cli/2.1.299", session_headers), Response(), caller)

    assert {line["model_id"] for line in token_count_log_lines()} == {inference._hidden_params["model_id"]}


@pytest.mark.asyncio
async def test_asking_the_provider_endpoint_leaves_an_openrouter_deployments_count_unchanged(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "or-gpt",
                    "litellm_params": {
                        "model": "openai/gpt-4o",
                        "custom_llm_provider": "openrouter",
                        "api_key": "sk-or-token-count",
                    },
                }
            ]
        ),
    )
    request: Final = TokenCountRequest(
        model="or-gpt", messages=[{"role": "user", "content": "Count these tokens, ünïcödé 你好 🙂"}]
    )

    via_provider_endpoint: Final = await count_request_tokens(request=request, call_endpoint=True)
    counted_locally: Final = await count_request_tokens(request=request, call_endpoint=False)

    assert (via_provider_endpoint.total_tokens, via_provider_endpoint.model_used) == (
        counted_locally.total_tokens,
        counted_locally.model_used,
    )


@pytest.mark.asyncio
async def test_gpt_token_counting():
    """
    Test Token counter
    -> should work for gpt-4
    """

    llm_router = Router(
        model_list=[
            {
                "model_name": "gpt-4",
                "litellm_params": {
                    "model": "gpt-4",
                },
            }
        ]
    )

    setattr(litellm.proxy.proxy_server, "llm_router", llm_router)

    response = await count_request_tokens(
        request=TokenCountRequest(
            model="gpt-4",
            messages=[{"role": "user", "content": "hello"}],
        )
    )

    print("response: ", response)

    assert response.tokenizer_type == "openai_tokenizer"  # SHOULD use the OpenAI tokenizer
    assert response.request_model == "gpt-4"


@pytest.mark.asyncio
async def test_token_counter_leaves_the_routers_deployment_without_the_credentials_it_resolves(tmp_path, monkeypatch):
    """token_counter reads the router's own deployment, so loading the named credential into it would leave the
    token read from the file on the shared deployment for every later request."""
    from litellm.types.utils import CredentialItem

    monkeypatch.setenv("LITELLM_OIDC_ALLOWED_CREDENTIAL_DIRS", str(tmp_path))
    token_file = tmp_path / "token"
    token_file.write_text("sa-token-from-file")
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="mistral-sa",
                credential_values={"api_key": f"oidc/file/{token_file}"},
                credential_info={},
            )
        ],
    )
    llm_router = Router(
        model_list=[
            {
                "model_name": "devstral",
                "litellm_params": {"model": "mistral/devstral-latest", "litellm_credential_name": "mistral-sa"},
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", llm_router)

    response = await count_request_tokens(
        request=TokenCountRequest(model="devstral", messages=[{"role": "user", "content": "hello"}])
    )

    assert response.total_tokens > 0
    stored = (await llm_router.async_get_available_deployment(model="devstral", request_kwargs={}))["litellm_params"]
    assert "api_key" not in stored
    assert stored["litellm_credential_name"] == "mistral-sa"


@pytest.mark.asyncio
@pytest.mark.parametrize("call_endpoint", [False, True], ids=["local tokenizer", "provider count api"])
async def test_token_counter_reads_an_oidc_api_key_only_when_it_calls_the_provider(
    tmp_path, monkeypatch, call_endpoint
):
    monkeypatch.setenv("LITELLM_OIDC_ALLOWED_CREDENTIAL_DIRS", str(tmp_path))
    llm_router = Router(
        model_list=[
            {
                "model_name": "claude",
                "litellm_params": {
                    "model": "anthropic/claude-sonnet-5-5",
                    "api_key": f"oidc/file/{tmp_path / 'missing-token'}",
                },
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", llm_router)
    request = TokenCountRequest(model="claude", messages=[{"role": "user", "content": "hello"}])

    if not call_endpoint:
        assert (await count_request_tokens(request=request, call_endpoint=call_endpoint)).total_tokens > 0
        return
    with pytest.raises(ProxyException) as excinfo:
        await count_request_tokens(request=request, call_endpoint=call_endpoint)
    assert excinfo.value.code == "401"
    assert str(tmp_path) not in excinfo.value.message


@pytest.mark.asyncio
async def test_token_counter_answers_503_when_the_metadata_server_behind_an_oidc_google_api_key_fails(
    monkeypatch: pytest.MonkeyPatch,
):
    audience: Final = f"https://count.test/{uuid.uuid4().hex}"
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "claude",
                    "litellm_params": {"model": "anthropic/claude-sonnet-5-5", "api_key": f"oidc/google/{audience}"},
                }
            ]
        ),
    )

    with respx.mock(assert_all_called=True) as upstream:
        upstream.get(url__regex=r"/computeMetadata/v1/instance/service-accounts/default/identity").respond(
            500, text="metadata server unavailable"
        )
        with pytest.raises(ProxyException) as excinfo:
            await count_request_tokens(
                request=TokenCountRequest(model="claude", messages=[{"role": "user", "content": "hello"}]),
                call_endpoint=True,
            )

    assert excinfo.value.code == "503"
    assert "oidc/google secret reference could not be resolved" in excinfo.value.message
    assert audience.removeprefix("https://") not in excinfo.value.message


@pytest.mark.asyncio
async def test_native_openai_responses_count_sends_the_token_an_oidc_api_key_points_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("LITELLM_OIDC_ALLOWED_CREDENTIAL_DIRS", str(tmp_path))
    token_file: Final = tmp_path / "token"
    token_file.write_text("sa-token-from-file")
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "gpt-oidc",
                    "litellm_params": {
                        "model": "openai/gpt-4o-mini",
                        "api_key": f"oidc/file/{token_file}",
                        "api_base": "https://count.test/v1",
                    },
                }
            ]
        ),
    )
    authorizations: Final[list[str | None]] = []  # mutable-ok: collects what the mock peer receives

    def count_peer(request: httpx.Request) -> httpx.Response:
        authorizations.append(request.headers.get("authorization"))
        return httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 9}, request=request)

    with patch.object(
        openai_count_tokens_http,
        "get_async_httpx_client",
        return_value=AsyncHTTPHandler(transport=httpx.MockTransport(count_peer)),
    ):
        result: Final = await count_request_tokens(
            request=TokenCountRequest(model="gpt-oidc", messages=[{"role": "user", "content": "hello"}]),
            call_endpoint=True,
            responses_request={"model": "gpt-oidc", "input": "hello"},
        )

    assert (result.error, result.total_tokens) == (False, 9)
    assert authorizations == ["Bearer sa-token-from-file"]


@pytest.mark.asyncio
async def test_anthropic_messages_count_tokens_endpoint():
    """
    Test /v1/messages/count_tokens endpoint with Anthropic model
    - Should return response in Anthropic format: {"input_tokens": <count>}
    - Should work as wrapper around internal token_counter function
    """
    from unittest.mock import MagicMock

    from fastapi import Request

    from litellm.proxy.anthropic_endpoints.endpoints import count_tokens

    # Mock request object
    mock_request = MagicMock(spec=Request)
    mock_request.headers = {}
    mock_request_data = {
        "model": "claude-3-sonnet-20240229",
        "messages": [{"role": "user", "content": "Hello Claude!"}],
    }

    # Mock the _read_request_body function
    async def mock_read_request_body(request):
        return mock_request_data

    # Mock UserAPIKeyAuth
    mock_user_api_key_dict = MagicMock()

    # Patch the _read_request_body function
    import litellm.proxy.anthropic_endpoints.endpoints as anthropic_endpoints

    original_read_request_body = anthropic_endpoints.read_request_body
    anthropic_endpoints.read_request_body = mock_read_request_body

    # Mock the internal token_counter function to return a controlled response
    async def mock_token_counter(
        request,
        call_endpoint=False,
        messages_format="openai",
        output_format=None,
        context_management=None,
        request_litellm_params=None,
        litellm_call_id=None,
        client_oauth_token=None,
        count_options=None,
        caller=None,
        request_routing=None,
    ):
        assert call_endpoint == True, "Should be called with call_endpoint=True for Anthropic endpoint"
        assert request.model == "claude-3-sonnet-20240229"
        assert request.messages == [{"role": "user", "content": "Hello Claude!"}]

        from litellm.types.utils import TokenCountResponse

        return TokenCountResponse(
            total_tokens=15,
            request_model="claude-3-sonnet-20240229",
            model_used="claude-3-sonnet-20240229",
            tokenizer_type="openai_tokenizer",
        )

    # Patch the imported token_counter function from proxy_server
    import litellm.proxy.proxy_server as proxy_server

    original_token_counter = proxy_server.count_request_tokens
    proxy_server.count_request_tokens = mock_token_counter

    try:
        # Call the endpoint
        response = await count_tokens(mock_request, Response(), mock_user_api_key_dict)

        # Verify response format matches Anthropic spec
        assert isinstance(response, dict)
        assert "input_tokens" in response
        assert response["input_tokens"] == 15
        assert len(response) == 1  # Should only contain input_tokens

        print("✅ Anthropic endpoint test passed!")

    finally:
        # Restore original functions
        anthropic_endpoints.read_request_body = original_read_request_body
        proxy_server.count_request_tokens = original_token_counter


@pytest.mark.asyncio
async def test_anthropic_messages_count_tokens_with_non_anthropic_model():
    """
    Test /v1/messages/count_tokens endpoint with non-Anthropic model (GPT-4)
    - Should still work and return Anthropic format
    - Should call internal token_counter with from_anthropic_endpoint=True
    """
    from unittest.mock import MagicMock

    from fastapi import Request

    from litellm.proxy.anthropic_endpoints.endpoints import count_tokens

    # Mock request object
    mock_request = MagicMock(spec=Request)
    mock_request.headers = {}
    mock_request_data = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "Hello GPT!"}],
    }

    # Mock the _read_request_body function
    async def mock_read_request_body(request):
        return mock_request_data

    # Mock UserAPIKeyAuth
    mock_user_api_key_dict = MagicMock()

    # Patch the _read_request_body function
    import litellm.proxy.anthropic_endpoints.endpoints as anthropic_endpoints

    original_read_request_body = anthropic_endpoints.read_request_body
    anthropic_endpoints.read_request_body = mock_read_request_body

    # Mock the internal token_counter function to return a controlled response
    async def mock_token_counter(
        request,
        call_endpoint=True,
        messages_format="openai",
        output_format=None,
        context_management=None,
        request_litellm_params=None,
        litellm_call_id=None,
        client_oauth_token=None,
        count_options=None,
        caller=None,
        request_routing=None,
    ):
        assert call_endpoint == True, "Should be called with call_endpoint=True for Anthropic endpoint"
        assert request.model == "gpt-4"
        assert request.messages == [{"role": "user", "content": "Hello GPT!"}]

        from litellm.types.utils import TokenCountResponse

        return TokenCountResponse(
            total_tokens=12,
            request_model="gpt-4",
            model_used="gpt-4",
            tokenizer_type="openai_tokenizer",
        )

    # Patch the imported token_counter function from proxy_server
    import litellm.proxy.proxy_server as proxy_server

    original_token_counter = proxy_server.count_request_tokens
    proxy_server.count_request_tokens = mock_token_counter

    try:
        # Call the endpoint
        response = await count_tokens(mock_request, Response(), mock_user_api_key_dict)

        # Verify response format matches Anthropic spec
        assert isinstance(response, dict)
        assert "input_tokens" in response
        assert response["input_tokens"] == 12
        assert len(response) == 1  # Should only contain input_tokens

        print("✅ Non-Anthropic model test passed!")

    finally:
        # Restore original functions
        anthropic_endpoints.read_request_body = original_read_request_body
        proxy_server.count_request_tokens = original_token_counter


@pytest.mark.asyncio
async def test_internal_token_counter_anthropic_provider_detection():
    """
    Test that the internal token_counter correctly detects Anthropic providers
    and handles the from_anthropic_endpoint flag appropriately
    """

    # Test with Anthropic provider
    llm_router = Router(
        model_list=[
            {
                "model_name": "claude-test",
                "litellm_params": {
                    "model": "anthropic/claude-3-sonnet-20240229",
                    "api_key": "test-key",
                },
            }
        ]
    )

    setattr(litellm.proxy.proxy_server, "llm_router", llm_router)

    # Test with is_direct_request=False (simulating call from Anthropic endpoint)
    # The provider counter is engaged: its API error surfaces instead of a local count
    with pytest.raises(ProxyException) as exc_info:
        await count_request_tokens(
            request=TokenCountRequest(
                model="claude-test",
                messages=[{"role": "user", "content": "hello"}],
            ),
            call_endpoint=True,
        )
    assert exc_info.value.type == "token_counting_error"

    # Test with non-Anthropic provider
    llm_router = Router(
        model_list=[
            {
                "model_name": "gpt-test",
                "litellm_params": {
                    "model": "gpt-4",
                },
            }
        ]
    )

    setattr(litellm.proxy.proxy_server, "llm_router", llm_router)

    with pytest.raises(ProxyException) as missing_key:
        await count_request_tokens(
            request=TokenCountRequest(
                model="gpt-test",
                messages=[{"role": "user", "content": "hello"}],
            ),
            call_endpoint=True,
        )
    assert missing_key.value.code == "401"
    assert "No OpenAI API key is set for model gpt-test" in missing_key.value.message


@pytest.mark.asyncio
async def test_anthropic_endpoint_error_handling():
    """
    Test error handling in the /v1/messages/count_tokens endpoint
    """
    from unittest.mock import MagicMock

    from fastapi import Request

    from litellm.proxy.anthropic_endpoints.endpoints import count_tokens

    # Mock request object
    mock_request = MagicMock(spec=Request)
    mock_request.headers = {}
    mock_request.scope = {}
    mock_user_api_key_dict = MagicMock()

    # Test missing model parameter
    mock_request_data = {
        "messages": [{"role": "user", "content": "Hello!"}]
        # Missing "model" key
    }

    async def mock_read_request_body(request):
        return mock_request_data

    import litellm.proxy.anthropic_endpoints.endpoints as anthropic_endpoints

    original_read_request_body = anthropic_endpoints.read_request_body
    anthropic_endpoints.read_request_body = mock_read_request_body

    try:
        response = await count_tokens(mock_request, Response(), mock_user_api_key_dict)

        assert response.status_code == 400
        assert json.loads(response.body) == {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": "model parameter is required"},
        }

        print("✅ Error handling test passed!")

    finally:
        anthropic_endpoints.read_request_body = original_read_request_body


@pytest.mark.asyncio
async def test_factory_anthropic_endpoint_calls_anthropic_counter():
    """Test that /v1/messages/count_tokens with Anthropic model uses Anthropic counter."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from fastapi.testclient import TestClient

    from litellm.proxy.proxy_server import app

    # Mock the global handler instance in token_counter module
    mock_handler = MagicMock()
    mock_handler.handle_count_tokens_request = AsyncMock(return_value={"input_tokens": 42})

    with patch(
        "litellm.llms.anthropic.count_tokens.token_counter.anthropic_count_tokens_handler",
        mock_handler,
    ):
        # Mock router to return Anthropic deployment
        with patch("litellm.proxy.proxy_server.llm_router") as mock_router:
            route_entry_points_to_stubs(mock_router)
            mock_router.model_list = [
                {
                    "model_name": "claude-3-5-sonnet",
                    "litellm_params": {"model": "anthropic/claude-3-5-sonnet-20241022"},
                    "model_info": {},
                }
            ]

            # Mock the async method properly
            mock_router.async_get_available_deployment = AsyncMock(
                return_value={
                    "model_name": "claude-3-5-sonnet",
                    "litellm_params": {"model": "anthropic/claude-3-5-sonnet-20241022"},
                    "model_info": {},
                }
            )
            mock_router.get_routable_deployments = MagicMock(return_value=[mock_router.async_get_available_deployment.return_value])

            # Set ANTHROPIC_API_KEY for the test
            with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}):
                client = TestClient(app)

                response = client.post(
                    "/v1/messages/count_tokens",
                    json={
                        "model": "claude-3-5-sonnet",
                        "messages": [{"role": "user", "content": "Hello"}],
                    },
                    headers={"Authorization": "Bearer test-key"},
                )

                assert response.status_code == 200
                data = response.json()
                assert data["input_tokens"] == 42

                # Verify that Anthropic handler was called
                mock_handler.handle_count_tokens_request.assert_called_once()


@pytest.mark.asyncio
async def test_factory_gpt4_endpoint_does_not_call_anthropic_counter():
    """Test that /v1/messages/count_tokens with GPT-4 does NOT use Anthropic counter."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from fastapi.testclient import TestClient

    from litellm.proxy.proxy_server import app

    # Mock the global handler instance in token_counter module
    mock_handler = MagicMock()
    mock_handler.handle_count_tokens_request = AsyncMock(return_value={"input_tokens": 42})

    with patch(
        "litellm.llms.anthropic.count_tokens.token_counter.anthropic_count_tokens_handler",
        mock_handler,
    ):
        # Mock litellm token counter
        with patch("litellm.token_counter") as mock_litellm_counter:
            mock_litellm_counter.return_value = 50

            # Mock router to return GPT-4 deployment
            with patch("litellm.proxy.proxy_server.llm_router") as mock_router:
                route_entry_points_to_stubs(mock_router)
                mock_router.model_list = [
                    {
                        "model_name": "gpt-4",
                        "litellm_params": {"model": "databricks/gpt-4"},
                        "model_info": {},
                    }
                ]

                # Mock the async method properly
                mock_router.async_get_available_deployment = AsyncMock(
                    return_value={
                        "model_name": "gpt-4",
                        "litellm_params": {"model": "databricks/gpt-4"},
                        "model_info": {},
                    }
                )
                mock_router.get_routable_deployments = MagicMock(return_value=[mock_router.async_get_available_deployment.return_value])

                client = TestClient(app)

                response = client.post(
                    "/v1/messages/count_tokens",
                    json={
                        "model": "gpt-4",
                        "messages": [{"role": "user", "content": "Hello"}],
                    },
                    headers={"Authorization": "Bearer test-key"},
                )

                assert response.status_code == 200
                data = response.json()
                assert data["input_tokens"] == 50

                # Verify that Anthropic handler was NOT called
                mock_handler.handle_count_tokens_request.assert_not_called()


@pytest.mark.asyncio
async def test_factory_normal_token_counter_endpoint_does_not_call_anthropic():
    """Test that /utils/token_counter does NOT use Anthropic counter even with Anthropic model."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from fastapi.testclient import TestClient

    from litellm.proxy.proxy_server import app

    # Mock the global handler instance in token_counter module
    mock_handler = MagicMock()
    mock_handler.handle_count_tokens_request = AsyncMock(return_value={"input_tokens": 42})

    with patch(
        "litellm.llms.anthropic.count_tokens.token_counter.anthropic_count_tokens_handler",
        mock_handler,
    ):
        # Mock litellm token counter
        with patch("litellm.token_counter") as mock_litellm_counter:
            mock_litellm_counter.return_value = 35

            # Mock router to return Anthropic deployment
            with patch("litellm.proxy.proxy_server.llm_router") as mock_router:
                route_entry_points_to_stubs(mock_router)
                mock_router.model_list = [
                    {
                        "model_name": "claude-3-5-sonnet",
                        "litellm_params": {"model": "anthropic/claude-3-5-sonnet-20241022"},
                        "model_info": {},
                    }
                ]

                # Mock the async method properly
                mock_router.async_get_available_deployment = AsyncMock(
                    return_value={
                        "model_name": "claude-3-5-sonnet",
                        "litellm_params": {"model": "anthropic/claude-3-5-sonnet-20241022"},
                        "model_info": {},
                    }
                )
                mock_router.get_routable_deployments = MagicMock(return_value=[mock_router.async_get_available_deployment.return_value])

                client = TestClient(app)

                response = client.post(
                    "/utils/token_counter",
                    json={
                        "model": "claude-3-5-sonnet",
                        "messages": [{"role": "user", "content": "Hello"}],
                    },
                    headers={"Authorization": "Bearer test-key"},
                )

                assert response.status_code == 200
                data = response.json()
                assert data["total_tokens"] == 35

                # Verify that Anthropic handler was NOT called (since call_endpoint=False)
                mock_handler.handle_count_tokens_request.assert_not_called()


@pytest.mark.asyncio
async def test_factory_registration():
    """Test that the new factory pattern correctly provides counters."""
    from litellm.llms.anthropic.common_utils import AnthropicModelInfo

    # Test Anthropic ModelInfo provides token counter
    anthropic_model_info = AnthropicModelInfo()
    counter = anthropic_model_info.get_token_counter()
    assert counter is not None

    # Create test deployments
    anthropic_deployment = {"litellm_params": {"model": "anthropic/claude-3-5-sonnet-20241022"}}

    non_anthropic_deployment = {"litellm_params": {"model": "openai/gpt-4"}}

    # Test Anthropic counter supports provider
    assert counter.should_use_token_counting_api(custom_llm_provider="anthropic")
    assert not counter.should_use_token_counting_api(custom_llm_provider="openai")

    # Test non-Anthropic provider
    assert not counter.should_use_token_counting_api(custom_llm_provider="openai")

    # Test None deployment
    assert not counter.should_use_token_counting_api(custom_llm_provider=None)


@pytest.mark.asyncio
async def test_bedrock_count_tokens_endpoint():
    """
    Test that Bedrock CountTokens endpoint correctly extracts model from request body.
    """
    from litellm.router import Router

    # Mock the Bedrock CountTokens handler
    async def mock_count_tokens_handler(request_data, litellm_params, resolved_model):
        # Verify the correct model was resolved
        assert resolved_model == "anthropic.claude-3-sonnet-20240229-v1:0"
        assert request_data["model"] == "anthropic.claude-3-sonnet-20240229-v1:0"
        assert request_data["messages"] == [{"role": "user", "content": "Hello!"}]

        return {"input_tokens": 25}

    # Set up router with Bedrock model
    llm_router = Router(
        model_list=[
            {
                "model_name": "claude-bedrock",
                "litellm_params": {"model": "bedrock/anthropic.claude-3-sonnet-20240229-v1:0"},
            }
        ]
    )

    setattr(litellm.proxy.proxy_server, "llm_router", llm_router)

    # Test the mock handler directly to verify correct parameter extraction
    request_data = {
        "model": "anthropic.claude-3-sonnet-20240229-v1:0",
        "messages": [{"role": "user", "content": "Hello!"}],
    }

    # Test the mock handler directly to verify correct parameter extraction
    await mock_count_tokens_handler(request_data, {}, "anthropic.claude-3-sonnet-20240229-v1:0")


@pytest.mark.asyncio
async def test_vertex_ai_anthropic_token_counting():
    """
    Unit test for Vertex AI Anthropic token counting with mocked API calls.

    This tests the token counting implementation for Vertex AI partner models
    without making actual API calls. Mocks at the handler level to test the full flow.
    """
    from unittest.mock import patch

    # Mock the Vertex AI partner models token counter response
    mock_token_response = {
        "input_tokens": 15,
        "tokenizer_used": "vertex_ai_partner_models",
    }

    llm_router = Router(
        model_list=[
            {
                "model_name": "vertex_ai/claude-3-5-sonnet-20241022",
                "litellm_params": {
                    "model": "vertex_ai/claude-3-5-sonnet-20241022",
                    "vertex_project": "test-project",
                    "vertex_location": "us-east5",
                },
            }
        ]
    )

    setattr(litellm.proxy.proxy_server, "llm_router", llm_router)

    # Mock the lower level handler method
    with patch(
        "litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens.handler.VertexAIPartnerModelsTokenCounter.handle_count_tokens_request"
    ) as mock_handle_count_tokens:
        mock_handle_count_tokens.return_value = mock_token_response

        # Test with messages format and call_endpoint=True
        response = await count_request_tokens(
            request=TokenCountRequest(
                model="vertex_ai/claude-3-5-sonnet-20241022",
                messages=[
                    {
                        "role": "user",
                        "content": "Hello Claude on Vertex AI! How are you?",
                    }
                ],
            ),
            call_endpoint=True,
        )

        # Validate that handle_count_tokens_request was called
        assert mock_handle_count_tokens.called

        # Verify the call arguments
        call_args = mock_handle_count_tokens.call_args
        assert call_args is not None
        assert call_args.kwargs["model"] == "claude-3-5-sonnet-20241022"
        assert "messages" in call_args.kwargs["request_data"]
        assert call_args.kwargs["request_data"]["messages"][0]["content"] == "Hello Claude on Vertex AI! How are you?"

        # Validate response structure
        assert response.model_used == "claude-3-5-sonnet-20241022"
        assert response.request_model == "vertex_ai/claude-3-5-sonnet-20241022"
        assert response.total_tokens == 15
        assert response.tokenizer_type == "vertex_ai_partner_models"

        # Validate original response contains input_tokens
        assert response.original_response is not None
        assert "input_tokens" in response.original_response
        assert response.original_response["input_tokens"] == 15


@pytest.mark.parametrize("vertex_location", ["global", "us-central1"])
def test_vertex_ai_partner_models_token_counting_endpoint(vertex_location):
    """
    Test that the VertexAIPartnerModelsTokenCounter builds the correct endpoint URL
    for different vertex locations, including the special 'global' location.
    """
    from litellm.llms.vertex_ai.vertex_ai_partner_models.count_tokens.handler import (
        VertexAIPartnerModelsTokenCounter,
    )

    endpoint = VertexAIPartnerModelsTokenCounter()._build_count_tokens_endpoint(
        model="claude-3-5-sonnet-20241022",
        project_id="test-project",
        vertex_location=vertex_location,
        api_base=None,
    )
    if vertex_location == "global":
        assert endpoint.startswith("https://aiplatform.googleapis.com")
    else:
        assert endpoint.startswith(f"https://{vertex_location}-aiplatform.googleapis.com")


class _FailingRuntimeHandler(BedrockCountTokensHandler):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self._error = error

    async def handle_count_tokens_request(
        self,
        request_data: dict[str, object],
        litellm_params: dict[str, object],
        resolved_model: str,
        client: AsyncHTTPHandler | None = None,
    ) -> dict[str, JsonValue]:
        raise self._error


@pytest.mark.asyncio
async def test_bedrock_token_counter_error_propagation_bedrock_error():
    """
    Test that BedrockTokenCounter properly returns error response when BedrockError is raised.
    Verifies that the status code and error message are preserved.
    """
    counter = BedrockTokenCounter(
        runtime_handler=_FailingRuntimeHandler(BedrockError(status_code=429, message="Rate limit exceeded"))
    )

    result = await counter.count_tokens(
        model_to_use="anthropic.claude-3-sonnet",
        messages=[{"role": "user", "content": "hello"}],
        contents=None,
        deployment={"litellm_params": {}},
        request_model="bedrock/anthropic.claude-3-sonnet",
    )

    assert result is not None
    assert result.error is True
    assert result.status_code == 429
    assert "Rate limit exceeded" in result.error_message
    assert result.tokenizer_type == "bedrock_api"
    assert result.total_tokens == 0


@pytest.mark.asyncio
async def test_bedrock_token_counter_error_propagation_generic_exception():
    """
    Test that BedrockTokenCounter returns error response with 500 status for generic exceptions.
    """
    counter = BedrockTokenCounter(runtime_handler=_FailingRuntimeHandler(Exception("Unexpected error")))

    result = await counter.count_tokens(
        model_to_use="anthropic.claude-3-sonnet",
        messages=[{"role": "user", "content": "hello"}],
        contents=None,
        deployment={"litellm_params": {}},
        request_model="bedrock/anthropic.claude-3-sonnet",
    )

    assert result is not None
    assert result.error is True
    assert result.status_code == 500
    assert "Unexpected error" in result.error_message


@pytest.mark.asyncio
async def test_bedrock_handler_httpx_error_status_code_propagation():
    """
    Test that BedrockCountTokensHandler properly extracts status code from httpx.HTTPStatusError.
    """
    handler = BedrockCountTokensHandler()

    # Create a mock httpx response with 403 status
    mock_response = MagicMock()
    mock_response.status_code = 403
    mock_response.text = "Forbidden - Invalid credentials"

    # Create HTTPStatusError
    http_error = httpx.HTTPStatusError(
        message="Client error '403 Forbidden'",
        request=MagicMock(),
        response=mock_response,
    )

    with patch.object(handler, "_get_aws_region_name", return_value="us-west-2"):
        with patch.object(handler, "transform_anthropic_to_bedrock_count_tokens", return_value={}):
            with patch.object(
                handler,
                "get_bedrock_count_tokens_endpoint",
                return_value="https://example.com",
            ):
                with patch.object(handler, "_sign_request", return_value=({}, "{}")):
                    with patch("litellm.llms.bedrock.count_tokens.handler.get_async_httpx_client") as mock_client:
                        mock_async_client = AsyncMock()
                        mock_async_client.post = AsyncMock(side_effect=http_error)
                        mock_client.return_value = mock_async_client

                        with pytest.raises(BedrockError) as exc_info:
                            await handler.handle_count_tokens_request(
                                request_data={
                                    "model": "test",
                                    "messages": [{"role": "user", "content": "hello"}],
                                },
                                litellm_params={},
                                resolved_model="anthropic.claude-3-sonnet",
                            )

                        assert exc_info.value.status_code == 403
                        # Message should be the raw response text
                        assert exc_info.value.message == "Forbidden - Invalid credentials"


@pytest.mark.asyncio
async def test_token_counter_httpx_status_error_raises_proxy_exception():
    """
    When provider_counter.count_tokens() raises httpx.HTTPStatusError,
    the token_counter endpoint should catch it and raise a ProxyException
    with the upstream status code and error message.
    """

    upstream_status = 429
    upstream_message = "Rate limit exceeded"
    response = httpx.Response(
        status_code=upstream_status,
        request=httpx.Request("POST", "https://provider.example.com/count"),
    )
    http_error = httpx.HTTPStatusError(
        message=upstream_message,
        request=response.request,
        response=response,
    )

    mock_counter = MagicMock()
    mock_counter.should_use_token_counting_api.return_value = True
    mock_counter.count_tokens = AsyncMock(side_effect=http_error)

    # Save originals
    original_get_provider_token_counter = litellm.proxy.proxy_server._get_provider_token_counter
    original_router = litellm.proxy.proxy_server.llm_router

    try:

        def mock_get_provider_token_counter(deployment, model_to_use):
            return (mock_counter, "claude-4-6-sonnet", "vertex_ai")

        litellm.proxy.proxy_server._get_provider_token_counter = mock_get_provider_token_counter

        mock_router = route_entry_points_to_stubs(MagicMock())
        mock_router.async_get_available_deployment = AsyncMock(
            return_value={
                "litellm_params": {
                    "model": "vertex_ai/claude-4-6-sonnet",
                    "api_key": "fake-key",
                },
                "model_info": {},
            }
        )
        mock_router.get_routable_deployments = MagicMock(return_value=[mock_router.async_get_available_deployment.return_value])
        litellm.proxy.proxy_server.llm_router = mock_router

        with pytest.raises(ProxyException) as exc_info:
            await count_request_tokens(
                request=TokenCountRequest(
                    model="claude-4-6-sonnet",
                    messages=[{"role": "user", "content": "hello"}],
                ),
                call_endpoint=True,
            )

        assert exc_info.value.code == str(upstream_status)
        assert upstream_message in exc_info.value.message
        assert exc_info.value.type == "token_counting_error"
        assert exc_info.value.param == "model"
    finally:
        litellm.proxy.proxy_server._get_provider_token_counter = original_get_provider_token_counter
        litellm.proxy.proxy_server.llm_router = original_router


@pytest.mark.asyncio
async def test_proxy_token_counter_error_raises_exception_when_disabled():
    """
    Test that proxy token_counter raises ProxyException when disable_token_counter=True
    and provider returns an error response.
    """
    # Create error response
    error_response = TokenCountResponse(
        total_tokens=0,
        request_model="bedrock/anthropic.claude-3-sonnet",
        model_used="anthropic.claude-3-sonnet",
        tokenizer_type="bedrock_api",
        error=True,
        error_message="Rate limit exceeded",
        status_code=429,
    )

    # Create mock router that returns a deployment
    mock_deployment = {
        "litellm_params": {
            "model": "bedrock/anthropic.claude-3-sonnet",
        },
        "model_info": {},
    }

    mock_router = route_entry_points_to_stubs(MagicMock())
    mock_router.async_get_available_deployment = AsyncMock(return_value=mock_deployment)
    mock_router.get_routable_deployments = MagicMock(return_value=[mock_router.async_get_available_deployment.return_value])

    setattr(litellm.proxy.proxy_server, "llm_router", mock_router)

    # Save original value and function
    original_disable = litellm.disable_token_counter
    original_get_provider_token_counter = litellm.proxy.proxy_server._get_provider_token_counter

    try:
        litellm.disable_token_counter = True

        # Create a mock counter that returns an error response
        mock_counter = MagicMock(spec=BedrockTokenCounter)
        mock_counter.should_use_token_counting_api.return_value = True
        mock_counter.count_tokens = AsyncMock(return_value=error_response)

        # Replace the function directly
        def mock_get_provider_token_counter(deployment, model_to_use):
            return (mock_counter, "anthropic.claude-3-sonnet", "bedrock")

        litellm.proxy.proxy_server._get_provider_token_counter = mock_get_provider_token_counter

        with pytest.raises(ProxyException) as exc_info:
            await count_request_tokens(
                request=TokenCountRequest(
                    model="claude-bedrock",
                    messages=[{"role": "user", "content": "hello"}],
                ),
                call_endpoint=True,
            )

        assert exc_info.value.code == "429"
        assert "Rate limit exceeded" in exc_info.value.message
    finally:
        litellm.disable_token_counter = original_disable
        litellm.proxy.proxy_server._get_provider_token_counter = original_get_provider_token_counter


@pytest.mark.asyncio
async def test_proxy_token_counter_error_raises_when_enabled():
    """
    Test that proxy token_counter raises ProxyException when disable_token_counter=False
    and the provider returns an error response, never falling back to the local tokenizer.
    """
    # Create error response
    error_response = TokenCountResponse(
        total_tokens=0,
        request_model="bedrock/anthropic.claude-3-sonnet",
        model_used="anthropic.claude-3-sonnet",
        tokenizer_type="bedrock_api",
        error=True,
        error_message="Rate limit exceeded",
        status_code=429,
    )

    # Create mock router that returns a deployment
    mock_deployment = {
        "litellm_params": {
            "model": "bedrock/anthropic.claude-3-sonnet",
        },
        "model_info": {},
    }

    mock_router = route_entry_points_to_stubs(MagicMock())
    mock_router.async_get_available_deployment = AsyncMock(return_value=mock_deployment)
    mock_router.get_routable_deployments = MagicMock(return_value=[mock_router.async_get_available_deployment.return_value])

    setattr(litellm.proxy.proxy_server, "llm_router", mock_router)

    # Save original value and function
    original_disable = litellm.disable_token_counter
    original_get_provider_token_counter = litellm.proxy.proxy_server._get_provider_token_counter

    try:
        litellm.disable_token_counter = False

        # Create a mock counter that returns an error response
        mock_counter = MagicMock(spec=BedrockTokenCounter)
        mock_counter.should_use_token_counting_api.return_value = True
        mock_counter.count_tokens = AsyncMock(return_value=error_response)

        # Replace the function directly
        def mock_get_provider_token_counter(deployment, model_to_use):
            return (mock_counter, "anthropic.claude-3-sonnet", "bedrock")

        litellm.proxy.proxy_server._get_provider_token_counter = mock_get_provider_token_counter

        with patch("litellm.token_counter") as mock_local_counter:
            with pytest.raises(ProxyException) as exc_info:
                await count_request_tokens(
                    request=TokenCountRequest(
                        model="claude-bedrock",
                        messages=[{"role": "user", "content": "hello"}],
                    ),
                    call_endpoint=True,
                )

        assert exc_info.value.code == "429"
        assert "Rate limit exceeded" in exc_info.value.message
        assert exc_info.value.type == "token_counting_error"
        mock_local_counter.assert_not_called()
    finally:
        litellm.disable_token_counter = original_disable
        litellm.proxy.proxy_server._get_provider_token_counter = original_get_provider_token_counter


@pytest.mark.asyncio
async def test_anthropic_endpoint_returns_anthropic_error_format():
    """
    Test that /v1/messages/count_tokens returns errors in Anthropic format.
    """
    import litellm.proxy.anthropic_endpoints.endpoints as anthropic_endpoints
    import litellm.proxy.proxy_server as proxy_server

    # Mock request object
    mock_request = MagicMock(spec=Request)
    mock_request.headers = {}
    mock_request_data = {
        "model": "claude-bedrock",
        "messages": [{"role": "user", "content": "Hello!"}],
    }

    async def mock_read_request_body(request):
        return mock_request_data

    mock_user_api_key_dict = MagicMock()

    original_read_request_body = anthropic_endpoints.read_request_body
    anthropic_endpoints.read_request_body = mock_read_request_body

    original_token_counter = proxy_server.count_request_tokens

    # Mock token_counter to raise ProxyException with Bedrock-style error
    async def mock_token_counter_error(
        request,
        call_endpoint=False,
        messages_format="openai",
        output_format=None,
        context_management=None,
        request_litellm_params=None,
        litellm_call_id=None,
        client_oauth_token=None,
        count_options=None,
        caller=None,
        request_routing=None,
    ):
        raise ProxyException(
            message='{"detail":{"message":"Input is too long for requested model."}}',
            type="token_counting_error",
            param="model",
            code=400,
        )

    proxy_server.count_request_tokens = mock_token_counter_error

    try:
        response: Final[object] = await anthropic_count_tokens(mock_request, Response(), mock_user_api_key_dict)

        assert isinstance(response, JSONResponse)
        assert response.status_code == 400
        detail = json.loads(bytes(response.body))
        assert detail["type"] == "error"
        assert detail["error"]["type"] == "invalid_request_error"
        assert detail["error"]["message"] == "Input is too long for requested model."
    finally:
        anthropic_endpoints.read_request_body = original_read_request_body
        proxy_server.count_request_tokens = original_token_counter


@pytest.mark.asyncio
async def test_anthropic_endpoint_403_permission_error_format():
    """
    Test that 403 errors are returned as permission_error in Anthropic format.
    """
    import litellm.proxy.anthropic_endpoints.endpoints as anthropic_endpoints
    import litellm.proxy.proxy_server as proxy_server

    mock_request = MagicMock(spec=Request)
    mock_request.headers = {}
    mock_request_data = {
        "model": "claude-bedrock",
        "messages": [{"role": "user", "content": "Hello!"}],
    }

    async def mock_read_request_body(request):
        return mock_request_data

    mock_user_api_key_dict = MagicMock()

    original_read_request_body = anthropic_endpoints.read_request_body
    anthropic_endpoints.read_request_body = mock_read_request_body

    original_token_counter = proxy_server.count_request_tokens

    # Mock token_counter to raise ProxyException with 403 error
    async def mock_token_counter_error(
        request,
        call_endpoint=False,
        messages_format="openai",
        output_format=None,
        context_management=None,
        request_litellm_params=None,
        litellm_call_id=None,
        client_oauth_token=None,
        count_options=None,
        caller=None,
        request_routing=None,
    ):
        raise ProxyException(
            message='{"Message":"Bearer Token has expired"}',
            type="token_counting_error",
            param="model",
            code=403,
        )

    proxy_server.count_request_tokens = mock_token_counter_error

    try:
        response: Final[object] = await anthropic_count_tokens(mock_request, Response(), mock_user_api_key_dict)

        assert isinstance(response, JSONResponse)
        assert response.status_code == 403
        detail = json.loads(bytes(response.body))
        assert detail["type"] == "error"
        assert detail["error"]["type"] == "permission_error"
        assert detail["error"]["message"] == "Bearer Token has expired"
    finally:
        anthropic_endpoints.read_request_body = original_read_request_body
        proxy_server.count_request_tokens = original_token_counter


@pytest.mark.asyncio
async def test_anthropic_endpoint_429_rate_limit_error_format():
    """
    Test that 429 errors are returned as rate_limit_error in Anthropic format.
    """
    import litellm.proxy.anthropic_endpoints.endpoints as anthropic_endpoints
    import litellm.proxy.proxy_server as proxy_server

    mock_request = MagicMock(spec=Request)
    mock_request.headers = {}
    mock_request_data = {
        "model": "claude-bedrock",
        "messages": [{"role": "user", "content": "Hello!"}],
    }

    async def mock_read_request_body(request):
        return mock_request_data

    mock_user_api_key_dict = MagicMock()

    original_read_request_body = anthropic_endpoints.read_request_body
    anthropic_endpoints.read_request_body = mock_read_request_body

    original_token_counter = proxy_server.count_request_tokens

    # Mock token_counter to raise ProxyException with 429 error
    async def mock_token_counter_error(
        request,
        call_endpoint=False,
        messages_format="openai",
        output_format=None,
        context_management=None,
        request_litellm_params=None,
        litellm_call_id=None,
        client_oauth_token=None,
        count_options=None,
        caller=None,
        request_routing=None,
    ):
        raise ProxyException(
            message="Rate limit exceeded",
            type="token_counting_error",
            param="model",
            code=429,
        )

    proxy_server.count_request_tokens = mock_token_counter_error

    try:
        response: Final[object] = await anthropic_count_tokens(mock_request, Response(), mock_user_api_key_dict)

        assert isinstance(response, JSONResponse)
        assert response.status_code == 429
        detail = json.loads(bytes(response.body))
        assert detail["type"] == "error"
        assert detail["error"]["type"] == "rate_limit_error"
        assert detail["error"]["message"] == "Rate limit exceeded"
    finally:
        anthropic_endpoints.read_request_body = original_read_request_body
        proxy_server.count_request_tokens = original_token_counter


def _json_request(
    body: Mapping[str, object], user_agent: str, headers: Mapping[str, str] = MappingProxyType({})
) -> Request:
    payload: Final = json.dumps(body).encode()

    async def receive() -> Message:
        return {"type": "http.request", "body": payload, "more_body": False}

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/messages/count_tokens",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"user-agent", user_agent.encode()),
                *((name.encode(), value.encode()) for name, value in headers.items()),
            ],
        },
        receive,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_drop_params", "user_agent"),
    (({"drop_params": True}, "python-httpx/0.28.1"), ({}, "claude-cli/2.1.0 (external, cli)")),
)
async def test_anthropic_count_tokens_drops_a_malformed_tool_result_text_when_drop_params_applies(
    monkeypatch: pytest.MonkeyPatch, request_drop_params: dict[str, bool], user_agent: str
) -> None:
    import litellm.proxy.proxy_server as proxy_server

    body: Final = {
        "model": "gpt-tool-result",
        **request_drop_params,
        "messages": [
            {"role": "user", "content": "run the build"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "toolu_log", "name": "bash", "input": {"cmd": "make"}}],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_log",
                        "content": [{"type": "text", "text": "build ok"}, {"type": "text", "text": None}],
                    }
                ],
            },
        ],
    }
    router: Final = Router(
        model_list=[
            {"model_name": "gpt-tool-result", "litellm_params": {"model": "openai/gpt-5.6", "api_key": "sk-test"}}
        ]
    )
    request: Final = _json_request(body, user_agent)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "proxy_config", proxy_server.ProxyConfig())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    with respx.mock:
        route: Final = respx.post("https://api.openai.com/v1/responses/input_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 9})
        )
        response: Final = await anthropic_count_tokens(request, Response(), UserAPIKeyAuth())

    assert response["input_tokens"] == 9
    sent: Final = json.loads(route.calls.last.request.content)
    assert {"type": "function_call_output", "call_id": "toolu_log", "output": "build ok"} in sent["input"]


def _build_log_messages(log_text: JsonValue) -> list[dict[str, JsonValue]]:
    return [
        {"role": "user", "content": "run the build"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_log", "name": "bash", "input": {"cmd": "make"}}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "toolu_log",
                    "content": [{"type": "text", "text": "build ok"}, {"type": "text", "text": log_text}],
                }
            ],
        },
    ]


async def _count_on_a_model_without_a_count_api(
    monkeypatch: pytest.MonkeyPatch, body: Mapping[str, object], router_defaults: dict[str, JsonValue] | None = None
) -> JSONResponse | dict[str, JsonValue]:
    import litellm.proxy.proxy_server as proxy_server

    router: Final = Router(
        model_list=[
            {
                "model_name": "mistral-tool-result",
                "litellm_params": {"model": "mistral/mistral-large-4", "api_key": "sk-test"},
            }
        ],
        default_litellm_params=router_defaults,
    )
    request: Final = _json_request(body, "python-httpx/0.28.1")
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "proxy_config", proxy_server.ProxyConfig())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock:
        respx.post("https://api.mistral.ai/v1/responses/input_tokens").mock(
            return_value=httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 7})
        )
        return await anthropic_count_tokens(request, Response(), UserAPIKeyAuth())


@pytest.mark.asyncio
@pytest.mark.parametrize("log_text", (None, 5))
async def test_count_tokens_without_a_count_api_rejects_a_non_string_tool_result_text(
    monkeypatch: pytest.MonkeyPatch, log_text: JsonValue
) -> None:
    response: Final = await _count_on_a_model_without_a_count_api(
        monkeypatch, {"model": "mistral-tool-result", "messages": _build_log_messages(log_text)}
    )

    assert isinstance(response, JSONResponse)
    assert response.status_code == 400
    assert json.loads(bytes(response.body))["error"] == {
        "type": "invalid_request_error",
        "message": "tool_result toolu_log content.1.text: Input should be a valid string",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ("mistral-tool-result", "model-not-in-the-router"))
async def test_count_tokens_without_a_count_api_counts_a_non_string_tool_result_text_under_drop_params(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    response: Final = await _count_on_a_model_without_a_count_api(
        monkeypatch, {"model": model, "drop_params": True, "messages": _build_log_messages(None)}
    )

    assert isinstance(response, dict)
    assert isinstance(response["input_tokens"], int) and response["input_tokens"] > 0


@pytest.mark.asyncio
@pytest.mark.parametrize(("body_drop_params", "expected_status"), (({}, None), ({"drop_params": False}, 400)))
async def test_count_tokens_honors_router_default_drop_params_unless_the_body_overrides_it(
    monkeypatch: pytest.MonkeyPatch, body_drop_params: dict[str, JsonValue], expected_status: int | None
) -> None:
    response: Final = await _count_on_a_model_without_a_count_api(
        monkeypatch,
        {"model": "mistral-tool-result", "messages": _build_log_messages(None), **body_drop_params},
        router_defaults={"drop_params": True},
    )

    match response:
        case JSONResponse():
            assert response.status_code == expected_status
        case _:
            assert expected_status is None
            assert isinstance(response["input_tokens"], int) and response["input_tokens"] > 0


@pytest.mark.asyncio
async def test_anthropic_count_tokens_on_a_claude_deployment_drops_a_malformed_tool_result_text_under_drop_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server

    router: Final = Router(
        model_list=[
            {
                "model_name": "claude-native-drop",
                "litellm_params": {
                    "model": "anthropic/claude-sonnet-5-5",
                    "api_key": "sk-ant-test",
                    "drop_params": True,
                },
            }
        ]
    )
    request: Final = _json_request(
        {"model": "claude-native-drop", "messages": _build_log_messages(5)}, "python-httpx/0.28.1"
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "proxy_config", proxy_server.ProxyConfig())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    with respx.mock:
        route: Final = respx.post("https://api.anthropic.com/v1/messages/count_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 7})
        )
        response: Final = await anthropic_count_tokens(request, Response(), UserAPIKeyAuth())

    assert response["input_tokens"] == 7
    sent: Final = json.loads(route.calls.last.request.content)
    assert sent["messages"][2]["content"][0]["content"] == [{"type": "text", "text": "build ok"}]


_AZURE_GROK: Final = MappingProxyType(
    {
        "model_name": "azure-grok",
        "litellm_params": {
            "model": "azure_ai/grok-4-1-fast-reasoning",
            "api_key": "azure-key",
            "api_base": "https://grok.services.ai.azure.com/models",
        },
    }
)


def _xai_token_ids(count: int) -> httpx.Response:
    return httpx.Response(200, json={"token_ids": [{"token_id": i} for i in range(count)]})


def _cost_map_framing(model: str) -> int:
    framing: Final = litellm.get_model_info(model)["token_count_framing"]
    assert isinstance(framing, int) and framing > 0
    return framing


async def _count_with_xai_mocked(
    monkeypatch: pytest.MonkeyPatch,
    deployment: Mapping[str, object],
    token_ids: int,
    xai_reply: httpx.Response | None = None,
) -> tuple[JSONResponse | dict[str, JsonValue], respx.Route]:
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=[dict(deployment)]))
    monkeypatch.setattr(proxy_server, "proxy_config", proxy_server.ProxyConfig())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    request: Final = _json_request(
        {"model": deployment["model_name"], "messages": [{"role": "user", "content": "hi"}]}, "python-httpx/0.28.1"
    )
    with respx.mock:
        route: Final = respx.post("https://api.x.ai/v1/tokenize-text").mock(
            return_value=_xai_token_ids(token_ids) if xai_reply is None else xai_reply
        )
        return await anthropic_count_tokens(request, Response(), UserAPIKeyAuth()), route


@pytest.mark.asyncio
async def test_xai_deployment_counts_the_rendered_prompt_with_xai_plus_its_cost_map_framing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    deployment: Final = {
        "model_name": "grok",
        "litellm_params": {"model": "xai/grok-4.7", "api_key": "xai-deployment-key"},
    }

    response, route = await _count_with_xai_mocked(monkeypatch, deployment, token_ids=7)

    assert response == {"input_tokens": 7 + REPLY_PRIMER_TOKENS + _cost_map_framing("xai/grok-4.7"), "litellm_count_source": "provider"}
    assert json.loads(route.calls.last.request.content) == {"text": "Human: hi<|separator|>\n\n", "model": "grok-4.7"}
    assert route.calls.last.request.headers["Authorization"] == "Bearer xai-deployment-key"


@pytest.mark.parametrize(("thinks_by_default", "framing"), [(True, 30), (False, 10)], ids=["thinking", "not_thinking"])
@pytest.mark.asyncio
async def test_an_xai_count_adds_the_framing_for_the_thinking_state_the_request_leaves_the_host_in(
    monkeypatch: pytest.MonkeyPatch, thinks_by_default: bool, framing: int
) -> None:
    deployment: Final = {
        "model_name": "grok",
        "litellm_params": {"model": "xai/grok-4.7", "api_key": "k"},
        "model_info": {
            "token_count_non_thinking_framing": 10,
            "token_count_thinking_framing": 30,
            "token_count_thinking_on_by_default": thinks_by_default,
        },
    }

    response, _ = await _count_with_xai_mocked(monkeypatch, deployment, token_ids=7)

    assert response == {"input_tokens": 7 + REPLY_PRIMER_TOKENS + framing, "litellm_count_source": "provider"}


@pytest.mark.parametrize(
    "count_model",
    [
        {"model": "grok-4-1-fast-reasoning", "litellm_provider": "xai"},
        {"model": "xai/grok-4-1-fast-reasoning", "litellm_provider": "xai"},
        {"model": "xai/grok-4-1-fast-reasoning"},
    ],
    ids=["bare_model", "prefixed_model", "prefix_without_provider"],
)
@pytest.mark.asyncio
async def test_azure_grok_with_an_xai_token_count_model_counts_with_xai_and_the_proxy_xai_key(
    monkeypatch: pytest.MonkeyPatch, count_model: Mapping[str, str]
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "xai-env-key")
    deployment: Final = {**_AZURE_GROK, "model_info": {"token_count_model": dict(count_model)}}

    response, route = await _count_with_xai_mocked(monkeypatch, deployment, token_ids=5)

    assert response == {
        "input_tokens": 5 + REPLY_PRIMER_TOKENS + _cost_map_framing("azure_ai/grok-4-1-fast-reasoning"),
        "litellm_count_source": "token_count_model",
        "litellm_count_model": count_model["model"],
    }
    assert json.loads(route.calls.last.request.content)["model"] == "grok-4-1-fast-reasoning"
    assert route.calls.last.request.headers["Authorization"] == "Bearer xai-env-key"


@pytest.mark.parametrize(
    "xai_reply",
    [
        httpx.Response(401, json={"error": "bad key"}),
        httpx.Response(413, json={"error": "length limit exceeded"}),
        httpx.Response(429, json={"error": "slow down"}),
        httpx.Response(503),
    ],
    ids=["unauthorized", "too_large", "rate_limited", "unavailable"],
)
@pytest.mark.asyncio
async def test_an_xai_deployment_answers_the_framed_local_estimate_when_xai_cannot_count(
    monkeypatch: pytest.MonkeyPatch, xai_reply: httpx.Response
) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    deployment: Final = {"model_name": "grok", "litellm_params": {"model": "xai/grok-4.7", "api_key": "k"}}

    response, route = await _count_with_xai_mocked(monkeypatch, deployment, token_ids=0, xai_reply=xai_reply)

    assert route.call_count == 1
    assert isinstance(response, dict)
    assert response["litellm_count_source"] == "local_estimate"
    input_tokens: Final = response["input_tokens"]
    assert isinstance(input_tokens, int) and input_tokens > _cost_map_framing("xai/grok-4.7")


@pytest.mark.asyncio
async def test_an_opted_in_azure_grok_answers_the_xai_error_its_admin_chose_to_count_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "xai-env-key")
    deployment: Final = {
        **_AZURE_GROK,
        "model_info": {"token_count_model": {"model": "grok-4-1-fast-reasoning", "litellm_provider": "xai"}},
    }

    response, route = await _count_with_xai_mocked(
        monkeypatch, deployment, token_ids=0, xai_reply=httpx.Response(429, text="slow down")
    )

    assert route.call_count == 1
    assert isinstance(response, JSONResponse) and response.status_code == 429
    assert json.loads(bytes(response.body))["error"] == {"type": "rate_limit_error", "message": "slow down"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("xai_status", "error_type"),
    [(400, "invalid_request_error"), (401, "authentication_error"), (429, "rate_limit_error"), (500, "api_error")],
)
async def test_a_bedrock_mantle_grok_answers_the_xai_error_its_admin_chose_to_count_with(
    monkeypatch: pytest.MonkeyPatch, xai_status: int, error_type: str
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "xai-env-key")
    deployment: Final = {
        "model_name": "mantle-grok",
        "litellm_params": {"model": "bedrock_mantle/xai.grok-4.3", "api_base": "https://unused.invalid"},
        "model_info": {"token_count_model": {"model": "grok-4.3", "litellm_provider": "xai"}},
    }

    response, route = await _count_with_xai_mocked(
        monkeypatch, deployment, token_ids=0, xai_reply=httpx.Response(xai_status, text="xai refused")
    )

    assert route.call_count == 1
    assert isinstance(response, JSONResponse) and response.status_code == xai_status, response
    assert json.loads(bytes(response.body))["error"] == {"type": error_type, "message": "xai refused"}


@pytest.mark.asyncio
@pytest.mark.parametrize("custom_llm_provider", ["anthropic", "openai", "azure_ai"])
@pytest.mark.parametrize("denied_status", [401, 403])
@pytest.mark.parametrize("aws_region", ["us-east-1", "eu-west-1"])
async def test_a_bedrock_mantle_named_claude_counted_by_another_provider_estimates_when_the_count_is_denied(
    monkeypatch: pytest.MonkeyPatch, custom_llm_provider: str, denied_status: int, aws_region: str
) -> None:
    import litellm.proxy.proxy_server as proxy_server

    api_base: Final = "https://claude-gateway.invalid/v1"
    deployment: Final = {
        "model_name": "mantle-named-claude",
        "litellm_params": {
            "model": "bedrock_mantle/anthropic.claude-opus-5",
            "custom_llm_provider": custom_llm_provider,
            "api_base": api_base,
            "api_key": "gateway-key",
            "aws_region_name": aws_region,
        },
        "model_info": {"base_model": "bedrock_mantle/anthropic.claude-opus-5", "token_count_framing": 7},
    }
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=[deployment]))
    monkeypatch.setattr(proxy_server, "proxy_config", proxy_server.ProxyConfig())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    request: Final = _json_request(
        {"model": "mantle-named-claude", "messages": [{"role": "user", "content": "hi"}]}, "python-httpx/0.28.1"
    )

    with respx.mock:
        route: Final = respx.post(url__startswith="https://claude-gateway.invalid/").mock(
            return_value=httpx.Response(denied_status, text="count denied")
        )
        response: Final = await anthropic_count_tokens(request, Response(), UserAPIKeyAuth())

    assert route.call_count == 1
    assert isinstance(response, dict), response
    assert response["litellm_count_source"] == "local_estimate"
    input_tokens: Final = response["input_tokens"]
    assert isinstance(input_tokens, int) and input_tokens > 7


@pytest.mark.asyncio
async def test_a_token_count_model_no_provider_can_count_tells_the_admin_to_set_its_provider(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "xai-env-key")
    deployment: Final = {**_AZURE_GROK, "model_info": {"token_count_model": {"model": "grok-4-1-fast-reasoning"}}}
    verbose_proxy_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name):
            response, route = await _count_with_xai_mocked(monkeypatch, deployment, token_ids=5)
    finally:
        verbose_proxy_logger.removeHandler(caplog.handler)

    assert route.call_count == 0
    assert isinstance(response, dict) and response["litellm_count_source"] == "local_estimate"
    warnings: Final = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert any("azure-grok" in warning and "litellm_provider" in warning for warning in warnings)


_AZURE_GROK_UNMAPPED_COUNTED_BY_XAI: Final = MappingProxyType(
    {
        **_AZURE_GROK,
        "litellm_params": {**_AZURE_GROK["litellm_params"], "model": "azure_ai/grok-not-in-the-cost-map"},
        "model_info": {"token_count_model": {"model": "grok-4.7", "litellm_provider": "xai"}},
    }
)


@pytest.mark.asyncio
async def test_azure_grok_without_an_xai_token_count_model_never_sends_the_prompt_to_xai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "xai-env-key")

    response, route = await _count_with_xai_mocked(monkeypatch, _AZURE_GROK, token_ids=5)

    assert route.call_count == 0
    assert isinstance(response, dict)
    assert response["litellm_count_source"] == "local_estimate"


@pytest.mark.parametrize(
    "deployment",
    [
        {"model_name": "grok-unmapped", "litellm_params": {"model": "xai/grok-not-in-the-cost-map", "api_key": "k"}},
        _AZURE_GROK_UNMAPPED_COUNTED_BY_XAI,
    ],
    ids=["xai_model", "azure_model_counted_by_xai"],
)
@pytest.mark.asyncio
async def test_a_grok_model_without_known_framing_is_estimated_locally_instead_of_counted_short_by_xai(
    monkeypatch: pytest.MonkeyPatch, deployment: Mapping[str, object]
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "xai-env-key")

    response, route = await _count_with_xai_mocked(monkeypatch, deployment, token_ids=5)

    assert route.call_count == 0
    assert isinstance(response, dict)
    assert response["litellm_count_source"] == "local_estimate"


@pytest.mark.asyncio
async def test_an_xai_token_count_model_from_the_cost_map_never_sends_an_azure_prompt_to_xai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "xai-env-key")
    monkeypatch.setitem(
        litellm.model_cost,
        "azure_ai/grok-with-a-cost-map-xai-count",
        {
            "litellm_provider": "azure_ai",
            "mode": "chat",
            "token_count_framing": 7,
            "token_count_model": {"model": "grok-4.7", "litellm_provider": "xai"},
        },
    )
    deployment: Final = {
        **_AZURE_GROK,
        "litellm_params": {**_AZURE_GROK["litellm_params"], "model": "azure_ai/grok-with-a-cost-map-xai-count"},
    }

    response, route = await _count_with_xai_mocked(monkeypatch, deployment, token_ids=5)

    assert route.call_count == 0
    assert isinstance(response, dict)
    assert response["litellm_count_source"] == "local_estimate"


@pytest.mark.asyncio
async def test_an_opted_in_model_without_known_framing_tells_the_admin_how_to_count_with_xai(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "xai-env-key")
    verbose_proxy_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name):
            await _count_with_xai_mocked(monkeypatch, _AZURE_GROK_UNMAPPED_COUNTED_BY_XAI, token_ids=5)
    finally:
        verbose_proxy_logger.removeHandler(caplog.handler)

    warnings: Final = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert any("azure-grok" in warning and "model_info.token_count_framing" in warning for warning in warnings)


_XAI_WEATHER_FUNCTION: Final = MappingProxyType(
    {
        "name": "get_weather",
        "description": "Get the weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    }
)


@pytest.mark.parametrize(
    ("with_tools", "responses", "framing"),
    [(False, False, 7), (True, False, 50), (False, True, 5), (True, True, 2)],
    ids=["chat", "chat_tools", "responses", "responses_tools"],
)
@pytest.mark.asyncio
async def test_an_xai_count_adds_the_framing_of_its_request_kind(
    monkeypatch: pytest.MonkeyPatch, with_tools: bool, responses: bool, framing: int
) -> None:
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "grok",
                    "litellm_params": {"model": "xai/grok-4.7", "api_key": "xai-deployment-key"},
                    "model_info": {
                        "token_count_framing": 7,
                        "token_count_tool_framing": 50,
                        "token_count_responses_framing": 5,
                        "token_count_responses_tool_framing": 2,
                    },
                }
            ]
        ),
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    chat_tools: Final = [{"type": "function", "function": dict(_XAI_WEATHER_FUNCTION)}] if with_tools else None
    responses_tools: Final = {"tools": [{"type": "function", **_XAI_WEATHER_FUNCTION}]} if with_tools else {}
    with respx.mock:
        respx.post("https://api.x.ai/v1/tokenize-text").mock(return_value=_xai_token_ids(11))
        response: Final = await count_request_tokens(
            request=TokenCountRequest(model="grok", messages=[{"role": "user", "content": "hi"}], tools=chat_tools),
            call_endpoint=True,
            responses_request={"model": "grok", "input": "hi", **responses_tools} if responses else None,
        )

    assert (response.total_tokens, response.count_source) == (11 + REPLY_PRIMER_TOKENS + framing, "provider")



@pytest.mark.asyncio
async def test_an_xai_count_adds_the_turn_framing_for_each_later_user_turn_and_each_tool_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "grok",
                    "litellm_params": {"model": "xai/grok-4.7", "api_key": "xai-deployment-key"},
                    "model_info": {
                        "token_count_framing": 7,
                        "token_count_user_turn_framing": 5,
                        "token_count_tool_call_framing": 9,
                    },
                }
            ]
        ),
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    conversation: Final = [
        {"role": "user", "content": "Weather in Paris and Rome?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}},
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_0", "content": "18C"},
        {"role": "tool", "tool_call_id": "call_1", "content": "19C"},
        {"role": "assistant", "content": None, "function_call": {"name": "get_weather", "arguments": "{}"}},
        {"role": "function", "name": "get_weather", "content": "20C"},
        {"role": "assistant", "content": "18C in Paris, 19C in Rome and 20C in Oslo."},
        {"role": "user", "content": "And tomorrow?"},
    ]
    with respx.mock:
        respx.post("https://api.x.ai/v1/tokenize-text").mock(return_value=_xai_token_ids(11))
        response: Final = await count_request_tokens(
            request=TokenCountRequest(model="grok", messages=conversation), call_endpoint=True
        )

    assert (response.total_tokens, response.count_source) == (11 + REPLY_PRIMER_TOKENS + 7 + 5 + 3 * 9, "provider")


def test_responses_input_tokens_sends_a_json_schema_text_format_to_xai_with_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    deployment: Final[Mapping[str, JsonValue]] = {
        "model_name": "grok",
        "litellm_params": {"model": "xai/grok-4.7", "api_key": "xai-deployment-key"},
    }
    schema: Final[dict[str, JsonValue]] = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
        "additionalProperties": False,
    }

    def count(fields: Mapping[str, JsonValue]) -> tuple[int, str]:
        with respx.mock:
            route: Final = respx.post("https://api.x.ai/v1/tokenize-text").mock(return_value=_xai_token_ids(11))
            response: Final = _post_count(
                monkeypatch, "/v1/responses/input_tokens", deployment, {"model": "grok", "input": "hi", **fields}, {}
            )
            assert response.status_code == 200, response.text
            return response.json()["input_tokens"], json.loads(route.calls.last.request.content)["text"]

    plain_tokens, plain_text = count({})
    schema_tokens, schema_text = count(
        {"text": {"format": {"type": "json_schema", "name": "city", "schema": schema, "strict": True}}}
    )

    assert schema_text == plain_text + json.dumps(schema, separators=(",", ":"))
    assert schema_tokens > plain_tokens


async def _xai_text_for_an_azure_responses_tool(monkeypatch: pytest.MonkeyPatch, tool: Mapping[str, object]) -> str:
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.setenv("XAI_API_KEY", "xai-env-key")
    deployment: Final = {
        **_AZURE_GROK,
        "model_info": {"token_count_model": {"model": "grok-4-1-fast-reasoning", "litellm_provider": "xai"}},
    }
    monkeypatch.setattr(proxy_server, "llm_router", Router(model_list=[deployment]))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock:
        route: Final = respx.post("https://api.x.ai/v1/tokenize-text").mock(return_value=_xai_token_ids(11))
        await count_request_tokens(
            request=TokenCountRequest(
                model="azure-grok", messages=[{"role": "user", "content": "hi"}], tools=[dict(tool)]
            ),
            call_endpoint=True,
            responses_request={"model": "azure-grok", "input": "hi", "tools": [dict(tool)]},
        )
    text: Final = json.loads(route.calls.last.request.content)["text"]
    assert isinstance(text, str)
    return text


# POST /v1/responses through Azure AI Foundry grok-4-1-fast-reasoning, grok-4-1-fast-non-reasoning and grok-4.3 billed
# this tool the same with strict unset and with strict true or false on the schema that requires every property and
# closes every object, on 2026-12-25
@pytest.mark.asyncio
async def test_an_azure_responses_count_through_xai_renders_an_unset_strict_the_way_azure_bills_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    properties: Final = {"city": {"type": "string"}, "unit": {"type": "string"}}
    tool: Final = {
        "type": "function",
        "name": "get_weather",
        "description": "Get the weather",
        "parameters": {"type": "object", "properties": properties, "required": ["city"]},
    }
    enforced: Final = {
        **tool,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": ["city", "unit"],
            "additionalProperties": False,
        },
    }

    unset: Final = await _xai_text_for_an_azure_responses_tool(monkeypatch, tool)

    assert unset == await _xai_text_for_an_azure_responses_tool(monkeypatch, {**enforced, "strict": False})
    assert unset == await _xai_text_for_an_azure_responses_tool(monkeypatch, {**enforced, "strict": True})
    assert unset != await _xai_text_for_an_azure_responses_tool(monkeypatch, {**tool, "strict": False})


def _prompt_beside(text_block: Mapping[str, JsonValue]) -> list[dict[str, JsonValue]]:
    return [{"role": "user", "content": [{"type": "text", "text": "run the build"}, dict(text_block)]}]


_CLEAN_PROMPT: Final[list[dict[str, JsonValue]]] = [
    {"role": "user", "content": [{"type": "text", "text": "run the build"}]}
]

_BLANK_BEFORE_NULL_PROMPT: Final[list[dict[str, JsonValue]]] = [
    {
        "role": "user",
        "content": [{"type": "text", "text": ""}, {"type": "text", "text": None}, {"type": "text", "text": "run the build"}],
    }
]


async def _body_sent_to_anthropic_count(
    monkeypatch: pytest.MonkeyPatch, body: Mapping[str, object], deployment_params: Mapping[str, object]
) -> Mapping[str, JsonValue]:
    import litellm.proxy.proxy_server as proxy_server

    router: Final = Router(
        model_list=[
            {
                "model_name": "claude-count",
                "litellm_params": {
                    "model": "anthropic/claude-sonnet-5-5",
                    "api_key": "sk-ant-test",
                    **deployment_params,
                },
            }
        ]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "proxy_config", proxy_server.ProxyConfig())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    api_base: Final = deployment_params.get("api_base", "https://api.anthropic.com")
    with respx.mock:
        route: Final = respx.post(f"{api_base}/v1/messages/count_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 7})
        )
        response: Final = await anthropic_count_tokens(
            _json_request({"model": "claude-count", **body}, "python-httpx/0.28.1"), Response(), UserAPIKeyAuth()
        )

    assert response["input_tokens"] == 7
    return json.loads(route.calls.last.request.content)


async def _messages_sent_to_anthropic_count(
    monkeypatch: pytest.MonkeyPatch, body: Mapping[str, object], deployment_params: Mapping[str, object]
) -> JsonValue:
    return (await _body_sent_to_anthropic_count(monkeypatch, body, deployment_params))["messages"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text_block",
    ({"type": "text", "text": ""}, {"type": "text", "text": " \n"}, {"type": "text"}),
    ids=("empty", "blank", "missing"),
)
async def test_anthropic_count_tokens_on_a_claude_deployment_strips_empty_user_text_like_inference(
    monkeypatch: pytest.MonkeyPatch, text_block: Mapping[str, JsonValue]
) -> None:
    sent: Final = await _messages_sent_to_anthropic_count(monkeypatch, {"messages": _prompt_beside(text_block)}, {})

    assert sent == _CLEAN_PROMPT


@pytest.mark.asyncio
@pytest.mark.parametrize("text", (None, 5), ids=("null", "number"))
@pytest.mark.parametrize(
    ("request_params", "deployment_params"),
    (({"drop_params": True}, {}), ({}, {"drop_params": True})),
    ids=("body", "deployment"),
)
async def test_anthropic_count_tokens_on_a_claude_deployment_drops_a_non_string_user_text_under_drop_params(
    monkeypatch: pytest.MonkeyPatch,
    text: JsonValue,
    request_params: Mapping[str, JsonValue],
    deployment_params: Mapping[str, JsonValue],
) -> None:
    sent: Final = await _messages_sent_to_anthropic_count(
        monkeypatch, {"messages": _prompt_beside({"type": "text", "text": text}), **request_params}, deployment_params
    )

    assert sent == _CLEAN_PROMPT


_SYSTEM_TEXT: Final[dict[str, JsonValue]] = {"type": "text", "text": "Answer in one word"}


@pytest.mark.asyncio
@pytest.mark.parametrize("text", (None, 5), ids=("null", "number"))
@pytest.mark.parametrize(
    ("request_params", "deployment_params"),
    (({"drop_params": True}, {}), ({}, {"drop_params": True})),
    ids=("body", "deployment"),
)
async def test_anthropic_count_tokens_on_a_claude_deployment_drops_a_non_string_system_text_under_drop_params(
    monkeypatch: pytest.MonkeyPatch,
    text: JsonValue,
    request_params: Mapping[str, JsonValue],
    deployment_params: Mapping[str, JsonValue],
) -> None:
    non_string: Final[dict[str, JsonValue]] = {"type": "text", "text": text}

    dropped: Final = await _body_sent_to_anthropic_count(
        monkeypatch,
        {"messages": _CLEAN_PROMPT, "system": [non_string, _SYSTEM_TEXT], **request_params},
        deployment_params,
    )
    emptied: Final = await _body_sent_to_anthropic_count(
        monkeypatch, {"messages": _CLEAN_PROMPT, "system": [non_string], **request_params}, deployment_params
    )

    assert dropped["system"] == [_SYSTEM_TEXT]
    assert dropped["messages"] == emptied["messages"] == _CLEAN_PROMPT
    assert emptied.get("system") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment_params",
    ({}, {"model": "anthropic/sonnet-prod", "api_base": "http://gateway.test"}),
    ids=("anthropics-own-api", "claude-gateway"),
)
async def test_anthropic_count_tokens_on_a_claude_deployment_sends_the_messages_inference_sends(
    monkeypatch: pytest.MonkeyPatch, deployment_params: Mapping[str, JsonValue]
) -> None:
    from litellm.llms.anthropic.messages.native.utils import normalize_native_messages

    history: Final[list[dict[str, JsonValue]]] = [
        {"role": "user", "content": "run the build"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "functions.Bash:0", "name": "Bash", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "functions.Bash:0", "content": "ok"}]},
    ]

    sent: Final = await _messages_sent_to_anthropic_count(monkeypatch, {"messages": history}, deployment_params)

    assert sent == normalize_native_messages(history)
    assert sent != history


@pytest.mark.asyncio
async def test_count_tokens_without_a_count_api_counts_a_non_string_user_text_as_dropped_under_drop_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dropped: Final = await _count_on_a_model_without_a_count_api(
        monkeypatch,
        {"model": "mistral-tool-result", "drop_params": True, "messages": _prompt_beside({"type": "text", "text": 5})},
    )
    clean: Final = await _count_on_a_model_without_a_count_api(
        monkeypatch, {"model": "mistral-tool-result", "messages": _CLEAN_PROMPT}
    )

    assert isinstance(dropped, dict) and isinstance(clean, dict)
    assert dropped["input_tokens"] == clean["input_tokens"]



@pytest.mark.asyncio
@pytest.mark.parametrize("text", ("", " \n"), ids=("empty", "blank"))
async def test_anthropic_count_tokens_counts_a_request_with_only_blank_user_text_as_sent(
    monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    messages: Final[list[dict[str, JsonValue]]] = [{"role": "user", "content": [{"type": "text", "text": text}]}]

    assert await _messages_sent_to_anthropic_count(monkeypatch, {"messages": messages}, {}) == messages


_EMPTIED_MESSAGES_ERROR: Final = "messages: no message has content left after dropping empty or non-string text blocks"


def _non_string_text_error(field: str) -> str:
    return f"{field}: Input should be a valid string"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("messages", "request_params", "error"),
    (
        (
            [{"role": "user", "content": [{"type": "text", "text": None}]}],
            {"drop_params": True},
            _EMPTIED_MESSAGES_ERROR,
        ),
        (
            _prompt_beside({"type": "text", "text": None}),
            {},
            _non_string_text_error("messages.0.content.1.text"),
        ),
        (_BLANK_BEFORE_NULL_PROMPT, {}, _non_string_text_error("messages.0.content.1.text")),
        (
            _CLEAN_PROMPT,
            {"system": [{"type": "text", "text": "Answer in one word"}, {"type": "text", "text": None}]},
            _non_string_text_error("system.1.text"),
        ),
        (
            _prompt_beside({"type": "text", "text": None}),
            {"system": [{"type": "text", "text": "Answer in one word"}, {"type": "text", "text": None}]},
            _non_string_text_error("messages.0.content.1.text"),
        ),
    ),
    ids=(
        "only-null-dropped",
        "null-beside-text",
        "blank-before-null",
        "null-system-text",
        "null-user-text-before-null-system-text",
    ),
)
@pytest.mark.parametrize(
    "model",
    (
        "anthropic/claude-sonnet-5-5",
        "openai/gpt-5.6",
        "gemini/gemini-3.8-flash",
        "mistral/mistral-small-latest",
    ),
)
async def test_anthropic_count_tokens_answers_the_inference_400_before_any_provider_call(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    messages: list[dict[str, JsonValue]],
    request_params: Mapping[str, JsonValue],
    error: str,
) -> None:
    import litellm.proxy.proxy_server as proxy_server

    router: Final = Router(
        model_list=[{"model_name": "emptied-count", "litellm_params": {"model": model, "api_key": "sk-test"}}]
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "proxy_config", proxy_server.ProxyConfig())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    with respx.mock(assert_all_called=False) as upstream_mock:
        upstream: Final = upstream_mock.route().mock(
            return_value=httpx.Response(200, json={"input_tokens": 7, "totalTokens": 7})
        )
        response: Final = await anthropic_count_tokens(
            _json_request({"model": "emptied-count", "messages": messages, **request_params}, "python-httpx/0.28.1"),
            Response(),
            UserAPIKeyAuth(),
        )

    assert isinstance(response, JSONResponse)
    assert response.status_code == 400
    assert json.loads(bytes(response.body))["error"] == {"type": "invalid_request_error", "message": error}
    assert upstream.call_count == 0


def _weather_tool(description: str) -> dict[str, object]:
    return {
        "name": "get_weather",
        "description": description,
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    }


@pytest.mark.asyncio
async def test_anthropic_count_tokens_falls_back_to_a_local_estimate_that_counts_mid_conversation_tool_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "claude-framed",
                    "litellm_params": {"model": "anthropic/claude-sonnet-5-5", "api_key": "sk-ant-test"},
                    "model_info": {"token_count_framing": 100},
                }
            ]
        ),
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    brief: Final = _weather_tool("Weather.")
    detailed: Final = _weather_tool("Current weather, temperature and wind for a city in any country.")

    def conversation(tool: Mapping[str, object]) -> list[dict[str, object]]:
        return [
            {"role": "user", "content": "What is the weather in Paris?"},
            {"role": "system", "content": [{"type": "tool_addition", "tool": tool}]},
            {"role": "user", "content": "Never mind."},
            {
                "role": "system",
                "content": [{"type": "tool_removal", "tool": {"type": "tool_reference", "name": "get_weather"}}],
            },
        ]

    async def estimate(tool: Mapping[str, object], tools: list[dict[str, object]] | None) -> TokenCountResponse:
        return await count_request_tokens(
            request=TokenCountRequest(model="claude-framed", messages=conversation(tool), tools=tools),
            call_endpoint=True,
            messages_format="anthropic",
        )

    by_reference: Final = {"type": "tool_reference", "name": "get_weather"}
    with respx.mock:
        route: Final = respx.post("https://api.anthropic.com/v1/messages/count_tokens").mock(
            return_value=httpx.Response(
                404, json={"type": "error", "error": {"type": "not_found_error", "message": "count unavailable"}}
            )
        )
        inline_brief: Final = await estimate({"type": "tool_definition", "definition": brief}, None)
        inline_detailed: Final = await estimate({"type": "tool_definition", "definition": detailed}, None)
        declared_brief: Final = await estimate(by_reference, [brief])
        declared_detailed: Final = await estimate(by_reference, [detailed])

    inline_delta: Final = inline_detailed.total_tokens - inline_brief.total_tokens
    declared_delta: Final = declared_detailed.total_tokens - declared_brief.total_tokens
    assert route.called
    assert {inline_brief.count_source, inline_detailed.count_source} == {"local_estimate"}
    assert declared_delta > 0
    assert inline_delta == declared_delta


class _ScriptedCounter(BaseTokenCounter):
    def __init__(self, replies: dict[str, TokenCountResponse], burst: int = 1) -> None:
        self._replies = replies
        self._burst = burst
        self._burst_arrived = asyncio.Event()
        self.calls: list[tuple[str, object, object, object]] = []
        self.regions: list[object] = []

    def should_use_token_counting_api(self, custom_llm_provider: str | None = None) -> bool:
        return True

    async def count_tokens(
        self,
        model_to_use: str,
        messages: object,
        contents: object,
        deployment: object = None,
        request_model: str = "",
        tools: object = None,
        system: object = None,
        messages_format: TokenCountMessagesFormat = "openai",
        output_format: JsonValue = None,
        context_management: object = None,
        chat_params: object = None,
        count_options: object = None,
    ) -> TokenCountResponse | None:
        self.calls.append((model_to_use, messages, tools, system))
        self.regions.append(None if deployment is None else deployment["litellm_params"].get("aws_region_name"))
        if len(self.calls) >= self._burst:
            self._burst_arrived.set()
        await self._burst_arrived.wait()
        return self._replies[model_to_use]


def _provider_reply(
    model: str, total_tokens: int = 0, status_code: int | None = None, rejected_before_provider_call: bool = False
) -> TokenCountResponse:
    return TokenCountResponse(
        total_tokens=total_tokens,
        request_model="sonnet-5-5",
        model_used=model,
        tokenizer_type="bedrock_api",
        error=status_code is not None,
        error_message=None if status_code is None else f"scripted {status_code} for {model}",
        status_code=status_code,
        rejected_before_provider_call=rejected_before_provider_call,
    )


_COUNT_REQUEST = TokenCountRequest(
    model="sonnet-5-5",
    messages=[{"role": "user", "content": "hello"}],
    tools=[{"name": "get_quote", "input_schema": {"type": "object"}}],
    system="be brief",
)


_SONNET_DEPLOYMENT: Final = MappingProxyType(
    {"litellm_params": {"model": "bedrock/us.anthropic.claude-sonnet-5-5", "aws_region_name": "us-west-2"}}
)
_OPUS_IN_US_EAST_1: Final = TokenCountModel(model="us.anthropic.claude-opus-5-5", region="us-east-1")


async def _ladder(
    counter: _ScriptedCounter,
    settings: TokenCountSettings,
    local_estimate_allowed: bool = True,
    forwards_request_fields: bool = False,
) -> TokenCountResponse | None:
    return await _provider_token_count(
        count_with=partial(
            _try_provider_token_count,
            counter,
            "bedrock",
            messages=_COUNT_REQUEST.messages,
            contents=_COUNT_REQUEST.contents,
            deployment=_SONNET_DEPLOYMENT,
            request_model=_COUNT_REQUEST.model,
            tools=_COUNT_REQUEST.tools,
            system=_COUNT_REQUEST.system,
        ),
        model_to_use="us.anthropic.claude-sonnet-5-5",
        request_model=_COUNT_REQUEST.model,
        settings=settings,
        local_estimate_allowed=local_estimate_allowed,
        forwards_request_fields=forwards_request_fields,
    )


@pytest.mark.asyncio
async def test_model_without_token_count_model_counts_itself_in_the_deployment_region():
    counter: Final = _ScriptedCounter({"us.anthropic.claude-sonnet-5-5": _provider_reply("sonnet", total_tokens=447)})

    result: Final = await _ladder(counter, TokenCountSettings(framing=10, count_model=None))

    assert result is not None
    assert (result.total_tokens, result.count_source) == (447, "provider")
    assert ([call[0] for call in counter.calls], counter.regions) == (["us.anthropic.claude-sonnet-5-5"], ["us-west-2"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "expected_host", "expected_tokens"),
    (
        ("bedrock", "bedrock-runtime.us-east-1.amazonaws.com", 193),
        ("bedrock_mantle", "bedrock-mantle.us-east-1.api.aws", 271),
    ),
)
async def test_token_count_model_provider_selects_the_endpoint_and_preserves_the_public_model(
    provider: str, expected_host: str, expected_tokens: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    model: Final = "anthropic.claude-opus-5-5"

    def peer(request: httpx.Request) -> httpx.Response:
        assert request.url.host == expected_host
        if provider == "bedrock_mantle":
            assert json.loads(request.content)["model"] == model
            return httpx.Response(200, json={"input_tokens": expected_tokens})
        assert request.url.path == f"/model/{model}/count-tokens"
        return httpx.Response(200, json={"inputTokens": expected_tokens})

    settings: Final = resolve_token_count_settings(
        configured={},
        default={"token_count_model": {"model": model, "litellm_provider": provider, "region": "us-east-1"}},
        deployment_region=lambda: "us-west-2",
    )
    counter: Final = BedrockTokenCounter(client=AsyncHTTPHandler(transport=httpx.MockTransport(peer)))
    result: Final = await _provider_token_count(
        count_with=partial(
            _try_provider_token_count,
            counter,
            "bedrock",
            messages=_COUNT_REQUEST.messages,
            contents=_COUNT_REQUEST.contents,
            request_model=_COUNT_REQUEST.model,
            deployment={
                "litellm_params": {
                    "aws_access_key_id": "AKIATESTACCESSKEY",
                    "aws_secret_access_key": "test-secret",
                    "aws_region_name": "us-west-2",
                }
            },
            tools=_COUNT_REQUEST.tools,
            system=_COUNT_REQUEST.system,
        ),
        model_to_use="us.anthropic.claude-sonnet-5-5",
        request_model=_COUNT_REQUEST.model,
        settings=settings,
        local_estimate_allowed=False,
    )

    assert isinstance(result, TokenCountResponse)
    assert (result.total_tokens, result.model_used, result.count_source) == (
        expected_tokens,
        model,
        "token_count_model",
    )


@pytest.mark.parametrize(
    ("count_model", "region"),
    [
        (_OPUS_IN_US_EAST_1, "us-east-1"),
        (TokenCountModel(model="us.anthropic.claude-opus-5-5", region=None), "us-west-2"),
    ],
)
@pytest.mark.asyncio
async def test_token_count_model_counts_the_same_request_in_its_own_region_without_trying_the_model(
    count_model: TokenCountModel, region: str
):
    counter: Final = _ScriptedCounter({"us.anthropic.claude-opus-5-5": _provider_reply("opus", total_tokens=447)})

    result: Final = await _ladder(counter, TokenCountSettings(framing=None, count_model=count_model))

    assert result is not None
    assert (result.total_tokens, result.count_source, result.model_used) == (
        447,
        "token_count_model",
        "us.anthropic.claude-opus-5-5",
    )
    assert ([call[0] for call in counter.calls], counter.regions) == (["us.anthropic.claude-opus-5-5"], [region])
    assert counter.calls[0][1:] == (_COUNT_REQUEST.messages, _COUNT_REQUEST.tools, _COUNT_REQUEST.system)
    assert _SONNET_DEPLOYMENT["litellm_params"]["aws_region_name"] == "us-west-2"


@pytest.mark.parametrize(
    "count_model",
    [None, TokenCountModel(model="us.anthropic.claude-sonnet-5-5", region=None)],
    ids=["no_token_count_model", "shipped_token_count_model_in_the_deployment_region"],
)
@pytest.mark.parametrize("status_code", [401, 403, 429, 500])
@pytest.mark.asyncio
async def test_errors_other_than_cannot_count_raise_even_with_framing(
    count_model: TokenCountModel | None, status_code: int
):
    counter: Final = _ScriptedCounter(
        {"us.anthropic.claude-sonnet-5-5": _provider_reply("sonnet", status_code=status_code)}
    )

    with pytest.raises(ProxyException) as raised:
        await _ladder(counter, TokenCountSettings(framing=10, count_model=count_model))

    assert (raised.value.code, raised.value.message) == (str(status_code), f"scripted {status_code} for sonnet")


@pytest.mark.parametrize("status_code", [400, 403, 404, 500])
@pytest.mark.asyncio
async def test_token_count_model_failure_names_its_region_so_the_user_can_enable_it(status_code: int):
    counter: Final = _ScriptedCounter(
        {"us.anthropic.claude-opus-5-5": _provider_reply("opus", status_code=status_code)}
    )

    with pytest.raises(ProxyException) as raised:
        await _ladder(counter, TokenCountSettings(framing=None, count_model=_OPUS_IN_US_EAST_1))

    assert raised.value.code == str(status_code)
    assert raised.value.message.startswith(f"scripted {status_code} for opus")
    assert "us.anthropic.claude-opus-5-5 in us-east-1" in raised.value.message
    assert len(counter.calls) == 1


@pytest.mark.asyncio
async def test_token_count_model_without_a_region_answers_its_error_unchanged():
    counter: Final = _ScriptedCounter({"us.anthropic.claude-opus-5-5": _provider_reply("opus", status_code=404)})

    with pytest.raises(ProxyException) as raised:
        await _ladder(
            counter,
            TokenCountSettings(
                framing=None, count_model=TokenCountModel(model="us.anthropic.claude-opus-5-5", region=None)
            ),
        )

    assert (raised.value.code, raised.value.message) == ("404", "scripted 404 for opus")


@pytest.mark.asyncio
async def test_uncountable_model_without_framing_raises():
    counter: Final = _ScriptedCounter({"us.anthropic.claude-sonnet-5-5": _provider_reply("sonnet", status_code=404)})

    with pytest.raises(ProxyException) as raised:
        await _ladder(counter, TokenCountSettings(framing=None, count_model=None))

    assert raised.value.code == "404"


@pytest.mark.parametrize(
    "settings",
    [
        TokenCountSettings(framing=None, count_model=None, tool_framing=300),
        TokenCountSettings(framing=None, count_model=None, responses_framing=145),
        TokenCountSettings(framing=None, count_model=None, responses_tool_framing=100),
    ],
)
@pytest.mark.asyncio
async def test_uncountable_model_with_only_a_request_kind_framing_falls_through_to_the_local_estimate(
    settings: TokenCountSettings,
):
    counter: Final = _ScriptedCounter({"us.anthropic.claude-sonnet-5-5": _provider_reply("sonnet", status_code=404)})

    assert isinstance(await _ladder(counter, settings), ProviderCountFailure)


@pytest.mark.parametrize(
    ("count_model", "counted_as"),
    [
        (None, "us.anthropic.claude-sonnet-5-5"),
        (
            TokenCountModel(model="anthropic.claude-sonnet-5-5", region=None, litellm_provider="bedrock"),
            "bedrock/anthropic.claude-sonnet-5-5",
        ),
        (_OPUS_IN_US_EAST_1, "us.anthropic.claude-opus-5-5"),
    ],
    ids=[
        "no_token_count_model",
        "shipped_token_count_model_in_the_deployment_region",
        "shipped_token_count_model_pinned_to_a_region",
    ],
)
@pytest.mark.asyncio
async def test_uncountable_model_with_framing_falls_through_to_the_local_estimate(
    count_model: TokenCountModel | None, counted_as: str
):
    counter: Final = _ScriptedCounter({counted_as: _provider_reply("sonnet", status_code=400)})

    result: Final = await _ladder(counter, TokenCountSettings(framing=0, count_model=count_model))

    assert isinstance(result, ProviderCountFailure)
    assert [call[0] for call in counter.calls] == [counted_as]


@pytest.mark.parametrize("status_code", [401, 403])
@pytest.mark.asyncio
async def test_framing_stands_in_when_a_shipped_token_count_model_region_denies_the_account(status_code: int):
    counter: Final = _ScriptedCounter(
        {"us.anthropic.claude-opus-5-5": _provider_reply("opus", status_code=status_code)}
    )

    result: Final = await _ladder(counter, TokenCountSettings(framing=50, count_model=_OPUS_IN_US_EAST_1))

    assert isinstance(result, ProviderCountFailure)
    assert result.status_code == status_code


@pytest.mark.parametrize(
    ("count_model", "region_hints"),
    [
        (replace(_OPUS_IN_US_EAST_1, configured=True), 1),
        (replace(_OPUS_IN_US_EAST_1, region=None, configured=True), 0),
    ],
    ids=["pinned_to_a_region", "in_the_deployment_region"],
)
@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
@pytest.mark.asyncio
async def test_configured_token_count_model_error_stands_even_with_framing(
    count_model: TokenCountModel, region_hints: int, status_code: int
):
    counter: Final = _ScriptedCounter(
        {"us.anthropic.claude-opus-5-5": _provider_reply("opus", status_code=status_code)}
    )

    with pytest.raises(ProxyException) as raised:
        await _ladder(counter, TokenCountSettings(framing=78, count_model=count_model))

    assert raised.value.code == str(status_code)
    assert raised.value.message.startswith(f"scripted {status_code} for opus")
    assert raised.value.message.count("counts tokens with us.anthropic.claude-opus-5-5 in us-east-1") == region_hints


@pytest.mark.parametrize(("status_code", "region_hints"), [(400, 0), (403, 1)])
@pytest.mark.asyncio
async def test_a_pinned_token_count_model_rejecting_forwarded_edits_answers_without_the_region_hint(
    status_code: int, region_hints: int
):
    counter: Final = _ScriptedCounter(
        {"us.anthropic.claude-opus-5-5": _provider_reply("opus", status_code=status_code)}
    )

    with pytest.raises(ProxyException) as raised:
        await _ladder(
            counter,
            TokenCountSettings(framing=None, count_model=replace(_OPUS_IN_US_EAST_1, configured=True)),
            forwards_request_fields=True,
        )

    assert raised.value.code == str(status_code)
    assert raised.value.message.count("counts tokens with us.anthropic.claude-opus-5-5 in us-east-1") == region_hints


@pytest.mark.parametrize(
    ("count_model", "region_hints"),
    [(_OPUS_IN_US_EAST_1, frozenset({True})), (replace(_OPUS_IN_US_EAST_1, region=None), frozenset())],
    ids=["pinned_to_a_region", "in_the_deployment_region"],
)
@pytest.mark.asyncio
async def test_framing_standing_in_for_a_pinned_token_count_model_warns_with_its_model_and_region(
    count_model: TokenCountModel, region_hints: frozenset[bool], caplog: pytest.LogCaptureFixture
):
    counter: Final = _ScriptedCounter({"us.anthropic.claude-opus-5-5": _provider_reply("opus", status_code=404)})
    verbose_proxy_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name):
            result: Final = await _ladder(counter, TokenCountSettings(framing=50, count_model=count_model))
    finally:
        verbose_proxy_logger.removeHandler(caplog.handler)

    assert isinstance(result, ProviderCountFailure)
    stand_in_warnings: Final = [
        r.getMessage() for r in caplog.records if "falls back to the framed local estimate" in r.getMessage()
    ]
    assert {
        f"for {_COUNT_REQUEST.model} answered 404 from us.anthropic.claude-opus-5-5 in us-east-1" in message
        for message in stand_in_warnings
    } == region_hints


@pytest.mark.asyncio
async def test_uncountable_model_with_framing_raises_when_local_counting_is_disabled():
    counter: Final = _ScriptedCounter({"us.anthropic.claude-sonnet-5-5": _provider_reply("sonnet", status_code=400)})

    with pytest.raises(ProxyException) as raised:
        await _ladder(counter, TokenCountSettings(framing=10, count_model=None), local_estimate_allowed=False)

    assert raised.value.code == "400"


@pytest.mark.asyncio
async def test_request_the_counter_rejects_before_calling_the_provider_answers_400_without_framing():
    counter: Final = _ScriptedCounter(
        {
            "us.anthropic.claude-sonnet-5-5": _provider_reply(
                "sonnet", status_code=400, rejected_before_provider_call=True
            )
        }
    )

    with pytest.raises(ProxyException) as raised:
        await _ladder(counter, TokenCountSettings(framing=100, count_model=None))

    assert (raised.value.code, raised.value.message) == ("400", "scripted 400 for sonnet")


@pytest.mark.parametrize("model", ["openai/gpt-5.4-mini", "gemini/gemini-3.8-flash"])
@pytest.mark.asyncio
async def test_framing_keeps_the_400_for_blocks_the_provider_counter_cannot_convert(
    monkeypatch: pytest.MonkeyPatch, model: str
):
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "framed",
                    "litellm_params": {"model": model, "api_key": "sk-unused-framed"},
                    "model_info": {"token_count_framing": 100},
                }
            ]
        ),
    )
    search_result: Final = {"type": "search_result", "source": "https://example.com", "title": "Notes", "content": []}

    with pytest.raises(ProxyException) as raised:
        await count_request_tokens(
            request=TokenCountRequest(
                model="framed",
                messages=[{"role": "user", "content": [{"type": "text", "text": "Summarize."}, search_result]}],
            ),
            call_endpoint=True,
            messages_format="anthropic",
        )

    assert raised.value.code == "400"
    assert "search_result" in raised.value.message


@pytest.mark.asyncio
async def test_framed_estimate_counts_server_tool_history_when_the_provider_counter_rejects_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _framed_kimi(monkeypatch)
    _available_kimi_k3(monkeypatch, tmp_path)

    async def count(title: str) -> TokenCountResponse:
        return await count_request_tokens(
            request=TokenCountRequest(
                model="kimi",
                messages=[
                    {"role": "user", "content": "What is new?"},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "server_tool_use",
                                "id": "srvtoolu_01",
                                "name": "web_search",
                                "input": {"query": "new"},
                            },
                            {
                                "type": "web_search_tool_result",
                                "tool_use_id": "srvtoolu_01",
                                "content": [
                                    {"type": "web_search_result", "url": "https://example.invalid", "title": title}
                                ],
                            },
                        ],
                    },
                ],
            ),
            call_endpoint=True,
        )

    short: Final = await count("Release")
    long: Final = await count("Release notes " * 100)

    assert (short.count_source, long.count_source) == ("local_estimate", "local_estimate")
    assert long.total_tokens > short.total_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "unreadable_body",
    [
        pytest.param(
            {"messages": [], "contents": [{"role": "user", "parts": [{"text": "What is new?"}]}]},
            id="google_contents",
        ),
        pytest.param(
            {
                "messages": [{"role": "user", "content": "Describe this"}],
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {"text": "Describe this"},
                            {"fileData": {"mimeType": "image/png", "fileUri": "gs://b/c.png"}},
                        ],
                    }
                ],
            },
            id="google_contents_with_media_the_translation_dropped",
        ),
        pytest.param(
            {
                "messages": [
                    {"role": "user", "content": "What is new?"},
                    {"role": "assistant", "content": "Weighing the release notes"},
                ],
                "contents": [
                    {"role": "user", "parts": [{"text": "What is new?"}]},
                    {"role": "model", "parts": [{"text": "Weighing the release notes", "thought": True}]},
                ],
            },
            id="google_contents_with_a_thought_the_translation_counts_as_text",
        ),
    ],
)
async def test_framed_estimate_that_cannot_read_the_body_answers_the_provider_error(
    monkeypatch: pytest.MonkeyPatch, unreadable_body: dict[str, list[dict[str, object]]]
):
    counter: Final = _ScriptedCounter({"us.moonshotai.kimi-k3": _provider_reply("kimi", status_code=400)})
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(model_list=[{"model_name": "kimi", "litellm_params": {"model": "bedrock/us.moonshotai.kimi-k3"}}]),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )

    with pytest.raises(ProxyException) as raised:
        await count_request_tokens(request=TokenCountRequest(model="kimi", **unreadable_body), call_endpoint=True)
    readable: Final = await count_request_tokens(
        request=TokenCountRequest(model="kimi", messages=[{"role": "user", "content": "What is new?"}]),
        call_endpoint=True,
    )

    assert (raised.value.code, raised.value.message) == ("400", "scripted 400 for kimi")
    assert readable.count_source == "local_estimate"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("shorthand", "explicit"),
    [
        pytest.param({"type": "array"}, {"type": "array", "items": {}}, id="array_schema_without_items"),
        pytest.param(True, {}, id="boolean_subschema"),
    ],
)
async def test_framed_estimate_counts_a_json_schema_shorthand_like_its_explicit_form(
    monkeypatch: pytest.MonkeyPatch, shorthand: object, explicit: dict[str, object]
):
    counter: Final = _ScriptedCounter({"us.moonshotai.kimi-k3": _provider_reply("kimi", status_code=400)})
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(model_list=[{"model_name": "kimi", "litellm_params": {"model": "bedrock/us.moonshotai.kimi-k3"}}]),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )

    async def count(schema: object) -> TokenCountResponse:
        return await count_request_tokens(
            request=TokenCountRequest(
                model="kimi",
                messages=[{"role": "user", "content": "What is new?"}],
                tools=[{"name": "search", "input_schema": {"type": "object", "properties": {"tags": schema}}}],
            ),
            call_endpoint=True,
        )

    from_shorthand: Final = await count(shorthand)
    from_explicit: Final = await count(explicit)

    assert from_shorthand.count_source == "local_estimate"
    assert from_shorthand.total_tokens == from_explicit.total_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "contents",
    [
        pytest.param([{"role": "user", "parts": [{"text": "What is new in the release notes?"}]}], id="text"),
        pytest.param(
            [
                {"role": "user", "parts": [{"text": "Weather in Paris?"}]},
                {
                    "role": "model",
                    "parts": [
                        {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}, "thoughtSignature": "c2ln"}
                    ],
                },
                {
                    "role": "user",
                    "parts": [{"functionResponse": {"name": "get_weather", "response": {"forecast": "Sun"}}}],
                },
            ],
            id="sdk_agent_loop",
        ),
        pytest.param(
            [
                {"role": "user", "parts": [{"text": "Hi"}]},
                {"role": "model", "parts": [{"text": "Hello!", "thoughtSignature": "c2ln"}]},
                {"role": "user", "parts": [{"text": "What is new?"}]},
            ],
            id="sdk_chat_with_a_thought_signature",
        ),
        pytest.param([], id="empty"),
    ],
)
async def test_framed_estimate_counts_google_contents_like_the_same_conversation_sent_as_messages(
    monkeypatch: pytest.MonkeyPatch, contents: list[dict[str, object]]
):
    _framed_kimi(monkeypatch)
    google_request: Final = _google_count_tokens_request("kimi", {"contents": contents})

    from_google: Final = await count_request_tokens(request=google_request, call_endpoint=True)
    from_messages: Final = await count_request_tokens(
        request=TokenCountRequest(model="kimi", messages=google_request.messages), call_endpoint=True
    )

    assert from_google.count_source == "local_estimate"
    assert from_google.total_tokens == from_messages.total_tokens


def _local_luna(monkeypatch: pytest.MonkeyPatch) -> bool:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(model_list=[{"model_name": "kimi", "litellm_params": {"model": "openai/gpt-6-luna"}}]),
    )
    return False


def _framed_kimi_count(monkeypatch: pytest.MonkeyPatch) -> bool:
    _framed_kimi(monkeypatch)
    return True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment",
    [pytest.param(_local_luna, id="local_count"), pytest.param(_framed_kimi_count, id="provider_count_fails")],
)
@pytest.mark.parametrize(
    "contents",
    [
        pytest.param([{"role": "user", "parts": [{"text": "Return exactly OK."}]}], id="text"),
        pytest.param([{"role": "user", "parts": {"text": "Return exactly OK."}}], id="parts_as_one_object"),
        pytest.param(
            [
                {"role": "user", "parts": [{"text": "Weather in Paris?"}]},
                {"role": "model", "parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}]},
                {
                    "role": "user",
                    "parts": [{"functionResponse": {"name": "get_weather", "response": {"forecast": "Sun"}}}],
                },
            ],
            id="tool_loop",
        ),
    ],
)
async def test_utils_token_counter_counts_a_contents_only_body_like_the_google_count_tokens_route(
    monkeypatch: pytest.MonkeyPatch,
    deployment: Callable[[pytest.MonkeyPatch], bool],
    contents: Sequence[Mapping[str, object]],
):
    call_endpoint: Final = deployment(monkeypatch)

    from_utils: Final = await _token_counter_route(
        request=TokenCountRequest(model="kimi", contents=[dict(content) for content in contents]),
        call_endpoint=call_endpoint,
    )
    from_google: Final = await _token_counter_route(
        request=_google_count_tokens_request("kimi", {"contents": contents}), call_endpoint=call_endpoint
    )

    assert from_utils.count_source == "local_estimate"
    assert from_utils.total_tokens == from_google.total_tokens > 0


_WEATHER_CONTENTS: Final = ({"role": "user", "parts": [{"text": "What is the weather in Paris?"}]},)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment",
    [pytest.param(_local_luna, id="local_count"), pytest.param(_framed_kimi_count, id="provider_count_fails")],
)
async def test_utils_token_counter_counts_an_entry_without_parts_as_empty(
    monkeypatch: pytest.MonkeyPatch, deployment: Callable[[pytest.MonkeyPatch], bool]
):
    call_endpoint: Final = deployment(monkeypatch)

    with_partless_entries: Final = await _token_counter_route(
        request=TokenCountRequest(model="kimi", contents=[*_WEATHER_CONTENTS, {"role": "user"}, {}]),
        call_endpoint=call_endpoint,
    )
    without_them: Final = await _token_counter_route(
        request=TokenCountRequest(model="kimi", contents=list(_WEATHER_CONTENTS)), call_endpoint=call_endpoint
    )

    assert with_partless_entries.total_tokens == without_them.total_tokens > 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "field", "message"),
    [
        pytest.param(
            {"contents": [{"role": "user", "parts": [{"text": "Hi"}]}, {"role": "user", "parts": 4}]},
            "contents",
            "Invalid contents[1].parts: expected a list",
            id="second_entry_parts_number",
        ),
        pytest.param(
            {"contents": list(_WEATHER_CONTENTS), "systemInstruction": {"parts": 4}},
            "systemInstruction",
            "Invalid systemInstruction.parts: expected a list",
            id="system_instruction_parts_number",
        ),
        pytest.param(
            {"contents": list(_WEATHER_CONTENTS), "systemInstruction": "Answer briefly."},
            "systemInstruction",
            "Invalid systemInstruction: expected an object",
            id="system_instruction_string",
        ),
        pytest.param(
            {"contents": list(_WEATHER_CONTENTS), "systemInstruction": {"parts": [{"text": 4}]}},
            "systemInstruction",
            "Invalid systemInstruction.parts[0].text: expected a string",
            id="system_instruction_text_number",
        ),
    ],
)
async def test_utils_token_counter_answers_400_for_a_google_body_it_cannot_read(
    monkeypatch: pytest.MonkeyPatch, body: dict[str, object], field: str, message: str
):
    _local_luna(monkeypatch)

    with pytest.raises(ProxyException) as rejected:
        await _token_counter_route(request=TokenCountRequest(model="kimi", **body), call_endpoint=False)

    assert rejected.value.code == "400"
    assert rejected.value.param == field
    assert rejected.value.message == message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extras",
    [
        pytest.param(
            {"systemInstruction": {"parts": [{"text": "Answer in one short sentence."}]}}, id="system_instruction"
        ),
        pytest.param(
            {"system_instruction": {"parts": [{"text": "Answer in one short sentence."}]}},
            id="snake_case_system_instruction",
        ),
        pytest.param(
            {
                "tools": [
                    {
                        "functionDeclarations": [
                            {
                                "name": "get_weather",
                                "description": "Look up the forecast for a city",
                                "parameters": {"type": "OBJECT", "properties": {"city": {"type": "STRING"}}},
                            }
                        ]
                    }
                ]
            },
            id="google_tools",
        ),
    ],
)
async def test_utils_token_counter_counts_system_instruction_and_google_tools_like_the_google_count_tokens_route(
    monkeypatch: pytest.MonkeyPatch, extras: dict[str, object]
):
    _local_luna(monkeypatch)
    contents: Final = list(_WEATHER_CONTENTS)

    from_utils: Final = await _token_counter_route(
        request=TokenCountRequest(model="kimi", contents=contents, **extras), call_endpoint=False
    )
    from_google: Final = await _token_counter_route(
        request=_google_count_tokens_request("kimi", {"contents": contents, **extras}), call_endpoint=False
    )
    contents_only: Final = await _token_counter_route(
        request=TokenCountRequest(model="kimi", contents=contents), call_endpoint=False
    )

    assert from_utils.total_tokens == from_google.total_tokens > contents_only.total_tokens


_SYSTEM_TEXT: Final = {"text": "Answer in one short sentence."}
_SYSTEM_IMAGE: Final = {"inlineData": {"mimeType": "image/png", "data": "aGVsbG8="}}
_SYSTEM_PDF: Final = {"text": None, "fileData": {"mimeType": "application/pdf", "fileUri": "gs://bucket/rules.pdf"}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("parts", "countable_parts"),
    [
        pytest.param([_SYSTEM_TEXT, _SYSTEM_IMAGE], [_SYSTEM_TEXT], id="text_and_image"),
        pytest.param([_SYSTEM_PDF, _SYSTEM_TEXT], [_SYSTEM_TEXT], id="pdf_and_text"),
        pytest.param(_SYSTEM_IMAGE, [], id="image_alone"),
    ],
)
async def test_utils_token_counter_counts_the_system_text_beside_a_system_part_it_cannot_translate(
    monkeypatch: pytest.MonkeyPatch, parts: object, countable_parts: list[object]
):
    _local_luna(monkeypatch)
    contents: Final = list(_WEATHER_CONTENTS)

    with_media: Final = await _token_counter_route(
        request=TokenCountRequest(model="kimi", contents=contents, systemInstruction={"parts": parts}),
        call_endpoint=False,
    )
    countable: Final = await _token_counter_route(
        request=TokenCountRequest(model="kimi", contents=contents, systemInstruction={"parts": countable_parts}),
        call_endpoint=False,
    )

    assert with_media.total_tokens == countable.total_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool",
    [
        pytest.param(
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            },
            id="openai_tool",
        ),
        pytest.param(
            {
                "name": "get_weather",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
            id="anthropic_tool",
        ),
        pytest.param(
            {
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            },
            id="openai_tool_without_type",
        ),
    ],
)
async def test_utils_token_counter_keeps_its_own_system_and_tools_next_to_google_contents(
    monkeypatch: pytest.MonkeyPatch, tool: dict[str, object]
):
    _local_luna(monkeypatch)
    contents: Final = list(_WEATHER_CONTENTS)
    system: Final = "Answer in one short sentence."
    tools: Final = [tool]

    from_contents: Final = await _token_counter_route(
        request=TokenCountRequest(
            model="kimi",
            contents=contents,
            system=system,
            tools=tools,
            systemInstruction={"parts": [{"text": "A much longer instruction that the route's own system replaces."}]},
        ),
        call_endpoint=False,
    )
    from_messages: Final = await _token_counter_route(
        request=TokenCountRequest(
            model="kimi",
            messages=_google_count_tokens_request("kimi", {"contents": contents}).messages,
            system=system,
            tools=tools,
        ),
        call_endpoint=False,
    )

    assert from_contents.total_tokens == from_messages.total_tokens


@pytest.mark.asyncio
async def test_utils_token_counter_drops_a_prompt_sent_with_contents_like_one_sent_with_messages(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[{"model_name": "kimi", "litellm_params": {"model": "openai/gpt-6-luna", "drop_params": True}}]
        ),
    )
    prompt: Final = "one two three four five six seven eight nine ten eleven twelve"
    contents: Final = [{"role": "user", "parts": [{"text": "What is the weather in Paris and Rome?"}]}]

    from_contents: Final = await _token_counter_route(
        request=TokenCountRequest(model="kimi", prompt=prompt, contents=contents), call_endpoint=False
    )
    from_messages: Final = await _token_counter_route(
        request=TokenCountRequest(
            model="kimi", prompt=prompt, messages=_google_count_tokens_request("kimi", {"contents": contents}).messages
        ),
        call_endpoint=False,
    )
    prompt_only: Final = await _token_counter_route(
        request=TokenCountRequest(model="kimi", prompt=prompt), call_endpoint=False
    )

    assert from_contents.total_tokens == from_messages.total_tokens != prompt_only.total_tokens


@pytest.mark.asyncio
async def test_framed_deployment_whose_custom_tokenizer_cannot_load_answers_the_provider_error(
    monkeypatch: pytest.MonkeyPatch,
):
    counter: Final = _ScriptedCounter({"us.moonshotai.kimi-k3": _provider_reply("kimi", status_code=400)})
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "kimi",
                    "litellm_params": {"model": "bedrock/us.moonshotai.kimi-k3"},
                    "model_info": {"custom_tokenizer": {"identifier": "moonshotai/kimi-k3", "revision": "main"}},
                }
            ]
        ),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )

    def hub_unreachable(identifier: str, revision: str = "main", token: str | None = None) -> NoReturn:
        raise OSError("hub unreachable")

    monkeypatch.setattr(litellm.utils.tokenizer_dispatch, "from_pretrained", hub_unreachable)

    with pytest.raises(ProxyException) as raised:
        await count_request_tokens(
            request=TokenCountRequest(model="kimi", messages=[{"role": "user", "content": "What is new?"}]),
            call_endpoint=True,
        )

    assert (raised.value.code, raised.value.message) == ("400", "scripted 400 for kimi")


def _framed_kimis_with_custom_tokenizers(
    monkeypatch: pytest.MonkeyPatch, tokenizers: Mapping[str, tuple[str, str]], burst: int = 1
) -> None:
    counter: Final = _ScriptedCounter(
        {
            "us.moonshotai.kimi-k3": _provider_reply("kimi", status_code=400),
            "us.anthropic.claude-sonnet-5-5": _provider_reply("sonnet", total_tokens=12),
        },
        burst=burst,
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "sonnet",
                    "litellm_params": {"model": "bedrock/us.anthropic.claude-sonnet-5-5"},
                    "model_info": {"token_count_model": {}},
                },
                *(
                    {
                        "model_name": name,
                        "litellm_params": {"model": "bedrock/us.moonshotai.kimi-k3"},
                        "model_info": {
                            "custom_tokenizer": {"identifier": identifier, "revision": revision, "auth_token": None}
                        },
                    }
                    for name, (identifier, revision) in tokenizers.items()
                ),
            ]
        ),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )


def _framed_kimi_with_custom_tokenizer(monkeypatch: pytest.MonkeyPatch, identifier: str) -> None:
    _framed_kimis_with_custom_tokenizers(monkeypatch, {"kimi": (identifier, "main")})


async def _count_status(model: str = "kimi") -> str:
    try:
        response: Final = await count_request_tokens(
            request=TokenCountRequest(model=model, messages=[{"role": "user", "content": "What is new?"}]),
            call_endpoint=True,
        )
    except ProxyException as e:
        return e.code
    return response.count_source or ""


class _SkippableClockLoop(asyncio.SelectorEventLoop):
    skipped_seconds: float = 0.0

    def time(self) -> float:
        return super().time() + self.skipped_seconds

    def skip(self, seconds: float) -> None:
        self.skipped_seconds += seconds


def _run_on_skippable_clock(
    scenario: Callable[[_SkippableClockLoop], Coroutine[object, object, tuple[str, ...]]],
) -> tuple[str, ...]:
    loop: Final = _SkippableClockLoop()
    try:
        return loop.run_until_complete(scenario(loop))
    finally:
        loop.run_until_complete(loop.shutdown_default_executor())
        loop.close()


async def _until_finished(tasks: tuple[asyncio.Future[str], ...], count: int) -> None:
    for finished in itertools.islice(asyncio.as_completed(tasks), count):
        await finished


def _tokenizer_that_panics_while_encoding() -> SelectTokenizerResponse:
    template: Final = Tokenizer(WordLevel({"[UNK]": 0, "<s>": 1}, unk_token="[UNK]"))
    template.pre_tokenizer = Whitespace()
    template.post_processor = TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 1)])
    spec: Final = json.loads(template.to_str())
    return litellm.utils.create_tokenizer(
        json.dumps({**spec, "post_processor": {**spec["post_processor"], "special_tokens": {}}})
    )


def test_hanging_tokenizer_download_answers_the_provider_error_after_the_wait_with_one_download_while_it_runs(
    monkeypatch: pytest.MonkeyPatch,
):
    _framed_kimi_with_custom_tokenizer(monkeypatch, "lit-tests/hanging-tokenizer")
    download_started: Final = threading.Event()
    hub_released: Final = threading.Event()
    downloads: Final[list[str]] = []

    def hanging_download(model: str, custom_tokenizer: object = None) -> NoReturn:
        downloads.append(model)
        download_started.set()
        hub_released.wait(10)
        raise OSError("hub unreachable")

    monkeypatch.setattr(litellm.utils, "select_tokenizer", hanging_download)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_WAIT_SECONDS", 30)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_REUSE_SECONDS", 1e-9)

    async def burst_past_the_wait_then_one_more(loop: _SkippableClockLoop) -> tuple[str, ...]:
        try:
            burst: Final = asyncio.gather(*(_count_status() for _ in range(60)))
            await asyncio.to_thread(download_started.wait, 10)
            loop.skip(31)
            answered: Final = await asyncio.wait_for(burst, 8)
            later: Final = await asyncio.wait_for(_count_status(), 8)
        finally:
            hub_released.set()
        return (*answered, later)

    assert set(_run_on_skippable_clock(burst_past_the_wait_then_one_more)) == {"400"}
    assert len(downloads) == 1


@pytest.mark.asyncio
async def test_framed_count_waits_for_a_tokenizer_download_that_finishes_within_the_wait(
    monkeypatch: pytest.MonkeyPatch,
):
    _framed_kimi_with_custom_tokenizer(monkeypatch, "lit-tests/slow-tokenizer")
    real_select_tokenizer: Final = litellm.utils.select_tokenizer
    download_started: Final = threading.Event()
    hub_released: Final = threading.Event()

    def slow_download(model: str, custom_tokenizer: object = None):
        download_started.set()
        hub_released.wait(10)
        return real_select_tokenizer(model="gpt-5.4-mini")

    monkeypatch.setattr(litellm.utils, "select_tokenizer", slow_download)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_WAIT_SECONDS", 30)
    count: Final = asyncio.create_task(_count_status())
    try:
        await asyncio.to_thread(download_started.wait, 10)
    finally:
        hub_released.set()

    assert await asyncio.wait_for(count, 10) == "local_estimate"


@pytest.mark.asyncio
async def test_failed_tokenizer_download_is_reused_until_the_retry_window_passes(monkeypatch: pytest.MonkeyPatch):
    _framed_kimi_with_custom_tokenizer(monkeypatch, "lit-tests/flaky-tokenizer")
    real_select_tokenizer: Final = litellm.utils.select_tokenizer
    downloads: Final[list[str]] = []

    def hub_down_once(model: str, custom_tokenizer: object = None):
        downloads.append(model)
        if len(downloads) == 1:
            raise OSError("hub unreachable")
        return real_select_tokenizer(model="gpt-5.4-mini")

    monkeypatch.setattr(litellm.utils, "select_tokenizer", hub_down_once)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_REUSE_SECONDS", 1e9)
    within_window: Final = [await _count_status() for _ in range(3)]
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_REUSE_SECONDS", 1e-9)
    after_window: Final = await _count_status()

    assert within_window == ["400", "400", "400"]
    assert after_window == "local_estimate"
    assert len(downloads) == 2


def test_failed_tokenizer_load_is_reused_for_the_window_after_it_fails(monkeypatch: pytest.MonkeyPatch):
    _framed_kimi_with_custom_tokenizer(monkeypatch, "lit-tests/slow-failing-tokenizer")
    download_started: Final = threading.Event()
    hub_released: Final = threading.Event()
    downloads: Final[list[str]] = []

    def slow_failing_download(model: str, custom_tokenizer: object = None) -> NoReturn:
        downloads.append(model)
        download_started.set()
        hub_released.wait(10)
        raise OSError("hub unreachable")

    monkeypatch.setattr(litellm.utils, "select_tokenizer", slow_failing_download)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_WAIT_SECONDS", 1000)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_REUSE_SECONDS", 60)

    async def fail_after_longer_than_the_window_then_retry(loop: _SkippableClockLoop) -> tuple[str, ...]:
        first: Final = asyncio.ensure_future(_count_status())
        try:
            await asyncio.to_thread(download_started.wait, 10)
            loop.skip(120)
        finally:
            hub_released.set()
        return await asyncio.wait_for(first, 8), await asyncio.wait_for(_count_status(), 8)

    assert _run_on_skippable_clock(fail_after_longer_than_the_window_then_retry) == ("400", "400")
    assert len(downloads) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "second_tokenizer",
    [("lit-tests/tokenizer-b", "main"), ("lit-tests/tokenizer-a", "v2")],
    ids=["identifier", "revision"],
)
async def test_framed_deployments_with_different_custom_tokenizers_each_load_their_own(
    monkeypatch: pytest.MonkeyPatch, second_tokenizer: tuple[str, str]
):
    _framed_kimis_with_custom_tokenizers(
        monkeypatch, {"kimi-a": ("lit-tests/tokenizer-a", "main"), "kimi-b": second_tokenizer}
    )
    real_select_tokenizer: Final = litellm.utils.select_tokenizer
    loaded: Final[list[object]] = []

    def load(model: str, custom_tokenizer: object = None) -> SelectTokenizerResponse:
        loaded.append(custom_tokenizer)
        return real_select_tokenizer(model="gpt-5.4-mini")

    monkeypatch.setattr(litellm.utils, "select_tokenizer", load)

    statuses: Final = [await _count_status(name) for name in ("kimi-a", "kimi-b")]

    assert statuses == ["local_estimate", "local_estimate"]
    assert loaded == [
        {"identifier": "lit-tests/tokenizer-a", "revision": "main", "auth_token": None},
        {"identifier": second_tokenizer[0], "revision": second_tokenizer[1], "auth_token": None},
    ]


@pytest.mark.asyncio
async def test_tokenizer_loads_past_the_cap_answer_the_provider_error_without_stalling_other_counts(
    monkeypatch: pytest.MonkeyPatch,
):
    tokenizers: Final = {f"kimi-{n}": (f"lit-tests/unreachable-tokenizer-{n}", "main") for n in range(5)}
    _framed_kimis_with_custom_tokenizers(monkeypatch, tokenizers, burst=len(tokenizers))
    real_select_tokenizer: Final = litellm.utils.select_tokenizer
    hub_released: Final = threading.Event()
    downloads: Final[list[object]] = []

    def held_download(model: str, custom_tokenizer: object = None) -> SelectTokenizerResponse:
        downloads.append(custom_tokenizer)
        hub_released.wait(10)
        return real_select_tokenizer(model="gpt-5.4-mini")

    monkeypatch.setattr(litellm.utils, "select_tokenizer", held_download)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_MAX_RUNNING", 2)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_WAIT_SECONDS", 30)
    monkeypatch.setattr(anyio.to_thread.current_default_thread_limiter(), "total_tokens", 2)
    framed: Final = tuple(asyncio.ensure_future(_count_status(name)) for name in tokenizers)
    try:
        await asyncio.wait_for(_until_finished(framed, 3), 8)
        unrelated: Final = await asyncio.wait_for(_count_status("sonnet"), 5)
    finally:
        hub_released.set()
    statuses: Final = await asyncio.wait_for(asyncio.gather(*framed), 8)

    assert sorted(statuses) == ["400"] * 3 + ["local_estimate"] * 2
    assert unrelated == "provider"
    assert len(downloads) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("panics_while", ["loading", "counting"])
async def test_framed_count_answers_the_provider_error_when_the_tokenizer_panics(
    monkeypatch: pytest.MonkeyPatch, panics_while: str
):
    _framed_kimi_with_custom_tokenizer(monkeypatch, f"lit-tests/panicking-tokenizer-{panics_while}")
    panicking: Final = _tokenizer_that_panics_while_encoding()

    def load(model: str, custom_tokenizer: object = None) -> SelectTokenizerResponse:
        if panics_while == "loading":
            panicking["tokenizer"].encode("hello world")
        return panicking

    monkeypatch.setattr(litellm.utils, "select_tokenizer", load)

    assert await _count_status() == "400"


@pytest.mark.asyncio
@pytest.mark.parametrize("custom_tokenizer", [42, {"revision": "main"}], ids=["number", "mapping without identifier"])
async def test_framed_count_with_an_invalid_custom_tokenizer_answers_the_provider_error(
    monkeypatch: pytest.MonkeyPatch, custom_tokenizer: object
) -> None:
    counter: Final = _ScriptedCounter({"us.moonshotai.kimi-k3": _provider_reply("kimi", status_code=400)})
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "kimi",
                    "litellm_params": {"model": "bedrock/us.moonshotai.kimi-k3"},
                    "model_info": {"custom_tokenizer": custom_tokenizer},
                }
            ]
        ),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )

    assert await _count_status() == "400"


def _framed_kimi(monkeypatch: pytest.MonkeyPatch) -> None:
    counter: Final = _ScriptedCounter({"us.moonshotai.kimi-k3": _provider_reply("kimi", status_code=400)})
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(model_list=[{"model_name": "kimi", "litellm_params": {"model": "bedrock/us.moonshotai.kimi-k3"}}]),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reuse_seconds", "tokenizer_types"),
    [(1e9, ("openai_tokenizer", "openai_tokenizer")), (1e-9, ("openai_tokenizer", "huggingface_tokenizer"))],
    ids=["within_the_window", "after_the_window"],
)
async def test_framed_count_loads_the_tokenizer_again_only_after_the_window_of_a_load_that_fell_back(
    monkeypatch: pytest.MonkeyPatch, reuse_seconds: float, tokenizer_types: tuple[str, str]
):
    _framed_kimi(monkeypatch)
    real_select_tokenizer: Final = litellm.utils.select_tokenizer
    hub_tokenizer: Final = litellm.utils.create_tokenizer(
        Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")).to_str()
    )
    loads: Final[list[str]] = []

    def hub_up_on_the_second_load(model: str, custom_tokenizer: object = None):
        loads.append(model)
        return real_select_tokenizer(model="gpt-5.4-mini") if len(loads) == 1 else hub_tokenizer

    monkeypatch.setattr(litellm.utils, "select_tokenizer", hub_up_on_the_second_load)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_REUSE_SECONDS", reuse_seconds)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_MAX_RUNNING", 1)
    request: Final = TokenCountRequest(model="kimi", messages=[{"role": "user", "content": "What is new?"}])

    first: Final = await count_request_tokens(request=request, call_endpoint=True)
    second: Final = await count_request_tokens(request=request, call_endpoint=True)

    assert (first.tokenizer_type, second.tokenizer_type) == tokenizer_types


async def _fork_guard_traceback_frames() -> int:
    with pytest.raises(ForkedAfterRustRuntimeStarted) as raised:
        await count_request_tokens(
            request=TokenCountRequest(model="kimi", messages=[{"role": "user", "content": "What is new?"}]),
            call_endpoint=True,
        )
    return len(traceback.extract_tb(raised.value.__traceback__))


@pytest.mark.asyncio
async def test_fork_guard_error_while_loading_the_tokenizer_is_raised_to_every_count_sharing_the_load(
    monkeypatch: pytest.MonkeyPatch,
):
    _framed_kimi(monkeypatch)

    def forked_load(model: str, custom_tokenizer: object = None) -> NoReturn:
        raise ForkedAfterRustRuntimeStarted("native runtime started before fork")

    monkeypatch.setattr(litellm.utils, "select_tokenizer", forked_load)

    frames: Final = [await _fork_guard_traceback_frames() for _ in range(3)]

    assert len(set(frames)) == 1


@pytest.mark.asyncio
async def test_swallowed_estimate_error_is_logged_by_type_without_the_request_content(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    counter: Final = _ScriptedCounter({"us.moonshotai.kimi-k3": _provider_reply("kimi", status_code=400)})
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(model_list=[{"model_name": "kimi", "litellm_params": {"model": "bedrock/us.moonshotai.kimi-k3"}}]),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )
    verbose_proxy_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=verbose_proxy_logger.name), pytest.raises(ProxyException):
            await count_request_tokens(
                request=TokenCountRequest(
                    model="kimi",
                    messages=[
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "ok", "tool_calls": "private-marker-in-the-prompt"},
                    ],
                ),
                call_endpoint=True,
            )
    finally:
        verbose_proxy_logger.removeHandler(caplog.handler)

    warnings: Final = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("count error 400" in message and "ValueError" in message for message in warnings)
    assert not any("private-marker-in-the-prompt" in message for message in warnings)


@pytest.mark.asyncio
async def test_fork_guard_error_in_the_estimate_is_never_answered_as_the_provider_error():
    async def forked_estimate() -> NoReturn:
        raise ForkedAfterRustRuntimeStarted("native runtime started before fork")

    with pytest.raises(ForkedAfterRustRuntimeStarted):
        await _estimate_or_provider_error(
            forked_estimate(), provider_failure=ProviderCountFailure(status_code=400, message="scripted 400")
        )


@pytest.mark.asyncio
async def test_local_estimate_adds_the_configured_framing_once_per_request(monkeypatch: pytest.MonkeyPatch):
    def deployment(name: str, model_info: dict[str, object]) -> dict[str, object]:
        return {
            "model_name": name,
            "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": f"sk-unused-{name}"},
            "model_info": model_info,
        }

    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(model_list=[deployment("framed", {"token_count_framing": 100}), deployment("plain", {})]),
    )
    messages: Final = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello there"}]

    plain: Final = await count_request_tokens(request=TokenCountRequest(model="plain", messages=messages))
    framed: Final = await count_request_tokens(request=TokenCountRequest(model="framed", messages=messages))
    framed_prompt: Final = await count_request_tokens(request=TokenCountRequest(model="framed", prompt="hello there"))

    assert plain.total_tokens == litellm.token_counter(model="gpt-5.4-mini", messages=messages)
    assert framed.total_tokens == plain.total_tokens + 100
    assert (plain.count_source, framed.count_source) == ("local_estimate", "local_estimate")
    assert framed_prompt.total_tokens == litellm.token_counter(model="gpt-5.4-mini", text="hello there")


@pytest.mark.asyncio
async def test_framing_comes_from_the_row_the_deployment_provider_or_base_model_names(monkeypatch: pytest.MonkeyPatch):
    def deployment(name: str, litellm_params: dict[str, object], model_info: dict[str, object]) -> dict[str, object]:
        return {
            "model_name": name,
            "litellm_params": {**litellm_params, "api_key": "unused", "api_base": "https://unused.invalid"},
            "model_info": model_info,
        }

    kimi: Final = "databricks/system.ai.kimi-k3"
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                deployment("prefixed", {"model": kimi}, {}),
                deployment("split", {"model": "system.ai.kimi-k3", "custom_llm_provider": "databricks"}, {}),
                deployment("aliased", {"model": "gpt-5.4-mini", "custom_llm_provider": "openai"}, {"base_model": kimi}),
            ]
        ),
    )
    messages: Final = [{"role": "user", "content": "hello there"}]
    framing: Final = cost_map_entry(kimi)["token_count_framing"]

    prefixed: Final = await count_request_tokens(request=TokenCountRequest(model="prefixed", messages=messages))
    split: Final = await count_request_tokens(request=TokenCountRequest(model="split", messages=messages))
    aliased: Final = await count_request_tokens(request=TokenCountRequest(model="aliased", messages=messages))

    assert prefixed.total_tokens == litellm.token_counter(model="system.ai.kimi-k3", messages=messages) + framing
    assert split.total_tokens == prefixed.total_tokens
    assert aliased.total_tokens == litellm.token_counter(model="gpt-5.4-mini", messages=messages) + framing


@pytest.mark.asyncio
async def test_a_tool_request_counts_its_framing_in_place_of_the_plain_one_per_api(monkeypatch: pytest.MonkeyPatch):
    def deployment(name: str, model_info: dict[str, object]) -> dict[str, object]:
        return {
            "model_name": name,
            "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": f"sk-unused-{name}"},
            "model_info": model_info,
        }

    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                deployment("plain", {}),
                deployment("chat", {"token_count_framing": 7, "token_count_tool_framing": 50}),
                deployment(
                    "per-api",
                    {
                        "token_count_framing": 7,
                        "token_count_tool_framing": 50,
                        "token_count_responses_framing": 5,
                        "token_count_responses_tool_framing": 2,
                    },
                ),
            ]
        ),
    )
    messages: Final = [{"role": "user", "content": "What is the weather in Paris?"}]
    tools: Final = [_KIMI_WEATHER]

    async def count(model: str, request_tools: list[dict[str, object]] | None, responses: bool) -> int:
        response: Final = await count_request_tokens(
            request=TokenCountRequest(model=model, messages=messages, tools=request_tools),
            responses_request={"model": model, "input": "What is the weather in Paris?"} if responses else None,
        )
        return response.total_tokens

    plain_with_tools: Final = await count("plain", tools, responses=False)
    plain_without_tools: Final = await count("plain", None, responses=False)

    assert await count("plain", tools, responses=True) == plain_with_tools
    assert await count("chat", tools, responses=False) == plain_with_tools + 50
    assert await count("chat", None, responses=False) == plain_without_tools + 7
    assert await count("chat", [], responses=False) == plain_without_tools + 7
    assert await count("chat", tools, responses=True) == plain_with_tools + 50
    assert await count("chat", None, responses=True) == plain_without_tools + 7
    assert await count("per-api", tools, responses=False) == plain_with_tools + 50
    assert await count("per-api", tools, responses=True) == plain_with_tools + 2
    assert await count("per-api", None, responses=True) == plain_without_tools + 5


_GET_WEATHER: Final = {
    "name": "get_weather",
    "description": "Get the current weather for a city",
    "input_schema": {
        "type": "object",
        "properties": {"city": {"type": "string", "description": "City name"}},
        "required": ["city"],
    },
}
_THREE_TOOLS: Final = (
    _GET_WEATHER,
    {
        "name": "get_time",
        "description": "Get the local time in a timezone",
        "input_schema": {
            "type": "object",
            "properties": {"timezone": {"type": "string", "description": "IANA timezone"}},
            "required": ["timezone"],
        },
    },
    {
        "name": "search_docs",
        "description": "Search internal documents and return the top matches",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "description": "Max results"}},
            "required": ["query"],
        },
    },
)
_FORM_FIELDS: Final = tuple(f"field_{index}" for index in range(10))
_FILL_FORM: Final = {
    "name": "fill_form",
    "description": "Fill a form",
    "input_schema": {
        "type": "object",
        "properties": {
            field: {"type": "string", "description": f"Value for field number {index}"}
            for index, field in enumerate(_FORM_FIELDS)
        },
        "required": list(_FORM_FIELDS),
    },
}
_DEPLOYMENT_TOOLS: Final = (
    {
        "name": "configure_deployment",
        "description": (
            "Configure a model deployment with routing, limits, retries, fallbacks and observability settings for a "
            "production gateway"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Deployment name"},
                "provider": {
                    "type": "string",
                    "enum": ["openai", "azure", "anthropic", "bedrock", "vertex_ai", "xai"],
                    "description": "Upstream provider",
                },
                "limits": {
                    "type": "object",
                    "description": "Rate limits",
                    "properties": {
                        "rpm": {"type": "integer", "description": "Requests per minute"},
                        "tpm": {"type": "integer", "description": "Tokens per minute"},
                        "max_parallel": {"type": "integer", "description": "Max parallel requests"},
                    },
                },
                "retries": {
                    "type": "object",
                    "description": "Retry policy",
                    "properties": {
                        "count": {"type": "integer"},
                        "backoff_seconds": {"type": "number"},
                        "retry_on": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Error classes to retry",
                        },
                    },
                },
                "fallbacks": {
                    "type": "array",
                    "description": "Ordered fallback deployments",
                    "items": {
                        "type": "object",
                        "properties": {"model": {"type": "string"}, "weight": {"type": "number"}},
                    },
                },
                "observability": {
                    "type": "object",
                    "properties": {
                        "log_requests": {"type": "boolean"},
                        "callbacks": {"type": "array", "items": {"type": "string"}},
                        "sample_rate": {"type": "number", "description": "Fraction of requests to trace"},
                    },
                },
                "tags": {"type": "array", "items": {"type": "string"}, "description": "Free-form tags"},
            },
            "required": ["name", "provider"],
        },
    },
    {
        "name": "search_docs",
        "description": "Search the internal documentation",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "limit": {"type": "integer", "description": "Max results"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "send_email",
        "description": "Send an email to a recipient",
        "input_schema": {
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient address"},
                "subject": {"type": "string", "description": "Subject line"},
                "body": {"type": "string", "description": "Plain text body"},
            },
            "required": ["to", "subject", "body"],
        },
    },
)
_TICKET_FIELDS: Final = tuple(f"field_{index}" for index in range(15))
_CREATE_TICKET: Final = {
    "name": "create_ticket",
    "description": "Create a support ticket",
    "input_schema": {
        "type": "object",
        "properties": {
            field: {"type": "integer" if index % 3 == 0 else "string", "description": f"Field number {index} of the ticket"}
            for index, field in enumerate(_TICKET_FIELDS)
        },
        "required": list(_TICKET_FIELDS[:2]),
    },
}
_WEATHER_SYSTEM: Final = "You are a helpful assistant that answers weather questions briefly."
_AZURE_GROK_4_1: Final = "azure_ai/grok-4-1-fast-reasoning"
_FIREWORKS_DEEPSEEK_V4_1: Final = "fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash"
_BASETEN_DEEPSEEK_V4_1: Final = "baseten/deepseek-ai/DeepSeek-V4.1-Flash"
_TOGETHER_DEEPSEEK_V4_1: Final = "together_ai/deepseek-ai/DeepSeek-V4.1-Flash"
_XAI_GROK_4_3: Final = "xai/grok-4.3"
_AZURE_GROK_4_1_NON_REASONING: Final = "azure_ai/grok-4-1-fast-non-reasoning"
_AZURE_GROK_4_3: Final = "azure_ai/grok-4.3"
_VERTEX_GROK_4_3: Final = "vertex_ai/xai/grok-4.3"
_MANTLE_GROK_4_3: Final = "bedrock_mantle/xai.grok-4.3"
_PERPLEXITY_GROK_4_3: Final = "perplexity/xai/grok-4.3"
_BEDROCK_GROK_4_6: Final = "bedrock/us.xai.grok-4.6"
_BEDROCK_GLOBAL_GROK_4_6: Final = "bedrock/converse/global.xai.grok-4.6"
_BEDROCK_KIMI_K2_5: Final = "bedrock/moonshotai.kimi-k2.5"
_BEDROCK_DEEPSEEK_R1: Final = "bedrock/us.deepseek.r1-v1:0"
_NATIVE_RESPONSES_BASE: Final = {
    _AZURE_GROK_4_1: "https://unused.services.ai.azure.com/models",
    _AZURE_GROK_4_1_NON_REASONING: "https://unused.services.ai.azure.com/models",
    _FIREWORKS_DEEPSEEK_V4_1: "https://unused.invalid",
    _XAI_GROK_4_3: "https://unused.invalid",
    _PERPLEXITY_GROK_4_3: "https://unused.invalid",
    _VERTEX_GROK_4_3: "https://unused.invalid",
}


def _responses_function(tool: Mapping[str, object], **strict: bool | None) -> dict[str, object]:
    return {
        "type": "function",
        "name": tool["name"],
        "description": tool["description"],
        "parameters": tool["input_schema"],
        **strict,
    }


def _get_weather_copies(count: int) -> tuple[dict[str, object], ...]:
    return tuple({**_GET_WEATHER, "name": f"get_weather_{index}"} for index in range(count))


_EDIT_FILE: Final = {
    "name": "edit_file",
    "description": "Apply a list of edits to a file in the workspace",
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Absolute path of the file to edit"},
            "mode": {
                "type": "string",
                "enum": ["replace", "insert", "delete"],
                "description": "How to apply the edits",
            },
            "options": {
                "type": "object",
                "description": "Edit options",
                "properties": {
                    "create_if_missing": {"type": "boolean", "description": "Create the file when it does not exist"},
                    "encoding": {"type": "string", "description": "Text encoding of the file"},
                },
            },
            "edits": {
                "type": "array",
                "description": "Edits to apply in order",
                "items": {
                    "type": "object",
                    "properties": {
                        "old_text": {"type": "string", "description": "Text to replace"},
                        "new_text": {"type": "string", "description": "Replacement text"},
                        "line": {"type": "integer", "description": "1-based line number"},
                    },
                    "required": ["old_text", "new_text"],
                },
            },
        },
        "required": ["path", "edits"],
    },
}


def _edit_file_copies(count: int) -> tuple[dict[str, object], ...]:
    return tuple({**_EDIT_FILE, "name": f"edit_file_{index}"} for index in range(1, count + 1))


_MAX_TOKENS_OVER_A_FLAT_HOST_BILL: Final = 4
_MOST_OVER_A_NORMALIZING_HOST_BILL: Final = 1.03
_MOST_OFF_A_HOST_RENDERED_BILL: Final = 0.05


@pytest.fixture
def checked_in_cost_map() -> None:
    assert isinstance(
        install_model_cost_map(GetModelCostMap.read_local_model_cost_map_bytes()), ModelCostMapReloaded
    )


# usage.input_tokens plus cache_read_input_tokens that POST /v1/messages billed for these requests with the user turn
# "What is the weather in Paris?" through Azure AI Foundry grok-4-1-fast-reasoning, Fireworks deepseek-v4p1-flash and
# xAI grok-4.3 on 2026-10-29, usage.prompt_tokens that POST /v1/chat/completions billed through DeepSeek's API on
# 2026-10-30, and usage.input_tokens that POST /v1/messages billed through xAI grok-4.3-latest, Kyma grok-4.3, Azure AI
# Foundry grok-4-1-fast-non-reasoning and grok-4.3, Vertex AI xai/grok-4.3 and Bedrock Mantle xai.grok-4.3 on 2026-11-17,
# except the request with no tools through Azure AI Foundry grok-4.3, billed on 2026-11-21, usage.prompt_tokens that
# POST /v1/chat/completions billed through Baseten and Together for each DeepSeek-V4.1-Flash name on 2026-12-04 and for
# their -1214 names and Together's -1017-spot on 2026-12-24, and
# usage.input_tokens plus cache_read_input_tokens and cache_creation_input_tokens that POST /v1/messages billed through
# Bedrock us.xai.grok-4.6, moonshotai.kimi-k2.5 and us.deepseek.r1-v1:0 on 2026-12-08
@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "system", "tools", "billed_prompt_tokens"),
    [
        (_AZURE_GROK_4_1, None, (), 163),
        (_AZURE_GROK_4_1, None, (_GET_WEATHER,), 357),
        (_AZURE_GROK_4_1, None, _THREE_TOOLS, 445),
        (_AZURE_GROK_4_1, None, (_FILL_FORM,), 550),
        (_AZURE_GROK_4_1, _WEATHER_SYSTEM, (_GET_WEATHER,), 368),
        (_FIREWORKS_DEEPSEEK_V4_1, None, (), 37),
        (_FIREWORKS_DEEPSEEK_V4_1, None, (_GET_WEATHER,), 304),
        (_FIREWORKS_DEEPSEEK_V4_1, None, _THREE_TOOLS, 430),
        (_FIREWORKS_DEEPSEEK_V4_1, None, (_FILL_FORM,), 550),
        (_FIREWORKS_DEEPSEEK_V4_1, _WEATHER_SYSTEM, (_GET_WEATHER,), 315),
        (_BASETEN_DEEPSEEK_V4_1, None, (), 38),
        (_BASETEN_DEEPSEEK_V4_1, None, (_GET_WEATHER,), 305),
        (_BASETEN_DEEPSEEK_V4_1, None, _THREE_TOOLS, 431),
        (_BASETEN_DEEPSEEK_V4_1, None, (_FILL_FORM,), 551),
        (_BASETEN_DEEPSEEK_V4_1, _WEATHER_SYSTEM, (_GET_WEATHER,), 317),
        ("baseten/deepseek-ai/DeepSeek-V4.1-Flash-Fast", None, (_GET_WEATHER,), 305),
        ("baseten/deepseek-ai/DeepSeek-V4.1-Flash-1017", None, (_GET_WEATHER,), 305),
        ("baseten/deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast", None, (_GET_WEATHER,), 305),
        (_TOGETHER_DEEPSEEK_V4_1, None, (), 37),
        (_TOGETHER_DEEPSEEK_V4_1, None, (_GET_WEATHER,), 304),
        (_TOGETHER_DEEPSEEK_V4_1, None, _THREE_TOOLS, 430),
        (_TOGETHER_DEEPSEEK_V4_1, None, (_FILL_FORM,), 550),
        (_TOGETHER_DEEPSEEK_V4_1, _WEATHER_SYSTEM, (_GET_WEATHER,), 315),
        ("together_ai/deepseek-ai/DeepSeek-V4.1-Flash-1017", None, (_GET_WEATHER,), 304),
        ("together_ai/deepseek-ai/DeepSeek-V4.1-Flash-1017-fast", None, (_GET_WEATHER,), 304),
        ("together_ai/deepseek-ai/DeepSeek-V4.1-Flash-1017-spot", None, (_GET_WEATHER,), 304),
        ("baseten/deepseek-ai/DeepSeek-V4.1-Flash-1214", None, (), 38),
        ("baseten/deepseek-ai/DeepSeek-V4.1-Flash-1214", None, (_GET_WEATHER,), 305),
        ("baseten/deepseek-ai/DeepSeek-V4.1-Flash-1214-Fast", None, (_GET_WEATHER,), 305),
        ("together_ai/deepseek-ai/DeepSeek-V4.1-Flash-1214", None, (), 37),
        ("together_ai/deepseek-ai/DeepSeek-V4.1-Flash-1214", None, (_GET_WEATHER,), 304),
        ("together_ai/deepseek-ai/DeepSeek-V4.1-Flash-1214-fast", None, (_GET_WEATHER,), 304),
        ("together_ai/deepseek-ai/DeepSeek-V4.1-Flash-1214-spot", None, (_GET_WEATHER,), 304),
        (_XAI_GROK_4_3, None, (), 199),
        (_XAI_GROK_4_3, None, (_GET_WEATHER,), 283),
        (_XAI_GROK_4_3, None, _THREE_TOOLS, 402),
        (_XAI_GROK_4_3, None, (_FILL_FORM,), 530),
        (_XAI_GROK_4_3, _WEATHER_SYSTEM, (_GET_WEATHER,), 297),
        ("deepseek/deepseek-v4-flash", None, (), 37),
        ("deepseek/deepseek-v4-flash", None, (_GET_WEATHER,), 304),
        ("deepseek/deepseek-v4-flash", None, _THREE_TOOLS, 430),
        ("deepseek/deepseek-v4-flash", _WEATHER_SYSTEM, (_GET_WEATHER,), 315),
        ("deepseek/deepseek-v4-pro", None, (), 90),
        ("deepseek/deepseek-v4-pro", None, (_GET_WEATHER,), 367),
        ("deepseek/deepseek-v4-pro", None, _THREE_TOOLS, 493),
        ("deepseek/deepseek-v4-pro", _WEATHER_SYSTEM, (_GET_WEATHER,), 378),
        ("xai/grok-4.3-latest", None, (), 199),
        ("xai/grok-4.3-latest", None, (_GET_WEATHER,), 283),
        ("xai/grok-4.3-latest", None, _THREE_TOOLS, 402),
        ("xai/grok-4.3-latest", None, (_FILL_FORM,), 530),
        ("xai/grok-4.3-latest", _WEATHER_SYSTEM, (_GET_WEATHER,), 297),
        ("kyma/grok-4.3", None, (), 199),
        ("kyma/grok-4.3", None, (_GET_WEATHER,), 283),
        ("kyma/grok-4.3", None, _THREE_TOOLS, 402),
        ("kyma/grok-4.3", None, (_FILL_FORM,), 530),
        ("kyma/grok-4.3", _WEATHER_SYSTEM, (_GET_WEATHER,), 297),
        (_AZURE_GROK_4_1_NON_REASONING, None, (), 175),
        (_AZURE_GROK_4_1_NON_REASONING, None, (_GET_WEATHER,), 369),
        (_AZURE_GROK_4_1_NON_REASONING, None, _THREE_TOOLS, 457),
        (_AZURE_GROK_4_1_NON_REASONING, None, (_FILL_FORM,), 562),
        (_AZURE_GROK_4_1_NON_REASONING, _WEATHER_SYSTEM, (_GET_WEATHER,), 380),
        (_AZURE_GROK_4_3, None, (), 11),
        (_AZURE_GROK_4_3, None, (_GET_WEATHER,), 96),
        (_AZURE_GROK_4_3, None, _THREE_TOOLS, 215),
        (_AZURE_GROK_4_3, None, (_FILL_FORM,), 343),
        (_AZURE_GROK_4_3, _WEATHER_SYSTEM, (_GET_WEATHER,), 110),
        (_VERTEX_GROK_4_3, None, (), 342),
        (_VERTEX_GROK_4_3, None, (_GET_WEATHER,), 441),
        (_VERTEX_GROK_4_3, None, _THREE_TOOLS, 560),
        (_VERTEX_GROK_4_3, None, (_FILL_FORM,), 688),
        (_VERTEX_GROK_4_3, _WEATHER_SYSTEM, (_GET_WEATHER,), 455),
        (_MANTLE_GROK_4_3, None, (), 37),
        (_BEDROCK_GROK_4_6, None, (), 38),
        (_BEDROCK_GROK_4_6, _WEATHER_SYSTEM, (), 52),
        (_BEDROCK_KIMI_K2_5, None, (), 34),
        (_BEDROCK_DEEPSEEK_R1, None, (), 12),
    ],
)
async def test_local_estimate_matches_the_billed_prompt_with_the_shipped_framing(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    system: str | None,
    tools: tuple[dict[str, object], ...],
    billed_prompt_tokens: int,
):
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "billed",
                    "litellm_params": {"model": model, "api_key": "unused", "api_base": "https://unused.invalid"},
                }
            ]
        ),
    )

    counted: Final = await count_request_tokens(
        request=TokenCountRequest(
            model="billed",
            messages=[{"role": "user", "content": "What is the weather in Paris?"}],
            tools=list(tools) or None,
            system=system,
        )
    )

    assert counted.count_source == "local_estimate"
    assert 0 <= counted.total_tokens - billed_prompt_tokens <= _MAX_TOKENS_OVER_A_FLAT_HOST_BILL


# usage.input_tokens that POST /v1/responses billed for these requests with the input "What is the weather in Paris?"
# through Azure AI Foundry grok-4-1-fast-reasoning, Fireworks deepseek-v4p1-flash and xAI grok-4.3 on 2026-10-29, and
# through Azure AI Foundry grok-4-1-fast-non-reasoning, Perplexity xai/grok-4.3 and Vertex AI xai/grok-4.3 on 2026-11-17
@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "system", "tools", "billed_prompt_tokens"),
    [
        (_AZURE_GROK_4_1, None, (), 159),
        (_AZURE_GROK_4_1, None, (_GET_WEATHER,), 159),
        (_AZURE_GROK_4_1, None, _THREE_TOOLS, 257),
        (_AZURE_GROK_4_1, None, (_FILL_FORM,), 352),
        (_AZURE_GROK_4_1, _WEATHER_SYSTEM, (_GET_WEATHER,), 170),
        (_FIREWORKS_DEEPSEEK_V4_1, None, (_GET_WEATHER,), 304),
        (_XAI_GROK_4_3, None, (_GET_WEATHER,), 283),
        (_AZURE_GROK_4_1_NON_REASONING, None, (), 181),
        (_PERPLEXITY_GROK_4_3, None, (), 218),
        (_VERTEX_GROK_4_3, None, (), 342),
        (_VERTEX_GROK_4_3, None, (_GET_WEATHER,), 441),
        (_VERTEX_GROK_4_3, None, _THREE_TOOLS, 560),
    ],
)
async def test_responses_estimate_matches_the_billed_responses_prompt_with_the_shipped_framing(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    system: str | None,
    tools: tuple[dict[str, object], ...],
    billed_prompt_tokens: int,
):
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "billed",
                    "litellm_params": {"model": model, "api_key": "unused", "api_base": _NATIVE_RESPONSES_BASE[model]},
                }
            ]
        ),
    )

    counted: Final = await count_request_tokens(
        request=TokenCountRequest(
            model="billed",
            messages=[{"role": "user", "content": "What is the weather in Paris?"}],
            tools=[_responses_function(tool) for tool in tools] or None,
            system=system,
        ),
        responses_request={"model": "billed", "input": "What is the weather in Paris?"},
    )

    assert counted.count_source == "local_estimate"
    assert 0 <= counted.total_tokens - billed_prompt_tokens <= _MAX_TOKENS_OVER_A_FLAT_HOST_BILL


_PARIS_QUESTION: Final = "What is the weather in Paris?"
_TEMPLATE_THINKING_OFF: Final = {"chat_template_kwargs": {"thinking": False}}
_THINKING_DISABLED: Final = {"thinking": {"type": "disabled"}}
_THINKING_ENABLED: Final = {"thinking": {"type": "enabled", "budget_tokens": 1024}}
_REASONING_EFFORT_NONE_IN_EXTRA_BODY: Final = {"extra_body": {"reasoning": {"effort": "none"}}}
_REASONING_DISABLED_IN_EXTRA_BODY: Final = {"extra_body": {"reasoning": {"enabled": False}}}
_FIREWORKS_DEEPSEEK_V4_1_1017: Final = "fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash-1017"
_TOGETHER_DEEPSEEK_V4_1_1017: Final = "together_ai/deepseek-ai/DeepSeek-V4.1-Flash-1017"
_THINKING_DEPLOYMENTS: Final[Mapping[str, Mapping[str, JsonValue]]] = {
    "baseten": {"model": _BASETEN_DEEPSEEK_V4_1},
    "baseten-effort-none": {"model": _BASETEN_DEEPSEEK_V4_1, "reasoning_effort": "none"},
    "together": {"model": _TOGETHER_DEEPSEEK_V4_1},
    "together-template-off": {"model": _TOGETHER_DEEPSEEK_V4_1, "extra_body": _TEMPLATE_THINKING_OFF},
    "together-1017": {"model": _TOGETHER_DEEPSEEK_V4_1_1017},
    "fireworks": {"model": _FIREWORKS_DEEPSEEK_V4_1_1017},
    "fireworks-effort-none": {"model": _FIREWORKS_DEEPSEEK_V4_1_1017, "reasoning_effort": "none"},
    "fireworks-template-off": {"model": _FIREWORKS_DEEPSEEK_V4_1_1017, **_TEMPLATE_THINKING_OFF},
    "fireworks-flat": {"model": _FIREWORKS_DEEPSEEK_V4_1},
    "fireworks-serverless": {"model": "fireworks_ai/deepseek-v4p1-flash"},
    "deepinfra": {"model": "deepinfra/deepseek-ai/DeepSeek-V4.1-Flash"},
    "nebius-1017": {"model": "nebius/deepseek-ai/DeepSeek-V4.1-Flash-1017"},
    "together-allows-thinking": {"model": _TOGETHER_DEEPSEEK_V4_1, "allowed_openai_params": ["thinking"]},
    "together-allows-effort": {"model": _TOGETHER_DEEPSEEK_V4_1, "allowed_openai_params": ["reasoning_effort"]},
    "empiriolabs": {"model": "empiriolabs/deepseek-v4-1-flash-1017"},
    "sail": {"model": "sail/deepseek-ai/DeepSeek-V4.1-Flash"},
    "aiand": {"model": "aiand/deepseek-ai/deepseek-v4.1-flash-1017"},
    "inferenceapis": {"model": "inferenceapis/deepseek-ai/DeepSeek-V4.1-Flash"},
    "baseten-1214": {"model": "baseten/deepseek-ai/DeepSeek-V4.1-Flash-1214"},
    "together-1214": {"model": "together_ai/deepseek-ai/DeepSeek-V4.1-Flash-1214"},
    "refuseless-fast": {"model": "refuseless/deepseek-v4.1-flash-fast"},
}


def _thinking_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {"api_key": "unused", "api_base": "https://unused.invalid", **params},
            }
            for name, params in _THINKING_DEPLOYMENTS.items()
        ]
    )


async def _chat_route_thinking_count(
    model: str, switches: Mapping[str, JsonValue], tools: tuple[dict[str, object], ...]
) -> int:
    response: Final = await token_counter(
        request=TokenCountRequest.model_validate(
            {
                "model": model,
                "messages": [{"role": "user", "content": _PARIS_QUESTION}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": tool["name"],
                            "description": tool["description"],
                            "parameters": tool["input_schema"],
                        },
                    }
                    for tool in tools
                ]
                or None,
                **switches,
            }
        ),
        http_request=_json_request({}, "python-httpx/0.28.1"),
        fastapi_response=Response(),
        user_api_key_dict=UserAPIKeyAuth(),
    )
    return response.total_tokens


async def _messages_route_thinking_count(
    model: str, switches: Mapping[str, JsonValue], tools: tuple[dict[str, object], ...]
) -> int:
    body: Final = {
        "model": model,
        "messages": [{"role": "user", "content": _PARIS_QUESTION}],
        **({"tools": list(tools)} if tools else {}),
        **switches,
    }
    response: Final = await anthropic_count_tokens(
        _json_request(body, "python-httpx/0.28.1"), Response(), UserAPIKeyAuth()
    )
    assert isinstance(response, dict)
    return response["input_tokens"]


async def _responses_route_thinking_count(
    model: str, switches: Mapping[str, JsonValue], tools: tuple[dict[str, object], ...]
) -> int:
    from litellm.proxy.response_api_endpoints.endpoints import responses_input_tokens

    body: Final = {
        "model": model,
        "input": _PARIS_QUESTION,
        **({"tools": [_responses_function(tool) for tool in tools]} if tools else {}),
        **switches,
    }
    response: Final = await responses_input_tokens(
        request=_json_request(body, "python-httpx/0.28.1"),
        fastapi_response=Response(),
        general_settings=MappingProxyType({}),
        token_counter=count_request_tokens,
        llm_router=litellm.proxy.proxy_server.llm_router,
        user_api_key_dict=UserAPIKeyAuth(),
        response_id_security=None,
        managed_files=None,
    )
    assert isinstance(response, dict)
    return response["input_tokens"]


# usage.prompt_tokens each host billed on 2026-12-04 for the user turn "What is the weather in Paris?", with no tools or
# with get_weather, for the request LiteLLM sent it from POST /v1/chat/completions, /v1/messages and /v1/responses
# through a proxy carrying these deployments (Baseten, Together and Fireworks), or sent straight to the host
# (Fireworks deepseek-v4p1-flash-1017 and DeepInfra). On /v1/messages it is usage.input_tokens plus
# cache_read_input_tokens. A host that thinks by default bills its hidden prompt unless the request it is sent turns
# thinking off, and DeepInfra bills it only when the request turns thinking on. Fireworks ignores the reasoning object
# and DeepInfra ignores thinking and chat_template_kwargs.thinking (2026-12-05). InferenceAPIs serves /v1/messages
# natively and billed no hidden prompt there unless the request turned thinking on (2026-12-07). Sail and aiand serve
# /v1/responses natively and turned thinking off there for chat_template_kwargs in extra_body (2026-12-07). They serve
# /v1/messages natively too, where reasoning_effort none and chat_template_kwargs left them thinking (2026-12-07).
# Baseten and Together -1214 turned thinking off for reasoning_effort none and chat_template_kwargs, and Refuseless
# deepseek-v4.1-flash-fast billed its hidden prompt only when the request turned thinking on (2026-12-24)
@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_count", "model", "switches", "tools", "billed_prompt_tokens"),
    [
        (_chat_route_thinking_count, "baseten", {}, (), 38),
        (_chat_route_thinking_count, "baseten", {"reasoning_effort": "none"}, (), 12),
        (_chat_route_thinking_count, "baseten", {"reasoning_effort": "none"}, (_GET_WEATHER,), 281),
        (_chat_route_thinking_count, "baseten", {"reasoning_effort": "high"}, (), 38),
        (_chat_route_thinking_count, "baseten", _THINKING_DISABLED, (), 38),
        (_chat_route_thinking_count, "baseten", _TEMPLATE_THINKING_OFF, (), 12),
        (_chat_route_thinking_count, "baseten", {"extra_body": _TEMPLATE_THINKING_OFF}, (_GET_WEATHER,), 281),
        (_chat_route_thinking_count, "baseten-effort-none", {}, (), 12),
        (_chat_route_thinking_count, "baseten-effort-none", {"reasoning_effort": "high"}, (_GET_WEATHER,), 305),
        (_chat_route_thinking_count, "together", {"reasoning_effort": "none"}, (), 37),
        (_chat_route_thinking_count, "together", _TEMPLATE_THINKING_OFF, (_GET_WEATHER,), 280),
        (_chat_route_thinking_count, "together-template-off", {"reasoning_effort": "high"}, (), 11),
        (_chat_route_thinking_count, "together-1017", {"reasoning_effort": "none"}, (_GET_WEATHER,), 280),
        (_chat_route_thinking_count, "fireworks", _THINKING_DISABLED, (), 11),
        (_chat_route_thinking_count, "fireworks", {"extra_body": _TEMPLATE_THINKING_OFF}, (_GET_WEATHER,), 280),
        (_chat_route_thinking_count, "fireworks-template-off", {}, (), 11),
        (_chat_route_thinking_count, "fireworks-template-off", {"reasoning_effort": "high"}, (_GET_WEATHER,), 304),
        (_chat_route_thinking_count, "fireworks", {}, (_GET_WEATHER,), 304),
        (_chat_route_thinking_count, "fireworks", {"reasoning_effort": "none"}, (), 11),
        (_chat_route_thinking_count, "fireworks", _REASONING_EFFORT_NONE_IN_EXTRA_BODY, (), 37),
        (_chat_route_thinking_count, "fireworks", _REASONING_DISABLED_IN_EXTRA_BODY, (), 37),
        (
            _chat_route_thinking_count,
            "fireworks-effort-none",
            {"extra_body": {"reasoning": {"effort": "high"}}},
            (),
            11,
        ),
        (_chat_route_thinking_count, "baseten", {"reasoning": {"effort": "none"}}, (), 12),
        (_chat_route_thinking_count, "together", {"reasoning": {"effort": "none"}}, (_GET_WEATHER,), 280),
        (_chat_route_thinking_count, "fireworks", {"reasoning": {"effort": "none"}}, (), 37),
        (_chat_route_thinking_count, "baseten", _REASONING_EFFORT_NONE_IN_EXTRA_BODY, (), 12),
        (_chat_route_thinking_count, "baseten", _REASONING_DISABLED_IN_EXTRA_BODY, (), 12),
        (
            _chat_route_thinking_count,
            "baseten",
            {"reasoning_effort": "none", "extra_body": {"reasoning_effort": "high"}},
            (),
            38,
        ),
        (
            _chat_route_thinking_count,
            "baseten",
            {"reasoning_effort": "high", "extra_body": {"reasoning_effort": "none"}},
            (),
            12,
        ),
        (_chat_route_thinking_count, "deepinfra", {}, (), 11),
        (_chat_route_thinking_count, "deepinfra", {"reasoning_effort": "high"}, (_GET_WEATHER,), 304),
        (_chat_route_thinking_count, "deepinfra", {"extra_body": {"chat_template_kwargs": {"thinking": True}}}, (), 11),
        (
            _chat_route_thinking_count,
            "deepinfra",
            {"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}},
            (),
            37,
        ),
        (_chat_route_thinking_count, "deepinfra", {"extra_body": {"thinking": {"type": "enabled"}}}, (), 11),
        (_chat_route_thinking_count, "baseten-1214", {"reasoning_effort": "none"}, (_GET_WEATHER,), 281),
        (_chat_route_thinking_count, "together-1214", _TEMPLATE_THINKING_OFF, (_GET_WEATHER,), 280),
        (_chat_route_thinking_count, "refuseless-fast", {}, (), 11),
        (_chat_route_thinking_count, "refuseless-fast", {"reasoning_effort": "high"}, (), 37),
        (_chat_route_thinking_count, "refuseless-fast", {"reasoning_effort": "low"}, (_GET_WEATHER,), 304),
        (_messages_route_thinking_count, "baseten", _THINKING_DISABLED, (), 12),
        (_messages_route_thinking_count, "baseten", _THINKING_DISABLED, (_GET_WEATHER,), 281),
        (_messages_route_thinking_count, "baseten", _THINKING_ENABLED, (), 38),
        (_messages_route_thinking_count, "baseten", {"output_config": {"effort": "low"}}, (), 38),
        (_messages_route_thinking_count, "baseten", _TEMPLATE_THINKING_OFF, (), 12),
        (_messages_route_thinking_count, "baseten-effort-none", {}, (_GET_WEATHER,), 281),
        (_messages_route_thinking_count, "baseten-effort-none", _THINKING_ENABLED, (), 38),
        (_messages_route_thinking_count, "together", _THINKING_DISABLED, (), 37),
        (_messages_route_thinking_count, "together-1017", _THINKING_DISABLED, (_GET_WEATHER,), 280),
        (_messages_route_thinking_count, "fireworks", _THINKING_DISABLED, (_GET_WEATHER,), 280),
        (_messages_route_thinking_count, "fireworks-template-off", _THINKING_ENABLED, (), 37),
        (_messages_route_thinking_count, "inferenceapis", {}, (), 11),
        (_messages_route_thinking_count, "inferenceapis", {}, (_GET_WEATHER,), 280),
        (_messages_route_thinking_count, "sail", {"reasoning_effort": "none"}, (_GET_WEATHER,), 304),
        (_messages_route_thinking_count, "sail", _THINKING_DISABLED, (), 11),
        (_messages_route_thinking_count, "aiand", _TEMPLATE_THINKING_OFF, (), 37),
        (_messages_route_thinking_count, "aiand", {"reasoning_effort": "none"}, (), 37),
        (_responses_route_thinking_count, "baseten", {}, (), 38),
        (_responses_route_thinking_count, "baseten", {"reasoning": {"effort": "none"}}, (), 12),
        (_responses_route_thinking_count, "baseten", {"reasoning": {"effort": "high"}}, (), 38),
        (_responses_route_thinking_count, "together", {"reasoning": {"effort": "none"}}, (), 37),
        (_responses_route_thinking_count, "together-1017", {"reasoning": {"effort": "none"}}, (), 11),
        (_responses_route_thinking_count, "fireworks", {"reasoning": {"effort": "none"}}, (_GET_WEATHER,), 280),
        (_responses_route_thinking_count, "fireworks", _TEMPLATE_THINKING_OFF, (_GET_WEATHER,), 304),
        (_responses_route_thinking_count, "fireworks", _REASONING_DISABLED_IN_EXTRA_BODY, (), 37),
        (_responses_route_thinking_count, "fireworks", {"extra_body": _TEMPLATE_THINKING_OFF}, (), 37),
        (_responses_route_thinking_count, "baseten", _REASONING_DISABLED_IN_EXTRA_BODY, (), 12),
        (_responses_route_thinking_count, "fireworks-effort-none", {}, (), 11),
        (_responses_route_thinking_count, "fireworks-effort-none", {"reasoning": {"effort": "high"}}, (_GET_WEATHER,), 304),
        (_responses_route_thinking_count, "sail", {"extra_body": _TEMPLATE_THINKING_OFF}, (), 11),
        (
            _responses_route_thinking_count,
            "aiand",
            {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
            (_GET_WEATHER,),
            280,
        ),
        (_responses_route_thinking_count, "aiand", {}, (), 37),
    ],
)
async def test_estimate_adds_the_thinking_prompt_only_when_the_request_the_host_gets_leaves_thinking_on(
    monkeypatch: pytest.MonkeyPatch,
    route_count: Callable[[str, Mapping[str, JsonValue], tuple[dict[str, object], ...]], Coroutine[None, None, int]],
    model: str,
    switches: Mapping[str, JsonValue],
    tools: tuple[dict[str, object], ...],
    billed_prompt_tokens: int,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _thinking_router())
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())

    counted: Final = await route_count(model, switches, tools)

    assert 0 <= counted - billed_prompt_tokens <= _MAX_TOKENS_OVER_A_FLAT_HOST_BILL


_COUNT_KEYS_RELEASED_PROXIES_IGNORE: Final = frozenset(
    {
        "token_count_thinking_framing",
        "token_count_non_thinking_framing",
        "token_count_thinking_on_by_default",
        "token_count_thinking_switches",
        "token_count_responses_thinking_switches",
    }
)
_COST_MAP_ROWS: Final = TypeAdapter(dict[str, dict[str, JsonValue]])


@pytest.fixture
def cost_map_as_a_released_proxy_reads_it() -> None:
    rows: Final = _COST_MAP_ROWS.validate_json(GetModelCostMap.read_local_model_cost_map_bytes())
    released_view: Final = {
        name: {key: value for key, value in row.items() if key not in _COUNT_KEYS_RELEASED_PROXIES_IGNORE}
        for name, row in rows.items()
    }
    assert isinstance(install_model_cost_map(json.dumps(released_view).encode()), ModelCostMapReloaded)


# usage.prompt_tokens each host billed on 2026-12-04 for the user turn "What is the weather in Paris?" with thinking
# left at its default, which is on
@pytest.mark.usefixtures("cost_map_as_a_released_proxy_reads_it")
@pytest.mark.asyncio
@pytest.mark.parametrize("route_count", [_chat_route_thinking_count, _messages_route_thinking_count])
@pytest.mark.parametrize(
    ("model", "tools", "billed_prompt_tokens"),
    [
        ("fireworks-flat", (), 37),
        ("fireworks-flat", (_GET_WEATHER,), 304),
        ("fireworks-serverless", (), 37),
        ("fireworks-serverless", (_GET_WEATHER,), 304),
    ],
)
async def test_a_proxy_that_reads_only_the_released_count_keys_still_counts_a_default_request_at_the_bill(
    monkeypatch: pytest.MonkeyPatch,
    route_count: Callable[[str, Mapping[str, JsonValue], tuple[dict[str, object], ...]], Coroutine[None, None, int]],
    model: str,
    tools: tuple[dict[str, object], ...],
    billed_prompt_tokens: int,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _thinking_router())
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())

    counted: Final = await route_count(model, {}, tools)

    assert 0 <= counted - billed_prompt_tokens <= _MAX_TOKENS_OVER_A_FLAT_HOST_BILL


# usage.prompt_tokens Baseten and Together billed on 2026-12-04 for the user turn "What is the weather in Paris?" with
# thinking turned off. A released proxy cannot tell thinking on from off on these rows, so it counts every request there
# at the thinking-off bill rather than a thinking-off request over its bill
@pytest.mark.usefixtures("cost_map_as_a_released_proxy_reads_it")
@pytest.mark.asyncio
@pytest.mark.parametrize("route_count", [_chat_route_thinking_count, _messages_route_thinking_count])
@pytest.mark.parametrize("switches", [{}, _TEMPLATE_THINKING_OFF])
@pytest.mark.parametrize(
    ("model", "tools", "billed_while_not_thinking"),
    [
        ("baseten", (), 12),
        ("baseten", (_GET_WEATHER,), 281),
        ("together", (), 11),
        ("together", (_GET_WEATHER,), 280),
    ],
)
async def test_a_proxy_that_reads_only_the_released_count_keys_counts_a_thinking_row_at_the_bill_without_thinking(
    monkeypatch: pytest.MonkeyPatch,
    route_count: Callable[[str, Mapping[str, JsonValue], tuple[dict[str, object], ...]], Coroutine[None, None, int]],
    switches: Mapping[str, JsonValue],
    model: str,
    tools: tuple[dict[str, object], ...],
    billed_while_not_thinking: int,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _thinking_router())
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())

    counted: Final = await route_count(model, switches, tools)

    assert 0 <= counted - billed_while_not_thinking <= _MAX_TOKENS_OVER_A_FLAT_HOST_BILL


@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_count", "allowing", "plain", "switches"),
    [
        (_chat_route_thinking_count, "together-allows-effort", "together", {"reasoning_effort": "none"}),
        (_chat_route_thinking_count, "together-allows-thinking", "together", _THINKING_DISABLED),
        (_messages_route_thinking_count, "together-allows-effort", "together", _THINKING_DISABLED),
    ],
)
async def test_a_thinking_switch_the_deployment_allows_through_is_counted_as_the_host_gets_it(
    monkeypatch: pytest.MonkeyPatch,
    route_count: Callable[[str, Mapping[str, JsonValue], tuple[dict[str, object], ...]], Coroutine[None, None, int]],
    allowing: str,
    plain: str,
    switches: Mapping[str, JsonValue],
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _thinking_router())
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())

    thinking_on: Final = await route_count(plain, {}, ())
    thinking_off: Final = await route_count(plain, _TEMPLATE_THINKING_OFF, ())

    assert thinking_off < thinking_on
    assert await route_count(allowing, switches, ()) == thinking_off
    assert await route_count(plain, switches, ()) == thinking_on


_ALLOWS_EFFORT: Final = {"allowed_openai_params": ["reasoning_effort"]}


@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_count", "model", "switches", "thinking"),
    [
        (_chat_route_thinking_count, "together", {"reasoning_effort": "none", **_ALLOWS_EFFORT}, False),
        (_messages_route_thinking_count, "together", {**_THINKING_DISABLED, **_ALLOWS_EFFORT}, False),
        (_responses_route_thinking_count, "together", {"reasoning": {"effort": "none"}, **_ALLOWS_EFFORT}, False),
        (
            _chat_route_thinking_count,
            "together-allows-effort",
            {"reasoning_effort": "none", "allowed_openai_params": ["thinking"]},
            True,
        ),
    ],
)
async def test_a_thinking_switch_the_request_allows_through_is_counted_as_the_host_gets_it(
    monkeypatch: pytest.MonkeyPatch,
    route_count: Callable[[str, Mapping[str, JsonValue], tuple[dict[str, object], ...]], Coroutine[None, None, int]],
    model: str,
    switches: Mapping[str, JsonValue],
    thinking: bool,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _thinking_router())
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())

    thinking_on: Final = await route_count("together", {}, ())
    thinking_off: Final = await route_count("together", _TEMPLATE_THINKING_OFF, ())

    assert thinking_off < thinking_on
    assert await route_count(model, switches, ()) == (thinking_on if thinking else thinking_off)


_KEEPS_PARAMS: Final = {"drop_params": False}
_DROPS_PARAMS: Final = {"drop_params": True}
_DECLARES_NONE: Final = {"reasoning_effort_levels": ["none", "low", "high"]}
_DECLARES_LOW_AND_HIGH: Final = {"reasoning_effort_levels": ["low", "high"]}
_DECLARES_LOW_AND_HIGH_NOT_THINKING_BY_DEFAULT: Final = {
    **_DECLARES_LOW_AND_HIGH,
    "token_count_thinking_on_by_default": False,
}


@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_count", "deployment_params", "model_info", "switches", "thinking"),
    [
        (_chat_route_thinking_count, _KEEPS_PARAMS, _DECLARES_NONE, {"reasoning_effort": "none"}, False),
        (_messages_route_thinking_count, _KEEPS_PARAMS, _DECLARES_NONE, _THINKING_DISABLED, False),
        (_chat_route_thinking_count, _KEEPS_PARAMS, _DECLARES_LOW_AND_HIGH, {"reasoning_effort": "none"}, False),
        (_chat_route_thinking_count, _DROPS_PARAMS, _DECLARES_LOW_AND_HIGH, {"reasoning_effort": "none"}, True),
        (
            _chat_route_thinking_count,
            {**_DROPS_PARAMS, "allowed_openai_params": ["reasoning_effort"]},
            _DECLARES_LOW_AND_HIGH,
            {"reasoning_effort": "none"},
            True,
        ),
        (_chat_route_thinking_count, _DROPS_PARAMS, _DECLARES_LOW_AND_HIGH_NOT_THINKING_BY_DEFAULT, {}, False),
        (
            _chat_route_thinking_count,
            _DROPS_PARAMS,
            _DECLARES_LOW_AND_HIGH_NOT_THINKING_BY_DEFAULT,
            {"reasoning_effort": "minimal"},
            True,
        ),
        (_chat_route_thinking_count, _DROPS_PARAMS, {"mode": "responses"}, {"reasoning_effort": "none"}, False),
    ],
)
async def test_a_reasoning_effort_the_deployment_declares_is_counted_as_inference_sends_it(
    monkeypatch: pytest.MonkeyPatch,
    route_count: Callable[[str, Mapping[str, JsonValue], tuple[dict[str, object], ...]], Coroutine[None, None, int]],
    deployment_params: Mapping[str, JsonValue],
    model_info: Mapping[str, JsonValue],
    switches: Mapping[str, JsonValue],
    thinking: bool,
) -> None:
    router: Final = Router(
        model_list=[
            *_thinking_router().model_list,
            {
                "model_name": "nebius-1017-declared",
                "litellm_params": {
                    "model": "nebius/deepseek-ai/DeepSeek-V4.1-Flash-1017",
                    "api_key": "unused",
                    "api_base": "https://unused.invalid",
                    **deployment_params,
                },
                "model_info": dict(model_info),
            },
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())

    thinking_on: Final = await route_count("nebius-1017", {}, ())
    thinking_off: Final = await route_count("nebius-1017", _TEMPLATE_THINKING_OFF, ())

    assert thinking_off < thinking_on
    assert await route_count("nebius-1017-declared", switches, ()) == (thinking_on if thinking else thinking_off)


@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_count", "switches"),
    [
        (_chat_route_thinking_count, {"reasoning_effort": "none"}),
        (_chat_route_thinking_count, {"reasoning_effort": "medium"}),
        (_messages_route_thinking_count, _THINKING_DISABLED),
    ],
)
async def test_a_count_leaves_logging_a_remapped_reasoning_level_to_the_inference_call(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    route_count: Callable[[str, Mapping[str, JsonValue], tuple[dict[str, object], ...]], Coroutine[None, None, int]],
    switches: Mapping[str, JsonValue],
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "nebius-1017-declared",
                "litellm_params": {
                    "model": "nebius/deepseek-ai/DeepSeek-V4.1-Flash-1017",
                    "api_key": "unused",
                    "api_base": "https://unused.invalid",
                    **_DROPS_PARAMS,
                },
                "model_info": dict(_DECLARES_LOW_AND_HIGH),
            },
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())
    caplog.set_level(logging.INFO, logger=verbose_logger.name)
    verbose_logger.addHandler(caplog.handler)
    try:
        await route_count("nebius-1017-declared", switches, ())
    finally:
        verbose_logger.removeHandler(caplog.handler)

    assert [record.getMessage() for record in caplog.records if "reasoning" in record.getMessage()] == []


@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "reads_enabled"), [("empiriolabs", True), ("sail", False)])
async def test_a_native_responses_count_reads_reasoning_enabled_only_on_a_host_that_reads_it_on_responses(
    monkeypatch: pytest.MonkeyPatch, model: str, reads_enabled: bool
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _thinking_router())
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())

    thinking_on: Final = await _responses_route_thinking_count(model, {}, ())
    thinking_off: Final = await _responses_route_thinking_count(model, {"reasoning": {"effort": "none"}}, ())
    enabled_false: Final = await _responses_route_thinking_count(model, {"reasoning": {"enabled": False}}, ())

    assert thinking_off < thinking_on
    assert enabled_false == (thinking_off if reads_enabled else thinking_on)


# usage.prompt_tokens Baseten and Fireworks billed on 2026-12-04 for the user turn "What is the weather in Paris?", with
# no tools and with get_weather, while the host thinks and when the request turns thinking off
@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_count", "switches", "thinks"),
    [
        (_chat_route_thinking_count, {}, True),
        (_chat_route_thinking_count, {"reasoning_effort": "high"}, True),
        (_chat_route_thinking_count, {"reasoning_effort": "none"}, False),
        (_messages_route_thinking_count, {}, True),
        (_messages_route_thinking_count, _THINKING_ENABLED, True),
        (_messages_route_thinking_count, _THINKING_DISABLED, False),
    ],
)
@pytest.mark.parametrize(
    ("model", "tools", "billed_while_thinking", "billed_while_not"),
    [
        ("baseten", (), 38, 12),
        ("baseten", (_GET_WEATHER,), 305, 281),
        ("fireworks", (), 37, 11),
        ("fireworks", (_GET_WEATHER,), 304, 280),
    ],
)
async def test_a_thinking_row_counts_the_thinking_prompt_once_while_the_host_thinks_and_not_at_all_otherwise(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    route_count: Callable[[str, Mapping[str, JsonValue], tuple[dict[str, object], ...]], Coroutine[None, None, int]],
    switches: Mapping[str, JsonValue],
    thinks: bool,
    tools: tuple[dict[str, object], ...],
    billed_while_thinking: int,
    billed_while_not: int,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _thinking_router())
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())

    counted: Final = await route_count(model, switches, tools)

    billed_prompt_tokens: Final = billed_while_thinking if thinks else billed_while_not
    assert 0 <= counted - billed_prompt_tokens <= _MAX_TOKENS_OVER_A_FLAT_HOST_BILL


# usage.prompt_tokens each host billed on 2026-12-26 for a one-line user turn: Baseten 33 by default and 7 with
# chat_template_args off, Sail 32 and 6 with reasoning_effort minimal, Fireworks 32 and 6 with reasoning_effort false.
# Sail billed 32 with chat_template_args off and Baseten billed 33 with reasoning_effort minimal
@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "switches", "thinks"),
    [
        ("baseten", {"chat_template_args": {"enable_thinking": False}}, False),
        ("baseten", {"chat_template_args": {"thinking": False}}, False),
        ("baseten", {"extra_body": {"chat_template_args": {"enable_thinking": False}}}, False),
        ("baseten", {"chat_template_args": {"enable_thinking": True}}, True),
        ("baseten", {"reasoning_effort": "minimal"}, True),
        ("sail", {"reasoning_effort": "minimal"}, False),
        ("sail", {"reasoning_effort": "low"}, True),
        ("sail", {"chat_template_args": {"enable_thinking": False}}, True),
        ("fireworks", {"reasoning_effort": False}, False),
        ("fireworks", {"reasoning_effort": True}, True),
        ("fireworks", {"reasoning_effort": "minimal"}, True),
    ],
)
async def test_a_chat_count_leaves_the_thinking_prompt_out_for_each_way_a_host_reads_thinking_as_off(
    monkeypatch: pytest.MonkeyPatch, model: str, switches: Mapping[str, JsonValue], thinks: bool
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _thinking_router())
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())

    thinking_on: Final = await _chat_route_thinking_count(model, {}, ())
    thinking_off: Final = await _chat_route_thinking_count(model, {"reasoning_effort": "none"}, ())
    counted: Final = await _chat_route_thinking_count(model, switches, ())

    assert thinking_off < thinking_on
    assert counted == (thinking_on if thinks else thinking_off)


def _baseten_router_with_deployment_framing(model_info: Mapping[str, JsonValue]) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "baseten",
                "litellm_params": {
                    "model": _BASETEN_DEEPSEEK_V4_1,
                    "api_key": "unused",
                    "api_base": "https://unused.invalid",
                },
                "model_info": dict(model_info),
            }
        ]
    )


@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_count", "switches"),
    [
        (_chat_route_thinking_count, {}),
        (_chat_route_thinking_count, {"reasoning_effort": "high"}),
        (_chat_route_thinking_count, {"reasoning_effort": "none"}),
        (_messages_route_thinking_count, {}),
        (_messages_route_thinking_count, _THINKING_ENABLED),
        (_messages_route_thinking_count, _THINKING_DISABLED),
    ],
)
@pytest.mark.parametrize(
    ("model_info", "tools", "added"),
    [
        ({"token_count_framing": 24}, (), 24),
        ({"token_count_framing": 24}, (_GET_WEATHER,), 24),
        ({"token_count_tool_framing": 50}, (), 0),
        ({"token_count_tool_framing": 50}, (_GET_WEATHER,), 50),
    ],
)
async def test_a_deployment_framing_is_counted_once_with_no_cost_map_thinking_prompt_on_top(
    monkeypatch: pytest.MonkeyPatch,
    route_count: Callable[[str, Mapping[str, JsonValue], tuple[dict[str, object], ...]], Coroutine[None, None, int]],
    switches: Mapping[str, JsonValue],
    model_info: Mapping[str, JsonValue],
    tools: tuple[dict[str, object], ...],
    added: int,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "llm_router", _baseten_router_with_deployment_framing({"token_count_framing": 0})
    )
    unframed: Final = await route_count("baseten", switches, tools)
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _baseten_router_with_deployment_framing(model_info))
    framed: Final = await route_count("baseten", switches, tools)

    assert framed - unframed == added


_VERTEX_DEEPSEEK_V4_1: Final = "vertex_ai/deepseek-ai/deepseek-v4.1-flash-maas"


async def _route_status(route: str, model: str) -> int:
    from litellm.proxy.response_api_endpoints.endpoints import responses_input_tokens

    try:
        match route:
            case "messages":
                response: Final = await anthropic_count_tokens(
                    _json_request(
                        {"model": model, "messages": [{"role": "user", "content": _PARIS_QUESTION}]},
                        "python-httpx/0.28.1",
                    ),
                    Response(),
                    UserAPIKeyAuth(),
                )
                return response.status_code if isinstance(response, JSONResponse) else 200
            case "responses":
                responses_reply: Final = await responses_input_tokens(
                    request=_json_request({"model": model, "input": _PARIS_QUESTION}, "python-httpx/0.28.1"),
                    fastapi_response=Response(),
                    general_settings=MappingProxyType({}),
                    token_counter=count_request_tokens,
                    llm_router=litellm.proxy.proxy_server.llm_router,
                    user_api_key_dict=UserAPIKeyAuth(),
                    response_id_security=None,
                    managed_files=None,
                )
                return responses_reply.status_code if isinstance(responses_reply, JSONResponse) else 200
            case _:
                _ = await token_counter(
                    request=TokenCountRequest(model=model, messages=[{"role": "user", "content": _PARIS_QUESTION}]),
                    http_request=_json_request({}, "python-httpx/0.28.1"),
                    fastapi_response=Response(),
                    user_api_key_dict=UserAPIKeyAuth(),
                    call_endpoint=True,
                )
                return 200
    except ProxyException as error:
        return int(error.code)


@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["messages", "responses", "token_counter_with_call_endpoint"])
async def test_a_row_framed_only_by_the_thinking_keys_answers_the_provider_400_in_place_of_a_local_estimate(
    monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "vertex-deepseek",
                    "litellm_params": {
                        "model": _VERTEX_DEEPSEEK_V4_1,
                        "vertex_project": "unused",
                        "vertex_location": "global",
                    },
                }
            ]
        ),
    )

    assert await _route_status(route, "vertex-deepseek") == 400


_OPERATOR_THINKING_DEPLOYMENTS: Final = MappingProxyType(
    {
        "anthropic-operator-thinking": "anthropic/claude-haiku-5-5",
        "openai-operator-thinking": "openai/gpt-5.4-mini",
        "ollama-operator-thinking": "ollama/qwen3",
        "databricks-claude-operator-thinking": "databricks/databricks-claude-sonnet-4-5",
    }
)


def _hostile_switch_router() -> Router:
    return Router(
        model_list=[
            *(
                {
                    "model_name": name,
                    "litellm_params": {"api_key": "unused", "api_base": "https://unused.invalid", **params},
                }
                for name, params in _THINKING_DEPLOYMENTS.items()
            ),
            *(
                {
                    "model_name": name,
                    "litellm_params": {"model": model, "api_key": "unused", "api_base": "https://unused.invalid"},
                    "model_info": {"token_count_thinking_framing": 10},
                }
                for name, model in _OPERATOR_THINKING_DEPLOYMENTS.items()
            ),
        ]
    )


_BIG_SWITCH: Final = "x" * 5000
_NON_OBJECT_EXTRA_BODIES: Final = (5, [1, "a"], "", _BIG_SWITCH, "xhigh", True)
_UNMAPPABLE_EFFORTS: Final = ("", _BIG_SWITCH, {"effort": "bogus"}, [1, "a"], ["high"], 5, True)


def _hostile_switch_cells() -> Iterator[
    tuple[
        Callable[[str, Mapping[str, JsonValue], tuple[dict[str, object], ...]], Coroutine[None, None, int]],
        str,
        Mapping[str, JsonValue],
    ]
]:
    for extra_body in _NON_OBJECT_EXTRA_BODIES:
        for model in ("baseten", "baseten-effort-none", "fireworks"):
            for route_count in (_chat_route_thinking_count, _messages_route_thinking_count):
                yield route_count, model, {"extra_body": extra_body}
        yield _responses_route_thinking_count, "baseten", {"extra_body": extra_body}
        yield _chat_route_thinking_count, "openai-operator-thinking", {"extra_body": extra_body}
    for effort in _UNMAPPABLE_EFFORTS:
        for model in (
            "anthropic-operator-thinking",
            "ollama-operator-thinking",
            "databricks-claude-operator-thinking",
            "baseten",
        ):
            yield _chat_route_thinking_count, model, {"reasoning_effort": effort}
        yield _responses_route_thinking_count, "baseten", {"reasoning": {"effort": effort}}
    for model in ("ollama-operator-thinking", "databricks-claude-operator-thinking"):
        yield _chat_route_thinking_count, model, {"reasoning_effort": {"effort": "high"}}
    for thinking in ({"type": "bogus"}, {"type": "enabled", "budget_tokens": "lots"}):
        yield _chat_route_thinking_count, "baseten", {"thinking": thinking}
    for option in ({"thinking": 5}, {"thinking": "xhigh"}, {"output_config": {"effort": 5}}, {"output_config": "high"}):
        yield _messages_route_thinking_count, "baseten", option


# The request shapes the hostile cells of a live /live-pr-risk run sent on 2026-12-05, which answered 500 on a row with a
# thinking framing while the merge base answered 200
@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(("route_count", "model", "switches"), list(_hostile_switch_cells()))
async def test_a_malformed_thinking_switch_is_counted_as_if_it_was_not_sent(
    monkeypatch: pytest.MonkeyPatch,
    route_count: Callable[[str, Mapping[str, JsonValue], tuple[dict[str, object], ...]], Coroutine[None, None, int]],
    model: str,
    switches: Mapping[str, JsonValue],
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _hostile_switch_router())
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())

    unsent: Final = await route_count(model, {}, (_GET_WEATHER,))
    malformed: Final = await route_count(model, switches, (_GET_WEATHER,))

    assert malformed == unsent


@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize("malformed", [{"output_config": {"effort": 5}}, {"output_config": "high"}])
async def test_a_malformed_messages_option_leaves_a_well_formed_thinking_off_deciding_the_count(
    monkeypatch: pytest.MonkeyPatch, malformed: Mapping[str, JsonValue]
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _hostile_switch_router())
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())
    thinking_off: Final = {"thinking": {"type": "disabled"}}

    alone: Final = await _messages_route_thinking_count("baseten", thinking_off, (_GET_WEATHER,))
    beside_malformed: Final = await _messages_route_thinking_count(
        "baseten", {**thinking_off, **malformed}, (_GET_WEATHER,)
    )

    assert beside_malformed == alone


@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
async def test_counting_an_anthropic_deployment_with_a_thinking_framing_never_fetches_the_beta_header_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm import anthropic_beta_headers_manager, anthropic_beta_headers_url

    monkeypatch.delenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", raising=False)
    monkeypatch.delenv("LITELLM_OFFLINE_MODE", raising=False)
    monkeypatch.setattr(anthropic_beta_headers_manager, "_BETA_HEADERS_CONFIG", None)
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _hostile_switch_router())
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())

    with respx.mock(assert_all_called=False) as upstream:
        table: Final = upstream.get(anthropic_beta_headers_url).respond(
            json=anthropic_beta_headers_manager.GetAnthropicBetaHeadersConfig.load_local_beta_headers_config()
        )
        _ = await _chat_route_thinking_count("anthropic-operator-thinking", {"reasoning_effort": "high"}, ())

    assert table.call_count == 0


def _single_deployment_router(litellm_params: dict[str, object], model_info: dict[str, object]) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "counted",
                "litellm_params": {"api_key": "unused", **litellm_params},
                "model_info": model_info,
            }
        ]
    )


async def _count_with_router(
    monkeypatch: pytest.MonkeyPatch, router: Router, tools: tuple[dict[str, object], ...], responses: bool
) -> int:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    counted: Final = await count_request_tokens(
        request=TokenCountRequest(
            model="counted",
            messages=[{"role": "user", "content": "What is the weather in Paris?"}],
            tools=list(tools) or None,
        ),
        responses_request={"model": "counted", "input": "What is the weather in Paris?"} if responses else None,
    )
    return counted.total_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [(), (_GET_WEATHER,), _THREE_TOOLS, (_FILL_FORM,)])
@pytest.mark.parametrize("responses", [False, True])
async def test_a_custom_deployment_name_counts_like_the_base_model_it_names(
    monkeypatch: pytest.MonkeyPatch, tools: tuple[dict[str, object], ...], responses: bool
):
    api_base: Final = _NATIVE_RESPONSES_BASE[_AZURE_GROK_4_1]
    custom_name: Final = _single_deployment_router(
        {"model": "azure_ai/prod-grok", "api_base": api_base}, {"base_model": _AZURE_GROK_4_1}
    )
    row_name: Final = _single_deployment_router({"model": _AZURE_GROK_4_1, "api_base": api_base}, {})

    assert await _count_with_router(monkeypatch, custom_name, tools, responses) == await _count_with_router(
        monkeypatch, row_name, tools, responses
    )


# xAI answers its retired grok-3 and grok-4 names with grok-4.3
# (https://docs.x.ai/developers/migration/may-15-retirement), and POST /v1/chat/completions billed 194 prompt tokens for
# grok-4-1-fast-reasoning, grok-4-0709, grok-3-mini, grok-4-1-fast-reasoning-latest and grok-4.3 alike on 2026-12-23
@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "retired_name",
    [
        {"model": "xai/grok-4-1-fast-reasoning"},
        {"model": "xai/grok-4-fast-non-reasoning"},
        {"model": "xai/grok-4-0709"},
        {"model": "xai/grok-3-mini"},
        {"model": "grok-4-1-fast-reasoning-latest", "custom_llm_provider": "xai"},
        {"model": "openai/grok-4", "api_base": "https://api.x.ai/v1"},
        {"model": "xai/grok-4-1-fast-reasoning", "base_model": "xai/grok-4-1-fast-reasoning"},
        {"model": "openai/grok-4-1-fast-reasoning", "api_base": "https://api.x.ai/v1", "base_model": "xai/grok-3"},
    ],
    ids=[
        "grok-4-1",
        "grok-4-fast",
        "grok-4-0709",
        "grok-3-mini",
        "custom-provider-alias",
        "openai-compatible",
        "retired-base-model",
        "openai-compatible-retired-base-model",
    ],
)
@pytest.mark.parametrize("tools", [(), (_GET_WEATHER,), _THREE_TOOLS, (_FILL_FORM,)])
@pytest.mark.parametrize("tool_choice", [None, "required"])
@pytest.mark.parametrize("responses", [False, True])
async def test_an_xai_deployment_on_a_retired_name_counts_like_the_grok_4_3_xai_serves_for_it(
    monkeypatch: pytest.MonkeyPatch,
    retired_name: dict[str, object],
    tools: tuple[dict[str, object], ...],
    tool_choice: str | None,
    responses: bool,
):
    async def count(litellm_params: dict[str, object]) -> int:
        monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _single_deployment_router(litellm_params, {}))
        counted: Final = await count_request_tokens(
            request=TokenCountRequest(
                model="counted",
                messages=[{"role": "user", "content": "What is the weather in Paris?"}],
                tools=list(tools) or None,
                tool_choice=tool_choice if tools else None,
            ),
            responses_request={"model": "counted", "input": "What is the weather in Paris?"} if responses else None,
        )
        return counted.total_tokens

    api_base: Final = _NATIVE_RESPONSES_BASE[_XAI_GROK_4_3]

    assert await count({"api_base": api_base, **retired_name}) == await count(
        {"model": _XAI_GROK_4_3, "api_base": api_base}
    )


# xAI answers its retired grok-3 and grok-4 names with grok-4.3
# (https://docs.x.ai/developers/migration/may-15-retirement), and POST /v1/tokenize-text returned the same token ids for
# grok-4-1-fast-reasoning, grok-3 and grok-4.3 on 2026-12-23
@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize("retired_name", ["xai/grok-4-1-fast-reasoning", "xai/grok-3"])
@pytest.mark.parametrize("tools", [(), (_GET_WEATHER,), _THREE_TOOLS])
async def test_an_xai_deployment_on_a_retired_name_has_xai_tokenize_the_grok_4_3_prompt_under_its_own_name(
    monkeypatch: pytest.MonkeyPatch, retired_name: str, tools: tuple[dict[str, object], ...]
) -> None:
    monkeypatch.delenv("XAI_API_KEY", raising=False)

    async def count(model: str) -> tuple[JSONResponse | dict[str, JsonValue], bytes]:
        deployment: Final = {"model_name": "grok", "litellm_params": {"model": model, "api_key": "k"}}
        monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", Router(model_list=[deployment]))
        monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())
        monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
        request: Final = _json_request(
            {
                "model": "grok",
                "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
                **({"tools": list(tools)} if tools else {}),
            },
            "python-httpx/0.28.1",
        )
        with respx.mock:
            route: Final = respx.post("https://api.x.ai/v1/tokenize-text").mock(return_value=_xai_token_ids(7))
            response: Final = await anthropic_count_tokens(request, Response(), UserAPIKeyAuth())
        return response, route.calls.last.request.content

    retired_response, retired_sent = await count(retired_name)
    served_response, served_sent = await count(_XAI_GROK_4_3)

    assert retired_response == served_response
    assert json.loads(retired_sent) == {
        "text": json.loads(served_sent)["text"],
        "model": retired_name.removeprefix("xai/"),
    }


# usage.input_tokens that POST /v1/responses billed through Azure AI Foundry grok-4-1-fast-reasoning on 2026-10-29 for
# the input "What is the weather in Paris?" with these function tools, strict left unset or sent as false or null,
# the same on the .services.ai.azure.com and .openai.azure.com hosts, and on 2026-12-25 for the 15-property and nested
# tool sets
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tools", "strict", "billed_prompt_tokens"),
    [
        ((_GET_WEATHER,), {}, 159),
        ((_GET_WEATHER,), {"strict": False}, 155),
        ((_GET_WEATHER,), {"strict": None}, 155),
        (_THREE_TOOLS, {}, 257),
        (_get_weather_copies(5), {}, 345),
        (_get_weather_copies(10), {}, 575),
        (_get_weather_copies(10), {"strict": False}, 535),
        (_get_weather_copies(10), {"strict": None}, 535),
        ((_CREATE_TICKET,), {}, 473),
        ((_CREATE_TICKET,), {"strict": False}, 417),
        (_DEPLOYMENT_TOOLS, {}, 595),
        (_DEPLOYMENT_TOOLS, {"strict": False}, 514),
    ],
)
@pytest.mark.parametrize(
    ("litellm_params", "model_info"),
    [
        ({"model": _AZURE_GROK_4_1, "api_base": _NATIVE_RESPONSES_BASE[_AZURE_GROK_4_1]}, {}),
        (
            {"model": "azure/grok-4-1-fast-reasoning", "api_base": "https://unused.openai.azure.com/openai/v1"},
            {"base_model": _AZURE_GROK_4_1},
        ),
    ],
)
async def test_azure_responses_estimate_stays_at_or_just_over_the_billed_prompt_as_function_tools_are_added(
    monkeypatch: pytest.MonkeyPatch,
    tools: tuple[dict[str, object], ...],
    strict: dict[str, bool | None],
    billed_prompt_tokens: int,
    litellm_params: dict[str, object],
    model_info: dict[str, object],
):
    router: Final = _single_deployment_router(litellm_params, model_info)

    counted: Final = await _count_with_router(
        monkeypatch, router, tuple(_responses_function(tool, **strict) for tool in tools), responses=True
    )

    assert billed_prompt_tokens <= counted <= billed_prompt_tokens * 1.025


# usage.input_tokens that POST /v1/messages billed through Bedrock Mantle xai.grok-4.3 for the input "What is the weather
# in Paris?" with these tools, on 2026-11-17 for one to three tools and on 2026-12-28 for 10 and 30 copies of _EDIT_FILE.
# Mantle bills each tool as its name and description over its parameters as indented JSON, so one host-rendered tool
# framing keeps every tool count from one small tool to 30 nested ones within 5% of its bill
@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "tools", "billed_prompt_tokens"),
    [
        (_MANTLE_GROK_4_3, (_GET_WEATHER,), 114),
        (_MANTLE_GROK_4_3, _THREE_TOOLS, 256),
        (_MANTLE_GROK_4_3, (_FILL_FORM,), 424),
        (_MANTLE_GROK_4_3, _DEPLOYMENT_TOOLS, 789),
        (_MANTLE_GROK_4_3, _edit_file_copies(10), 3481),
        (_MANTLE_GROK_4_3, _edit_file_copies(30), 10341),
        ("bedrock_mantle/us-gov-west-1/xai.grok-4.3", _edit_file_copies(30), 10341),
    ],
)
async def test_mantle_grok_counts_tools_the_way_mantle_renders_them_within_five_percent_of_the_bill(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    tools: tuple[dict[str, object], ...],
    billed_prompt_tokens: int,
):
    router: Final = _single_deployment_router({"model": model, "api_base": "https://unused.invalid"}, {})

    counted: Final = await _count_with_router(monkeypatch, router, tools, responses=False)

    assert (
        abs(counted - billed_prompt_tokens) <= billed_prompt_tokens * _MOST_OFF_A_HOST_RENDERED_BILL
    ), f"{model} counted {counted} for a request billed {billed_prompt_tokens}"


# usage.input_tokens that POST /v1/responses billed through Perplexity xai/grok-4.3 and Azure AI Foundry
# grok-4-1-fast-non-reasoning for the input "What is the weather in Paris?" with these tools, on 2026-11-17 for one to
# three tools and on 2026-12-25 for 10 and 30 copies of _EDIT_FILE. Both hosts render each schema strict-normalized,
# so one host-rendered tool framing per host keeps every tool count from one small tool to 30 nested ones near its bill
@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "tools", "strict", "billed_prompt_tokens"),
    [
        (_PERPLEXITY_GROK_4_3, (_GET_WEATHER,), {}, 308),
        (_PERPLEXITY_GROK_4_3, _THREE_TOOLS, {}, 442),
        (_PERPLEXITY_GROK_4_3, (_FILL_FORM,), {}, 555),
        (_PERPLEXITY_GROK_4_3, _DEPLOYMENT_TOOLS, {}, 913),
        (_PERPLEXITY_GROK_4_3, _edit_file_copies(10), {}, 3218),
        (_PERPLEXITY_GROK_4_3, _edit_file_copies(10), {"strict": True}, 3218),
        (_PERPLEXITY_GROK_4_3, _edit_file_copies(10), {"strict": False}, 3018),
        (_PERPLEXITY_GROK_4_3, _edit_file_copies(30), {}, 9158),
        (_AZURE_GROK_4_1_NON_REASONING, (_GET_WEATHER,), {}, 178),
        (_AZURE_GROK_4_1_NON_REASONING, _THREE_TOOLS, {}, 276),
        (_AZURE_GROK_4_1_NON_REASONING, (_FILL_FORM,), {}, 371),
        (_AZURE_GROK_4_1_NON_REASONING, _DEPLOYMENT_TOOLS, {}, 614),
        (_AZURE_GROK_4_1_NON_REASONING, _edit_file_copies(10), {}, 2344),
        (_AZURE_GROK_4_1_NON_REASONING, _edit_file_copies(10), {"strict": False}, 2084),
        (_AZURE_GROK_4_1_NON_REASONING, _edit_file_copies(30), {}, 6764),
    ],
)
async def test_a_host_that_strict_normalizes_tool_schemas_counts_near_the_bill_at_any_tool_count(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    tools: tuple[dict[str, object], ...],
    strict: dict[str, bool],
    billed_prompt_tokens: int,
):
    router: Final = _single_deployment_router({"model": model, "api_base": _NATIVE_RESPONSES_BASE[model]}, {})

    counted: Final = await _count_with_router(
        monkeypatch, router, tuple(_responses_function(tool, **strict) for tool in tools), responses=True
    )

    assert (
        billed_prompt_tokens <= counted <= billed_prompt_tokens * _MOST_OVER_A_NORMALIZING_HOST_BILL
    ), f"{model} counted {counted} for a request billed {billed_prompt_tokens}"


def _ticket_function(parameters: Mapping[str, object] | None, **strict: bool) -> dict[str, object]:
    return {
        "type": "function",
        "name": "create_ticket",
        "description": "Create a support ticket",
        **({} if parameters is None else {"parameters": parameters}),
        **strict,
    }


_OPEN_OBJECT_IN_DEFINITIONS: Final = {
    "type": "object",
    "properties": {"meta": {"$ref": "#/$defs/Meta"}},
    "$defs": {"Meta": {"type": "object", "properties": {"k": {"type": "string"}}, "additionalProperties": True}},
}
_OPEN_OBJECT_IN_ANY_OF: Final = {
    "type": "object",
    "properties": {
        "query": {
            "anyOf": [
                {"type": "object", "properties": {"k": {"type": "string"}}, "additionalProperties": True},
                {"type": "null"},
            ]
        }
    },
}
_OPEN_NESTED_OBJECT: Final = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "meta": {"type": "object", "properties": {"source": {"type": "string"}}, "additionalProperties": True},
    },
}


# POST /v1/responses through Azure AI Foundry grok-4-1-fast-reasoning, grok-4-1-fast-non-reasoning and grok-4.3 billed
# each tool below with strict unset within 3 input tokens of the schema beside it sent with strict false on 2026-12-25
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("parameters", "billed_like"),
    [
        pytest.param(
            {"type": "object", "properties": {"title": {"type": "string"}, "rank": {"type": "integer"}}, "required": []},
            {
                "type": "object",
                "properties": {"title": {"type": "string"}, "rank": {"type": "integer"}},
                "required": ["title", "rank"],
                "additionalProperties": False,
            },
            id="optional-properties",
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {
                    "limits": {"type": "object", "properties": {"rpm": {"type": "integer"}}},
                    "fallbacks": {"type": "array", "items": {"type": "object", "properties": {"model": {"type": "string"}}}},
                },
            },
            {
                "type": "object",
                "properties": {
                    "limits": {
                        "type": "object",
                        "properties": {"rpm": {"type": "integer"}},
                        "required": ["rpm"],
                        "additionalProperties": False,
                    },
                    "fallbacks": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"model": {"type": "string"}},
                            "required": ["model"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["limits", "fallbacks"],
                "additionalProperties": False,
            },
            id="nested-objects",
        ),
        pytest.param(
            None,
            {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
            id="no-parameters",
        ),
        pytest.param(
            {"type": "object", "properties": {"link": {"type": "string", "format": "uri"}}},
            {"type": "object", "properties": {"link": {"type": "string", "format": "uri"}}},
            id="format-strict-mode-rejects",
        ),
        pytest.param(
            {"type": "object", "properties": {"title": {"type": "string"}}, "additionalProperties": True},
            {"type": "object", "properties": {"title": {"type": "string"}}, "additionalProperties": True},
            id="open-object",
        ),
        pytest.param(_OPEN_NESTED_OBJECT, _OPEN_NESTED_OBJECT, id="open-nested-object"),
        pytest.param(_OPEN_OBJECT_IN_DEFINITIONS, _OPEN_OBJECT_IN_DEFINITIONS, id="open-object-in-defs"),
        pytest.param(_OPEN_OBJECT_IN_ANY_OF, _OPEN_OBJECT_IN_ANY_OF, id="open-object-in-any-of"),
    ],
)
async def test_an_azure_responses_count_of_an_unset_strict_matches_strict_false_on_the_schema_azure_enforces(
    monkeypatch: pytest.MonkeyPatch,
    parameters: Mapping[str, object] | None,
    billed_like: Mapping[str, object],
):
    router: Final = _single_deployment_router(
        {"model": _AZURE_GROK_4_1, "api_base": _NATIVE_RESPONSES_BASE[_AZURE_GROK_4_1]}, {}
    )

    unset: Final = await _count_with_router(monkeypatch, router, (_ticket_function(parameters),), responses=True)

    assert unset == await _count_with_router(
        monkeypatch, router, (_ticket_function(billed_like, strict=False),), responses=True
    )


# usage.input_tokens that POST /v1/messages billed through Bedrock us.xai.grok-4.6, global.xai.grok-4.6 and
# moonshotai.kimi-k2.5 on 2026-12-08 for the input "What is the weather in Paris?" with these tools, the bills adding
# cache_read_input_tokens and cache_creation_input_tokens. Each host bills more hidden tokens per tool as the schema
# grows, so one flat tool framing per host lands from 0 to 26 tokens over these bills on grok-4.6 and 56 on Kimi K2.5
@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "responses", "tools", "billed_prompt_tokens", "most_over"),
    [
        (_BEDROCK_GROK_4_6, False, (_GET_WEATHER,), 124, 30),
        (_BEDROCK_GROK_4_6, False, _THREE_TOOLS, 246, 30),
        (_BEDROCK_GROK_4_6, False, (_FILL_FORM,), 371, 30),
        (_BEDROCK_GROK_4_6, False, _DEPLOYMENT_TOOLS, 626, 30),
        (_BEDROCK_GROK_4_6, False, _get_weather_copies(20), 1228, 30),
        (_BEDROCK_GROK_4_6, True, _THREE_TOOLS, 246, 30),
        (_BEDROCK_GLOBAL_GROK_4_6, False, (_GET_WEATHER,), 123, 30),
        (_BEDROCK_GLOBAL_GROK_4_6, False, _DEPLOYMENT_TOOLS, 619, 30),
        (_BEDROCK_GLOBAL_GROK_4_6, False, _get_weather_copies(20), 1208, 30),
        (_BEDROCK_KIMI_K2_5, False, (_GET_WEATHER,), 81, 60),
        (_BEDROCK_KIMI_K2_5, False, _THREE_TOOLS, 148, 60),
        (_BEDROCK_KIMI_K2_5, False, (_FILL_FORM,), 226, 60),
        (_BEDROCK_KIMI_K2_5, False, _DEPLOYMENT_TOOLS, 371, 60),
        (_BEDROCK_KIMI_K2_5, False, _get_weather_copies(20), 710, 60),
        (_BEDROCK_KIMI_K2_5, True, _THREE_TOOLS, 148, 60),
    ],
)
async def test_a_host_whose_tool_prompt_grows_with_the_schema_counts_at_or_a_bounded_amount_over_the_bill(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    responses: bool,
    tools: tuple[dict[str, object], ...],
    billed_prompt_tokens: int,
    most_over: int,
):
    router: Final = _single_deployment_router(
        {"model": model, "api_base": _NATIVE_RESPONSES_BASE.get(model, "https://unused.invalid")}, {}
    )
    sent_tools: Final = tuple(_responses_function(tool) for tool in tools) if responses else tools

    counted: Final = await _count_with_router(monkeypatch, router, sent_tools, responses)

    assert (
        billed_prompt_tokens <= counted <= billed_prompt_tokens + most_over
    ), f"{model} counted {counted} for a request billed {billed_prompt_tokens}"


_EARLIER_TURN_TOPICS: Final = (
    "the tallest mountain",
    "how bees make honey",
    "the speed of light",
    "why the sky is blue",
    "the largest ocean",
    "how tides work",
    "the boiling point of water",
    "who wrote Hamlet",
    "the capital of Japan",
    "how rainbows form",
    "the longest river",
    "what a black hole is",
)
_WEATHER_CITIES: Final = ("Paris", "Rome", "Oslo", "Lima", "Cairo", "Tokyo")
_WEATHER_TASK: Final = "What is the weather in Paris, Rome, Oslo, Lima, Cairo and Tokyo?"


def _earlier_pairs(count: int) -> tuple[dict[str, object], ...]:
    return (
        *itertools.chain.from_iterable(
            (
                {"role": "user", "content": f"Tell me one short fact about {topic}."},
                {"role": "assistant", "content": f"Here is a short fact about {topic}: it is well studied."},
            )
            for topic in _EARLIER_TURN_TOPICS[:count]
        ),
        {"role": "user", "content": "What is the weather in Paris?"},
    )


def _tool_use(index: int, city: str) -> dict[str, object]:
    return {"type": "tool_use", "id": f"toolu_{index}", "name": "get_weather", "input": {"city": city}}


def _tool_result(index: int, city: str) -> dict[str, object]:
    return {"type": "tool_result", "tool_use_id": f"toolu_{index}", "content": f"18C and sunny in {city}"}


def _anthropic_tool_round_trips(count: int, result_text: str | None = None) -> tuple[dict[str, object], ...]:
    note: Final = () if result_text is None else ({"type": "text", "text": result_text},)
    return (
        {"role": "user", "content": _WEATHER_TASK},
        *itertools.chain.from_iterable(
            (
                {"role": "assistant", "content": [_tool_use(index, city)]},
                {"role": "user", "content": [_tool_result(index, city), *note]},
            )
            for index, city in enumerate(_WEATHER_CITIES[:count])
        ),
    )


def _anthropic_parallel_tool_calls(count: int) -> tuple[dict[str, object], ...]:
    cities: Final = tuple(enumerate(_WEATHER_CITIES[:count]))
    return (
        {"role": "user", "content": _WEATHER_TASK},
        {"role": "assistant", "content": [_tool_use(index, city) for index, city in cities]},
        {"role": "user", "content": [_tool_result(index, city) for index, city in cities]},
    )


def _openai_function(tool: Mapping[str, object]) -> dict[str, object]:
    return {
        "type": "function",
        "function": {"name": tool["name"], "description": tool["description"], "parameters": tool["input_schema"]},
    }


def _openai_tool_call(index: int, city: str) -> dict[str, object]:
    return {
        "id": f"call_{index}",
        "type": "function",
        "function": {"name": "get_weather", "arguments": json.dumps({"city": city})},
    }


def _openai_tool_round_trips(count: int) -> tuple[dict[str, object], ...]:
    return (
        {"role": "user", "content": _WEATHER_TASK},
        *itertools.chain.from_iterable(
            (
                {"role": "assistant", "content": None, "tool_calls": [_openai_tool_call(index, city)]},
                {"role": "tool", "tool_call_id": f"call_{index}", "content": f"18C and sunny in {city}"},
            )
            for index, city in enumerate(_WEATHER_CITIES[:count])
        ),
    )


def _responses_tool_round_trips(count: int) -> tuple[dict[str, object], ...]:
    return (
        {"type": "message", "role": "user", "content": _WEATHER_TASK},
        *itertools.chain.from_iterable(
            (
                {
                    "type": "function_call",
                    "call_id": f"call_{index}",
                    "name": "get_weather",
                    "arguments": json.dumps({"city": city}),
                },
                {"type": "function_call_output", "call_id": f"call_{index}", "output": f"18C and sunny in {city}"},
            )
            for index, city in enumerate(_WEATHER_CITIES[:count])
        ),
    )


def _as_responses_input(messages: tuple[dict[str, object], ...]) -> tuple[dict[str, object], ...]:
    return tuple({"type": "message", **message} for message in messages)


async def _route_count(route: str, conversation: tuple[dict[str, object], ...], tools: bool) -> int:
    from litellm.proxy.response_api_endpoints.endpoints import responses_input_tokens

    match route:
        case "messages":
            body: Final = {"model": "counted", "messages": list(conversation), **({"tools": [_GET_WEATHER]} if tools else {})}
            counted: Final = await anthropic_count_tokens(
                _json_request(body, "python-httpx/0.28.1"), Response(), UserAPIKeyAuth()
            )
            assert isinstance(counted, dict)
            return counted["input_tokens"]
        case "utils":
            utils_counted: Final = await token_counter(
                request=TokenCountRequest(
                    model="counted",
                    messages=list(conversation),
                    tools=[_openai_function(_GET_WEATHER)] if tools else None,
                ),
                http_request=_json_request({}, "python-httpx/0.28.1"),
                fastapi_response=Response(),
                user_api_key_dict=UserAPIKeyAuth(),
            )
            return utils_counted.total_tokens
        case _:
            responses_body: Final = {
                "model": "counted",
                "input": list(conversation),
                **({"tools": [_responses_function(_GET_WEATHER)]} if tools else {}),
            }
            responses_counted: Final = await responses_input_tokens(
                request=_json_request(responses_body, "python-httpx/0.28.1"),
                fastapi_response=Response(),
                general_settings=MappingProxyType({}),
                token_counter=count_request_tokens,
                llm_router=litellm.proxy.proxy_server.llm_router,
                user_api_key_dict=UserAPIKeyAuth(),
                response_id_security=None,
                managed_files=None,
            )
            assert isinstance(responses_counted, dict)
            return responses_counted["input_tokens"]


# usage.input_tokens (plus cache_read_input_tokens on POST /v1/messages) that POST /v1/messages, POST
# /v1/chat/completions and POST /v1/responses billed on 2026-12-25 through Perplexity xai/grok-4.3 and Azure AI Foundry
# grok-4-1-fast-non-reasoning for these conversations, each with get_weather when it carries tool calls. Perplexity
# bills about 19 tokens for each user message past the first and Azure about 3 per earlier pair and 22 per tool call,
# which xAI's own grok-4.3 does not, so one flat framing per request falls further under the bill every turn. Azure's
# Responses tool requests already count over their bill by the growing tool preamble the test above bounds
@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "route", "conversation", "tools", "billed_prompt_tokens", "most_over"),
    [
        *(
            pytest.param(_PERPLEXITY_GROK_4_3, route, conversation, False, billed, 4, id=f"perplexity-{route}-{pairs}")
            for route, (pairs, conversation, billed) in itertools.product(
                ("messages", "utils"),
                ((1, _earlier_pairs(1), 270), (3, _earlier_pairs(3), 378), (6, _earlier_pairs(6), 538)),
            )
        ),
        pytest.param(_PERPLEXITY_GROK_4_3, "messages", _earlier_pairs(12), False, 862, 4, id="perplexity-messages-12"),
        pytest.param(
            _PERPLEXITY_GROK_4_3, "responses", _as_responses_input(_earlier_pairs(12)), False, 862, 4,
            id="perplexity-responses-12",
        ),
        *(
            pytest.param(
                _AZURE_GROK_4_1_NON_REASONING, route, conversation, False, billed, 4, id=f"azure-{route}-{pairs}"
            )
            for route, (pairs, conversation, billed) in itertools.product(
                ("messages", "utils"),
                ((1, _earlier_pairs(1), 211), (3, _earlier_pairs(3), 287), (12, _earlier_pairs(12), 627)),
            )
        ),
        pytest.param(
            _AZURE_GROK_4_1_NON_REASONING, "responses", _as_responses_input(_earlier_pairs(6)), False, 405, 4,
            id="azure-responses-6",
        ),
        pytest.param(
            _AZURE_GROK_4_1_NON_REASONING, "messages", _anthropic_tool_round_trips(1), True, 422, 10,
            id="azure-messages-1-tool-call",
        ),
        pytest.param(
            _AZURE_GROK_4_1_NON_REASONING, "messages", _anthropic_tool_round_trips(6), True, 640, 10,
            id="azure-messages-6-tool-calls",
        ),
        pytest.param(
            _AZURE_GROK_4_1_NON_REASONING, "messages", _anthropic_parallel_tool_calls(3), True, 495, 10,
            id="azure-messages-3-parallel-tool-calls",
        ),
        pytest.param(
            _AZURE_GROK_4_1_NON_REASONING, "messages", _anthropic_tool_round_trips(4, "Keep going."), True, 581, 10,
            id="azure-messages-tool-results-with-text",
        ),
        pytest.param(
            _AZURE_GROK_4_1_NON_REASONING, "utils", _openai_tool_round_trips(6), True, 640, 20,
            id="azure-utils-6-tool-calls",
        ),
        pytest.param(
            _AZURE_GROK_4_1_NON_REASONING, "responses", _responses_tool_round_trips(6), True, 449, 90,
            id="azure-responses-6-tool-calls",
        ),
    ],
)
async def test_a_multi_turn_conversation_counts_at_or_just_over_the_bill_on_a_host_that_frames_each_turn(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    route: str,
    conversation: tuple[dict[str, object], ...],
    tools: bool,
    billed_prompt_tokens: int,
    most_over: int,
):
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        _single_deployment_router({"model": model, "api_base": _NATIVE_RESPONSES_BASE[model]}, {}),
    )

    counted: Final = await _route_count(route, conversation, tools)

    assert (
        billed_prompt_tokens <= counted <= billed_prompt_tokens + most_over
    ), f"{model} counted {counted} on {route} for a conversation billed {billed_prompt_tokens}"


# usage.input_tokens that POST /v1/messages billed on 2026-12-25 through Perplexity xai/grok-4.3 for four get_weather
# round trips, with and without a text block after each tool result. Perplexity bills each such text turn about 3
# tokens more than its per-turn framing, so the second conversation counts a few tokens under its bill
@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("conversation", "billed_prompt_tokens"),
    [
        pytest.param(_anthropic_tool_round_trips(4), 404, id="tool-results-are-no-user-turn"),
        pytest.param(_anthropic_tool_round_trips(4, "Keep going."), 504, id="tool-results-with-text-are-user-turns"),
    ],
)
async def test_perplexity_tool_round_trips_count_within_two_percent_of_the_bill(
    monkeypatch: pytest.MonkeyPatch,
    conversation: tuple[dict[str, object], ...],
    billed_prompt_tokens: int,
):
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        _single_deployment_router(
            {"model": _PERPLEXITY_GROK_4_3, "api_base": _NATIVE_RESPONSES_BASE[_PERPLEXITY_GROK_4_3]}, {}
        ),
    )

    counted: Final = await _route_count("messages", conversation, True)

    assert (
        abs(counted - billed_prompt_tokens) <= billed_prompt_tokens * 0.02
    ), f"perplexity counted {counted} for four tool round trips billed {billed_prompt_tokens}"


async def _count_six_pairs_on_perplexity(monkeypatch: pytest.MonkeyPatch, model_info: dict[str, object]) -> int:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        _single_deployment_router(
            {"model": _PERPLEXITY_GROK_4_3, "api_base": _NATIVE_RESPONSES_BASE[_PERPLEXITY_GROK_4_3]}, model_info
        ),
    )
    return await _route_count("utils", _earlier_pairs(6), False)


@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
async def test_an_operator_flat_framing_turns_the_turn_framing_off_unless_the_operator_sets_it(
    monkeypatch: pytest.MonkeyPatch,
):
    flat_alone: Final = await _count_six_pairs_on_perplexity(monkeypatch, {"token_count_framing": 204})
    with_turns: Final = await _count_six_pairs_on_perplexity(
        monkeypatch, {"token_count_framing": 204, "token_count_user_turn_framing": 19}
    )

    assert with_turns - flat_alone == 6 * 19
    assert 538 <= with_turns <= 538 + _MAX_TOKENS_OVER_A_FLAT_HOST_BILL


@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [(), (_GET_WEATHER,), _THREE_TOOLS])
async def test_the_govcloud_mantle_grok_row_counts_like_the_commercial_row(
    monkeypatch: pytest.MonkeyPatch, tools: tuple[dict[str, object], ...]
):
    govcloud: Final = _single_deployment_router(
        {"model": "bedrock_mantle/us-gov-west-1/xai.grok-4.3", "api_base": "https://unused.invalid"}, {}
    )
    commercial: Final = _single_deployment_router({"model": _MANTLE_GROK_4_3, "api_base": "https://unused.invalid"}, {})

    assert await _count_with_router(monkeypatch, govcloud, tools, False) == await _count_with_router(
        monkeypatch, commercial, tools, False
    )


# usage.input_tokens plus cache_read_input_tokens that POST /v1/messages billed on 2026-12-08 for the user turn "What is
# the weather in Paris?", while Bedrock CountTokens answered 400 "The provided model doesn't support counting tokens."
@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "billed_prompt_tokens"),
    [(_BEDROCK_GLOBAL_GROK_4_6, 38), (_BEDROCK_KIMI_K2_5, 34), (_BEDROCK_DEEPSEEK_R1, 12)],
)
async def test_a_bedrock_model_count_tokens_refuses_counts_the_billed_prompt_locally(
    monkeypatch: pytest.MonkeyPatch, model: str, billed_prompt_tokens: int
):
    counter: Final = _ScriptedCounter({model.removeprefix("bedrock/"): _provider_reply(model, status_code=400)})
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(model_list=[{"model_name": "billed", "litellm_params": {"model": model}}]),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, sent: (counter, sent, "bedrock")
    )

    counted: Final = await count_request_tokens(
        request=TokenCountRequest(model="billed", messages=[{"role": "user", "content": "What is the weather in Paris?"}]),
        call_endpoint=True,
    )

    assert counted.count_source == "local_estimate"
    assert 0 <= counted.total_tokens - billed_prompt_tokens <= _MAX_TOKENS_OVER_A_FLAT_HOST_BILL


@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_id", "measured"),
    [
        ("xai.grok-4.6", _BEDROCK_GROK_4_6),
        ("moonshotai.kimi-k2.5", _BEDROCK_KIMI_K2_5),
        ("deepseek.r1-v1:0", _BEDROCK_DEEPSEEK_R1),
    ],
)
@pytest.mark.parametrize("tools", [(), (_GET_WEATHER,)])
async def test_every_bedrock_row_of_a_model_counts_like_the_row_it_was_measured_on(
    monkeypatch: pytest.MonkeyPatch, model_id: str, measured: str, tools: tuple[dict[str, object], ...]
):
    rows: Final = tuple(
        row if "/" in row else f"bedrock/converse/{row}" for row in litellm.model_cost if row.endswith(model_id)
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "_get_provider_token_counter",
        lambda deployment, sent: (_ScriptedCounter({sent: _provider_reply(sent, status_code=400)}), sent, "bedrock"),
    )

    async def count(model: str) -> int:
        monkeypatch.setattr(
            litellm.proxy.proxy_server,
            "llm_router",
            Router(model_list=[{"model_name": "counted", "litellm_params": {"model": model}}]),
        )
        counted: Final = await count_request_tokens(
            request=TokenCountRequest(
                model="counted",
                messages=[{"role": "user", "content": "What is the weather in Paris?"}],
                tools=list(tools) or None,
            ),
            call_endpoint=True,
        )
        return counted.total_tokens

    expected: Final = await count(measured)
    counted: Final = {row: await count(row) for row in rows}

    assert len(rows) > 1
    assert counted == dict.fromkeys(rows, expected)


# POST /v1/responses billed the same usage.input_tokens with strict unset and false on 2026-10-29, 283 for one tool
# through xAI grok-4.3
@pytest.mark.asyncio
async def test_a_responses_host_that_bills_an_unset_strict_like_false_counts_them_alike(
    monkeypatch: pytest.MonkeyPatch,
):
    router: Final = _single_deployment_router(
        {"model": _XAI_GROK_4_3, "api_base": _NATIVE_RESPONSES_BASE[_XAI_GROK_4_3]}, {}
    )

    unset: Final = await _count_with_router(monkeypatch, router, (_responses_function(_GET_WEATHER),), responses=True)

    assert unset == await _count_with_router(
        monkeypatch, router, (_responses_function(_GET_WEATHER, strict=False),), responses=True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("built_in_tool", "responses"),
    [({"type": "web_search"}, True), ({"type": "web_search_20250305", "name": "web_search"}, False)],
)
async def test_a_request_whose_only_tools_are_built_in_counts_like_one_without_tools(
    monkeypatch: pytest.MonkeyPatch, built_in_tool: dict[str, object], responses: bool
):
    router: Final = _single_deployment_router(
        {"model": _AZURE_GROK_4_1, "api_base": _NATIVE_RESPONSES_BASE[_AZURE_GROK_4_1]}, {}
    )

    assert await _count_with_router(monkeypatch, router, (built_in_tool,), responses) == await _count_with_router(
        monkeypatch, router, (), responses
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("tools", [(), (_GET_WEATHER,), _THREE_TOOLS])
async def test_a_responses_count_the_proxy_bridges_to_chat_completions_frames_like_the_chat_count(
    monkeypatch: pytest.MonkeyPatch, tools: tuple[dict[str, object], ...]
):
    bridged: Final = _single_deployment_router(
        {"model": _AZURE_GROK_4_1, "api_base": "https://unused.cognitiveservices.azure.com/models"}, {}
    )
    native: Final = _single_deployment_router(
        {"model": _AZURE_GROK_4_1, "api_base": _NATIVE_RESPONSES_BASE[_AZURE_GROK_4_1]}, {}
    )
    chat_count: Final = await _count_with_router(monkeypatch, bridged, tools, responses=False)

    assert await _count_with_router(monkeypatch, bridged, tools, responses=True) == chat_count
    assert await _count_with_router(monkeypatch, native, tools, responses=True) != chat_count


@pytest.mark.asyncio
@pytest.mark.parametrize("from_router_defaults", [False, True])
async def test_a_responses_count_that_asks_for_the_chat_completions_bridge_frames_like_the_chat_count(
    monkeypatch: pytest.MonkeyPatch, from_router_defaults: bool
):
    router: Final = Router(
        model_list=[
            {
                "model_name": "counted",
                "litellm_params": {
                    "api_key": "unused",
                    "model": _AZURE_GROK_4_1,
                    "api_base": _NATIVE_RESPONSES_BASE[_AZURE_GROK_4_1],
                },
                "model_info": {},
            }
        ],
        default_litellm_params={"use_chat_completions_api": True} if from_router_defaults else None,
    )
    chat_count: Final = await _count_with_router(monkeypatch, router, (_GET_WEATHER,), responses=False)

    counted: Final = await count_request_tokens(
        request=TokenCountRequest(
            model="counted",
            messages=[{"role": "user", "content": "What is the weather in Paris?"}],
            tools=[_GET_WEATHER],
        ),
        responses_request={
            "model": "counted",
            "input": "What is the weather in Paris?",
            **({} if from_router_defaults else {"use_chat_completions_api": True}),
        },
    )

    assert counted.total_tokens == chat_count


@pytest.mark.asyncio
async def test_a_responses_count_frames_for_the_api_base_router_defaults_send_inference_to(
    monkeypatch: pytest.MonkeyPatch,
):
    router: Final = Router(
        model_list=[
            {
                "model_name": "counted",
                "litellm_params": {
                    "api_key": "unused",
                    "model": _AZURE_GROK_4_1,
                    "api_base": _NATIVE_RESPONSES_BASE[_AZURE_GROK_4_1],
                },
                "model_info": {},
            }
        ],
        default_litellm_params={"api_base": "https://unused.cognitiveservices.azure.com/models"},
    )
    chat_count: Final = await _count_with_router(monkeypatch, router, (_GET_WEATHER,), responses=False)

    assert await _count_with_router(monkeypatch, router, (_GET_WEATHER,), responses=True) == chat_count


@pytest.mark.asyncio
@pytest.mark.parametrize("use_chat_completions_api", ["maybe", {"a": 1}])
async def test_a_responses_count_with_a_malformed_bridge_flag_reads_it_the_way_the_responses_route_does(
    monkeypatch: pytest.MonkeyPatch, use_chat_completions_api: object
):
    router: Final = _single_deployment_router(
        {"model": _AZURE_GROK_4_1, "api_base": _NATIVE_RESPONSES_BASE[_AZURE_GROK_4_1]}, {}
    )
    chat_count: Final = await _count_with_router(monkeypatch, router, (_GET_WEATHER,), responses=False)

    counted: Final = await count_request_tokens(
        request=TokenCountRequest(
            model="counted",
            messages=[{"role": "user", "content": "What is the weather in Paris?"}],
            tools=[_GET_WEATHER],
        ),
        responses_request={
            "model": "counted",
            "input": "What is the weather in Paris?",
            "use_chat_completions_api": use_chat_completions_api,
        },
    )

    assert counted.total_tokens == chat_count


@pytest.mark.asyncio
async def test_an_azure_responses_count_leaves_strict_unset_for_templates_not_measured_there(
    monkeypatch: pytest.MonkeyPatch,
):
    router: Final = _single_deployment_router(
        {"model": "azure_ai/deepseek-v4.1-flash", "api_base": "https://unused.services.ai.azure.com/models"}, {}
    )

    async def counted(**strict: bool) -> int:
        return await _count_with_router(monkeypatch, router, (_responses_function(_GET_WEATHER, **strict),), True)

    assert await counted() < await counted(strict=True)


_AZURE_FOUNDRY_BASE: Final = "https://unused.services.ai.azure.com/models"
_OPEN_EDIT_SCHEMA: Final = {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
        "options": {"type": "object", "properties": {"force": {"type": "boolean"}}},
        "edits": {"type": "array", "items": {"type": "object", "properties": {"old": {"type": "string"}}}},
    },
    "required": ["path"],
}
_NORMALIZED_EDIT_SCHEMA: Final = {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
        "options": {
            "type": "object",
            "properties": {"force": {"type": "boolean"}},
            "required": ["force"],
            "additionalProperties": False,
        },
        "edits": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"old": {"type": "string"}},
                "required": ["old"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["path", "options", "edits"],
    "additionalProperties": False,
}
_CLOSED_EDIT_SCHEMA: Final = {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
        "options": {"type": "object", "properties": {"force": {"type": "boolean"}}, "additionalProperties": False},
        "edits": {
            "type": "array",
            "items": {"type": "object", "properties": {"old": {"type": "string"}}, "additionalProperties": False},
        },
    },
    "required": ["path"],
    "additionalProperties": False,
}


def _edit_file_tool(
    request_format: str, schema: Mapping[str, object], strict: Mapping[str, bool | None]
) -> Mapping[str, object]:
    function: Final = {"name": "edit_file", "description": "Edit a file", "parameters": schema, **strict}
    match request_format:
        case "chat":
            return {"type": "function", "function": function}
        case "messages":
            return {"name": "edit_file", "description": "Edit a file", "input_schema": schema, **strict}
        case _:
            return {"type": "function", **function}


@dataclass(frozen=True, slots=True)
class _CountedDeployment:
    model: str
    api_base: str
    model_info: Mapping[str, object] = MappingProxyType({})


async def _deployment_count(
    monkeypatch: pytest.MonkeyPatch,
    deployment: _CountedDeployment,
    request_format: str,
    tools: Sequence[Mapping[str, object]],
) -> int:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        _single_deployment_router(
            {"model": deployment.model, "api_base": deployment.api_base}, dict(deployment.model_info)
        ),
    )
    counted: Final = await count_request_tokens(
        request=TokenCountRequest(
            model="counted",
            messages=[{"role": "user", "content": "What is the weather in Paris?"}],
            tools=[dict(tool) for tool in tools] or None,
        ),
        responses_request=(
            {"model": "counted", "input": "What is the weather in Paris?"} if request_format == "responses" else None
        ),
        messages_format="anthropic" if request_format == "messages" else "openai",
    )
    return counted.total_tokens


async def _edit_file_count(
    monkeypatch: pytest.MonkeyPatch,
    deployment: _CountedDeployment,
    request_format: str,
    schema: Mapping[str, object],
    strict: Mapping[str, bool | None],
) -> int:
    return await _deployment_count(
        monkeypatch, deployment, request_format, (_edit_file_tool(request_format, schema, strict),)
    )


_PERPLEXITY_GROK: Final = _CountedDeployment(_PERPLEXITY_GROK_4_3, "https://unused.invalid")
_AZURE_FOUNDRY_GROK: Final = _CountedDeployment(_AZURE_GROK_4_1, _AZURE_FOUNDRY_BASE)
_AZURE_FOUNDRY_GROK_NON_REASONING: Final = _CountedDeployment(_AZURE_GROK_4_1_NON_REASONING, _AZURE_FOUNDRY_BASE)
_AZURE_FOUNDRY_GROK_ON_RESPONSES: Final = replace(
    _AZURE_FOUNDRY_GROK, model_info=MappingProxyType({"mode": "responses"})
)
_XAI_GROK: Final = _CountedDeployment(_XAI_GROK_4_3, "https://unused.invalid")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment", "request_format", "strict"),
    [
        (_PERPLEXITY_GROK, "responses", {}),
        (_PERPLEXITY_GROK, "responses", {"strict": True}),
        (_PERPLEXITY_GROK, "responses", {"strict": None}),
        (_PERPLEXITY_GROK, "chat", {}),
        (_PERPLEXITY_GROK, "chat", {"strict": True}),
        (_PERPLEXITY_GROK, "chat", {"strict": None}),
        (_PERPLEXITY_GROK, "messages", {}),
        (_PERPLEXITY_GROK, "messages", {"strict": True}),
        (_CountedDeployment("perplexity/xai/grok-4.6", "https://unused.invalid"), "chat", {}),
        (_CountedDeployment("perplexity/xai/grok-4-1-fast-non-reasoning", "https://unused.invalid"), "responses", {}),
    ],
)
async def test_a_perplexity_grok_tool_counts_with_every_property_required_and_every_object_closed_on_every_route(
    monkeypatch: pytest.MonkeyPatch,
    deployment: _CountedDeployment,
    request_format: str,
    strict: Mapping[str, bool | None],
):
    sent: Final = await _edit_file_count(monkeypatch, deployment, request_format, _OPEN_EDIT_SCHEMA, strict)

    assert sent == await _edit_file_count(monkeypatch, deployment, request_format, _NORMALIZED_EDIT_SCHEMA, {})


@pytest.mark.asyncio
@pytest.mark.parametrize("request_format", ["responses", "chat", "messages"])
async def test_a_false_strict_on_perplexity_grok_counts_every_object_closed_with_its_required_kept(
    monkeypatch: pytest.MonkeyPatch, request_format: str
):
    no_strict: Final = {"strict": False}

    sent: Final = await _edit_file_count(monkeypatch, _PERPLEXITY_GROK, request_format, _OPEN_EDIT_SCHEMA, no_strict)

    assert sent == await _edit_file_count(
        monkeypatch, _PERPLEXITY_GROK, request_format, _CLOSED_EDIT_SCHEMA, no_strict
    )
    assert sent < await _edit_file_count(
        monkeypatch, _PERPLEXITY_GROK, request_format, _NORMALIZED_EDIT_SCHEMA, no_strict
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment", "request_format", "strict"),
    [
        (_XAI_GROK, "responses", {}),
        (_XAI_GROK, "chat", {}),
        (_XAI_GROK, "messages", {}),
        (_CountedDeployment(_VERTEX_GROK_4_3, "https://unused.invalid"), "responses", {}),
        (_AZURE_FOUNDRY_GROK, "chat", {}),
        (_AZURE_FOUNDRY_GROK, "chat", {"strict": True}),
        (_AZURE_FOUNDRY_GROK, "messages", {}),
        (_AZURE_FOUNDRY_GROK_NON_REASONING, "chat", {}),
        (_AZURE_FOUNDRY_GROK_ON_RESPONSES, "chat", {}),
        (_AZURE_FOUNDRY_GROK_ON_RESPONSES, "chat", {"strict": True}),
        (_AZURE_FOUNDRY_GROK, "responses", {"strict": False}),
    ],
)
async def test_a_grok_tool_counts_its_schema_as_sent_where_no_responses_host_normalizes_it(
    monkeypatch: pytest.MonkeyPatch,
    deployment: _CountedDeployment,
    request_format: str,
    strict: Mapping[str, bool | None],
):
    sent: Final = await _edit_file_count(monkeypatch, deployment, request_format, _OPEN_EDIT_SCHEMA, strict)

    assert sent < await _edit_file_count(monkeypatch, deployment, request_format, _NORMALIZED_EDIT_SCHEMA, strict)


_HOSTED_WEB_SEARCH: Final = {"type": "web_search"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment", "request_format", "carries_edit_file", "host_renders"),
    [
        (_PERPLEXITY_GROK, "responses", True, True),
        (_PERPLEXITY_GROK, "chat", True, True),
        (_PERPLEXITY_GROK, "messages", True, True),
        (_AZURE_FOUNDRY_GROK_NON_REASONING, "responses", True, True),
        (_PERPLEXITY_GROK, "responses", False, False),
        (_PERPLEXITY_GROK, "chat", False, False),
        (_AZURE_FOUNDRY_GROK_NON_REASONING, "responses", False, False),
        (_AZURE_FOUNDRY_GROK_NON_REASONING, "chat", True, False),
        (_AZURE_FOUNDRY_GROK_ON_RESPONSES, "chat", True, False),
        (_XAI_GROK, "responses", True, False),
        (_XAI_GROK, "chat", True, False),
    ],
)
async def test_the_host_rendered_tool_framing_counts_only_where_the_host_renders_the_function_tools_sent(
    monkeypatch: pytest.MonkeyPatch,
    deployment: _CountedDeployment,
    request_format: str,
    carries_edit_file: bool,
    host_renders: bool,
):
    tools: Final = (
        (_edit_file_tool(request_format, _OPEN_EDIT_SCHEMA, {}),)
        if carries_edit_file
        else (() if request_format == "chat" else (_HOSTED_WEB_SEARCH,))
    )

    async def counted(host_rendered_tool_framing: int) -> int:
        framed: Final = replace(
            deployment,
            model_info=MappingProxyType(
                {**deployment.model_info, "token_count_host_rendered_tool_framing": host_rendered_tool_framing}
            ),
        )
        return await _deployment_count(monkeypatch, framed, request_format, tools)

    assert await counted(1000) - await counted(0) == (1000 if host_renders else 0)


@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment", "request_format", "framing_key"),
    [
        (_PERPLEXITY_GROK, "responses", "token_count_tool_framing"),
        (_PERPLEXITY_GROK, "chat", "token_count_tool_framing"),
        (_PERPLEXITY_GROK, "chat", "token_count_framing"),
        (_AZURE_FOUNDRY_GROK_NON_REASONING, "responses", "token_count_responses_tool_framing"),
        (_AZURE_FOUNDRY_GROK_NON_REASONING, "responses", "token_count_responses_framing"),
    ],
)
async def test_an_operator_framing_key_counts_in_place_of_the_cost_map_host_rendered_tool_framing(
    monkeypatch: pytest.MonkeyPatch, deployment: _CountedDeployment, request_format: str, framing_key: str
):
    async def counted(framing: int) -> int:
        configured: Final = replace(deployment, model_info=MappingProxyType({framing_key: framing}))
        return await _edit_file_count(monkeypatch, configured, request_format, _OPEN_EDIT_SCHEMA, {})

    assert await counted(1000) - await counted(0) == 1000


_KIMI_WEATHER: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


def _byte_level_kimi_k3(path: Path) -> KimiK3TokenizerSource:
    path.write_bytes(b"\n".join(base64.b64encode(bytes((value,))) + b" %d" % value for value in range(256)))
    return KimiK3TokenizerSource(ranks_path=lambda: str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def _available_kimi_k3(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tiktoken.Encoding:
    source: Final = _byte_level_kimi_k3(tmp_path / "tiktoken.model")
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_KIMI_K3_ENCODINGS", KimiK3Encodings(source=source, retry_after_seconds=60)
    )
    encoding: Final = load_kimi_k3_encoding(source)
    assert encoding is not None
    return encoding


def _shipped_kimi_k3_framing() -> int:
    framing: Final = cost_map_entry("bedrock/us.moonshotai.kimi-k3")["token_count_framing"]
    assert isinstance(framing, int)
    return framing


@pytest.mark.asyncio
@pytest.mark.parametrize("as_blocks", [False, True])
@pytest.mark.parametrize(
    "model", ["azure/responses/gpt-6.2-sol", "bedrock_mantle/openai.gpt-6.2-sol", "openai/gpt-6.2-sol"]
)
async def test_bridged_messages_local_count_ignores_leading_claude_code_billing_header(
    monkeypatch: pytest.MonkeyPatch, as_blocks: bool, model: str
) -> None:
    router: Final = _single_deployment_router({"model": model}, {})
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    billing: Final = "x-anthropic-billing-header: cc_version=2.1.263.abc; cc_entrypoint=cli; cch=781fd;"
    system: Final = [{"type": "text", "text": "Be concise."}] if as_blocks else "Be concise."
    with_billing: Final = (
        [{"type": "text", "text": billing}, *system] if isinstance(system, list) else billing + "\n" + system
    )
    request: Final = TokenCountRequest(model="counted", messages=[{"role": "user", "content": "Hello"}], system=system)

    baseline: Final = await count_request_tokens(request=request, messages_format="anthropic")
    counted: Final = await count_request_tokens(
        request=request.model_copy(update={"system": with_billing}), messages_format="anthropic"
    )

    assert counted.total_tokens == baseline.total_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_fallback", [False, True])
@pytest.mark.parametrize("with_edits", [False, True])
@pytest.mark.parametrize("as_blocks", [False, True])
async def test_provider_count_removes_only_the_first_adjacent_billing_block(
    monkeypatch: pytest.MonkeyPatch, chat_fallback: bool, with_edits: bool, as_blocks: bool
) -> None:
    monkeypatch.setattr(litellm, "use_chat_completions_url_for_anthropic_messages", chat_fallback)
    router: Final = _single_deployment_router(
        {"model": "openai/gpt-6.2-sol", "api_key": "test-key", "store": False}, {}
    )
    billing_a: Final = "x-anthropic-billing-header: cc_version=2; cc_entrypoint=cli; cch=A;"
    billing_b: Final = "x-anthropic-billing-header: cc_version=2; cc_entrypoint=cli; cch=B;"
    bodies: Final[list[dict[str, object]]] = []  # mutable-ok: records the HTTP peer's input

    def peer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 47}, request=request)

    with patch.object(
        openai_count_tokens_http,
        "get_async_httpx_client",
        return_value=AsyncHTTPHandler(transport=httpx.MockTransport(peer)),
    ):
        assert (
            await _input_tokens(
                router,
                {
                    "model": "counted",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "system": [
                        {"type": "text", "text": billing_a},
                        {"type": "text", "text": billing_b},
                        {"type": "text", "text": "Be concise."},
                    ]
                    if as_blocks
                    else billing_a + "\n" + billing_b + "\nBe concise.",
                    **({"context_management": _CLEAR_TOOL_USES} if with_edits else {}),
                },
            )
            == 47
        )

    assert bodies[0]["input"] == [
        {
            "type": "message",
            "role": "developer",
            "content": [{"type": "input_text", "text": billing_b}, {"type": "input_text", "text": "Be concise."}]
            if as_blocks
            else [{"type": "input_text", "text": billing_b + "\nBe concise."}],
        },
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hello"}]},
    ]


@pytest.mark.parametrize("as_blocks", [False, True])
def test_generation_keeps_the_second_adjacent_billing_block(as_blocks: bool) -> None:
    billing_a: Final = "x-anthropic-billing-header: cc_version=2; cc_entrypoint=cli; cch=A;"
    billing_b: Final = "x-anthropic-billing-header: cc_version=2; cc_entrypoint=cli; cch=B;"
    request: Final[AnthropicMessagesRequest] = {
        "model": "openai/gpt-6.2-sol",
        "max_tokens": 32,
        "messages": [{"role": "user", "content": "Hello"}],
        "system": [
            {"type": "text", "text": billing_a},
            {"type": "text", "text": billing_b},
            {"type": "text", "text": "Be concise."},
        ]
        if as_blocks
        else billing_a + "\n" + billing_b + "\nBe concise.",
    }
    chat, _ = LiteLLMAnthropicMessagesAdapter().translate_anthropic_to_openai(request)
    responses: Final = LiteLLMAnthropicToResponsesAPIAdapter().translate_request(request)
    assert chat["messages"][0] == {
        "role": "system",
        "content": [{"type": "text", "text": billing_b}, {"type": "text", "text": "Be concise."}]
        if as_blocks
        else billing_b + "\nBe concise.",
    }
    assert responses["input"][0] == {
        "type": "message",
        "role": "developer",
        "content": [{"type": "input_text", "text": billing_b}, {"type": "input_text", "text": "Be concise."}]
        if as_blocks
        else [{"type": "input_text", "text": billing_b + "\nBe concise."}],
    }


@pytest.mark.asyncio
async def test_bedrock_kimi_k3_is_counted_with_its_tokenizer_plus_the_shipped_framing_in_both_request_formats(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _framed_kimi(monkeypatch)
    encoding: Final = _available_kimi_k3(monkeypatch, tmp_path)
    question: Final = {"role": "user", "content": "Weather in Paris?"}
    openai_messages: Final = [
        {"role": "system", "content": "Be terse."},
        question,
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "Sun"},
    ]

    openai: Final = await count_request_tokens(
        request=TokenCountRequest(model="kimi", messages=openai_messages, tools=[_KIMI_WEATHER]), call_endpoint=True
    )
    anthropic: Final = await count_request_tokens(
        request=TokenCountRequest(
            model="kimi",
            system="Be terse.",
            messages=[
                question,
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "c1", "name": "get_weather", "input": {"city": "Paris"}}],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "Sun"}]},
            ],
            tools=[
                {
                    "name": "get_weather",
                    "description": "Get the weather",
                    "input_schema": _KIMI_WEATHER["function"]["parameters"],
                }
            ],
        ),
        call_endpoint=True,
        messages_format="anthropic",
    )
    exact: Final = kimi_k3_tokens(encoding, "us.moonshotai.kimi-k3", openai_messages, [_KIMI_WEATHER])

    assert exact is not None
    assert (openai.total_tokens, openai.tokenizer_type, openai.count_source) == (
        exact + _shipped_kimi_k3_framing(),
        "huggingface_tokenizer",
        "local_estimate",
    )
    assert (anthropic.total_tokens, anthropic.tokenizer_type) == (openai.total_tokens, "huggingface_tokenizer")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("messages_format", "tools", "forced", "unforced"),
    [
        pytest.param(
            "openai", [_KIMI_WEATHER], {"type": "function", "function": {"name": "get_weather"}}, "auto", id="openai"
        ),
        pytest.param(
            "anthropic",
            [
                {
                    "name": "get_weather",
                    "description": "Get the weather",
                    "input_schema": _KIMI_WEATHER["function"]["parameters"],
                }
            ],
            {"type": "tool", "name": "get_weather"},
            {"type": "auto"},
            id="anthropic",
        ),
    ],
)
@pytest.mark.parametrize("drops_tool_choice", [False, True])
async def test_bedrock_kimi_k3_count_adds_the_template_message_of_a_forced_tool_choice_inference_sends(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    messages_format: TokenCountMessagesFormat,
    tools: list[dict[str, object]],
    forced: dict[str, object],
    unforced: str | dict[str, object],
    drops_tool_choice: bool,
):
    _framed_kimi(monkeypatch)
    if drops_tool_choice:
        monkeypatch.setattr(
            litellm.proxy.proxy_server,
            "llm_router",
            Router(
                model_list=[
                    {
                        "model_name": "kimi",
                        "litellm_params": {
                            "model": "bedrock/us.moonshotai.kimi-k3",
                            "additional_drop_params": ["tool_choice"],
                        },
                    }
                ]
            ),
        )
    encoding: Final = _available_kimi_k3(monkeypatch, tmp_path)
    question: Final = [{"role": "user", "content": "Weather in Paris?"}]

    async def count(tool_choice: str | dict[str, object] | None) -> int:
        counted: Final = await count_request_tokens(
            request=TokenCountRequest(model="kimi", messages=question, tools=tools, tool_choice=tool_choice),
            call_endpoint=True,
            messages_format=messages_format,
        )
        assert counted.tokenizer_type == "huggingface_tokenizer"
        return counted.total_tokens

    plain: Final = kimi_k3_tokens(encoding, "us.moonshotai.kimi-k3", question, [_KIMI_WEATHER])
    required: Final = kimi_k3_tokens(encoding, "us.moonshotai.kimi-k3", question, [_KIMI_WEATHER], "required")
    unset: Final = await count(None)

    assert plain is not None and required is not None and required > plain
    assert (await count(unforced), await count(forced)) == (
        unset,
        unset if drops_tool_choice else unset + required - plain,
    )


@pytest.mark.asyncio
async def test_bedrock_kimi_k3_deployment_with_a_custom_tokenizer_keeps_counting_with_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _framed_kimi_with_custom_tokenizer(monkeypatch, "lit-tests/kimi-custom-tokenizer")
    _available_kimi_k3(monkeypatch, tmp_path)
    custom: Final = litellm.utils.select_tokenizer(model="gpt-5.4-mini")
    monkeypatch.setattr(litellm.utils, "select_tokenizer", lambda model, custom_tokenizer=None: custom)
    messages: Final = [{"role": "user", "content": "What is new?"}]

    counted: Final = await count_request_tokens(
        request=TokenCountRequest(model="kimi", messages=messages), call_endpoint=True
    )

    assert counted.total_tokens == (
        litellm.token_counter(model=counted.model_used, messages=messages, custom_tokenizer=custom)
        + kimi_k3_template_tokens(len(messages), False)
        + _shipped_kimi_k3_framing()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("messages", "tools", "template_tokens"),
    [
        pytest.param([{"role": "user", "content": "What is new?"}], None, 14, id="one_message"),
        pytest.param(
            [
                {"role": "system", "content": "Be terse."},
                {"role": "user", "content": "Weather in Paris?"},
                {"role": "assistant", "content": "Sunny."},
                {"role": "user", "content": "And Oslo?"},
            ],
            [_KIMI_WEATHER],
            14 + 3 * 13 + 40,
            id="turns_and_tools",
        ),
    ],
)
async def test_bedrock_kimi_k3_without_its_tokenizer_adds_the_template_offsets_to_the_local_estimate(
    monkeypatch: pytest.MonkeyPatch,
    messages: list[dict[str, object]],
    tools: list[dict[str, object]] | None,
    template_tokens: int,
):
    _framed_kimi(monkeypatch)

    counted: Final = await count_request_tokens(
        request=TokenCountRequest(model="kimi", messages=messages, tools=tools), call_endpoint=True
    )
    estimate: Final = litellm.token_counter(
        model=counted.model_used,
        messages=messages,
        tools=tools,
        custom_tokenizer=litellm.utils.select_tokenizer(model=counted.model_used),
    )

    assert counted.total_tokens == estimate + template_tokens + _shipped_kimi_k3_framing()


@pytest.mark.asyncio
async def test_slow_cost_map_lookup_does_not_stall_other_requests_on_the_worker(monkeypatch: pytest.MonkeyPatch):
    real_get_model_info: Final = litellm.get_model_info
    lookup_started: Final = threading.Event()
    other_request_ran: Final = threading.Event()
    released_by_the_other_request: Final[list[bool]] = []

    def slow_get_model_info(model: str, *args: object, **kwargs: object):
        if model == "slow-lookup-model":
            lookup_started.set()
            released_by_the_other_request.append(other_request_ran.wait(5))
        return real_get_model_info(model, *args, **kwargs)

    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", None)
    monkeypatch.setattr(litellm, "get_model_info", slow_get_model_info)
    counting: Final = asyncio.create_task(
        count_request_tokens(
            request=TokenCountRequest(model="slow-lookup-model", messages=[{"role": "user", "content": "hi"}])
        )
    )
    assert await asyncio.to_thread(lookup_started.wait, 5)
    other_request_ran.set()
    await counting

    assert set(released_by_the_other_request) == {True}


@pytest.mark.asyncio
async def test_uncountable_model_keeps_the_provider_error_when_local_counting_is_disabled(
    monkeypatch: pytest.MonkeyPatch,
):
    counter: Final = _ScriptedCounter({"us.moonshotai.kimi-k3": _provider_reply("kimi", status_code=400)})
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "kimi",
                    "litellm_params": {"model": "bedrock/us.moonshotai.kimi-k3"},
                    "model_info": {"token_count_framing": 78},
                }
            ]
        ),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )
    monkeypatch.setattr(litellm, "disable_token_counter", True)

    with pytest.raises(ProxyException) as raised:
        await count_request_tokens(
            request=TokenCountRequest(model="kimi", messages=[{"role": "user", "content": "hi"}]), call_endpoint=True
        )

    assert raised.value.code == "400"
    assert "scripted 400 for kimi" in raised.value.message


@pytest.mark.parametrize(
    ("model_info", "counted_with"),
    [
        ({}, ("bedrock_mantle/us.anthropic.claude-opus-5-5", "us-east-1", 447)),
        (
            {"token_count_model": {"model": "us.anthropic.claude-opus-5-5", "region": "ap-southeast-4"}},
            ("us.anthropic.claude-opus-5-5", "ap-southeast-4", 447),
        ),
        ({"token_count_model": {}}, ("us.anthropic.claude-sonnet-5-5", "us-west-2", 300)),
    ],
)
@pytest.mark.asyncio
async def test_configured_token_count_model_overrides_the_shipped_one_and_an_empty_one_counts_the_model_itself(
    monkeypatch: pytest.MonkeyPatch, model_info: dict[str, object], counted_with: tuple[str, str, int]
):
    counter: Final = _ScriptedCounter(
        {
            "us.anthropic.claude-sonnet-5-5": _provider_reply("sonnet", total_tokens=300),
            "us.anthropic.claude-opus-5-5": _provider_reply("opus", total_tokens=447),
            "bedrock_mantle/us.anthropic.claude-opus-5-5": _provider_reply("opus", total_tokens=447),
        }
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "sonnet",
                    "litellm_params": {
                        "model": "bedrock/us.anthropic.claude-sonnet-5-5",
                        "aws_region_name": "us-west-2",
                    },
                    "model_info": model_info,
                }
            ]
        ),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )

    counted: Final = await count_request_tokens(
        request=TokenCountRequest(model="sonnet", messages=[{"role": "user", "content": "hi"}]), call_endpoint=True
    )

    assert (counter.calls[0][0], counter.regions[0], counted.total_tokens) == counted_with
    assert len(counter.calls) == 1


@pytest.mark.parametrize(
    ("aws_region_name", "counted_in"),
    [("eu-central-1", "eu-central-1"), ("us-west-2", "us-east-1")],
)
@pytest.mark.asyncio
async def test_shipped_token_count_model_keeps_the_prompt_in_the_deployment_geography(
    monkeypatch: pytest.MonkeyPatch, aws_region_name: str, counted_in: str
):
    counter: Final = _ScriptedCounter(
        {"bedrock_mantle/anthropic.claude-opus-5-5": _provider_reply("opus", total_tokens=447)}
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "sonnet",
                    "litellm_params": {
                        "model": "bedrock/anthropic.claude-sonnet-5-5",
                        "aws_region_name": aws_region_name,
                    },
                }
            ]
        ),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )

    await count_request_tokens(
        request=TokenCountRequest(model="sonnet", messages=[{"role": "user", "content": "hi"}]), call_endpoint=True
    )

    assert (counter.calls[0][0], counter.regions[0]) == ("bedrock_mantle/anthropic.claude-opus-5-5", counted_in)


_LOOP_PROGRESS_TIMEOUT_SECONDS: Final = 5


class _VaultWaitingForLoopProgress:
    def __init__(
        self,
        lookup_started: threading.Event,
        loop_progressed: threading.Event,
        loop_progressed_during_lookup: threading.Event,
    ) -> None:
        self._lookup_started = lookup_started
        self._loop_progressed = loop_progressed
        self._loop_progressed_during_lookup = loop_progressed_during_lookup

    def sync_read_secret(self, secret_name: str) -> None:
        self._lookup_started.set()
        if self._loop_progressed.wait(_LOOP_PROGRESS_TIMEOUT_SECONDS):
            self._loop_progressed_during_lookup.set()


@pytest.mark.asyncio
async def test_region_lookup_for_a_shipped_count_model_leaves_the_event_loop_free(monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy import proxy_server

    counter: Final = _ScriptedCounter(
        {"bedrock_mantle/anthropic.claude-opus-5-5": _provider_reply("opus", total_tokens=447)}
    )

    def bedrock_counter(deployment: object, model: str) -> tuple[_ScriptedCounter, str, str]:
        return counter, model, "bedrock"

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[{"model_name": "sonnet", "litellm_params": {"model": "bedrock/anthropic.claude-sonnet-5-5"}}]
        ),
    )
    monkeypatch.setattr(proxy_server, "_get_provider_token_counter", bedrock_counter)
    lookup_started: Final = threading.Event()
    loop_progressed: Final = threading.Event()
    loop_progressed_during_lookup: Final = threading.Event()
    monkeypatch.setattr(
        litellm,
        "secret_manager_client",
        _VaultWaitingForLoopProgress(lookup_started, loop_progressed, loop_progressed_during_lookup),
    )
    monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.HASHICORP_VAULT)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(access_mode="read_only"))

    async def count() -> TokenCountResponse:
        return await count_request_tokens(
            request=TokenCountRequest(model="sonnet", messages=[{"role": "user", "content": "hi"}]),
            call_endpoint=True,
        )

    async def prove_loop_progress() -> None:
        assert await asyncio.to_thread(lookup_started.wait, _LOOP_PROGRESS_TIMEOUT_SECONDS)
        loop_progressed.set()

    response, _ = await asyncio.gather(count(), prove_loop_progress())

    assert loop_progressed_during_lookup.is_set()
    assert response.total_tokens == 447


@pytest.mark.asyncio
async def test_framing_still_applies_while_the_deployment_is_cooling_down(monkeypatch: pytest.MonkeyPatch):
    router: Final = Router(
        model_list=[
            {
                "model_name": "framed",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "sk-unused-framed"},
                "model_info": {"id": "framed-deployment", "token_count_framing": 100},
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    messages: Final = [{"role": "user", "content": "hello there"}]
    warm: Final = await count_request_tokens(request=TokenCountRequest(model="framed", messages=messages))

    router.cooldown_cache.add_deployment_to_cooldown(
        model_id="framed-deployment",
        original_exception=Exception("rate limited"),
        exception_status=429,
        cooldown_time=60,
    )
    cooling: Final = await count_request_tokens(request=TokenCountRequest(model="framed", messages=messages))

    assert warm.total_tokens == litellm.token_counter(model="gpt-5.4-mini", messages=messages) + 100
    assert cooling.total_tokens - 100 == litellm.token_counter(model="framed", messages=messages)
    assert cooling.count_source == "local_estimate"


@pytest.mark.asyncio
async def test_a_cooling_team_deployment_frames_with_its_own_settings_not_a_same_named_global_one(
    monkeypatch: pytest.MonkeyPatch,
):
    router: Final = Router(
        model_list=[
            {
                "model_name": "shared-framed",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "sk-unused-global"},
                "model_info": {"id": "global-framed", "token_count_framing": 7},
            },
            {
                "model_name": "model_name_team-a_1",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "sk-unused-team"},
                "model_info": {
                    "id": "team-a-framed",
                    "team_id": "team-a",
                    "team_public_model_name": "shared-framed",
                    "token_count_framing": 100,
                },
            },
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    router.cooldown_cache.add_deployment_to_cooldown(
        model_id="team-a-framed",
        original_exception=Exception("rate limited"),
        exception_status=429,
        cooldown_time=60,
    )
    messages: Final = [{"role": "user", "content": "hello there"}]

    cooling: Final = await count_request_tokens(
        request=TokenCountRequest(model="shared-framed", messages=messages), caller=UserAPIKeyAuth(team_id="team-a")
    )

    assert cooling.count_source == "local_estimate"
    assert cooling.total_tokens - 100 == litellm.token_counter(model="shared-framed", messages=messages)


_GEMINI_TOOL_OUTPUT: Final = "line of a long file that the agent read earlier. " * 180


class _GeminiCountTokensPeer:
    def __init__(self) -> None:
        self.request_bodies: tuple[bytes, ...] = ()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.request_bodies = (*self.request_bodies, request.content)
        return httpx.Response(200, json={"totalTokens": 41}, request=request)


def _agent_turns_with_tool_results(rounds: int) -> list[dict[str, JsonValue]]:
    return [
        *(
            turn
            for index in range(rounds)
            for turn in (
                {"role": "user", "content": f"Read file {index}."},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": f"toolu_{index}", "name": "read_file", "input": {"path": f"{index}"}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": f"toolu_{index}", "content": _GEMINI_TOOL_OUTPUT}
                    ],
                },
            )
        ),  # comprehension-ok: flattens each round into its three turns
        {"role": "user", "content": "Summarize what you read."},
    ]


_READ_FILE_TOOL: Final[dict[str, JsonValue]] = {
    "name": "read_file",
    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
}
_CLEAR_TOOL_USES_EDITS: Final[list[JsonValue]] = [
    {
        "type": "clear_tool_uses_20250919",
        "trigger": {"type": "input_tokens", "value": 500},
        "keep": {"type": "tool_uses", "value": 1},
    }
]
_CLEAR_TOOL_USES: Final[dict[str, JsonValue]] = {"edits": _CLEAR_TOOL_USES_EDITS}
_INVALID_COMPACT_EDIT: Final[dict[str, JsonValue]] = {
    "edits": [{"type": "compact_20260112", "trigger": {"type": "input_tokens", "value": 1000}}]
}


def _gemini_deployment(model_name: str, litellm_params: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    return {
        "model_name": model_name,
        "litellm_params": {"model": "gemini/gemini-2.5-flash", "api_key": "test-key", **litellm_params},
    }


async def _count_through_the_messages_endpoint(
    router: Router, request_options: Mapping[str, JsonValue], caller: UserAPIKeyAuth | None = None
) -> tuple[object, tuple[bytes, ...]]:
    import litellm.proxy.anthropic_endpoints.endpoints as anthropic_endpoints
    import litellm.proxy.proxy_server as proxy_server
    from litellm.llms.gemini.count_tokens import handler as gemini_count_tokens_handler

    peer: Final = _GeminiCountTokensPeer()
    request_body: Final[dict[str, JsonValue]] = {
        "messages": _agent_turns_with_tool_results(3),
        "tools": [_READ_FILE_TOOL],
        "context_management": _CLEAR_TOOL_USES,
        **request_options,
    }
    mock_request: Final = MagicMock(spec=Request)
    mock_request.headers = {}

    with (
        patch.object(proxy_server, "llm_router", router),
        patch.object(anthropic_endpoints, "read_request_body", AsyncMock(return_value=request_body)),
        patch.object(
            gemini_count_tokens_handler,
            "get_async_httpx_client",
            return_value=AsyncHTTPHandler(transport=httpx.MockTransport(peer)),
        ),
    ):
        response: Final = await anthropic_count_tokens(mock_request, Response(), caller or MagicMock())
    return response, peer.request_bodies


@pytest.mark.asyncio
@pytest.mark.parametrize(("body_drop_params", "counted"), (({}, False), ({"drop_params": True}, True)))
async def test_utils_token_counter_drops_a_style_the_model_cannot_take_when_the_body_sets_drop_params(
    body_drop_params: dict[str, JsonValue], counted: bool
) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm.llms.gemini.count_tokens import handler as gemini_count_tokens_handler

    peer: Final = _GeminiCountTokensPeer()
    styled_message: Final[dict[str, JsonValue]] = {
        "role": "user",
        "content": [{"type": "text", "text": "Say hello", "speech_metadata": {"style": "Say it calmly"}}],
    }
    body: Final[dict[str, JsonValue]] = {"model": "gemini-text", "messages": [styled_message], **body_drop_params}
    router: Final = Router(
        model_list=[
            {"model_name": "gemini-text", "litellm_params": {"model": "gemini/gemini-3.8-flash", "api_key": "test-key"}}
        ]
    )

    with (
        patch.object(proxy_server, "llm_router", router),
        patch.object(
            gemini_count_tokens_handler,
            "get_async_httpx_client",
            return_value=AsyncHTTPHandler(transport=httpx.MockTransport(peer)),
        ),
    ):
        try:
            response: object = await token_counter(
                request=TokenCountRequest.model_validate(body),
                http_request=_json_request(body, "python-httpx/0.28.1"),
                fastapi_response=Response(),
                user_api_key_dict=UserAPIKeyAuth(),
                call_endpoint=True,
            )
        except ProxyException as rejected:
            response = rejected

    if not counted:
        assert isinstance(response, ProxyException)
        assert response.code == "400"
        assert "speech_metadata" in response.message
        assert peer.request_bodies == ()
        return
    assert isinstance(response, TokenCountResponse)
    assert response.total_tokens == 41
    assert len(peer.request_bodies) == 1
    sent: Final = json.loads(peer.request_bodies[0])
    assert "Say hello" in json.dumps(sent)
    assert "speechMetadata" not in json.dumps(sent) and "Say it calmly" not in json.dumps(sent)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "requested_model",
        "additional_drop_params",
        "router_additional_drop_params",
        "request_options",
        "expected_tool_outputs_sent",
    ),
    (
        ("gemini-agent", None, None, {}, 1),
        ("gemini-agent", ["context_management"], None, {}, 3),
        ("gemini-agent", None, None, {"additional_drop_params": ["context_management"]}, 3),
        ("gemini-agent", ["context_management"], None, {"additional_drop_params": []}, 1),
        ("gemini-agent", None, ["context_management"], {}, 3),
        ("gemini-agent", None, ["context_management"], {"additional_drop_params": []}, 1),
        ("gemini/gemini-2.5-flash", None, None, {}, 1),
        ("gemini/gemini-2.5-flash", ["context_management"], None, {}, 3),
        ("gemini/gemini-2.5-flash", None, ["context_management"], {}, 3),
        ("gemini/gemini-2.5-flash", None, None, {"additional_drop_params": ["context_management"]}, 3),
        ("gemini/gemini-2.5-flash", ["context_management"], None, {"additional_drop_params": []}, 1),
    ),
    ids=(
        "edits-applied",
        "deployment-drops-context-management",
        "request-drops-context-management",
        "request-overrides-the-deployment-drop",
        "router-default-drops-context-management",
        "request-overrides-the-router-default-drop",
        "litellm-model-name-edits-applied",
        "litellm-model-name-deployment-drops-context-management",
        "litellm-model-name-router-default-drops-context-management",
        "litellm-model-name-request-drops-context-management",
        "litellm-model-name-request-overrides-the-deployment-drop",
    ),
)
async def test_gemini_messages_count_tokens_applies_the_context_edits_inference_applies(
    requested_model: str,
    additional_drop_params: list[str] | None,
    router_additional_drop_params: list[str] | None,
    request_options: dict[str, JsonValue],
    expected_tool_outputs_sent: int,
) -> None:
    router: Final = Router(
        model_list=[_gemini_deployment("gemini-agent", {"additional_drop_params": additional_drop_params})],
        default_litellm_params={"additional_drop_params": router_additional_drop_params},
    )
    response, sent_bodies = await _count_through_the_messages_endpoint(
        router, {**request_options, "model": requested_model}
    )

    assert response == {"input_tokens": 41, "litellm_count_source": "provider"}
    assert len(sent_bodies) == 1
    assert sent_bodies[0].decode().count(_GEMINI_TOOL_OUTPUT) == expected_tool_outputs_sent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested_model", "model_list"),
    (
        (
            "gemini-agent",
            [
                {
                    "model_name": "gemini-agent",
                    "litellm_params": {"model": "gemini/gemini-2.5-flash", "api_key": "test-key", "order": 1},
                },
                {
                    "model_name": "gemini-agent",
                    "litellm_params": {
                        "model": "gemini/gemini-2.5-flash",
                        "api_key": "test-key",
                        "order": 2,
                        "additional_drop_params": ["context_management"],
                    },
                },
            ],
        ),
        (
            "gemini-agent-deployment-id",
            [
                {
                    "model_name": "gemini-agent",
                    "litellm_params": {
                        "model": "gemini/gemini-2.5-flash",
                        "api_key": "test-key",
                        "additional_drop_params": ["context_management"],
                    },
                    "model_info": {"id": "gemini-agent-deployment-id"},
                },
            ],
        ),
        (
            "gemini-agent-deployment-id",
            [
                {"model_name": "*", "litellm_params": {"model": "gemini/*", "api_key": "test-key"}},
                {
                    "model_name": "gemini-agent",
                    "litellm_params": {
                        "model": "gemini/gemini-2.5-flash",
                        "api_key": "test-key",
                        "additional_drop_params": ["context_management"],
                    },
                    "model_info": {"id": "gemini-agent-deployment-id"},
                },
            ],
        ),
    ),
    ids=("group-member-drops", "deployment-id-drops", "deployment-id-drops-beside-a-wildcard"),
)
async def test_gemini_messages_count_tokens_keeps_tool_results_when_a_routable_deployment_drops_context_management(
    requested_model: str, model_list: list[dict[str, JsonValue]]
) -> None:
    response, sent_bodies = await _count_through_the_messages_endpoint(
        Router(model_list=model_list), {"model": requested_model}
    )

    assert response == {"input_tokens": 41, "litellm_count_source": "provider"}
    assert sent_bodies[0].decode().count(_GEMINI_TOOL_OUTPUT) == 3


def _team_and_global_gemini_router(team_drops_context_management: bool) -> Router:
    drops: Final[dict[str, JsonValue]] = {"additional_drop_params": ["context_management"]}
    return Router(
        model_list=[
            _gemini_deployment("gemini-agent", {} if team_drops_context_management else drops),
            {
                **_gemini_deployment("model_name_team-a_1", drops if team_drops_context_management else {}),
                "model_info": {"id": "team-a-gemini", "team_id": "team-a", "team_public_model_name": "gemini-agent"},
            },
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_drops_context_management", "team_id", "expected_tool_outputs_sent"),
    (
        (True, "team-a", 3),
        (True, "team-b", 1),
        (False, "team-a", 1),
        (False, "team-b", 3),
    ),
    ids=(
        "team-deployment-drops-for-its-team",
        "team-deployment-drop-skips-other-teams",
        "global-drop-skips-the-team-with-its-own-deployment",
        "global-drop-applies-to-teams-on-the-global-deployment",
    ),
)
async def test_gemini_messages_count_tokens_reads_the_context_management_opt_out_from_the_callers_deployments(
    team_drops_context_management: bool, team_id: str, expected_tool_outputs_sent: int
) -> None:
    response, sent_bodies = await _count_through_the_messages_endpoint(
        _team_and_global_gemini_router(team_drops_context_management),
        {"model": "gemini-agent"},
        UserAPIKeyAuth(team_id=team_id),
    )

    assert response == {"input_tokens": 41, "litellm_count_source": "provider"}
    assert sent_bodies[0].decode().count(_GEMINI_TOOL_OUTPUT) == expected_tool_outputs_sent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested_model", "make_router", "request_options", "expected_tool_outputs_sent"),
    (
        (
            "unrouted-model",
            lambda: Router(model_list=[_gemini_deployment("gemini-agent", {})], default_fallbacks=["gemini-agent"]),
            {},
            1,
        ),
        (
            "unrouted-model",
            lambda: Router(
                model_list=[_gemini_deployment("gemini-agent", {"additional_drop_params": ["context_management"]})],
                default_fallbacks=["gemini-agent"],
            ),
            {},
            3,
        ),
        (
            "unrouted-model",
            lambda: Router(
                model_list=[_gemini_deployment("gemini-agent", {})],
                default_fallbacks=["gemini-agent"],
                default_litellm_params={"additional_drop_params": ["context_management"]},
            ),
            {},
            3,
        ),
        (
            "unrouted-model",
            lambda: Router(model_list=[_gemini_deployment("gemini-agent", {})], default_fallbacks=["gemini-agent"]),
            {"additional_drop_params": ["context_management"]},
            3,
        ),
        (
            "flash-alias",
            lambda: Router(
                model_list=[_gemini_deployment("gemini-agent", {"additional_drop_params": ["context_management"]})],
                model_group_alias={"flash-alias": "gemini/gemini-2.5-flash"},
            ),
            {},
            3,
        ),
    ),
    ids=(
        "default-fallback-edits-applied",
        "default-fallback-deployment-drops-context-management",
        "default-fallback-router-default-drops-context-management",
        "default-fallback-request-drops-context-management",
        "alias-to-a-litellm-model-deployment-drops-context-management",
    ),
)
async def test_gemini_messages_count_tokens_reads_the_opt_out_of_the_deployment_the_router_falls_back_to(
    requested_model: str,
    make_router: Callable[[], Router],
    request_options: dict[str, JsonValue],
    expected_tool_outputs_sent: int,
) -> None:
    response, sent_bodies = await _count_through_the_messages_endpoint(
        make_router(), {**request_options, "model": requested_model}
    )

    assert response == {"input_tokens": 41, "litellm_count_source": "provider"}
    assert sent_bodies[0].decode().count(_GEMINI_TOOL_OUTPUT) == expected_tool_outputs_sent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested_model", "completion_model", "expected_tool_outputs_sent"),
    (("gemini-agent", "gemini-dropping", 3), ("gemini-dropping", "gemini-agent", 1)),
    ids=("completion-model-drops-context-management", "completion-model-keeps-context-management"),
)
async def test_gemini_messages_count_tokens_reads_the_opt_out_of_the_completion_model_inference_sends_to(
    requested_model: str, completion_model: str, expected_tool_outputs_sent: int
) -> None:
    import litellm.proxy.proxy_server as proxy_server

    router: Final = Router(
        model_list=[
            _gemini_deployment("gemini-agent", {}),
            _gemini_deployment("gemini-dropping", {"additional_drop_params": ["context_management"]}),
        ]
    )
    with patch.object(proxy_server, "general_settings", {"completion_model": completion_model}):
        response, sent_bodies = await _count_through_the_messages_endpoint(router, {"model": requested_model})

    assert response == {"input_tokens": 41, "litellm_count_source": "provider"}
    assert sent_bodies[0].decode().count(_GEMINI_TOOL_OUTPUT) == expected_tool_outputs_sent


class _GeminiPart(BaseModel):
    model_config = ConfigDict(frozen=True)
    text: str = ""


class _GeminiContent(BaseModel):
    model_config = ConfigDict(frozen=True)
    parts: tuple[_GeminiPart, ...] = ()


class _GeminiCountTokensBody(BaseModel):
    model_config = ConfigDict(frozen=True)
    contents: tuple[_GeminiContent, ...] = ()


def _word_count(content: _GeminiContent) -> int:
    return sum(len(part.text.split()) for part in content.parts)


def _gemini_word_counting_peer(request: httpx.Request) -> httpx.Response:
    body: Final = _GeminiCountTokensBody.model_validate_json(request.content)
    total: Final = sum(_word_count(content) for content in body.contents)
    return httpx.Response(200, json={"totalTokens": total}, request=request)


def _unavailable_peer(request: httpx.Request) -> httpx.Response:
    return httpx.Response(503, json={"error": {"message": "unavailable"}}, request=request)


def _gemini_router(drop_params: bool = False) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "gemini-counted",
                "litellm_params": {
                    "model": "gemini/gemini-3.8-flash",
                    "api_key": "test-key",
                    "api_base": "https://count-tokens.test",
                    "drop_params": drop_params,
                },
            }
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_params", "router_defaults", "request_options", "litellm_drop_params"),
    (
        ({"drop_params": True}, {}, {}, False),
        ({}, {"drop_params": True}, {}, False),
        ({}, {}, {"drop_params": True}, False),
        ({}, {}, {"drop_params": "true"}, False),
        ({}, {}, {}, True),
    ),
    ids=(
        "deployment-drop-params",
        "router-default-drop-params",
        "request-drop-params",
        "request-drop-params-string",
        "litellm-drop-params",
    ),
)
async def test_gemini_messages_count_tokens_counts_the_unedited_body_when_drop_params_drops_an_invalid_edit(
    deployment_params: dict[str, JsonValue],
    router_defaults: dict[str, JsonValue],
    request_options: dict[str, JsonValue],
    litellm_drop_params: bool,
) -> None:
    router: Final = Router(
        model_list=[_gemini_deployment("gemini-agent", deployment_params)], default_litellm_params=router_defaults
    )
    with patch.object(litellm, "drop_params", litellm_drop_params):
        response, sent_bodies = await _count_through_the_messages_endpoint(
            router, {**request_options, "model": "gemini-agent", "context_management": _INVALID_COMPACT_EDIT}
        )

    assert response == {"input_tokens": 41, "litellm_count_source": "provider"}
    assert sent_bodies[0].decode().count(_GEMINI_TOOL_OUTPUT) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("router_defaults", "request_options", "expected_status"),
    (({}, {"drop_params": True}, None), ({"drop_params": True}, {}, None), ({}, {}, 400)),
    ids=("request-drop-params", "router-default-drop-params", "no-drop-params"),
)
async def test_messages_count_tokens_for_a_model_with_no_deployment_drops_an_invalid_edit_only_under_drop_params(
    monkeypatch: pytest.MonkeyPatch,
    router_defaults: dict[str, JsonValue],
    request_options: dict[str, JsonValue],
    expected_status: int | None,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    with patch.object(litellm, "drop_params", False):
        response, _ = await _count_through_the_messages_endpoint(
            Router(model_list=[_gemini_deployment("gemini-agent", {})], default_litellm_params=router_defaults),
            {**request_options, "model": "gemini/gemini-3.8-pro", "context_management": _INVALID_COMPACT_EDIT},
        )

    assert (response.status_code if isinstance(response, JSONResponse) else None) == expected_status


@pytest.mark.asyncio
async def test_gemini_messages_count_tokens_rejects_an_invalid_edit_without_drop_params() -> None:
    with patch.object(litellm, "drop_params", False):
        response, sent_bodies = await _count_through_the_messages_endpoint(
            Router(model_list=[_gemini_deployment("gemini-agent", {})]),
            {"model": "gemini-agent", "context_management": _INVALID_COMPACT_EDIT},
        )

    assert isinstance(response, JSONResponse)
    assert response.status_code == 400
    assert sent_bodies == ()


_GROQ_MODEL: Final = "groq/llama-3.3-70b-versatile"


def _groq_router(
    litellm_params: Mapping[str, JsonValue] = MappingProxyType({}),
    router_defaults: Mapping[str, JsonValue] = MappingProxyType({}),
) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "groq-agent",
                "litellm_params": {"model": _GROQ_MODEL, "api_key": "test-key", **litellm_params},
            }
        ],
        default_litellm_params=dict(router_defaults),
    )


async def _messages_endpoint_count(router: Router, request_body: Mapping[str, JsonValue]) -> object:
    import litellm.proxy.anthropic_endpoints.endpoints as anthropic_endpoints
    import litellm.proxy.proxy_server as proxy_server

    mock_request: Final = MagicMock(spec=Request)
    mock_request.headers = {}
    with (
        patch.object(proxy_server, "llm_router", router),
        patch.object(anthropic_endpoints, "read_request_body", AsyncMock(return_value=dict(request_body))),
    ):
        return await anthropic_count_tokens(mock_request, Response(), MagicMock())


class _MessagesCountReply(BaseModel):
    model_config = ConfigDict(frozen=True)
    input_tokens: int


async def _input_tokens(router: Router, request_body: Mapping[str, JsonValue]) -> int:
    return _MessagesCountReply.model_validate(await _messages_endpoint_count(router, request_body)).input_tokens


async def _messages_the_inference_polyfill_sends(model: str) -> list[dict[str, JsonValue]]:
    from litellm.llms.anthropic.messages.adapters.handler import prepare_context_managed_request

    prepared: Final = await prepare_context_managed_request(
        model=model,
        messages=[dict(message) for message in _agent_turns_with_tool_results(3)],
        tools=[dict(_READ_FILE_TOOL)],
        system=None,
        context_management_spec=dict(_CLEAR_TOOL_USES),
        litellm_metadata=None,
        additional_drop_params=None,
        llm_router=None,
    )
    assert prepared is not None
    return TypeAdapter(list[dict[str, JsonValue]]).validate_python(prepared.messages)


@pytest.mark.asyncio
async def test_messages_count_tokens_counts_the_body_the_inference_polyfill_sends_on_a_bridged_provider() -> None:
    router: Final = _groq_router()
    unedited_body: Final[dict[str, JsonValue]] = {
        "model": "groq-agent",
        "messages": _agent_turns_with_tool_results(3),
        "tools": [_READ_FILE_TOOL],
    }

    edited: Final = await _input_tokens(router, {**unedited_body, "context_management": _CLEAR_TOOL_USES})
    unedited: Final = await _input_tokens(router, unedited_body)
    polyfilled: Final = await _input_tokens(
        router, {**unedited_body, "messages": await _messages_the_inference_polyfill_sends(_GROQ_MODEL)}
    )

    assert edited < unedited
    assert edited == polyfilled


class _MistralCountTokensPeer:
    def __init__(self) -> None:
        self.request_bodies: tuple[bytes, ...] = ()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.request_bodies = (*self.request_bodies, request.content)
        return httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 57}, request=request)


@pytest.mark.asyncio
@pytest.mark.parametrize("as_blocks", [False, True])
@pytest.mark.parametrize("prefix", ["ordinary", "single", "adjacent", "empty_first", "literal", "header_only", "style"])
async def test_mistral_count_system_matches_the_generation_http_payload(
    monkeypatch: pytest.MonkeyPatch, as_blocks: bool, prefix: str
) -> None:
    billing_a: Final = "x-anthropic-billing-header: cc_version=2; cc_entrypoint=cli; cch=A;"
    billing_b: Final = "x-anthropic-billing-header: cc_version=2; cc_entrypoint=cli; cch=B;"
    before, after = {
        "ordinary": (["answer=OK"], ["answer=OK"]),
        "single": ([billing_a, "Be concise."], ["Be concise."]),
        "adjacent": ([billing_a, billing_b, "answer=OK"], [billing_b, "answer=OK"]),
        "empty_first": (["", billing_b, "Be concise."], ["", billing_b, "Be concise."]),
        "literal": (
            ["x-anthropic-billing-header: not metadata", "answer=OK"],
            ["x-anthropic-billing-header: not metadata", "answer=OK"],
        ),
        "header_only": ([billing_a], []),
        "style": ([billing_a, "style=concise"], ["style=concise"]),
    }[prefix]
    system: Final = [{"type": "text", "text": text} for text in before] if as_blocks else "\n".join(before)
    expected: Final = ("" if as_blocks else "\n").join(after)
    router: Final = Router(
        model_list=[
            {
                "model_name": "mistral-agent",
                "litellm_params": {"model": "mistral/mistral-large-4", "api_key": "test-key"},
            }
        ]
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock:
        counted: Final = respx.post("https://api.mistral.ai/v1/responses/input_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 57})
        )
        generated: Final = respx.post("https://api.mistral.ai/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "mistral-large-4",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 57, "completion_tokens": 1, "total_tokens": 58},
                },
            )
        )
        assert (
            await _input_tokens(
                router, {"model": "mistral-agent", "messages": [{"role": "user", "content": "Hello"}], "system": system}
            )
            == 57
        )
        await litellm.anthropic.messages.acreate(
            model="mistral/mistral-large-4",
            api_key="test-key",
            messages=[{"role": "user", "content": "Hello"}],
            system=system,
            max_tokens=32,
        )
    sent: Final = json.loads(generated.calls.last.request.content)
    assert sent["messages"] == ([{"role": "system", "content": expected}] if expected else []) + [
        {"role": "user", "content": "Hello"}
    ]
    count_body: Final = json.loads(counted.calls.last.request.content)
    assert count_body == {
        "model": "mistral-large-4",
        "input": (
            [{"type": "message", "role": "developer", "content": [{"type": "input_text", "text": expected}]}]
            if expected
            else []
        )
        + [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hello"}]}],
    }


_MISTRAL_THINKING_ROW: Final = "mistral/deepseek-v4-1-flash-1017"
_MISTRAL_CHAT_REPLY: Final = {
    "id": "chatcmpl-test",
    "object": "chat.completion",
    "created": 0,
    "model": "deepseek-v4-1-flash-1017",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Sunny"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 57, "completion_tokens": 1, "total_tokens": 58},
}


async def _mistral_messages_generation(switches: Mapping[str, JsonValue]) -> None:
    await litellm.anthropic.messages.acreate(
        model=_MISTRAL_THINKING_ROW,
        api_key="test-key",
        messages=[{"role": "user", "content": _PARIS_QUESTION}],
        max_tokens=4096,
        **switches,
    )


async def _mistral_responses_generation(switches: Mapping[str, JsonValue]) -> None:
    await litellm.aresponses(model=_MISTRAL_THINKING_ROW, api_key="test-key", input=_PARIS_QUESTION, **switches)


@pytest.mark.usefixtures("checked_in_cost_map")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_count", "generate", "switches", "sent_effort"),
    [
        (_messages_route_thinking_count, _mistral_messages_generation, {}, None),
        (_messages_route_thinking_count, _mistral_messages_generation, _THINKING_ENABLED, "low"),
        (_messages_route_thinking_count, _mistral_messages_generation, _THINKING_DISABLED, "none"),
        (_messages_route_thinking_count, _mistral_messages_generation, {"output_config": {"effort": "low"}}, "low"),
        (_responses_route_thinking_count, _mistral_responses_generation, {}, None),
        (_responses_route_thinking_count, _mistral_responses_generation, {"reasoning": {"effort": "high"}}, "high"),
        (_responses_route_thinking_count, _mistral_responses_generation, {"reasoning": {"effort": "none"}}, "none"),
    ],
)
async def test_a_mistral_count_asks_with_the_reasoning_effort_the_generation_sends(
    monkeypatch: pytest.MonkeyPatch,
    route_count: Callable[[str, Mapping[str, JsonValue], tuple[dict[str, object], ...]], Coroutine[None, None, int]],
    generate: Callable[[Mapping[str, JsonValue]], Coroutine[None, None, None]],
    switches: Mapping[str, JsonValue],
    sent_effort: str | None,
) -> None:
    router: Final = Router(
        model_list=[
            {"model_name": "mistral-thinking", "litellm_params": {"model": _MISTRAL_THINKING_ROW, "api_key": "test-key"}}
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock:
        counted: Final = respx.post("https://api.mistral.ai/v1/responses/input_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 57})
        )
        generated: Final = respx.post("https://api.mistral.ai/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_MISTRAL_CHAT_REPLY)
        )
        assert await route_count("mistral-thinking", switches, ()) == 57
        await generate(switches)

    assert json.loads(generated.calls.last.request.content).get("reasoning_effort") == sent_effort
    assert json.loads(counted.calls.last.request.content).get("reasoning") == (
        None if sent_effort is None else {"effort": sent_effort}
    )


@pytest.mark.asyncio
async def test_messages_count_tokens_sends_mistral_the_messages_the_inference_polyfill_edits() -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "mistral-agent",
                "litellm_params": {"model": "mistral/mistral-large-4", "api_key": "test-mistral-key"},
            }
        ]
    )
    unedited_body: Final[dict[str, JsonValue]] = {
        "model": "mistral-agent",
        "messages": _agent_turns_with_tool_results(3),
        "tools": [_READ_FILE_TOOL],
    }
    polyfilled_messages: Final = await _messages_the_inference_polyfill_sends("mistral/mistral-large-4")
    peer: Final = _MistralCountTokensPeer()

    with patch.object(
        mistral_count_tokens_http,
        "get_async_httpx_client",
        return_value=AsyncHTTPHandler(transport=httpx.MockTransport(peer)),
    ):
        for request_body in (
            {**unedited_body, "context_management": _CLEAR_TOOL_USES},
            {**unedited_body, "messages": polyfilled_messages},
            unedited_body,
        ):
            assert await _input_tokens(router, request_body) == 57

    edited, polyfilled, unedited = (json.loads(body)["input"] for body in peer.request_bodies)
    assert edited == polyfilled
    assert edited != unedited


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_params", "router_defaults", "request_options"),
    (
        ({"additional_drop_params": ["context_management"]}, {}, {}),
        ({}, {"additional_drop_params": ["context_management"]}, {}),
        ({}, {}, {"additional_drop_params": ["context_management"]}),
    ),
    ids=("deployment-drops", "router-default-drops", "request-drops"),
)
async def test_messages_count_tokens_on_a_bridged_provider_keeps_the_unedited_count_when_context_management_is_dropped(
    deployment_params: dict[str, JsonValue],
    router_defaults: dict[str, JsonValue],
    request_options: dict[str, JsonValue],
) -> None:
    router: Final = _groq_router(deployment_params, router_defaults)
    unedited_body: Final[dict[str, JsonValue]] = {
        "model": "groq-agent",
        "messages": _agent_turns_with_tool_results(3),
        "tools": [_READ_FILE_TOOL],
        **request_options,
    }

    edited: Final = await _input_tokens(router, {**unedited_body, "context_management": _CLEAR_TOOL_USES})

    assert edited == await _input_tokens(router, unedited_body)


@pytest.mark.asyncio
async def test_messages_count_tokens_on_a_bridged_provider_rejects_an_invalid_edit_without_drop_params() -> None:
    with patch.object(litellm, "drop_params", False):
        response: Final = await _messages_endpoint_count(
            _groq_router(),
            {
                "model": "groq-agent",
                "messages": _agent_turns_with_tool_results(3),
                "tools": [_READ_FILE_TOOL],
                "context_management": _INVALID_COMPACT_EDIT,
            },
        )

    assert isinstance(response, JSONResponse)
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_messages_count_tokens_on_a_bridged_provider_counts_without_an_invalid_edit_under_drop_params() -> None:
    router: Final = _groq_router()
    unedited_body: Final[dict[str, JsonValue]] = {
        "model": "groq-agent",
        "messages": _agent_turns_with_tool_results(3),
        "tools": [_READ_FILE_TOOL],
        "drop_params": True,
    }

    with patch.object(litellm, "drop_params", False):
        edited: Final = await _input_tokens(router, {**unedited_body, "context_management": _INVALID_COMPACT_EDIT})
        unedited: Final = await _input_tokens(router, unedited_body)

    assert edited == unedited


def _turns_compacted_by_the_client() -> list[dict[str, JsonValue]]:
    return [
        *_agent_turns_with_tool_results(3)[:-1],
        {"role": "assistant", "content": [{"type": "compaction", "content": "The agent read files 0, 1 and 2."}]},
        {"role": "user", "content": "Summarize what you read."},
    ]


@pytest.mark.asyncio
async def test_messages_count_tokens_on_a_bridged_provider_counts_only_what_follows_a_client_compaction_block() -> None:
    from litellm.llms.anthropic.messages.adapters.handler import prepare_context_managed_request

    router: Final = _groq_router()
    sent: Final = await prepare_context_managed_request(
        model=_GROQ_MODEL,
        messages=[dict(message) for message in _turns_compacted_by_the_client()],
        tools=[dict(_READ_FILE_TOOL)],
        system=None,
        context_management_spec=None,
        litellm_metadata=None,
        additional_drop_params=None,
        llm_router=None,
    )
    assert sent is not None

    compacted: Final = await _input_tokens(
        router, {"model": "groq-agent", "messages": _turns_compacted_by_the_client(), "tools": [_READ_FILE_TOOL]}
    )
    uncompacted: Final = await _input_tokens(
        router, {"model": "groq-agent", "messages": _agent_turns_with_tool_results(3), "tools": [_READ_FILE_TOOL]}
    )
    sent_body_count: Final = await _input_tokens(
        router,
        {
            "model": "groq-agent",
            "messages": TypeAdapter(list[dict[str, JsonValue]]).validate_python(sent.messages),
            "system": TypeAdapter(JsonValue).validate_python(sent.system),
            "tools": [_READ_FILE_TOOL],
        },
    )

    assert compacted < uncompacted
    assert compacted == sent_body_count


@pytest.mark.asyncio
async def test_messages_count_tokens_applies_the_edits_a_responses_api_bridge_polyfills_for_a_non_openai_provider() -> (
    None
):
    perplexity_model: Final = "perplexity/perplexity/sonar"
    router: Final = Router(
        model_list=[{"model_name": "sonar-agent", "litellm_params": {"model": perplexity_model, "api_key": "test-key"}}]
    )
    unedited_body: Final[dict[str, JsonValue]] = {
        "model": "sonar-agent",
        "messages": _agent_turns_with_tool_results(3),
        "tools": [_READ_FILE_TOOL],
    }

    edited: Final = await _input_tokens(router, {**unedited_body, "context_management": _CLEAR_TOOL_USES})
    unedited: Final = await _input_tokens(router, unedited_body)
    polyfilled: Final = await _input_tokens(
        router, {**unedited_body, "messages": await _messages_the_inference_polyfill_sends(perplexity_model)}
    )

    assert edited < unedited
    assert edited == polyfilled


@pytest.mark.asyncio
async def test_messages_count_tokens_on_a_responses_api_bridge_counts_the_unedited_body_when_an_edit_fails() -> None:
    from litellm.llms.anthropic.messages.responses_adapters import handler as responses_adapters_handler

    router: Final = Router(
        model_list=[
            {
                "model_name": "sonar-agent",
                "litellm_params": {"model": "perplexity/perplexity/sonar", "api_key": "test-key"},
            }
        ]
    )
    unedited_body: Final[dict[str, JsonValue]] = {
        "model": "sonar-agent",
        "messages": _agent_turns_with_tool_results(3),
        "tools": [_READ_FILE_TOOL],
    }

    with patch.object(
        responses_adapters_handler, "apply_context_management", AsyncMock(side_effect=RuntimeError("editor bug"))
    ):
        edited: Final = await _input_tokens(router, {**unedited_body, "context_management": _CLEAR_TOOL_USES})

    assert edited == await _input_tokens(router, unedited_body)


@pytest.mark.asyncio
async def test_messages_count_tokens_on_a_responses_api_bridge_rejects_an_invalid_edit_without_drop_params() -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "sonar-agent",
                "litellm_params": {"model": "perplexity/perplexity/sonar", "api_key": "test-key"},
            }
        ]
    )
    invalid_clear_edit: Final[dict[str, JsonValue]] = {
        "edits": [{"type": "clear_tool_uses_20250919", "clear_at_least": "all of them"}]
    }

    with patch.object(litellm, "drop_params", False):
        response: Final = await _messages_endpoint_count(
            router,
            {
                "model": "sonar-agent",
                "messages": _agent_turns_with_tool_results(3),
                "tools": [_READ_FILE_TOOL],
                "context_management": invalid_clear_edit,
            },
        )

    assert isinstance(response, JSONResponse)
    assert response.status_code == 400
    message: Final = json.loads(bytes(response.body))["error"]["message"]
    assert "context_management.edits.0.clear_tool_uses_20250919.clear_at_least" in message


class _CountTokensPeer:
    def __init__(self, reply: Mapping[str, JsonValue], status_code: int = 200) -> None:
        self._reply: Final = reply
        self._status_code: Final = status_code
        self.requests: tuple[httpx.Request, ...] = ()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests = (*self.requests, request)
        return httpx.Response(self._status_code, json=dict(self._reply), request=request)


@pytest.mark.asyncio
async def test_a_claude_on_google_cloud_count_is_googles_count_for_the_deployments_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm.proxy.anthropic_endpoints.endpoints as anthropic_endpoints
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.setenv("ANTHROPIC_API_KEY", "<ANTHROPIC_API_KEY>")
    google: Final = _CountTokensPeer({"input_tokens": 17})
    router: Final = Router(
        model_list=[
            {
                "model_name": "claude-gcp",
                "litellm_params": {
                    "model": "anthropic_google_cloud/claude-opus-5-5",
                    "api_key": "<GOOGLE_ACCESS_TOKEN>",
                    "vertex_project": "claude-project",
                    "workspace_id": "wrkspc_01TEST",
                },
            }
        ]
    )
    mock_request: Final = MagicMock(spec=Request)
    mock_request.headers = {}

    with (
        patch.object(proxy_server, "llm_router", router),
        patch.object(
            anthropic_endpoints,
            "read_request_body",
            AsyncMock(return_value={"model": "claude-gcp", "messages": [{"role": "user", "content": "Hello"}]}),
        ),
        patch.object(
            anthropic_count_tokens_handler,
            "get_async_httpx_client",
            return_value=AsyncHTTPHandler(transport=httpx.MockTransport(google)),
        ),
    ):
        response: Final = await anthropic_count_tokens(mock_request, Response(), MagicMock())

    assert response == {"input_tokens": 17, "litellm_count_source": "provider"}
    (sent,) = google.requests
    assert str(sent.url) == (
        "https://claude.googleapis.com/v1/projects/claude-project/locations/global/workspaces/wrkspc_01TEST"
        "/invoke/v1/messages/count_tokens"
    )
    assert sent.headers["authorization"] == "Bearer <GOOGLE_ACCESS_TOKEN>"
    assert "x-api-key" not in sent.headers


class _BedrockInvokeModel(BaseModel):
    model_config = ConfigDict(frozen=True)
    body: str


class _BedrockCountTokensInput(BaseModel):
    model_config = ConfigDict(frozen=True)
    invoke_model: _BedrockInvokeModel = Field(alias="invokeModel")


class _BedrockCountTokensBody(BaseModel):
    model_config = ConfigDict(frozen=True)
    input: _BedrockCountTokensInput


def _bedrock_counted_request(request_body: bytes) -> str:
    invoke_model: Final = _BedrockCountTokensBody.model_validate_json(request_body).input.invoke_model
    return base64.b64decode(invoke_model.body).decode()


@pytest.mark.asyncio
@pytest.mark.parametrize("as_blocks", [False, True])
@pytest.mark.parametrize("provider", ["gemini", "bedrock"])
async def test_nontranslating_provider_count_removes_only_the_first_billing_block(
    monkeypatch: pytest.MonkeyPatch, as_blocks: bool, provider: str
) -> None:
    billing_a: Final = "x-anthropic-billing-header: cc_version=2; cc_entrypoint=cli; cch=A;"
    billing_b: Final = "x-anthropic-billing-header: cc_version=2; cc_entrypoint=cli; cch=B;"
    body: Final[dict[str, JsonValue]] = {
        "messages": [{"role": "user", "content": "Hello"}],
        "system": [{"type": "text", "text": text} for text in (billing_a, billing_b, "Be concise.")]
        if as_blocks
        else billing_a + "\n" + billing_b + "\nBe concise.",
    }
    expected: Final = (
        [{"text": text} for text in (billing_b, "Be concise.")]
        if as_blocks
        else [{"text": billing_b + "\nBe concise."}]
    )
    if provider == "bedrock":
        response, sent = await _count_on_a_bridged_provider_count_api(body, monkeypatch)
        assert response == {"input_tokens": 57, "litellm_count_source": "provider"}
        assert json.loads(sent[0].content)["input"]["converse"]["system"] == expected
        return
    router: Final = Router(model_list=[_gemini_deployment("gemini-agent", {})])
    response, sent_bodies = await _count_through_the_messages_endpoint(router, {**body, "model": "gemini-agent"})
    assert response == {"input_tokens": 41, "litellm_count_source": "provider"}
    assert json.loads(sent_bodies[0])["generateContentRequest"]["systemInstruction"] == {"parts": expected}


async def _count_on_a_bridged_provider_count_api(
    request_body: Mapping[str, JsonValue],
    monkeypatch: pytest.MonkeyPatch,
    bedrock_model: str = "bedrock/us.amazon.nova-2-lite-v1:0",
    peer_reply: Mapping[str, JsonValue] = MappingProxyType({"inputTokens": 57}),
    model_info: Mapping[str, JsonValue] = MappingProxyType({}),
    peer_status: int = 200,
) -> tuple[object, tuple[httpx.Request, ...]]:
    from litellm.llms.bedrock.count_tokens import handler as bedrock_count_tokens_handler
    from litellm.llms.bedrock.count_tokens import mantle_handler as bedrock_mantle_count_tokens_handler

    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    peer: Final = _CountTokensPeer(peer_reply, peer_status)
    router: Final = Router(
        model_list=[
            {
                "model_name": "nova-agent",
                "litellm_params": {
                    "model": bedrock_model,
                    "aws_access_key_id": "AKIATESTACCESSKEY",
                    "aws_secret_access_key": "test-secret",
                    "aws_region_name": "us-east-1",
                },
                "model_info": dict(model_info),
            }
        ]
    )
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(peer))
    with (
        patch.object(bedrock_count_tokens_handler, "get_async_httpx_client", return_value=client),
        patch.object(bedrock_mantle_count_tokens_handler, "get_async_httpx_client", return_value=client),
    ):
        response: Final = await _messages_endpoint_count(router, {**request_body, "model": "nova-agent"})
    return response, peer.requests


@pytest.mark.asyncio
async def test_messages_count_tokens_sends_the_edited_messages_to_a_bridged_provider_count_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, sent_bodies = await _count_on_a_bridged_provider_count_api(
        {
            "messages": _agent_turns_with_tool_results(3),
            "tools": [_READ_FILE_TOOL],
            "context_management": _CLEAR_TOOL_USES,
        },
        monkeypatch,
    )

    assert response == {"input_tokens": 57, "litellm_count_source": "provider"}
    assert len(sent_bodies) == 1
    assert _bedrock_counted_request(sent_bodies[0].content).count(_GEMINI_TOOL_OUTPUT) == 1


@pytest.mark.asyncio
async def test_messages_count_tokens_counts_only_empty_text_on_a_bridged_provider_count_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_turn: Final[dict[str, JsonValue]] = {"role": "user", "content": [{"type": "text", "text": ""}]}

    response, sent_bodies = await _count_on_a_bridged_provider_count_api({"messages": [empty_turn]}, monkeypatch)

    assert response == {"input_tokens": 57, "litellm_count_source": "provider"}
    assert len(sent_bodies) == 1


_BEDROCK_CLAUDE_MODEL: Final = "bedrock/us.anthropic.claude-sonnet-5-5"
_CLEAR_THINKING_EDIT: Final[dict[str, JsonValue]] = {"type": "clear_thinking_20251015"}
_COUNTED_ON_MANTLE: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {"token_count_model": {"model": "us.anthropic.claude-sonnet-5-5", "litellm_provider": "bedrock_mantle"}}
)
_COUNTED_ON_RUNTIME: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {"token_count_model": {"model": "us.anthropic.claude-sonnet-5-5", "litellm_provider": "bedrock"}}
)


def _bedrock_claude_count_request(edits: list[JsonValue]) -> Mapping[str, JsonValue]:
    return MappingProxyType(
        {
            "messages": _agent_turns_with_tool_results(3),
            "tools": [_READ_FILE_TOOL],
            "context_management": {"edits": edits},
        }
    )


@pytest.mark.asyncio
async def test_messages_count_tokens_forwards_bedrock_supported_edits_and_their_beta_to_the_mantle_count_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, sent = await _count_on_a_bridged_provider_count_api(
        _bedrock_claude_count_request([*_CLEAR_TOOL_USES_EDITS, _CLEAR_THINKING_EDIT]),
        monkeypatch,
        _BEDROCK_CLAUDE_MODEL,
        MappingProxyType({"input_tokens": 57, "context_management": {"original_input_tokens": 4100}}),
        _COUNTED_ON_MANTLE,
    )

    assert isinstance(response, dict)
    assert (response["input_tokens"], response["context_management"]) == (57, {"original_input_tokens": 4100})
    assert len(sent) == 1
    assert json.loads(sent[0].content)["context_management"] == _CLEAR_TOOL_USES
    assert sent[0].headers["anthropic-beta"] == ANTHROPIC_BETA_HEADER_VALUES.CONTEXT_MANAGEMENT_2025_06_27.value


@pytest.mark.asyncio
async def test_messages_count_tokens_forwards_bedrock_supported_edits_and_their_beta_to_the_runtime_count_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, sent = await _count_on_a_bridged_provider_count_api(
        _bedrock_claude_count_request([*_CLEAR_TOOL_USES_EDITS, _CLEAR_THINKING_EDIT]),
        monkeypatch,
        _BEDROCK_CLAUDE_MODEL,
        model_info=_COUNTED_ON_RUNTIME,
    )

    assert isinstance(response, dict)
    assert response["input_tokens"] == 57
    assert len(sent) == 1
    invoke_body: Final = json.loads(_bedrock_counted_request(sent[0].content))
    assert (invoke_body["context_management"], invoke_body["anthropic_beta"]) == (
        _CLEAR_TOOL_USES,
        [ANTHROPIC_BETA_HEADER_VALUES.CONTEXT_MANAGEMENT_2025_06_27.value],
    )


@pytest.mark.parametrize(
    ("count_options", "region_hints"),
    [({"thinking": {"type": "enabled", "budget_tokens": 1024}}, 0), ({}, 1)],
    ids=["count_options_forwarded", "no_count_options"],
)
@pytest.mark.asyncio
async def test_a_mantle_count_rejecting_the_forwarded_count_options_answers_without_the_region_hint(
    count_options: Mapping[str, JsonValue], region_hints: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    response, sent = await _count_on_a_bridged_provider_count_api(
        {"messages": [{"role": "user", "content": "Read the README"}], **count_options},
        monkeypatch,
        _BEDROCK_CLAUDE_MODEL,
        MappingProxyType(
            {"type": "error", "error": {"type": "invalid_request_error", "message": "thinking: invalid value"}}
        ),
        MappingProxyType(
            {
                "token_count_model": {
                    "model": "us.anthropic.claude-sonnet-5-5",
                    "litellm_provider": "bedrock_mantle",
                    "region": "us-west-2",
                }
            }
        ),
        peer_status=400,
    )

    assert isinstance(response, JSONResponse)
    assert response.status_code == 400
    assert len(sent) == 1
    assert ("thinking" in json.loads(sent[0].content)) == bool(count_options)
    message: Final = json.loads(bytes(response.body))["error"]["message"]
    assert message.count("counts tokens with us.anthropic.claude-sonnet-5-5 in us-west-2") == region_hints


@pytest.mark.asyncio
async def test_messages_count_tokens_sends_no_context_management_to_bedrock_when_no_edit_is_bedrock_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, sent = await _count_on_a_bridged_provider_count_api(
        _bedrock_claude_count_request([_CLEAR_THINKING_EDIT]),
        monkeypatch,
        _BEDROCK_CLAUDE_MODEL,
        MappingProxyType({"input_tokens": 57}),
        _COUNTED_ON_MANTLE,
    )

    assert isinstance(response, dict)
    assert response["input_tokens"] == 57
    assert len(sent) == 1
    assert "context_management" not in json.loads(sent[0].content)
    assert "anthropic-beta" not in sent[0].headers


@pytest.mark.asyncio
async def test_messages_count_tokens_rejects_a_non_string_tool_result_text_before_a_bridged_provider_applies_edits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, sent_bodies = await _count_on_a_bridged_provider_count_api(
        {"messages": _build_log_messages(5), "context_management": _CLEAR_TOOL_USES}, monkeypatch
    )

    assert isinstance(response, JSONResponse)
    assert response.status_code == 400
    assert "tool_result toolu_log content.1.text" in json.loads(bytes(response.body))["error"]["message"]
    assert sent_bodies == ()


@pytest.mark.asyncio
async def test_messages_count_tokens_applies_a_responses_api_deployment_edits_once() -> None:
    peer: Final = _CountTokensPeer({"object": "response.input_tokens", "input_tokens": 71})
    router: Final = Router(
        model_list=[{"model_name": "gpt-agent", "litellm_params": {"model": "openai/gpt-5.5", "api_key": "test-key"}}]
    )

    with patch.object(
        openai_count_tokens_http,
        "get_async_httpx_client",
        return_value=AsyncHTTPHandler(transport=httpx.MockTransport(peer)),
    ):
        response: Final = await _messages_endpoint_count(
            router,
            {
                "model": "gpt-agent",
                "messages": _agent_turns_with_tool_results(3),
                "tools": [_READ_FILE_TOOL],
                "context_management": _CLEAR_TOOL_USES,
            },
        )

    assert response == {"input_tokens": 71, "litellm_count_source": "provider"}
    assert len(peer.requests) == 1
    assert peer.requests[0].content.decode().count(_GEMINI_TOOL_OUTPUT) == 1


_DATABRICKS_CLAUDE_MODEL: Final = "databricks/databricks-claude-sonnet-4-6"


def _databricks_claude_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "databricks-claude-agent",
                "litellm_params": {
                    "model": _DATABRICKS_CLAUDE_MODEL,
                    "api_key": "test-key",
                    "api_base": "https://example.cloud.databricks.com/serving-endpoints",
                },
            }
        ]
    )


@pytest.mark.asyncio
async def test_messages_count_tokens_counts_the_edited_body_on_a_native_messages_deployment_without_a_count_api() -> (
    None
):
    router: Final = _databricks_claude_router()
    unedited_body: Final[dict[str, JsonValue]] = {
        "model": "databricks-claude-agent",
        "messages": _agent_turns_with_tool_results(3),
        "tools": [_READ_FILE_TOOL],
    }

    edited: Final = await _input_tokens(router, {**unedited_body, "context_management": _CLEAR_TOOL_USES})
    unedited: Final = await _input_tokens(router, unedited_body)
    polyfilled: Final = await _input_tokens(
        router, {**unedited_body, "messages": await _messages_the_inference_polyfill_sends(_DATABRICKS_CLAUDE_MODEL)}
    )

    assert edited < unedited
    assert edited == polyfilled


@pytest.mark.asyncio
@pytest.mark.parametrize("drop_params", [False, True])
async def test_messages_count_tokens_on_a_native_messages_deployment_without_a_count_api_rejects_an_invalid_edit(
    drop_params: bool,
) -> None:
    with patch.object(litellm, "drop_params", drop_params):
        response: Final = await _messages_endpoint_count(
            _databricks_claude_router(),
            {
                "model": "databricks-claude-agent",
                "messages": _agent_turns_with_tool_results(3),
                "tools": [_READ_FILE_TOOL],
                "context_management": _INVALID_COMPACT_EDIT,
            },
        )

    assert isinstance(response, JSONResponse)
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_messages_count_tokens_leaves_the_edits_to_a_native_messages_deployment() -> None:
    peer: Final = _CountTokensPeer({"input_tokens": 63})
    router: Final = Router(
        model_list=[
            {
                "model_name": "claude-agent",
                "litellm_params": {"model": "anthropic/claude-sonnet-5-5", "api_key": "test-key"},
            }
        ]
    )

    with patch.object(
        anthropic_count_tokens_handler,
        "get_async_httpx_client",
        return_value=AsyncHTTPHandler(transport=httpx.MockTransport(peer)),
    ):
        response: Final = await _messages_endpoint_count(
            router,
            {
                "model": "claude-agent",
                "messages": _agent_turns_with_tool_results(3),
                "tools": [_READ_FILE_TOOL],
                "context_management": _CLEAR_TOOL_USES,
            },
        )

    assert response == {"input_tokens": 63, "litellm_count_source": "provider"}
    assert len(peer.requests) == 1
    assert peer.requests[0].content.decode().count(_GEMINI_TOOL_OUTPUT) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text", ["hello there", "The quick brown fox jumps over the lazy dog. " * 50], ids=["short", "long"]
)
async def test_call_endpoint_counts_a_prompt_like_the_same_text_sent_as_a_user_message(
    text: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _gemini_router())
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(_gemini_word_counting_peer))

    with patch.object(gemini_count_tokens_handler, "get_async_httpx_client", return_value=client):
        from_prompt: Final = await count_request_tokens(
            request=TokenCountRequest(model="gemini-counted", prompt=text), call_endpoint=True
        )
        from_message: Final = await count_request_tokens(
            request=TokenCountRequest(model="gemini-counted", messages=[{"role": "user", "content": text}]),
            call_endpoint=True,
        )

    assert from_prompt.error is False
    assert from_prompt.total_tokens == from_message.total_tokens == len(text.split())


class _PartnerMessage(BaseModel):
    model_config = ConfigDict(frozen=True)
    content: str = ""


class _PartnerCountRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    messages: tuple[_PartnerMessage, ...] = ()


async def _vertex_partner_word_count(
    model: str, request_data: JsonValue, litellm_params: JsonValue
) -> dict[str, JsonValue]:
    body: Final = _PartnerCountRequest.model_validate(request_data)
    return {"input_tokens": sum(len(message.content.split()) for message in body.messages)}


@pytest.mark.asyncio
async def test_call_endpoint_counts_a_prompt_on_a_vertex_ai_deployment(monkeypatch: pytest.MonkeyPatch) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "vertex-counted",
                "litellm_params": {
                    "model": "vertex_ai/claude-sonnet-5-5",
                    "vertex_project": "test-project",
                    "vertex_location": "us-east5",
                },
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    text: Final = "The quick brown fox jumps over the lazy dog."

    with patch.object(
        VertexAIPartnerModelsTokenCounter, "handle_count_tokens_request", side_effect=_vertex_partner_word_count
    ):
        from_prompt: Final = await count_request_tokens(
            request=TokenCountRequest(model="vertex-counted", prompt=text), call_endpoint=True
        )

    assert (from_prompt.error, from_prompt.total_tokens) == (False, 9)


_FOX: Final = "The quick brown fox jumps over the lazy dog."


_CONVERSATIONS: Final = (
    {"messages": [{"role": "user", "content": _FOX}]},
    {"contents": [{"role": "user", "parts": [{"text": _FOX}]}]},
)


@pytest.mark.asyncio
@pytest.mark.parametrize("conversation", _CONVERSATIONS, ids=["messages", "contents"])
@pytest.mark.parametrize("call_endpoint", [True, False], ids=["provider", "local"])
async def test_prompt_next_to_a_conversation_answers_400_without_drop_params(
    conversation: dict[str, JsonValue], call_endpoint: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _gemini_router())
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(_gemini_word_counting_peer))

    with (
        patch.object(gemini_count_tokens_handler, "get_async_httpx_client", return_value=client),
        pytest.raises(ProxyException) as rejected,
    ):
        await count_request_tokens(
            request=TokenCountRequest(model="gemini-counted", prompt="hi", **conversation), call_endpoint=call_endpoint
        )

    assert (rejected.value.code, rejected.value.param) == ("400", "prompt")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("conversation", "call_endpoint", "global_drop_params", "deployment_drop_params"),
    [
        (_CONVERSATIONS[0], True, False, True),
        (_CONVERSATIONS[1], True, False, True),
        (_CONVERSATIONS[0], False, False, True),
        (_CONVERSATIONS[0], False, True, False),
    ],
    ids=[
        "provider_messages",
        "provider_contents",
        "local_messages",
        "local_messages_global_setting",
    ],
)
async def test_drop_params_counts_a_conversation_without_the_prompt(
    conversation: dict[str, JsonValue],
    call_endpoint: bool,
    global_drop_params: bool,
    deployment_drop_params: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _gemini_router(drop_params=deployment_drop_params))
    monkeypatch.setattr(litellm, "drop_params", global_drop_params)
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(_gemini_word_counting_peer))

    with patch.object(gemini_count_tokens_handler, "get_async_httpx_client", return_value=client):
        with_prompt: Final = await count_request_tokens(
            request=TokenCountRequest(model="gemini-counted", prompt="hi", **conversation), call_endpoint=call_endpoint
        )
        conversation_only: Final = await count_request_tokens(
            request=TokenCountRequest(model="gemini-counted", **conversation), call_endpoint=call_endpoint
        )

    assert with_prompt.error is False
    assert with_prompt.total_tokens == conversation_only.total_tokens > 0


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_conversation", [{"messages": []}, {"contents": []}], ids=["messages", "contents"])
async def test_call_endpoint_prompt_next_to_an_empty_conversation_counts_the_prompt(
    empty_conversation: dict[str, JsonValue], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _gemini_router())
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(_gemini_word_counting_peer))

    with patch.object(gemini_count_tokens_handler, "get_async_httpx_client", return_value=client):
        counted: Final = await count_request_tokens(
            request=TokenCountRequest(model="gemini-counted", prompt=_FOX, **empty_conversation), call_endpoint=True
        )

    assert (counted.error, counted.total_tokens) == (False, 9)


@pytest.mark.asyncio
async def test_local_count_of_a_prompt_next_to_empty_messages_counts_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _gemini_router())

    with_empty: Final = await count_request_tokens(
        request=TokenCountRequest(model="gemini-counted", prompt=_FOX, messages=[])
    )
    alone: Final = await count_request_tokens(request=TokenCountRequest(model="gemini-counted", prompt=_FOX))

    assert with_empty.error is False
    assert with_empty.total_tokens == alone.total_tokens > 0


_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chat_fields",
    [{"system": "You answer in one short sentence. " * 20}, {"tools": [_WEATHER_TOOL]}],
    ids=["system", "tools"],
)
@pytest.mark.parametrize("empty_conversation", [{}, {"messages": []}], ids=["no_messages", "empty_messages"])
async def test_local_count_of_a_prompt_with_system_or_tools_counts_them_like_the_message_form(
    chat_fields: dict[str, JsonValue], empty_conversation: dict[str, JsonValue], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _gemini_router())

    from_prompt: Final = await count_request_tokens(
        request=TokenCountRequest(model="gemini-counted", prompt=_FOX, **empty_conversation, **chat_fields)
    )
    from_message: Final = await count_request_tokens(
        request=TokenCountRequest(model="gemini-counted", messages=[{"role": "user", "content": _FOX}], **chat_fields)
    )
    prompt_alone: Final = await count_request_tokens(request=TokenCountRequest(model="gemini-counted", prompt=_FOX))

    assert from_prompt.error is False
    assert from_prompt.total_tokens == from_message.total_tokens > prompt_alone.total_tokens


_PROVIDER_COUNTED_DEPLOYMENTS: Final = (
    pytest.param(
        {"model": "anthropic/claude-sonnet-5-5", "api_key": "test-key", "api_base": "https://count-tokens.test"},
        id="anthropic",
    ),
    pytest.param(
        {"model": "azure_ai/claude-sonnet-5-5", "api_key": "test-key", "api_base": "https://count-tokens.test"},
        id="azure_ai",
    ),
    pytest.param(
        {"model": "openai/gpt-5.6", "api_key": "test-key", "api_base": "https://count-tokens.test/v1"}, id="openai"
    ),
    pytest.param(
        {
            "model": "bedrock/us.anthropic.claude-sonnet-5-5",
            "aws_access_key_id": "AKIATESTACCESSKEY",
            "aws_secret_access_key": "test-secret",
            "aws_region_name": "us-west-2",
        },
        id="bedrock",
    ),
)


@contextmanager
def _count_apis_answering(peer: Callable[[httpx.Request], httpx.Response]) -> Iterator[None]:
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(peer))
    with (
        patch.object(anthropic_count_tokens_handler, "get_async_httpx_client", return_value=client),
        patch.object(azure_ai_count_tokens_http, "get_async_httpx_client", return_value=client),
        patch.object(bedrock_count_tokens_http, "get_async_httpx_client", return_value=client),
        patch.object(bedrock_mantle_count_tokens_http, "get_async_httpx_client", return_value=client),
        patch.object(openai_count_tokens_http, "get_async_httpx_client", return_value=client),
    ):
        yield


def _route_to_one_deployment(litellm_params: dict[str, JsonValue], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(model_list=[{"model_name": "provider-counted", "litellm_params": litellm_params}]),
    )


_FOX_AS_PROMPT: Final = TokenCountRequest(model="provider-counted", prompt=_FOX)
_FOX_AS_MESSAGE: Final = TokenCountRequest(model="provider-counted", messages=[{"role": "user", "content": _FOX}])


@pytest.mark.asyncio
@pytest.mark.parametrize("litellm_params", _PROVIDER_COUNTED_DEPLOYMENTS)
async def test_call_endpoint_sends_a_prompt_to_the_provider_as_one_user_message(
    litellm_params: dict[str, JsonValue], monkeypatch: pytest.MonkeyPatch
) -> None:
    _route_to_one_deployment(litellm_params, monkeypatch)
    sent_bodies: Final[list[JsonValue]] = []  # mutable-ok: collects what the mock peer receives

    def count_api(request: httpx.Request) -> httpx.Response:
        sent_bodies.append(json.loads(request.content))
        return httpx.Response(
            200, json={"object": "response.input_tokens", "input_tokens": 41, "inputTokens": 41}, request=request
        )

    with _count_apis_answering(count_api):
        from_prompt: Final = await count_request_tokens(request=_FOX_AS_PROMPT, call_endpoint=True)
        from_message: Final = await count_request_tokens(request=_FOX_AS_MESSAGE, call_endpoint=True)

    assert (from_prompt.total_tokens, from_prompt.error) == (41, False)
    assert from_prompt.count_source != "local_estimate"
    assert from_prompt == from_message
    assert len(sent_bodies) == 2 and sent_bodies[0] == sent_bodies[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [404, 503])
@pytest.mark.parametrize("litellm_params", _PROVIDER_COUNTED_DEPLOYMENTS)
async def test_call_endpoint_answers_a_provider_error_on_a_prompt_like_on_the_same_text_sent_as_a_user_message(
    litellm_params: dict[str, JsonValue], status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    _route_to_one_deployment(litellm_params, monkeypatch)

    def count_api(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": {"message": f"scripted {status}"}}, request=request)

    with _count_apis_answering(count_api):
        with pytest.raises(ProxyException) as from_prompt:
            await count_request_tokens(request=_FOX_AS_PROMPT, call_endpoint=True)
        with pytest.raises(ProxyException) as from_message:
            await count_request_tokens(request=_FOX_AS_MESSAGE, call_endpoint=True)

    assert from_prompt.value.code == str(status)
    assert f"scripted {status}" in from_prompt.value.message
    assert (from_prompt.value.code, from_prompt.value.type, from_prompt.value.message) == (
        from_message.value.code,
        from_message.value.type,
        from_message.value.message,
    )


@pytest.mark.asyncio
async def test_framed_stand_in_counts_a_prompt_like_the_same_text_sent_as_a_user_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _framed_kimi(monkeypatch)

    from_prompt: Final = await count_request_tokens(request=TokenCountRequest(model="kimi", prompt=_FOX), call_endpoint=True)
    from_message: Final = await count_request_tokens(
        request=TokenCountRequest(model="kimi", messages=[{"role": "user", "content": _FOX}]), call_endpoint=True
    )
    local_prompt: Final = await count_request_tokens(request=TokenCountRequest(model="kimi", prompt=_FOX))

    assert (from_prompt.count_source, from_prompt.error) == ("local_estimate", False)
    assert from_prompt.total_tokens == from_message.total_tokens > local_prompt.total_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    ["fireworks_ai/accounts/fireworks/models/glm-5", "fireworks_ai/accounts/fireworks/models/deepseek-v4p1-flash"],
    ids=["plain", "framed"],
)
async def test_call_endpoint_counts_a_prompt_on_a_provider_without_a_count_api_as_raw_text(
    model: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _route_to_one_deployment({"model": model, "api_key": "test-key"}, monkeypatch)
    sent: Final[list[httpx.Request]] = []  # mutable-ok: collects what the mock peer receives

    def count_api(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={"input_tokens": 41}, request=request)

    with _count_apis_answering(count_api):
        from_prompt: Final = await count_request_tokens(request=_FOX_AS_PROMPT, call_endpoint=True)
        from_message: Final = await count_request_tokens(request=_FOX_AS_MESSAGE, call_endpoint=True)
    local_prompt: Final = await count_request_tokens(request=_FOX_AS_PROMPT, call_endpoint=False)

    assert sent == []
    assert (from_prompt.count_source, from_prompt.error) == ("local_estimate", False)
    assert from_prompt.total_tokens == local_prompt.total_tokens < from_message.total_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deployment",
    [
        pytest.param(
            {"litellm_params": {"model": "openai/text-embedding-3-small", "api_key": "test-key"}}, id="cost map mode"
        ),
        pytest.param(
            {
                "litellm_params": {"model": "openai/in-house-embedder", "api_key": "test-key"},
                "model_info": {"mode": "embedding"},
            },
            id="configured mode",
        ),
    ],
)
async def test_call_endpoint_counts_a_prompt_on_a_non_chat_deployment_as_raw_text_without_the_provider(
    deployment: dict[str, JsonValue], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "llm_router", Router(model_list=[{"model_name": "provider-counted", **deployment}])
    )
    sent: Final[list[httpx.Request]] = []  # mutable-ok: collects what the mock peer receives

    def count_api(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={"input_tokens": 41}, request=request)

    with _count_apis_answering(count_api):
        from_endpoint: Final = await count_request_tokens(request=_FOX_AS_PROMPT, call_endpoint=True)
    local: Final = await count_request_tokens(request=_FOX_AS_PROMPT, call_endpoint=False)

    assert sent == []
    assert (from_endpoint.total_tokens, from_endpoint.error) == (local.total_tokens, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["chat", "responses"])
async def test_call_endpoint_sends_a_prompt_on_a_chat_mode_deployment_to_the_provider(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "provider-counted",
                    "litellm_params": {
                        "model": "openai/gpt-5.6",
                        "api_key": "test-key",
                        "api_base": "https://count-tokens.test/v1",
                    },
                    "model_info": {"mode": mode},
                }
            ]
        ),
    )
    sent: Final[list[httpx.Request]] = []  # mutable-ok: collects what the mock peer receives

    def count_api(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 41}, request=request)

    with _count_apis_answering(count_api):
        from_prompt: Final = await count_request_tokens(request=_FOX_AS_PROMPT, call_endpoint=True)

    assert (from_prompt.total_tokens, from_prompt.error) == (41, False)
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_call_endpoint_counts_a_prompt_for_a_model_without_a_deployment_as_raw_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(model_list=[{"model_name": "other", "litellm_params": {"model": "openai/gpt-5.6"}}]),
    )
    request: Final = TokenCountRequest(model="deepseek/deepseek-v4-flash", prompt=_FOX)

    from_endpoint: Final = await count_request_tokens(request=request, call_endpoint=True)
    local: Final = await count_request_tokens(request=request, call_endpoint=False)

    assert (from_endpoint.total_tokens, from_endpoint.error) == (local.total_tokens, False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "path"),
    [("anthropic/claude-sonnet-5-5", ""), ("azure_ai/claude-sonnet-5-5", ""), ("openai/gpt-5.6", "/v1")],
    ids=["anthropic", "azure_ai", "openai"],
)
@pytest.mark.parametrize(
    ("row_timeout", "router_timeout"),
    [({"timeout": 0.5}, None), ({"request_timeout": 0.5}, 30.0), ({}, 0.5)],
    ids=["deployment timeout", "deployment request_timeout", "router_settings timeout"],
)
async def test_call_endpoint_answers_a_timeout_when_a_stalled_count_api_outlasts_the_chat_timeout(
    model: str,
    path: str,
    row_timeout: dict[str, JsonValue],
    router_timeout: float | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with socket.create_server(("127.0.0.1", 0)) as never_answers:
        port: Final = never_answers.getsockname()[1]
        litellm_params: Final[dict[str, JsonValue]] = {
            "model": model,
            "api_key": "test-key",
            "api_base": f"http://127.0.0.1:{port}{path}",
        }
        deployment: Final[dict[str, JsonValue]] = {
            "model_name": "provider-counted",
            "litellm_params": {**litellm_params, **row_timeout},
        }
        monkeypatch.setattr(
            litellm.proxy.proxy_server, "llm_router", Router(model_list=[deployment], timeout=router_timeout)
        )

        with pytest.raises(ProxyException) as error:
            async with asyncio.timeout(10):
                await count_request_tokens(request=_FOX_AS_PROMPT, call_endpoint=True)

    assert error.value.code == "408"


@pytest.mark.asyncio
async def test_responses_count_answers_a_timeout_when_a_stalled_count_api_outlasts_the_deployment_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with socket.create_server(("127.0.0.1", 0)) as never_answers:
        port: Final = never_answers.getsockname()[1]
        _route_to_one_deployment(
            {
                "model": "openai/gpt-5.6",
                "api_key": "test-key",
                "api_base": f"http://127.0.0.1:{port}/v1",
                "timeout": 0.5,
            },
            monkeypatch,
        )

        with pytest.raises(ProxyException) as error:
            async with asyncio.timeout(10):
                await count_request_tokens(
                    request=_FOX_AS_MESSAGE,
                    call_endpoint=True,
                    responses_request={"model": "provider-counted", "input": _FOX},
                )

    assert error.value.code == "408"


@pytest.mark.asyncio
async def test_call_endpoint_names_the_status_of_a_count_api_error_with_an_empty_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _route_to_one_deployment(
        {"model": "openai/gpt-5.6", "api_key": "test-key", "api_base": "https://count-tokens.test/v1"}, monkeypatch
    )

    with _count_apis_answering(lambda request: httpx.Response(404, request=request)):
        with pytest.raises(ProxyException) as error:
            await count_request_tokens(request=_FOX_AS_PROMPT, call_endpoint=True)

    assert error.value.code == "404"
    assert "404" in error.value.message


_PINNED_COUNTS: Final = MappingProxyType({"deployment-a.test": 11, "deployment-b.test": 22})


def _pinned_count_peer(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content).get("previous_response_id") != "resp_original":
        return httpx.Response(400, json={"error": {"message": "previous_response_id was not decoded"}}, request=request)
    return httpx.Response(200, json={"input_tokens": _PINNED_COUNTS[request.url.host]}, request=request)


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", ["deployment-a", "deployment-b"])
async def test_responses_count_goes_to_the_deployment_that_served_the_previous_response(
    monkeypatch: pytest.MonkeyPatch, pinned: str
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-group",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "test-key",
                    "api_base": f"https://{identity}.test/v1",
                },
                "model_info": {"id": identity},
            }
            for identity in ("deployment-a", "deployment-b")
        ],
        optional_pre_call_checks=["responses_api_deployment_check"],
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(_pinned_count_peer))
    previous_response_id: Final = ResponsesAPIRequestUtils._build_responses_api_response_id(
        "openai", pinned, "resp_original"
    )

    with patch.object(openai_count_tokens_http, "get_async_httpx_client", return_value=client):
        counts: Final = [
            (
                await count_request_tokens(
                    request=TokenCountRequest(model="gpt-group", messages=[{"role": "user", "content": "again"}]),
                    call_endpoint=True,
                    responses_request={
                        "model": "gpt-group",
                        "input": "again",
                        "previous_response_id": previous_response_id,
                    },
                )
            ).total_tokens
            for _ in range(8)
        ]

    assert counts == [_PINNED_COUNTS[f"{pinned}.test"]] * 8


def _managed_file_id(provider_file_id: str, model_id: str) -> str:
    unified: Final = SpecialEnums.LITELLM_MANAGED_FILE_COMPLETE_STR.value.format(
        "application/pdf", "3f0c9a", "gpt-files", provider_file_id, model_id
    )
    return base64.urlsafe_b64encode(unified.encode()).decode().rstrip("=")


@pytest.mark.asyncio
@pytest.mark.parametrize(("with_mapping", "expected_file_id"), [(False, "file-uploaded"), (True, "file-on-a")])
async def test_responses_count_sends_openai_the_provider_file_id_inference_sends(
    monkeypatch: pytest.MonkeyPatch, with_mapping: bool, expected_file_id: str
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-files",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": "test-key",
                    "api_base": "https://count.test/v1",
                },
                "model_info": {"id": "deployment-a"},
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    managed_id: Final = _managed_file_id("file-uploaded", "deployment-a")
    bodies: Final[list[dict[str, JsonValue]]] = []  # mutable-ok: collects what the mock peer receives

    def count_peer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 49}, request=request)

    with patch.object(
        openai_count_tokens_http,
        "get_async_httpx_client",
        return_value=AsyncHTTPHandler(transport=httpx.MockTransport(count_peer)),
    ):
        result: Final = await count_request_tokens(
            request=TokenCountRequest(model="gpt-files", messages=[{"role": "user", "content": "Summarize"}]),
            call_endpoint=True,
            responses_request={
                "model": "gpt-files",
                "input": [{"role": "user", "content": [{"type": "input_file", "file_id": managed_id}]}],
                **({"model_file_id_mapping": {managed_id: {"deployment-a": "file-on-a"}}} if with_mapping else {}),
            },
        )

    assert (result.error, result.total_tokens) == (False, 49)
    (body,) = bodies
    assert body["input"] == [{"role": "user", "content": [{"type": "input_file", "file_id": expected_file_id}]}]
    assert "model_file_id_mapping" not in body


_ANSWER_SCHEMA: Final[dict[str, JsonValue]] = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


@pytest.mark.asyncio
async def test_responses_count_on_claude_counts_the_chat_request_responses_inference_sends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "claude-counted",
                "litellm_params": {
                    "model": "anthropic/claude-opus-5-5",
                    "api_key": "test-key",
                    "api_base": "https://count-tokens.test",
                },
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    bodies: Final[list[dict[str, JsonValue]]] = []  # mutable-ok: collects what the mock peer receives

    def count_peer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"input_tokens": 77}, request=request)

    responses_tools: Final[list[dict[str, JsonValue]]] = [
        {"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {}}},
        {"type": "web_search"},
        {"type": "file_search", "vector_store_ids": ["vs_docs"]},
    ]
    with patch.object(
        anthropic_count_tokens_handler,
        "get_async_httpx_client",
        return_value=AsyncHTTPHandler(transport=httpx.MockTransport(count_peer)),
    ):
        result: Final = await count_request_tokens(
            request=TokenCountRequest(
                model="claude-counted", messages=[{"role": "user", "content": "Weather?"}], tools=responses_tools
            ),
            call_endpoint=True,
            responses_request={
                "model": "claude-counted",
                "input": "Weather?",
                "tools": responses_tools,
                "tool_choice": "auto",
                "text": {"format": {"type": "json_schema", "name": "answer", "schema": _ANSWER_SCHEMA}},
                "reasoning": {"effort": "low"},
            },
        )

    assert (result.error, result.total_tokens) == (False, 77)
    (body,) = bodies
    tools: Final = body["tools"]
    assert isinstance(tools, list)
    tool_names: Final = [tool["name"] for tool in tools if isinstance(tool, dict)]
    assert sorted(tool_names) == ["get_weather", "litellm_file_search", "web_search"]
    assert any(isinstance(tool, dict) and str(tool.get("type")).startswith("web_search") for tool in tools)
    assert body["tool_choice"] == {"type": "auto"}
    output_config: Final = body["output_config"]
    assert isinstance(output_config, dict)
    assert output_config["format"] == {"type": "json_schema", "schema": _ANSWER_SCHEMA}
    assert "thinking" in body


_WEATHER_TOOL: Final[dict[str, JsonValue]] = {
    "type": "function",
    "name": "get_weather",
    "parameters": {"type": "object", "properties": {}},
}


async def _claude_count(
    monkeypatch: pytest.MonkeyPatch,
    deployment_params: Mapping[str, JsonValue],
    responses_request: Mapping[str, object],
) -> tuple[TokenCountResponse, list[dict[str, JsonValue]]]:
    router: Final = Router(
        model_list=[
            {
                "model_name": "claude-counted",
                "litellm_params": {
                    "model": "anthropic/claude-zeta-9",
                    "api_key": "test-key",
                    "api_base": "https://count-tokens.test",
                    **deployment_params,
                },
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    bodies: Final[list[dict[str, JsonValue]]] = []  # mutable-ok: collects what the mock peer receives

    def count_peer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"input_tokens": 77}, request=request)

    with patch.object(
        anthropic_count_tokens_handler,
        "get_async_httpx_client",
        return_value=AsyncHTTPHandler(transport=httpx.MockTransport(count_peer)),
    ):
        result: Final = await count_request_tokens(
            request=TokenCountRequest(model="claude-counted", messages=[{"role": "user", "content": "Weather?"}]),
            call_endpoint=True,
            responses_request={"model": "claude-counted", **responses_request},
        )
    return result, bodies


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_params", "request_params"),
    [({"drop_params": True}, {}), ({}, {"drop_params": True})],
    ids=["deployment", "request"],
)
async def test_responses_count_on_claude_downgrades_forced_tool_choice_under_drop_params(
    monkeypatch: pytest.MonkeyPatch,
    deployment_params: Mapping[str, JsonValue],
    request_params: Mapping[str, JsonValue],
) -> None:
    monkeypatch.setitem(litellm.model_cost, "claude-zeta-9", {"supports_forced_tool_use": False})

    result, bodies = await _claude_count(
        monkeypatch,
        deployment_params,
        {"input": "Weather?", "tools": [_WEATHER_TOOL], "tool_choice": "required", **request_params},
    )

    assert (result.error, result.total_tokens) == (False, 77)
    (body,) = bodies
    assert body["tool_choice"] == {"type": "auto"}


@pytest.mark.asyncio
async def test_responses_count_on_claude_rejects_forced_tool_choice_without_drop_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(litellm.model_cost, "claude-zeta-9", {"supports_forced_tool_use": False})

    with pytest.raises(ProxyException) as rejected:
        await _claude_count(monkeypatch, {}, {"input": "Weather?", "tools": [_WEATHER_TOOL], "tool_choice": "required"})

    assert (rejected.value.code, "forced tool use" in rejected.value.message) == ("400", True)


def _texts(message: JsonValue) -> list[str]:
    assert isinstance(message, dict)
    content: Final = message["content"]
    if isinstance(content, str):
        return [content]
    assert isinstance(content, list)
    return [str(block["text"]) for block in content if isinstance(block, dict) and "text" in block]


@pytest.mark.asyncio
async def test_responses_count_on_claude_counts_the_turns_previous_response_id_replays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stored_turn: Final = {
        "request_id": "chatcmpl-stored",
        "call_type": "aresponses",
        "session_id": "session-1",
        "proxy_server_request": {"input": "Who won in 1998?", "model": "claude-counted"},
        "response": {
            "id": "chatcmpl-stored",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "The Bulls.",
                        "reasoning_content": "Chicago beat Utah in six games.",
                    },
                    "finish_reason": "stop",
                }
            ],
        },
        "status": "success",
    }

    with patch.object(
        ResponsesSessionHandler,
        "get_all_spend_logs_for_previous_response_id",
        new_callable=AsyncMock,
        return_value=[stored_turn],
    ) as spend_logs:
        result, bodies = await _claude_count(
            monkeypatch,
            {},
            {
                "input": "And in 1999?",
                "previous_response_id": "chatcmpl-stored",
                ADDRESSED_RESPONSE_ID_FIELD: "resp_client_form",
            },
        )

    assert (result.error, result.total_tokens) == (False, 77)
    (body,) = bodies
    messages: Final = body["messages"]
    assert isinstance(messages, list)
    assert list(itertools.chain.from_iterable(map(_texts, messages))) == [
        "Who won in 1998?",
        "The Bulls.",
        "And in 1999?",
    ]
    assert [sorted(message) for message in messages if isinstance(message, dict)] == [["content", "role"]] * 3
    spend_logs.assert_awaited_once_with("chatcmpl-stored", ("chatcmpl-stored", "resp_client_form"))


@pytest.mark.asyncio
async def test_responses_count_on_claude_refuses_to_count_turns_stored_redacted_naming_previous_response_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    redacted_turn: Final = {
        "request_id": "chatcmpl-stored",
        "call_type": "aresponses",
        "session_id": "session-1",
        "proxy_server_request": {
            "messages": [{"role": "user", "content": "redacted-by-litellm"}],
            "prompt": "",
            "input": "",
        },
        "response": {
            "id": "chatcmpl-stored",
            "object": "chat.completion",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "redacted-by-litellm"}, "finish_reason": "stop"}
            ],
        },
        "status": "success",
    }

    with (
        patch.object(
            ResponsesSessionHandler,
            "get_all_spend_logs_for_previous_response_id",
            new_callable=AsyncMock,
            return_value=[redacted_turn],
        ),
        pytest.raises(ProxyException) as refused,
    ):
        await _claude_count(monkeypatch, {}, {"input": "And in 1999?", "previous_response_id": "chatcmpl-stored"})

    assert (refused.value.code, refused.value.type, refused.value.param) == (
        "400",
        "invalid_request_error",
        "previous_response_id",
    )
    assert "cannot be replayed" in refused.value.message


@pytest.mark.asyncio
async def test_responses_count_on_claude_rejects_a_previous_response_id_with_no_stored_turns_on_that_param(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", SimpleNamespace(db=_SpendLogsTable(())))
    with pytest.raises(ProxyException) as rejected:
        await _claude_count(
            monkeypatch,
            {},
            {
                "input": "And in 1999?",
                "previous_response_id": "chatcmpl-lost",
                ADDRESSED_RESPONSE_ID_FIELD: "resp_client_form",
            },
        )

    assert (rejected.value.code, rejected.value.type, rejected.value.param) == (
        "400",
        "invalid_request_error",
        "previous_response_id",
    )
    assert "'resp_client_form' not found" in rejected.value.message


_MULTILINGUAL_TEXT: Final = "日本語のテキストとहिन्दी पाठ और русский текст. " * 20


@pytest.mark.asyncio
async def test_token_counter_counts_a_custom_azure_deployment_name_with_its_base_models_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
):
    azure_params: Final = {"api_key": "sk-test", "api_base": "https://example.openai.azure.com"}
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "named",
                    "litellm_params": {"model": "azure/my-gpt-6", "base_model": "azure/gpt-6.1-sol", **azure_params},
                },
                {"model_name": "served", "litellm_params": {"model": "azure/gpt-6.1-sol", **azure_params}},
            ]
        ),
    )
    messages: Final = [{"role": "user", "content": _MULTILINGUAL_TEXT}]

    named: Final = await count_request_tokens(request=TokenCountRequest(model="named", messages=messages))
    served: Final = await count_request_tokens(request=TokenCountRequest(model="served", messages=messages))

    assert named.total_tokens == served.total_tokens


_LOOKUP_TOOL: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up an order by its id",
            "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
        },
    }
)


_FLASH_BASE_MODEL: Final = "azure_ai/deepseek-v4-flash"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("served_model", "named_params", "named_model_info", "tools"),
    [
        pytest.param(
            "azure_ai/DeepSeek-V4-Flash-0731",
            {"model": "azure_ai/my-flash"},
            {"base_model": _FLASH_BASE_MODEL},
            [dict(_LOOKUP_TOOL)],
            id="model_info base_model, one tool",
        ),
        pytest.param(
            "azure_ai/DeepSeek-V4-Flash-0731",
            {"model": "azure_ai/my-flash"},
            {"base_model": _FLASH_BASE_MODEL},
            None,
            id="model_info base_model, text only",
        ),
        pytest.param(
            "azure_ai/DeepSeek-V4-Flash-0731",
            {"model": "azure_ai/my-flash", "base_model": _FLASH_BASE_MODEL},
            {},
            [dict(_LOOKUP_TOOL)],
            id="litellm_params base_model",
        ),
        pytest.param(
            "anthropic/claude-opus-5-5",
            {"model": "anthropic/my-opus"},
            {"base_model": "anthropic/claude-opus-5-5"},
            None,
            id="provider-prefixed claude base_model",
        ),
    ],
)
async def test_token_counter_counts_a_custom_named_deployment_like_the_base_model_it_declares(
    monkeypatch: pytest.MonkeyPatch,
    served_model: str,
    named_params: Mapping[str, str],
    named_model_info: Mapping[str, str],
    tools: list[dict[str, JsonValue]] | None,
) -> None:
    credentials: Final = {"api_key": "sk-test", "api_base": "https://example.services.ai.azure.com"}
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.llm_router",
        Router(
            model_list=[
                {
                    "model_name": "named",
                    "litellm_params": {**named_params, **credentials},
                    "model_info": dict(named_model_info),
                },
                {"model_name": "served", "litellm_params": {"model": served_model, **credentials}},
            ]
        ),
    )
    messages: Final = [{"role": "user", "content": _MULTILINGUAL_TEXT}]

    named: Final = await _token_counter_route(TokenCountRequest(model="named", messages=messages, tools=tools))
    served: Final = await _token_counter_route(TokenCountRequest(model="served", messages=messages, tools=tools))

    assert named.total_tokens == served.total_tokens


@pytest.fixture
def no_huggingface_tokenizer_loaded() -> Iterator[None]:
    _HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES.flush_cache()
    litellm.utils._select_custom_tokenizer_helper.cache_clear()
    yield
    _HUGGINGFACE_TOKENIZER_LOAD_OUTCOMES.flush_cache()
    litellm.utils._select_custom_tokenizer_helper.cache_clear()


_LLAMA_3_HUB_TOKENIZER: Final = "Xenova/llama-3-tokenizer"


async def _token_counter_route(request: TokenCountRequest, call_endpoint: bool = False) -> TokenCountResponse:
    return await token_counter(
        request=request,
        http_request=_json_request({}, "python-httpx/0.28.1"),
        fastapi_response=Response(),
        user_api_key_dict=UserAPIKeyAuth(),
        call_endpoint=call_endpoint,
    )


def _stub_hub_downloads(monkeypatch: pytest.MonkeyPatch, download: Callable[[str], None]) -> None:
    downloaded: Final = litellm.utils._load_huggingface_tokenizer("deepseek")

    def from_pretrained(identifier: str, revision: str = "main", token: str | None = None) -> HuggingFace:
        download(identifier)
        return downloaded

    monkeypatch.setattr(litellm.utils.tokenizer_dispatch, "from_pretrained", from_pretrained)


def _hanging_llama_download(
    monkeypatch: pytest.MonkeyPatch, download_started: threading.Event, hub_released: threading.Event
) -> None:
    def llama_download_hangs(identifier: str) -> None:
        if identifier == _LLAMA_3_HUB_TOKENIZER:
            download_started.set()
            hub_released.wait(10)

    _stub_hub_downloads(monkeypatch, llama_download_hangs)


@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
def test_custom_named_llama_deployment_counts_with_tiktoken_while_its_tokenizer_download_hangs(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.llm_router",
        Router(
            model_list=[
                {
                    "model_name": "my-llama",
                    "litellm_params": {"model": "hosted_vllm/my-llama", "api_base": "http://127.0.0.1:9/v1"},
                    "model_info": {"base_model": "hosted_vllm/meta-llama/Llama-3.3-70B-Instruct"},
                }
            ]
        ),
    )
    download_started: Final = threading.Event()
    hub_released: Final = threading.Event()
    downloads: Final[list[str]] = []

    def hanging_download(identifier: str) -> None:
        downloads.append(identifier)
        download_started.set()
        hub_released.wait(10)

    _stub_hub_downloads(monkeypatch, hanging_download)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_WAIT_SECONDS", 30)

    async def tokenizer_type() -> str:
        response: Final = await _token_counter_route(
            TokenCountRequest(model="my-llama", messages=[{"role": "user", "content": "What is new?"}])
        )
        return response.tokenizer_type or ""

    async def burst_past_the_wait(loop: _SkippableClockLoop) -> tuple[str, ...]:
        try:
            burst: Final = asyncio.gather(*(tokenizer_type() for _ in range(20)))
            await asyncio.to_thread(download_started.wait, 10)
            loop.skip(31)
            return tuple(await asyncio.wait_for(burst, 8))
        finally:
            hub_released.set()

    assert set(_run_on_skippable_clock(burst_past_the_wait)) == {"openai_tokenizer"}
    assert downloads == [_LLAMA_3_HUB_TOKENIZER]


@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
def test_custom_named_deepseek_deployment_keeps_its_bundled_tokenizer_while_a_hub_download_fills_the_load_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.llm_router",
        Router(
            model_list=[
                {
                    "model_name": "my-llama",
                    "litellm_params": {"model": "hosted_vllm/my-llama", "api_base": "http://127.0.0.1:9/v1"},
                    "model_info": {"base_model": "hosted_vllm/meta-llama/Llama-3.3-70B-Instruct"},
                },
                {
                    "model_name": "my-deepseek",
                    "litellm_params": {"model": "hosted_vllm/my-deepseek", "api_base": "http://127.0.0.1:9/v1"},
                    "model_info": {"base_model": "hosted_vllm/deepseek-ai/DeepSeek-V4-Flash"},
                },
            ]
        ),
    )
    download_started: Final = threading.Event()
    hub_released: Final = threading.Event()
    _hanging_llama_download(monkeypatch, download_started, hub_released)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_MAX_RUNNING", 1)

    async def tokenizer_type(model: str) -> str:
        response: Final = await _token_counter_route(
            TokenCountRequest(model=model, messages=[{"role": "user", "content": "What is new?"}])
        )
        return response.tokenizer_type or ""

    async def deepseek_while_the_llama_download_hangs() -> str:
        llama: Final = asyncio.ensure_future(tokenizer_type("my-llama"))
        try:
            await asyncio.to_thread(download_started.wait, 10)
            return await asyncio.wait_for(tokenizer_type("my-deepseek"), 5)
        finally:
            hub_released.set()
            await llama

    assert asyncio.run(deepseek_while_the_llama_download_hangs()) == "huggingface_tokenizer"


@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
@pytest.mark.parametrize(
    "model_info",
    [{}, {"base_model": "hosted_vllm/meta-llama/Llama-3.3-70B-Instruct"}],
    ids=["no base_model", "base_model naming its own model"],
)
def test_named_llama_deployment_keeps_waiting_for_its_slow_tokenizer_download(
    monkeypatch: pytest.MonkeyPatch, model_info: dict[str, str]
) -> None:
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.llm_router",
        Router(
            model_list=[
                {
                    "model_name": "llama-3.3-70b",
                    "litellm_params": {
                        "model": "hosted_vllm/meta-llama/Llama-3.3-70B-Instruct",
                        "api_base": "http://127.0.0.1:9/v1",
                    },
                    "model_info": model_info,
                }
            ]
        ),
    )
    download_started: Final = threading.Event()
    hub_released: Final = threading.Event()
    _hanging_llama_download(monkeypatch, download_started, hub_released)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_WAIT_SECONDS", 30)

    async def tokenizer_type() -> str:
        response: Final = await _token_counter_route(
            TokenCountRequest(model="llama-3.3-70b", messages=[{"role": "user", "content": "What is new?"}])
        )
        return response.tokenizer_type or ""

    async def count_past_the_wait(loop: _SkippableClockLoop) -> tuple[str, ...]:
        try:
            count: Final = asyncio.ensure_future(tokenizer_type())
            await asyncio.to_thread(download_started.wait, 10)
            loop.skip(31)
            await asyncio.wait({count}, timeout=1)
        finally:
            hub_released.set()
        return (await asyncio.wait_for(count, 8),)

    assert _run_on_skippable_clock(count_past_the_wait) == ("huggingface_tokenizer",)


def _custom_named_llama_router(model_info: Mapping[str, object]) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "my-llama",
                "litellm_params": {"model": "hosted_vllm/my-llama", "api_base": "http://127.0.0.1:9/v1"},
                "model_info": {"base_model": "hosted_vllm/meta-llama/Llama-3.3-70B-Instruct", **model_info},
            }
        ]
    )


async def _my_llama_tokenizer_type() -> str:
    response: Final = await _token_counter_route(
        TokenCountRequest(model="my-llama", messages=[{"role": "user", "content": "What is new?"}])
    )
    return response.tokenizer_type or ""


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
async def test_custom_named_llama_deployment_counts_with_its_base_models_tokenizer_once_downloaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _custom_named_llama_router({}))
    _stub_hub_downloads(monkeypatch, lambda identifier: None)

    assert await _my_llama_tokenizer_type() == "huggingface_tokenizer"


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
@pytest.mark.parametrize(
    ("model", "base_model"),
    [
        pytest.param(
            "anthropic/claude-sonnet-5-5", "bedrock/us.anthropic.claude-sonnet-5-5", id="bundled claude tokenizer"
        ),
        pytest.param(
            "databricks/databricks-meta-llama-3-3-70b-instruct",
            "bedrock/meta.llama3-3-70b-instruct-v1:0",
            id="hub llama tokenizer",
        ),
    ],
)
async def test_base_model_without_a_tokenizer_leaves_the_deployment_on_its_own_models_tokenizer(
    monkeypatch: pytest.MonkeyPatch, model: str, base_model: str
) -> None:
    credentials: Final = {"api_key": "sk-test", "api_base": "http://127.0.0.1:9/v1"}
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.llm_router",
        Router(
            model_list=[
                {
                    "model_name": "based",
                    "litellm_params": {"model": model, **credentials},
                    "model_info": {"base_model": base_model},
                },
                {"model_name": "own", "litellm_params": {"model": model, **credentials}},
            ]
        ),
    )
    _stub_hub_downloads(monkeypatch, lambda identifier: None)
    messages: Final = [{"role": "user", "content": _MULTILINGUAL_TEXT}]

    based: Final = await _token_counter_route(TokenCountRequest(model="based", messages=messages))
    own: Final = await _token_counter_route(TokenCountRequest(model="own", messages=messages))

    assert (based.tokenizer_type, based.total_tokens) == ("huggingface_tokenizer", own.total_tokens)


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
async def test_deployment_with_a_custom_tokenizer_never_waits_for_its_base_models_tokenizer_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        _custom_named_llama_router(
            {"custom_tokenizer": {"identifier": "lit-tests/my-llama", "revision": "main", "auth_token": None}}
        ),
    )
    hub_released: Final = threading.Event()
    downloads: Final[list[str]] = []

    def llama_download_hangs(identifier: str) -> None:
        downloads.append(identifier)
        if identifier == _LLAMA_3_HUB_TOKENIZER:
            hub_released.wait(10)

    _stub_hub_downloads(monkeypatch, llama_download_hangs)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_WAIT_SECONDS", 30)
    try:
        tokenizer_type: Final = await asyncio.wait_for(_my_llama_tokenizer_type(), 5)
    finally:
        hub_released.set()

    assert tokenizer_type == "huggingface_tokenizer"
    assert downloads == ["lit-tests/my-llama"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
async def test_cooling_down_deployment_with_a_custom_tokenizer_never_downloads_its_base_models_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = _custom_named_llama_router(
        {
            "id": "my-llama-deployment",
            "custom_tokenizer": {"identifier": "lit-tests/my-llama", "revision": "main", "auth_token": None},
        }
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    downloads: Final[list[str]] = []
    _stub_hub_downloads(monkeypatch, downloads.append)
    router.health().cooldowns.add_deployment_to_cooldown(
        model_id="my-llama-deployment",
        original_exception=Exception("rate limited"),
        exception_status=429,
        cooldown_time=60,
    )

    assert await _my_llama_tokenizer_type() == "openai_tokenizer"
    assert downloads == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
async def test_custom_named_deployments_whose_base_models_share_a_tokenizer_download_it_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": name,
                    "litellm_params": {"model": f"hosted_vllm/{name}", "api_base": "http://127.0.0.1:9/v1"},
                    "model_info": {"base_model": f"hosted_vllm/meta-llama/{base_model}"},
                }
                for name, base_model in (
                    ("my-llama-70b", "Llama-3.3-70B-Instruct"),
                    ("my-llama-8b", "Llama-3.1-8B-Instruct"),
                )
            ]
        ),
    )
    download_started: Final = threading.Event()
    second_download: Final = threading.Event()
    hub_released: Final = threading.Event()
    downloads: Final[list[str]] = []

    def hanging_download(identifier: str) -> None:
        downloads.append(identifier)
        (second_download if download_started.is_set() else download_started).set()
        hub_released.wait(10)

    _stub_hub_downloads(monkeypatch, hanging_download)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_WAIT_SECONDS", 30)

    async def tokenizer_type(model: str) -> str:
        response: Final = await _token_counter_route(
            TokenCountRequest(model=model, messages=[{"role": "user", "content": "What is new?"}])
        )
        return response.tokenizer_type or ""

    first: Final = asyncio.ensure_future(tokenizer_type("my-llama-70b"))
    try:
        await asyncio.to_thread(download_started.wait, 10)
        second: Final = asyncio.ensure_future(tokenizer_type("my-llama-8b"))
        await asyncio.to_thread(second_download.wait, 0.5)
    finally:
        hub_released.set()

    assert await asyncio.wait_for(asyncio.gather(first, second), 8) == ["huggingface_tokenizer"] * 2
    assert downloads == [_LLAMA_3_HUB_TOKENIZER]


@pytest.mark.asyncio
async def test_deployment_whose_own_model_has_a_tokenizer_keeps_it_when_base_model_names_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    credentials: Final = {"api_key": "sk-test", "api_base": "http://127.0.0.1:9/v1"}
    own_model: Final = "hosted_vllm/deepseek-ai/DeepSeek-V4-Flash"
    base_model: Final = "anthropic/claude-opus-5-5"
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "based",
                    "litellm_params": {"model": own_model, **credentials},
                    "model_info": {"base_model": base_model},
                },
                {"model_name": "own", "litellm_params": {"model": own_model, **credentials}},
                {"model_name": "base", "litellm_params": {"model": base_model, **credentials}},
            ]
        ),
    )
    messages: Final = [{"role": "user", "content": _MULTILINGUAL_TEXT}]

    based, own, base = [
        (await _token_counter_route(TokenCountRequest(model=name, messages=messages))).total_tokens
        for name in ("based", "own", "base")
    ]

    assert based == own != base


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
async def test_framed_count_still_estimates_while_base_model_tokenizer_downloads_hang(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counter: Final = _ScriptedCounter({"us.moonshotai.kimi-k3": _provider_reply("kimi", status_code=400)})
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "my-llama",
                    "litellm_params": {"model": "hosted_vllm/my-llama", "api_base": "http://127.0.0.1:9/v1"},
                    "model_info": {"base_model": "hosted_vllm/meta-llama/Llama-3.3-70B-Instruct"},
                },
                {
                    "model_name": "kimi",
                    "litellm_params": {"model": "bedrock/us.moonshotai.kimi-k3"},
                    "model_info": {
                        "custom_tokenizer": {"identifier": "lit-tests/kimi", "revision": "main", "auth_token": None}
                    },
                },
            ]
        ),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )
    download_started: Final = threading.Event()
    hub_released: Final = threading.Event()
    _hanging_llama_download(monkeypatch, download_started, hub_released)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_MAX_RUNNING", 1)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_WAIT_SECONDS", 30)
    llama: Final = asyncio.ensure_future(
        _token_counter_route(
            TokenCountRequest(model="my-llama", messages=[{"role": "user", "content": "What is new?"}])
        )
    )
    try:
        await asyncio.to_thread(download_started.wait, 10)
        framed: Final = await asyncio.wait_for(_count_status("kimi"), 5)
    finally:
        hub_released.set()
        await llama

    assert framed == "local_estimate"


@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
def test_framed_custom_named_deployment_counts_like_before_while_its_base_model_tokenizer_download_hangs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counter: Final = _ScriptedCounter({"us.moonshotai.kimi-k3": _provider_reply("kimi", status_code=400)})
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "framed-llama",
                    "litellm_params": {"model": "bedrock/us.moonshotai.kimi-k3"},
                    "model_info": {
                        "base_model": "hosted_vllm/meta-llama/Llama-3.3-70B-Instruct",
                        "token_count_framing": 7,
                    },
                }
            ]
        ),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )
    download_started: Final = threading.Event()
    hub_released: Final = threading.Event()
    _hanging_llama_download(monkeypatch, download_started, hub_released)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_WAIT_SECONDS", 30)

    async def count_past_the_wait(loop: _SkippableClockLoop) -> tuple[str, ...]:
        try:
            count: Final = asyncio.ensure_future(_count_status("framed-llama"))
            await asyncio.to_thread(download_started.wait, 10)
            loop.skip(31)
            return (await asyncio.wait_for(count, 8),)
        finally:
            hub_released.set()

    assert _run_on_skippable_clock(count_past_the_wait) == ("local_estimate",)


def _self_hosted_router(*deployments: tuple[str, str, object]) -> Router:
    return Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {"model": f"hosted_vllm/{model}", "api_base": "http://127.0.0.1:9/v1"},
                "model_info": {} if custom_tokenizer is None else {"custom_tokenizer": custom_tokenizer},
            }
            for name, model, custom_tokenizer in deployments
        ]
    )


async def _counted_by(model: str) -> str:
    try:
        response: Final = await _token_counter_route(
            TokenCountRequest(model=model, messages=[{"role": "user", "content": "What is new?"}])
        )
    except ProxyException as e:
        return f"{e.code} {e.message}"
    return f"{response.tokenizer_type} {response.total_tokens}"


@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
def test_count_with_a_custom_tokenizer_still_downloading_answers_503_until_the_download_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identifier: Final = "lit-tests/hanging-custom-tokenizer"
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        _self_hosted_router(("custom", "my-chat", {"identifier": identifier, "revision": "main", "auth_token": None})),
    )
    download_started: Final = threading.Event()
    hub_released: Final = threading.Event()
    downloads: Final[list[str]] = []

    def hanging_download(identifier: str) -> None:
        downloads.append(identifier)
        download_started.set()
        hub_released.wait(10)

    _stub_hub_downloads(monkeypatch, hanging_download)
    monkeypatch.setattr(litellm.proxy.proxy_server, "CUSTOM_TOKENIZER_LOAD_WAIT_SECONDS", 30)

    async def past_the_wait_then_after_the_download(loop: _SkippableClockLoop) -> tuple[str, ...]:
        first: Final = asyncio.ensure_future(_counted_by("custom"))
        try:
            await asyncio.to_thread(download_started.wait, 10)
            loop.skip(31)
            past_the_wait: Final = await asyncio.wait_for(first, 8)
            while_downloading: Final = await asyncio.wait_for(_counted_by("custom"), 8)
        finally:
            hub_released.set()
        monkeypatch.setattr(litellm.proxy.proxy_server, "CUSTOM_TOKENIZER_LOAD_WAIT_SECONDS", 1000)
        downloaded: Final = await asyncio.wait_for(_counted_by("custom"), 8)
        return past_the_wait, while_downloading, downloaded

    past_the_wait, while_downloading, downloaded = _run_on_skippable_clock(past_the_wait_then_after_the_download)

    assert past_the_wait == while_downloading
    assert past_the_wait.startswith("503 ") and identifier in past_the_wait and "still loading" in past_the_wait
    assert downloaded.startswith("huggingface_tokenizer ")
    assert downloads == [identifier]


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
@pytest.mark.parametrize(
    ("identifier", "reuse_seconds", "second_outcome", "attempts"),
    [
        ("lit-tests/failed-custom-tokenizer-reused", 1e9, "503", 1),
        ("lit-tests/failed-custom-tokenizer-retried", 1e-9, "huggingface_tokenizer", 2),
    ],
    ids=["within_the_window", "after_the_window"],
)
async def test_count_with_a_custom_tokenizer_that_failed_to_load_answers_503_until_the_retry_window_passes(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    identifier: str,
    reuse_seconds: float,
    second_outcome: str,
    attempts: int,
) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        _self_hosted_router(
            ("custom", "my-chat", {"identifier": identifier, "revision": "main", "auth_token": "hf_secret_token"})
        ),
    )
    downloaded: Final = litellm.utils._load_huggingface_tokenizer("deepseek")
    downloads: Final[list[str]] = []

    def hub_down_once(identifier: str, revision: str = "main", token: str | None = None) -> HuggingFace:
        downloads.append(identifier)
        if len(downloads) == 1:
            raise OSError(f"401 Unauthorized for token {token}")
        return downloaded

    monkeypatch.setattr(litellm.utils.tokenizer_dispatch, "from_pretrained", hub_down_once)
    monkeypatch.setattr(litellm.proxy.proxy_server, "CUSTOM_TOKENIZER_RETRY_SECONDS", reuse_seconds)
    verbose_proxy_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.DEBUG, logger=verbose_proxy_logger.name):
            first: Final = await _counted_by("custom")
            second: Final = await _counted_by("custom")
    finally:
        verbose_proxy_logger.removeHandler(caplog.handler)
    warnings: Final = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]

    assert first.startswith("503 ") and identifier in first and "could not be loaded" in first
    assert second.split()[0] == second_outcome
    assert len(downloads) == attempts
    assert any(identifier in message and "OSError" in message for message in warnings)
    assert "hf_secret_token" not in first + second
    assert not any("hf_secret_token" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
async def test_deployments_sharing_a_custom_tokenizer_download_it_once(monkeypatch: pytest.MonkeyPatch) -> None:
    shared: Final = {"identifier": "lit-tests/shared-custom-tokenizer", "revision": "main", "auth_token": None}
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        _self_hosted_router(("chat-a", "my-chat-a", shared), ("chat-b", "my-chat-b", shared)),
    )
    download_started: Final = threading.Event()
    second_download: Final = threading.Event()
    hub_released: Final = threading.Event()
    downloads: Final[list[str]] = []

    def hanging_download(identifier: str) -> None:
        downloads.append(identifier)
        (second_download if download_started.is_set() else download_started).set()
        hub_released.wait(10)

    _stub_hub_downloads(monkeypatch, hanging_download)
    monkeypatch.setattr(litellm.proxy.proxy_server, "CUSTOM_TOKENIZER_LOAD_WAIT_SECONDS", 30)

    first: Final = asyncio.ensure_future(_counted_by("chat-a"))
    try:
        await asyncio.to_thread(download_started.wait, 10)
        second: Final = asyncio.ensure_future(_counted_by("chat-b"))
        await asyncio.to_thread(second_download.wait, 0.5)
    finally:
        hub_released.set()
    counted: Final = await asyncio.wait_for(asyncio.gather(first, second), 8)

    assert [tokenizer_type for tokenizer_type, _ in map(str.split, counted)] == ["huggingface_tokenizer"] * 2
    assert downloads == [shared["identifier"]]


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
async def test_custom_tokenizer_past_the_load_cap_counts_once_a_slot_frees_within_the_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_tokenizer: Final = "lit-tests/first-custom-tokenizer"
    second_tokenizer: Final = "lit-tests/second-custom-tokenizer"
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        _self_hosted_router(
            ("chat-a", "my-chat-a", {"identifier": first_tokenizer, "revision": "main", "auth_token": None}),
            ("chat-b", "my-chat-b", {"identifier": second_tokenizer, "revision": "main", "auth_token": None}),
        ),
    )
    first_download_started: Final = threading.Event()
    hub_released: Final = threading.Event()
    downloads: Final[list[str]] = []

    def slow_first_download(identifier: str) -> None:
        downloads.append(identifier)
        if identifier == first_tokenizer:
            first_download_started.set()
            hub_released.wait(10)

    _stub_hub_downloads(monkeypatch, slow_first_download)
    monkeypatch.setattr(litellm.proxy.proxy_server, "CUSTOM_TOKENIZER_LOAD_MAX_RUNNING", 1)
    monkeypatch.setattr(litellm.proxy.proxy_server, "CUSTOM_TOKENIZER_LOAD_WAIT_SECONDS", 30)

    first: Final = asyncio.ensure_future(_counted_by("chat-a"))
    try:
        await asyncio.to_thread(first_download_started.wait, 10)
        second: Final = asyncio.ensure_future(_counted_by("chat-b"))
        await asyncio.wait((second,), timeout=0.5)
    finally:
        hub_released.set()
    counted: Final = await asyncio.wait_for(asyncio.gather(first, second), 8)

    assert [answer.split()[0] for answer in counted] == ["huggingface_tokenizer"] * 2
    assert downloads == [first_tokenizer, second_tokenizer]


@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
def test_loaded_custom_tokenizer_keeps_counting_after_the_retry_window_while_other_downloads_fill_every_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: Final = "lit-tests/loaded-custom-tokenizer"
    stuck: Final = "lit-tests/stuck-custom-tokenizer"
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        _self_hosted_router(
            ("loaded", "my-chat-a", {"identifier": loaded, "revision": "main", "auth_token": None}),
            ("stuck", "my-chat-b", {"identifier": stuck, "revision": "main", "auth_token": None}),
        ),
    )
    stuck_download_started: Final = threading.Event()
    hub_released: Final = threading.Event()

    def stuck_download(identifier: str) -> None:
        if identifier == stuck:
            stuck_download_started.set()
            hub_released.wait(10)

    _stub_hub_downloads(monkeypatch, stuck_download)
    monkeypatch.setattr(litellm.proxy.proxy_server, "CUSTOM_TOKENIZER_LOAD_MAX_RUNNING", 1)
    monkeypatch.setattr(litellm.proxy.proxy_server, "CUSTOM_TOKENIZER_LOAD_WAIT_SECONDS", 30)
    monkeypatch.setattr(litellm.proxy.proxy_server, "CUSTOM_TOKENIZER_RETRY_SECONDS", 60)

    async def count_past_the_window_while_the_slot_is_held(loop: _SkippableClockLoop) -> tuple[str, ...]:
        first: Final = await _counted_by("loaded")
        holding_the_slot: Final = asyncio.ensure_future(_counted_by("stuck"))
        try:
            await asyncio.to_thread(stuck_download_started.wait, 10)
            loop.skip(61)
            past_the_window: Final = await asyncio.wait_for(_counted_by("loaded"), 8)
        finally:
            hub_released.set()
        await asyncio.wait_for(holding_the_slot, 8)
        return first, past_the_window

    first, past_the_window = _run_on_skippable_clock(count_past_the_window_while_the_slot_is_held)

    assert first.startswith("huggingface_tokenizer ")
    assert past_the_window == first



def _pinned_custom_tokenizer(identifier: str) -> dict[str, str | None]:
    return {"identifier": identifier, "revision": "main", "auth_token": None}


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
async def test_custom_tokenizer_download_slower_than_the_fall_back_wait_still_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identifier: Final = "lit-tests/slow-custom-tokenizer"
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        _self_hosted_router(("custom", "my-chat", _pinned_custom_tokenizer(identifier))),
    )
    download_finished: Final = threading.Event()

    def slow_download(_identifier: str) -> None:
        download_finished.wait(0.5)

    _stub_hub_downloads(monkeypatch, slow_download)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_WAIT_SECONDS", 0.05)
    monkeypatch.setattr(litellm.proxy.proxy_server, "CUSTOM_TOKENIZER_LOAD_WAIT_SECONDS", 30)

    counted: Final = await asyncio.wait_for(_counted_by("custom"), 8)

    assert counted.startswith("huggingface_tokenizer ")


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
async def test_custom_tokenizer_queued_behind_another_download_gets_the_full_wait_once_its_download_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ahead: Final = "lit-tests/ahead-in-line-custom-tokenizer"
    behind: Final = "lit-tests/behind-in-line-custom-tokenizer"
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        _self_hosted_router(
            ("ahead", "my-chat-a", _pinned_custom_tokenizer(ahead)),
            ("behind", "my-chat-b", _pinned_custom_tokenizer(behind)),
        ),
    )
    ahead_started: Final = threading.Event()
    ahead_released: Final = threading.Event()
    behind_released: Final = threading.Event()

    def downloads_in_line(identifier: str) -> None:
        if identifier == ahead:
            ahead_started.set()
            ahead_released.wait(10)
        if identifier == behind:
            behind_released.wait(10)

    _stub_hub_downloads(monkeypatch, downloads_in_line)
    monkeypatch.setattr(litellm.proxy.proxy_server, "CUSTOM_TOKENIZER_LOAD_MAX_RUNNING", 1)
    monkeypatch.setattr(litellm.proxy.proxy_server, "CUSTOM_TOKENIZER_LOAD_WAIT_SECONDS", 2)

    first: Final = asyncio.ensure_future(_counted_by("ahead"))
    try:
        await asyncio.to_thread(ahead_started.wait, 10)
        second: Final = asyncio.ensure_future(_counted_by("behind"))
        await asyncio.sleep(1)
        ahead_released.set()
        await asyncio.wait((second,), timeout=1.5)
    finally:
        ahead_released.set()
        behind_released.set()
    counted: Final = await asyncio.wait_for(asyncio.gather(first, second), 8)

    assert [answer.split()[0] for answer in counted] == ["huggingface_tokenizer"] * 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
@pytest.mark.parametrize(
    "framed_model_info",
    [{}, {"custom_tokenizer": _pinned_custom_tokenizer("lit-tests/framed-deployment-custom-tokenizer")}],
    ids=["model name tokenizer", "own custom tokenizer"],
)
async def test_framed_count_still_estimates_while_custom_tokenizer_downloads_fill_every_slot(
    monkeypatch: pytest.MonkeyPatch, framed_model_info: dict[str, dict[str, str | None]]
) -> None:
    stuck: Final = "lit-tests/stuck-custom-tokenizer"
    counter: Final = _ScriptedCounter({"us.moonshotai.kimi-k3": _provider_reply("kimi", status_code=400)})
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "stuck",
                    "litellm_params": {"model": "hosted_vllm/my-chat", "api_base": "http://127.0.0.1:9/v1"},
                    "model_info": {"custom_tokenizer": _pinned_custom_tokenizer(stuck)},
                },
                {
                    "model_name": "kimi",
                    "litellm_params": {"model": "bedrock/us.moonshotai.kimi-k3"},
                    "model_info": framed_model_info,
                },
            ]
        ),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )
    download_started: Final = threading.Event()
    hub_released: Final = threading.Event()

    def stuck_download(identifier: str) -> None:
        if identifier == stuck:
            download_started.set()
            hub_released.wait(10)

    _stub_hub_downloads(monkeypatch, stuck_download)
    monkeypatch.setattr(litellm.proxy.proxy_server, "CUSTOM_TOKENIZER_LOAD_MAX_RUNNING", 1)
    holding_the_slot: Final = asyncio.ensure_future(_counted_by("stuck"))
    try:
        await asyncio.to_thread(download_started.wait, 10)
        framed: Final = await asyncio.wait_for(_count_status("kimi"), 5)
    finally:
        hub_released.set()
        await asyncio.wait_for(holding_the_slot, 8)

    assert framed == "local_estimate"


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
async def test_framed_count_estimates_with_a_custom_tokenizer_another_count_is_queued_for_behind_full_download_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stuck: Final = "lit-tests/stuck-custom-tokenizer"
    shared: Final = "lit-tests/shared-custom-tokenizer"
    counter: Final = _ScriptedCounter({"us.moonshotai.kimi-k3": _provider_reply("kimi", status_code=400)})
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "stuck",
                    "litellm_params": {"model": "hosted_vllm/my-chat-a", "api_base": "http://127.0.0.1:9/v1"},
                    "model_info": {"custom_tokenizer": _pinned_custom_tokenizer(stuck)},
                },
                {
                    "model_name": "queued",
                    "litellm_params": {"model": "hosted_vllm/my-chat-b", "api_base": "http://127.0.0.1:9/v1"},
                    "model_info": {"custom_tokenizer": _pinned_custom_tokenizer(shared)},
                },
                {
                    "model_name": "kimi",
                    "litellm_params": {"model": "bedrock/us.moonshotai.kimi-k3"},
                    "model_info": {"custom_tokenizer": _pinned_custom_tokenizer(shared)},
                },
            ]
        ),
    )
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "_get_provider_token_counter", lambda deployment, model: (counter, model, "bedrock")
    )
    download_started: Final = threading.Event()
    hub_released: Final = threading.Event()

    def stuck_download(identifier: str) -> None:
        if identifier == stuck:
            download_started.set()
            hub_released.wait(10)

    _stub_hub_downloads(monkeypatch, stuck_download)
    monkeypatch.setattr(litellm.proxy.proxy_server, "CUSTOM_TOKENIZER_LOAD_MAX_RUNNING", 1)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_WAIT_SECONDS", 1)
    holding_the_slot: Final = asyncio.ensure_future(_counted_by("stuck"))
    try:
        await asyncio.to_thread(download_started.wait, 10)
        queued: Final = asyncio.ensure_future(_counted_by("queued"))
        await asyncio.wait((queued,), timeout=0.5)
        framed: Final = await asyncio.wait_for(_count_status("kimi"), 5)
    finally:
        hub_released.set()
    await asyncio.wait_for(asyncio.gather(holding_the_slot, queued), 8)

    assert framed == "local_estimate"


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
async def test_custom_tokenizer_past_the_waiting_loads_answers_503_at_once_without_queueing_a_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stuck: Final = "lit-tests/stuck-custom-tokenizer"
    waiting: Final = "lit-tests/waiting-custom-tokenizer"
    turned_away: Final = "lit-tests/turned-away-custom-tokenizer"
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        _self_hosted_router(
            ("stuck", "my-chat-a", _pinned_custom_tokenizer(stuck)),
            ("waiting", "my-chat-b", _pinned_custom_tokenizer(waiting)),
            ("turned-away", "my-chat-c", _pinned_custom_tokenizer(turned_away)),
        ),
    )
    stuck_download_started: Final = threading.Event()
    hub_released: Final = threading.Event()
    downloads: Final[list[str]] = []

    def stuck_download(identifier: str) -> None:
        downloads.append(identifier)
        if identifier == stuck:
            stuck_download_started.set()
            hub_released.wait(10)

    _stub_hub_downloads(monkeypatch, stuck_download)
    monkeypatch.setattr(litellm.proxy.proxy_server, "CUSTOM_TOKENIZER_LOAD_MAX_RUNNING", 1)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_MAX_WAITING", 1)
    monkeypatch.setattr(litellm.proxy.proxy_server, "CUSTOM_TOKENIZER_LOAD_WAIT_SECONDS", 30)

    holding_the_slot: Final = asyncio.ensure_future(_counted_by("stuck"))
    try:
        await asyncio.to_thread(stuck_download_started.wait, 10)
        queued: Final = asyncio.ensure_future(_counted_by("waiting"))
        await asyncio.wait((queued,), timeout=0.5)
        turned_away_answer: Final = await asyncio.wait_for(_counted_by("turned-away"), 5)
    finally:
        hub_released.set()
    counted: Final = await asyncio.wait_for(asyncio.gather(holding_the_slot, queued), 8)

    assert turned_away_answer.startswith("503 ") and turned_away in turned_away_answer
    assert "still loading" in turned_away_answer
    assert [answer.split()[0] for answer in counted] == ["huggingface_tokenizer"] * 2
    assert downloads == [stuck, waiting]


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
async def test_custom_tokenizer_count_joins_its_running_download_after_many_other_tokenizers_were_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stuck: Final = "lit-tests/long-running-custom-tokenizer"
    others: Final = tuple(f"lit-tests/other-custom-tokenizer-{i}" for i in range(DEFAULT_MAX_LRU_CACHE_SIZE))
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        _self_hosted_router(
            ("stuck", "my-chat", _pinned_custom_tokenizer(stuck)),
            *((f"other-{i}", f"my-chat-{i}", _pinned_custom_tokenizer(other)) for i, other in enumerate(others)),
        ),
    )
    stuck_download_started: Final = threading.Event()
    hub_released: Final = threading.Event()

    def stuck_download(identifier: str) -> None:
        if identifier == stuck:
            stuck_download_started.set()
            hub_released.wait(10)

    _stub_hub_downloads(monkeypatch, stuck_download)
    monkeypatch.setattr(litellm.proxy.proxy_server, "CUSTOM_TOKENIZER_LOAD_MAX_RUNNING", 1)
    monkeypatch.setattr(litellm.proxy.proxy_server, "TOKENIZER_LOAD_MAX_WAITING", len(others))
    monkeypatch.setattr(litellm.proxy.proxy_server, "CUSTOM_TOKENIZER_LOAD_WAIT_SECONDS", 30)

    first: Final = asyncio.ensure_future(_counted_by("stuck"))
    try:
        await asyncio.to_thread(stuck_download_started.wait, 10)
        queued: Final = tuple(asyncio.ensure_future(_counted_by(f"other-{i}")) for i in range(len(others)))
        await asyncio.wait(queued, timeout=2)
        again: Final = asyncio.ensure_future(_counted_by("stuck"))
        await asyncio.wait((again,), timeout=0.5)
    finally:
        hub_released.set()
    counted: Final = await asyncio.wait_for(asyncio.gather(first, again, *queued), 20)

    assert [answer.split()[0] for answer in counted] == ["huggingface_tokenizer"] * len(counted)


@pytest.mark.asyncio
@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
async def test_custom_tokenizer_download_starts_at_once_while_every_other_custom_tokenizer_download_hangs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hung: Final = tuple(f"lit-tests/hung-custom-tokenizer-{i}" for i in range(CUSTOM_TOKENIZER_LOAD_MAX_RUNNING - 1))
    quick: Final = "lit-tests/quick-custom-tokenizer"
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        _self_hosted_router(
            ("quick", "my-chat", _pinned_custom_tokenizer(quick)),
            *((f"hung-{i}", f"my-chat-{i}", _pinned_custom_tokenizer(name)) for i, name in enumerate(hung)),
        ),
    )
    started: Final[list[str]] = []
    every_hung_download_started: Final = threading.Event()
    hub_released: Final = threading.Event()

    def hung_downloads(identifier: str) -> None:
        if identifier in hung:
            started.append(identifier)
            if len(started) == len(hung):
                every_hung_download_started.set()
            hub_released.wait(10)

    _stub_hub_downloads(monkeypatch, hung_downloads)
    monkeypatch.setattr(litellm.proxy.proxy_server, "CUSTOM_TOKENIZER_LOAD_WAIT_SECONDS", 2)

    holding_the_threads: Final = tuple(asyncio.ensure_future(_counted_by(f"hung-{i}")) for i in range(len(hung)))
    try:
        await asyncio.to_thread(every_hung_download_started.wait, 10)
        quick_count: Final = await asyncio.wait_for(_counted_by("quick"), 8)
    finally:
        hub_released.set()
    await asyncio.wait_for(asyncio.gather(*holding_the_threads), 20)

    assert quick_count.startswith("huggingface_tokenizer ")


@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
def test_custom_tokenizer_that_failed_to_load_downloads_again_once_the_503s_retry_after_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    identifier: Final = "lit-tests/briefly-unreachable-custom-tokenizer"
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        _self_hosted_router(("custom", "my-chat", _pinned_custom_tokenizer(identifier))),
    )
    downloaded: Final = litellm.utils._load_huggingface_tokenizer("deepseek")
    downloads: Final[list[str]] = []

    def hub_down_once(identifier: str, revision: str = "main", token: str | None = None) -> HuggingFace:
        downloads.append(identifier)
        if len(downloads) == 1:
            raise OSError("Connection reset by peer")
        return downloaded

    monkeypatch.setattr(litellm.utils.tokenizer_dispatch, "from_pretrained", hub_down_once)

    async def count_again_after_retry_after(loop: _SkippableClockLoop) -> tuple[str, ...]:
        try:
            await _token_counter_route(
                TokenCountRequest(model="custom", messages=[{"role": "user", "content": "What is new?"}])
            )
        except ProxyException as e:
            loop.skip(float(e.headers["Retry-After"]))
            return e.code, await _counted_by("custom")
        return ("200",)

    failed, after_retry_after = _run_on_skippable_clock(count_again_after_retry_after)

    assert failed == "503"
    assert after_retry_after.startswith("huggingface_tokenizer ")
    assert downloads == [identifier, identifier]


@pytest.mark.usefixtures("no_huggingface_tokenizer_loaded")
@pytest.mark.parametrize("path", ["/v1/messages/count_tokens", "/utils/token_counter"])
def test_custom_tokenizer_503_tells_the_client_when_to_retry(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    def hub_down(identifier: str, revision: str = "main", token: str | None = None) -> HuggingFace:
        raise OSError("Connection reset by peer")

    monkeypatch.setattr(litellm.utils.tokenizer_dispatch, "from_pretrained", hub_down)

    response: Final = _post_count(
        monkeypatch,
        path,
        {
            "model_name": "custom",
            "litellm_params": {"model": "hosted_vllm/my-chat", "api_base": "http://127.0.0.1:9/v1"},
            "model_info": {"custom_tokenizer": _pinned_custom_tokenizer("lit-tests/unreachable-custom-tokenizer")},
        },
        {"model": "custom", "messages": [{"role": "user", "content": "What is new?"}]},
        {},
    )

    assert response.status_code == 503, response.text
    assert response.headers["retry-after"] == str(CUSTOM_TOKENIZER_RETRY_SECONDS)


_COUNTED_HELLO: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {"model": "count-log-gpt", "messages": [{"role": "user", "content": "Hello, how many tokens is this?"}]}
)


def _post_count(
    monkeypatch: pytest.MonkeyPatch,
    path: str,
    deployment: Mapping[str, JsonValue],
    body: Mapping[str, JsonValue],
    headers: Mapping[str, str],
) -> httpx.Response:
    from fastapi.testclient import TestClient

    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
    from litellm.proxy.proxy_server import app

    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", Router(model_list=[dict(deployment)]))
    monkeypatch.setitem(app.dependency_overrides, user_api_key_auth, lambda: UserAPIKeyAuth(api_key="sk-test"))
    return TestClient(app, raise_server_exceptions=False).post(path, json=dict(body), headers=dict(headers))



def _utils_token_counter(
    monkeypatch: pytest.MonkeyPatch, body: Mapping[str, JsonValue], headers: Mapping[str, str]
) -> httpx.Response:
    deployment: Final[Mapping[str, JsonValue]] = {
        "model_name": "count-log-gpt",
        "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "test-key"},
        "model_info": {"id": "count-log-utils-deployment"},
    }
    return _post_count(monkeypatch, "/utils/token_counter", deployment, body, headers)


def test_utils_token_counter_logs_one_line_with_the_callers_call_id_model_and_count(
    monkeypatch: pytest.MonkeyPatch, token_count_log_lines: Callable[[], tuple[dict[str, object], ...]]
) -> None:
    response: Final = _utils_token_counter(monkeypatch, _COUNTED_HELLO, {"x-litellm-call-id": "count-log-utils"})

    assert response.status_code == 200, response.text
    assert token_count_log_lines() == (
        {
            "litellm_call_id": "count-log-utils",
            "request_model": "count-log-gpt",
            "model_id": "count-log-utils-deployment",
            "model_used": "gpt-4o-mini",
            "input_tokens": response.json()["total_tokens"],
            "count_source": "local_estimate",
            "status_code": 200,
        },
    )


def test_utils_token_counter_logs_a_generated_call_id_when_the_client_sends_none(
    monkeypatch: pytest.MonkeyPatch, token_count_log_lines: Callable[[], tuple[dict[str, object], ...]]
) -> None:
    response: Final = _utils_token_counter(monkeypatch, _COUNTED_HELLO, {})

    assert response.status_code == 200, response.text
    (line,) = token_count_log_lines()
    assert str(uuid.UUID(str(line["litellm_call_id"]))) == line["litellm_call_id"]


def test_utils_token_counter_without_messages_logs_the_400_it_answers(
    monkeypatch: pytest.MonkeyPatch, token_count_log_lines: Callable[[], tuple[dict[str, object], ...]]
) -> None:
    response: Final = _utils_token_counter(
        monkeypatch, {"model": "count-log-gpt"}, {"x-litellm-call-id": "count-log-utils-empty"}
    )

    assert response.status_code == 400, response.text
    assert token_count_log_lines() == (
        {
            "litellm_call_id": "count-log-utils-empty",
            "request_model": "count-log-gpt",
            "model_id": None,
            "model_used": None,
            "input_tokens": None,
            "count_source": None,
            "status_code": 400,
        },
    )


@pytest.mark.parametrize("nested", [False, True], ids=["user-content", "tool-result"])
def test_utils_token_counter_answers_400_naming_a_content_block_the_local_counter_cannot_read(
    monkeypatch: pytest.MonkeyPatch, token_count_log_lines: Callable[[], tuple[dict[str, object], ...]], nested: bool
) -> None:
    block: Final[JsonValue] = {"type": "future_block", "data": "opaque"}
    content: Final[JsonValue] = (
        [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [block]}] if nested else [block]
    )

    response: Final = _utils_token_counter(
        monkeypatch,
        {"model": "count-log-gpt", "messages": [{"role": "user", "content": content}]},
        {"x-litellm-call-id": "count-log-utils-unreadable"},
    )

    assert response.status_code == 400, response.text
    error: Final = response.json()["error"]
    assert (error["type"], error["param"], error["code"]) == ("invalid_request_error", "messages", "400"), error
    assert error["message"] == "The token counter can't count content blocks of type future_block", error
    assert [line["status_code"] for line in token_count_log_lines()] == [400]


def test_utils_token_counter_answers_400_naming_a_malformed_server_tool_block(monkeypatch: pytest.MonkeyPatch) -> None:
    block: Final[JsonValue] = {
        "type": "web_search_tool_result",
        "tool_use_id": "srv_1",
        "content": [{"url": "https://example.invalid"}],
    }

    response: Final = _utils_token_counter(
        monkeypatch, {"model": "count-log-gpt", "messages": [{"role": "user", "content": [block]}]}, {}
    )

    assert response.status_code == 400, response.text
    error: Final = response.json()["error"]
    assert (error["type"], error["param"]) == ("invalid_request_error", "messages"), error
    assert error["message"].startswith(
        "The token counter can't read the content field of a web_search_tool_result block: "
    ), error


_FUTURE_BLOCK: Final = MappingProxyType({"type": "future_block", "data": "opaque"})


@pytest.mark.parametrize(
    ("fields", "param"),
    [
        ({"system": [dict(_FUTURE_BLOCK)], "messages": [{"role": "user", "content": "hi"}]}, "system"),
        ({"system": "Be brief.", "messages": [{"role": "user", "content": [dict(_FUTURE_BLOCK)]}]}, "messages"),
        (
            {
                "system": [{"type": "text", "text": "Be brief."}],
                "messages": [{"role": "user", "content": [dict(_FUTURE_BLOCK)]}],
            },
            None,
        ),
        (
            {
                "messages": [{"role": "user", "content": [dict(_FUTURE_BLOCK)]}],
                "contents": [{"role": "user", "parts": [{"text": "Be brief."}]}],
            },
            "messages",
        ),
    ],
    ids=["block-in-system", "block-in-messages", "blocks-in-both-fields", "contents-sent-beside-messages"],
)
def test_utils_token_counter_points_param_only_at_the_one_field_that_can_hold_the_block(
    monkeypatch: pytest.MonkeyPatch, fields: Mapping[str, JsonValue], param: str | None
) -> None:
    response: Final = _utils_token_counter(monkeypatch, {"model": "count-log-gpt", **fields}, {})

    assert response.status_code == 400, response.text
    error: Final = response.json()["error"]
    assert (error["type"], error["param"]) == ("invalid_request_error", param), error


def test_utils_token_counter_keeps_500_for_a_known_block_it_fails_to_count(monkeypatch: pytest.MonkeyPatch) -> None:
    response: Final = _utils_token_counter(
        monkeypatch, {"model": "count-log-gpt", "messages": [{"role": "user", "content": [{"type": "image"}]}]}, {}
    )

    assert response.status_code == 500, response.text


_INPUT_AUDIO: Final = MappingProxyType({"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}})


@pytest.mark.parametrize(
    ("fields", "param"),
    [
        ({"input": "hi", "instructions": [dict(_FUTURE_BLOCK)]}, "instructions"),
    ],
    ids=["block-in-instructions"],
)
def test_responses_input_tokens_points_param_at_the_field_holding_a_block_the_local_counter_cannot_read(
    monkeypatch: pytest.MonkeyPatch, fields: Mapping[str, JsonValue], param: str
) -> None:
    deployment: Final[Mapping[str, JsonValue]] = {
        "model_name": "count-local-vllm",
        "litellm_params": {"model": "hosted_vllm/zai-org/GLM-5.3", "api_base": "http://127.0.0.1:9/v1"},
    }

    response: Final = _post_count(
        monkeypatch, "/v1/responses/input_tokens", deployment, {"model": "count-local-vllm", **fields}, {}
    )

    assert response.status_code == 400, response.text
    error: Final = response.json()["error"]
    assert (error["type"], error["param"]) == ("invalid_request_error", param), error
    assert error["message"] == "The token counter can't count content blocks of type future_block", error


def test_responses_input_tokens_counts_an_input_audio_block_in_input(monkeypatch: pytest.MonkeyPatch) -> None:
    deployment: Final[Mapping[str, JsonValue]] = {
        "model_name": "count-local-vllm",
        "litellm_params": {"model": "hosted_vllm/zai-org/GLM-5.3", "api_base": "http://127.0.0.1:9/v1"},
    }

    response: Final = _post_count(
        monkeypatch,
        "/v1/responses/input_tokens",
        deployment,
        {"model": "count-local-vllm", "input": [{"role": "user", "content": [dict(_INPUT_AUDIO)]}]},
        {},
    )

    assert response.status_code == 200, response.text
    assert response.json()["input_tokens"] >= 300, response.text


def test_utils_token_counter_failed_count_logs_its_status_in_place_of_a_count(
    monkeypatch: pytest.MonkeyPatch, token_count_log_lines: Callable[[], tuple[dict[str, object], ...]]
) -> None:
    response: Final = _utils_token_counter(
        monkeypatch, {**_COUNTED_HELLO, "prompt": "and a prompt"}, {"x-litellm-call-id": "count-log-utils-error"}
    )

    assert response.status_code == 400, response.text
    assert response.json() == {
        "error": {
            "message": "prompt cannot be sent with messages or contents. Set drop_params to count them without the prompt",
            "type": "invalid_request_error",
            "param": "prompt",
            "code": "400",
        }
    }
    assert token_count_log_lines() == (
        {
            "litellm_call_id": "count-log-utils-error",
            "request_model": "count-log-gpt",
            "model_id": "count-log-utils-deployment",
            "model_used": None,
            "input_tokens": None,
            "count_source": None,
            "status_code": 400,
        },
    )


@pytest.mark.parametrize(
    ("body", "headers", "status_code"),
    [
        (_COUNTED_HELLO, {}, 200),
        (_COUNTED_HELLO, {"x-litellm-call-id": "count-echo-utils"}, 200),
        ({"model": "count-log-gpt"}, {}, 400),
        ({**_COUNTED_HELLO, "prompt": "and a prompt"}, {"x-litellm-call-id": "count-echo-utils"}, 400),
        (
            {"model": "count-log-gpt", "messages": [{"role": "user", "content": "hi", "tool_calls": "x"}]},
            {"x-litellm-call-id": "count-echo-utils"},
            500,
        ),
    ],
    ids=["counted", "counted-with-client-id", "no-messages", "failed-count-with-client-id", "crash-with-client-id"],
)
def test_utils_token_counter_answers_the_call_id_its_count_line_names(
    monkeypatch: pytest.MonkeyPatch,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
    body: Mapping[str, JsonValue],
    headers: Mapping[str, str],
    status_code: int,
) -> None:
    response: Final = _utils_token_counter(monkeypatch, body, headers)

    (line,) = token_count_log_lines()
    assert (response.status_code, response.headers.get("x-litellm-call-id")) == (
        status_code,
        line["litellm_call_id"],
    ), response.text
    assert headers.get("x-litellm-call-id") in (None, line["litellm_call_id"])


def test_utils_token_counter_json_line_keeps_its_own_fields_when_the_call_id_is_a_dict(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
) -> None:
    forged_call_id: Final = "{'component':'forged-comp','logger':'forged.py:1','injected_key':'injected'}"

    _utils_token_counter(monkeypatch, _COUNTED_HELLO, {"x-litellm-call-id": forged_call_id})

    (line,) = token_count_log_lines()
    (record,) = (record for record in caplog.records if "count_source" in record.__dict__)
    rendered: Final = json.loads(JsonFormatter().format(record))
    assert line["litellm_call_id"] == forged_call_id
    assert {key: rendered.get(key) for key in ("litellm_call_id", "component", "logger", "injected_key")} == {
        "litellm_call_id": forged_call_id,
        "component": verbose_proxy_logger.name,
        "logger": f"{record.filename}:{record.lineno}",
        "injected_key": None,
    }


def test_utils_token_counter_line_stays_one_line_when_the_model_carries_a_newline(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    token_count_log_lines: Callable[[], tuple[dict[str, object], ...]],
) -> None:
    forged_model: Final = "count-log-gpt\ntoken count - litellm_call_id=forged input_tokens=1"

    _utils_token_counter(monkeypatch, {**_COUNTED_HELLO, "model": forged_model}, {"x-litellm-call-id": "count log"})

    (line,) = token_count_log_lines()
    (message,) = (record.getMessage() for record in caplog.records if "count_source" in record.__dict__)
    assert line["request_model"] == forged_model
    assert "\n" not in message
    assert message.startswith(f'token count - litellm_call_id="count log" request_model={json.dumps(forged_model)} ')


@pytest.mark.asyncio
async def test_mistral_proxy_token_counter_chat_and_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "mistral-proxy-model",
                "litellm_params": {
                    "model": "mistral/mistral-large-4",
                    "api_key": "test-mistral-key",
                },
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)

    def count_peer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 33}, request=request)

    with patch.object(
        mistral_count_tokens_http,
        "get_async_httpx_client",
        return_value=AsyncHTTPHandler(transport=httpx.MockTransport(count_peer)),
    ):
        utils_result: Final = await count_request_tokens(
            request=TokenCountRequest(
                model="mistral-proxy-model", messages=[{"role": "user", "content": "hello mistral"}]
            ),
            call_endpoint=True,
        )
        responses_result: Final = await count_request_tokens(
            request=TokenCountRequest(
                model="mistral-proxy-model", messages=[{"role": "user", "content": "hello mistral"}]
            ),
            call_endpoint=True,
            responses_request={"model": "mistral-proxy-model", "input": "hello mistral"},
        )

    assert utils_result.total_tokens == 33
    assert utils_result.tokenizer_type == "mistral_api"
    assert responses_result.total_tokens == 33
    assert responses_result.tokenizer_type == "mistral_api"


def _input_texts(item: JsonValue) -> list[str]:
    assert isinstance(item, dict)
    content: Final = item.get("content")
    if isinstance(content, str):
        return [content]
    assert isinstance(content, list)
    return [str(part["text"]) for part in content if isinstance(part, dict) and "text" in part]


class _SpendLogsTable:
    def __init__(self, rows: tuple[Mapping[str, object], ...]) -> None:
        self.rows: Final = rows

    async def query_raw(self, query: str, request_ids: list[str]) -> list[Mapping[str, object]]:
        sessions: Final = {row["session_id"] for row in self.rows if row["request_id"] in request_ids}
        return [row for row in self.rows if row["session_id"] in sessions]


@pytest.mark.asyncio
async def test_responses_count_on_mistral_counts_the_turns_previous_response_id_replays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "mistral-counted",
                "litellm_params": {"model": "mistral/mistral-large-4", "api_key": "test-mistral-key"},
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    stored_turn: Final = {
        "request_id": "chatcmpl-stored",
        "call_type": "aresponses",
        "session_id": "session-1",
        "proxy_server_request": {"input": "Who won in 1998?", "model": "mistral-counted"},
        "response": {
            "id": "chatcmpl-stored",
            "object": "chat.completion",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "The Bulls."}, "finish_reason": "stop"}
            ],
        },
        "status": "success",
    }
    bodies: Final[list[dict[str, JsonValue]]] = []  # mutable-ok: collects what the mock peer receives

    def count_peer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 41}, request=request)

    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", SimpleNamespace(db=_SpendLogsTable((stored_turn,))))
    with patch.object(
        mistral_count_tokens_http,
        "get_async_httpx_client",
        return_value=AsyncHTTPHandler(transport=httpx.MockTransport(count_peer)),
    ):
        result: Final = await count_request_tokens(
            request=TokenCountRequest(model="mistral-counted", messages=[{"role": "user", "content": "And in 1999?"}]),
            call_endpoint=True,
            responses_request={
                "model": "mistral-counted",
                "input": "And in 1999?",
                "previous_response_id": "chatcmpl-stored",
            },
        )

    assert (result.error, result.total_tokens, result.tokenizer_type) == (False, 41, "mistral_api")
    (body,) = bodies
    assert "previous_response_id" not in body
    sent_input: Final = body["input"]
    assert isinstance(sent_input, list)
    assert list(itertools.chain.from_iterable(map(_input_texts, sent_input))) == [
        "Who won in 1998?",
        "The Bulls.",
        "And in 1999?",
    ]


_COUNTED_OPTION_FIELDS: Final = ("thinking", "tool_choice", "output_config")
_DEEPSEEK_COUNT_ROUTE: Final = "https://api.deepseek.com/anthropic/v1/messages/count_tokens"
_CUSTOM_READ_FILE_TOOL: Final[dict[str, JsonValue]] = {**_READ_FILE_TOOL, "type": "custom"}


def _messages_inference_fields(
    config: object, model: str, body: Mapping[str, JsonValue], fields: tuple[str, ...]
) -> dict[str, object]:
    from litellm.types.router import GenericLiteLLMParams

    inference: Final = config.transform_anthropic_messages_request(
        model=model,
        messages=json.loads(json.dumps(body["messages"])),
        anthropic_messages_optional_request_params={
            **{key: json.loads(json.dumps(value)) for key, value in body.items() if key not in ("model", "messages")},
            "max_tokens": 4096,
        },
        litellm_params=GenericLiteLLMParams(),
        headers={},
    )
    return {field: inference.get(field) for field in fields}


async def _count_messages_body(
    monkeypatch: pytest.MonkeyPatch,
    deployment_params: Mapping[str, JsonValue],
    body: Mapping[str, JsonValue],
    count_route: str,
    provider_reply: httpx.Response,
) -> tuple[object, respx.Route]:
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.delenv("DEEPSEEK_API_BASE", raising=False)
    monkeypatch.delenv("DEEPSEEK_ANTHROPIC_API_BASE", raising=False)
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(model_list=[{"model_name": "counted", "litellm_params": dict(deployment_params)}]),
    )
    monkeypatch.setattr(proxy_server, "proxy_config", proxy_server.ProxyConfig())
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock:
        route: Final = respx.post(count_route).mock(return_value=provider_reply)
        response: Final = await anthropic_count_tokens(
            _json_request({"model": "counted", **body}, "python-httpx/0.28.1"), Response(), UserAPIKeyAuth()
        )
    return response, route


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "options"),
    (
        ("claude-sonnet-4-5", {"tool_choice": {"type": "any"}}),
        ("claude-sonnet-4-5", {"thinking": {"type": "enabled", "budget_tokens": 2048}}),
        ("claude-haiku-5-5", {"thinking": {"type": "enabled", "budget_tokens": 2048}, "tool_choice": {"type": "auto"}}),
        ("claude-opus-5-5", {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}),
    ),
)
async def test_messages_count_tokens_counts_the_thinking_tool_choice_and_effort_messages_inference_sends(
    monkeypatch: pytest.MonkeyPatch, model: str, options: Mapping[str, JsonValue]
) -> None:
    from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig

    body: Final[dict[str, JsonValue]] = {
        "messages": [{"role": "user", "content": "Read the README"}],
        "tools": [_READ_FILE_TOOL],
        **options,
    }

    response, route = await _count_messages_body(
        monkeypatch,
        {"model": f"anthropic/{model}", "api_key": "sk-ant-test"},
        body,
        "https://api.anthropic.com/v1/messages/count_tokens",
        httpx.Response(200, json={"input_tokens": 120}),
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert response == {"input_tokens": 120, "litellm_count_source": "provider"}
    assert {field: sent.get(field) for field in _COUNTED_OPTION_FIELDS} == _messages_inference_fields(
        AnthropicMessagesConfig(), model, body, _COUNTED_OPTION_FIELDS
    )


@pytest.mark.asyncio
async def test_messages_count_tokens_leaves_out_an_option_the_request_drops(monkeypatch: pytest.MonkeyPatch) -> None:
    response, route = await _count_messages_body(
        monkeypatch,
        {"model": "anthropic/claude-sonnet-4-5", "api_key": "sk-ant-test"},
        {
            "messages": [{"role": "user", "content": "Read the README"}],
            "tools": [_READ_FILE_TOOL],
            "tool_choice": {"type": "any"},
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "additional_drop_params": ["thinking"],
        },
        "https://api.anthropic.com/v1/messages/count_tokens",
        httpx.Response(200, json={"input_tokens": 120}),
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert response == {"input_tokens": 120, "litellm_count_source": "provider"}
    assert (sent["tool_choice"], "thinking" in sent) == ({"type": "any"}, False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body_options", "sent_thinking_type"),
    (
        ({}, "disabled"),
        ({"thinking": {"type": "enabled"}}, "enabled"),
        ({"additional_drop_params": ["thinking"]}, None),
    ),
)
async def test_messages_count_tokens_counts_the_thinking_the_deployment_sets_unless_the_request_overrides_it(
    monkeypatch: pytest.MonkeyPatch, body_options: Mapping[str, JsonValue], sent_thinking_type: str | None
) -> None:
    _, route = await _count_messages_body(
        monkeypatch,
        {"model": "deepseek/deepseek-v4-pro", "api_key": "sk-deepseek-test", "thinking": {"type": "disabled"}},
        {"messages": [{"role": "user", "content": "Read the README"}], **body_options},
        _DEEPSEEK_COUNT_ROUTE,
        httpx.Response(200, json={"input_tokens": 91}),
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert (sent.get("thinking") or {}).get("type") == sent_thinking_type


@pytest.mark.asyncio
async def test_messages_count_tokens_answers_400_for_a_thinking_budget_messages_inference_rejects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.exceptions import BadRequestError
    from litellm.llms.anthropic.messages.native.transformation import AnthropicMessagesConfig

    body: Final[dict[str, JsonValue]] = {
        "messages": [{"role": "user", "content": "Read the README"}],
        "thinking": {"type": "enabled", "budget_tokens": "lots"},
    }
    with pytest.raises(BadRequestError) as rejected:
        _messages_inference_fields(AnthropicMessagesConfig(), "claude-opus-5-5", body, _COUNTED_OPTION_FIELDS)

    response, route = await _count_messages_body(
        monkeypatch,
        {"model": "anthropic/claude-opus-5-5", "api_key": "sk-ant-test"},
        body,
        "https://api.anthropic.com/v1/messages/count_tokens",
        httpx.Response(200, json={"input_tokens": 120}),
    )

    assert isinstance(response, JSONResponse)
    assert response.status_code == 400
    assert rejected.value.message in json.loads(response.body)["error"]["message"]
    assert not route.called


@pytest.mark.asyncio
async def test_messages_count_tokens_counts_deepseek_on_its_anthropic_count_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.llms.deepseek.messages.transformation import DeepSeekAnthropicMessagesConfig

    body: Final[dict[str, JsonValue]] = {
        "messages": [{"role": "user", "content": "Read the README"}],
        "tools": [_CUSTOM_READ_FILE_TOOL],
        "tool_choice": {"type": "any"},
        "thinking": {"type": "enabled"},
        "output_config": {"effort": "max"},
    }

    response, route = await _count_messages_body(
        monkeypatch,
        {"model": "deepseek/deepseek-v4-pro", "api_key": "sk-deepseek-test"},
        body,
        _DEEPSEEK_COUNT_ROUTE,
        httpx.Response(200, json={"input_tokens": 91}),
    )

    sent_request: Final = route.calls.last.request
    sent: Final = json.loads(sent_request.content)
    inference: Final = _messages_inference_fields(
        DeepSeekAnthropicMessagesConfig(), "deepseek-v4-pro", body, ("tool_choice", "output_config", "tools", "thinking")
    )
    assert response == {"input_tokens": 91, "litellm_count_source": "provider"}
    assert sent_request.headers["x-api-key"] == "sk-deepseek-test"
    assert (sent["tool_choice"], sent.get("output_config"), sent["tools"], sent["thinking"]["type"]) == (
        inference["tool_choice"],
        inference["output_config"],
        inference["tools"],
        inference["thinking"]["type"],
    )


@pytest.mark.asyncio
async def test_messages_count_tokens_on_deepseek_on_another_host_answers_the_estimate_without_a_count_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, route = await _count_messages_body(
        monkeypatch,
        {"model": "deepseek/deepseek-v4-pro", "api_key": "sk-other-host", "api_base": "https://gateway.example/v1"},
        {"messages": [{"role": "user", "content": "Read the README"}]},
        "https://gateway.example/anthropic/v1/messages/count_tokens",
        httpx.Response(401, json={"error": "Authentication required."}),
    )

    assert not route.called
    assert isinstance(response, dict)
    assert response["litellm_count_source"] == "local_estimate"
    assert response["input_tokens"] > 0


async def _count_deepseek_responses(
    monkeypatch: pytest.MonkeyPatch,
    deployment_options: Mapping[str, JsonValue],
    responses_options: Mapping[str, JsonValue] | None,
    request_options: Mapping[str, JsonValue] = MappingProxyType({}),
) -> tuple[TokenCountResponse, dict[str, JsonValue]]:
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.delenv("DEEPSEEK_API_BASE", raising=False)
    monkeypatch.delenv("DEEPSEEK_ANTHROPIC_API_BASE", raising=False)
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "deepseek-counted",
                    "litellm_params": {
                        "model": "deepseek/deepseek-v4-pro",
                        "api_key": "sk-deepseek-test",
                        **deployment_options,
                    },
                }
            ]
        ),
    )
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    with respx.mock:
        route: Final = respx.post(_DEEPSEEK_COUNT_ROUTE).mock(return_value=httpx.Response(200, json={"input_tokens": 91}))
        result: Final = await count_request_tokens(
            request=TokenCountRequest.model_validate(
                {"model": "deepseek-counted", "messages": [{"role": "user", "content": "Say hi."}], **request_options}
            ),
            call_endpoint=True,
            responses_request=None
            if responses_options is None
            else {
                "model": "deepseek-counted",
                "input": "Say hi.",
                "tools": [_WEATHER_TOOL],
                **responses_options,
            },
        )
    return result, json.loads(route.calls.last.request.content)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reasoning", "expected_options"),
    (
        ({}, {}),
        ({"reasoning": {"effort": "none"}}, {"thinking": {"type": "disabled"}}),
        ({"reasoning": {"effort": "high"}}, {"thinking": {"type": "enabled"}, "output_config": {"effort": "high"}}),
        ({"reasoning": {"effort": "max"}}, {"thinking": {"type": "enabled"}, "output_config": {"effort": "max"}}),
    ),
)
async def test_responses_count_on_deepseek_maps_reasoning_effort_the_way_deepseek_chat_inference_does(
    monkeypatch: pytest.MonkeyPatch, reasoning: Mapping[str, JsonValue], expected_options: Mapping[str, JsonValue]
) -> None:
    result, sent = await _count_deepseek_responses(monkeypatch, {}, reasoning)

    assert (result.total_tokens, result.count_source) == (91, "provider")
    assert {field: sent[field] for field in ("thinking", "output_config") if field in sent} == expected_options
    assert all("type" not in tool for tool in sent["tools"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_options", "responses_options", "expected_options"),
    (
        ({"thinking": {"type": "disabled"}}, {}, {"thinking": {"type": "disabled"}}),
        ({"reasoning_effort": "none"}, {}, {"thinking": {"type": "disabled"}}),
        ({"thinking": {"type": "disabled"}}, {"additional_drop_params": ["thinking"]}, {}),
        ({"thinking": {"type": "disabled"}}, {"thinking": {"type": "enabled"}}, {"thinking": {"type": "enabled"}}),
    ),
)
async def test_responses_count_on_deepseek_counts_the_thinking_inference_sends_from_the_request_or_deployment(
    monkeypatch: pytest.MonkeyPatch,
    deployment_options: Mapping[str, JsonValue],
    responses_options: Mapping[str, JsonValue],
    expected_options: Mapping[str, JsonValue],
) -> None:
    result, sent = await _count_deepseek_responses(monkeypatch, deployment_options, responses_options)

    assert (result.total_tokens, result.count_source) == (91, "provider")
    assert {field: sent[field] for field in ("thinking", "output_config") if field in sent} == expected_options


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_options", "expected_options"),
    (
        ({"thinking": {"type": "disabled"}}, {"thinking": {"type": "disabled"}}),
        ({"reasoning_effort": "high"}, {"thinking": {"type": "enabled"}, "output_config": {"effort": "high"}}),
        ({"thinking": {"type": "disabled"}, "additional_drop_params": ["thinking"]}, {}),
    ),
)
async def test_chat_count_on_deepseek_counts_the_thinking_the_deployment_sets_unless_it_drops_it(
    monkeypatch: pytest.MonkeyPatch,
    deployment_options: Mapping[str, JsonValue],
    expected_options: Mapping[str, JsonValue],
) -> None:
    result, sent = await _count_deepseek_responses(monkeypatch, deployment_options, None)

    assert (result.total_tokens, result.count_source) == (91, "provider")
    assert {field: sent[field] for field in ("thinking", "output_config") if field in sent} == expected_options


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_options", "request_options", "expected_options"),
    (
        ({}, {"reasoning_effort": "none"}, {"thinking": {"type": "disabled"}}),
        ({}, {"reasoning_effort": "max"}, {"thinking": {"type": "enabled"}, "output_config": {"effort": "max"}}),
        ({"thinking": {"type": "disabled"}}, {"thinking": {"type": "enabled"}}, {"thinking": {"type": "enabled"}}),
    ),
)
async def test_chat_count_on_deepseek_counts_the_thinking_the_request_sends_over_the_deployment_default(
    monkeypatch: pytest.MonkeyPatch,
    deployment_options: Mapping[str, JsonValue],
    request_options: Mapping[str, JsonValue],
    expected_options: Mapping[str, JsonValue],
) -> None:
    result, sent = await _count_deepseek_responses(monkeypatch, deployment_options, None, request_options)

    assert (result.total_tokens, result.count_source) == (91, "provider")
    assert {field: sent[field] for field in ("thinking", "output_config") if field in sent} == expected_options


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_drops", "sent_options"),
    (
        ({}, (True, None)),
        ({"additional_drop_params": ["tool_choice"]}, (False, "enabled")),
    ),
)
async def test_messages_count_tokens_drops_what_the_deployment_drops_unless_the_request_sends_its_own_list(
    monkeypatch: pytest.MonkeyPatch, request_drops: Mapping[str, JsonValue], sent_options: tuple[bool, str | None]
) -> None:
    _, route = await _count_messages_body(
        monkeypatch,
        {"model": "anthropic/claude-sonnet-4-5", "api_key": "sk-ant-test", "additional_drop_params": ["thinking"]},
        {
            "messages": [{"role": "user", "content": "Read the README"}],
            "tools": [_READ_FILE_TOOL],
            "tool_choice": {"type": "auto"},
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            **request_drops,
        },
        "https://api.anthropic.com/v1/messages/count_tokens",
        httpx.Response(200, json={"input_tokens": 120}),
    )

    sent: Final = json.loads(route.calls.last.request.content)
    assert ("tool_choice" in sent, (sent.get("thinking") or {}).get("type")) == sent_options


_TOOL_CHOICE_MODEL: Final = "qwen/qwen3.8-27b"
_TOOL_CHOICE_QUESTION: Final = "What is the weather in Paris?"
_CITY_SCHEMA: Final[dict[str, JsonValue]] = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}
_CHAT_WEATHER_TOOL: Final[dict[str, JsonValue]] = {
    "type": "function",
    "function": {"name": "get_weather", "description": "Get the weather for a city", "parameters": _CITY_SCHEMA},
}


def _tool_choice_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "no-count-api",
                "litellm_params": {"model": f"groq/{_TOOL_CHOICE_MODEL}", "api_key": "sk-test"},
            }
        ]
    )


async def _utils_route_count(
    tool_choice: Mapping[str, JsonValue], model: str = "no-count-api", call_endpoint: bool = False
) -> int:
    response: Final = await token_counter(
        request=TokenCountRequest(
            model=model,
            messages=[{"role": "user", "content": _TOOL_CHOICE_QUESTION}],
            tools=[_CHAT_WEATHER_TOOL],
            **tool_choice,
        ),
        http_request=_json_request({}, "python-httpx/0.28.1"),
        fastapi_response=Response(),
        user_api_key_dict=UserAPIKeyAuth(),
        call_endpoint=call_endpoint,
    )
    return response.total_tokens


async def _messages_route_count(tool_choice: Mapping[str, JsonValue]) -> int:
    body: Final = {
        "model": "no-count-api",
        "messages": [{"role": "user", "content": _TOOL_CHOICE_QUESTION}],
        "tools": [{"name": "get_weather", "description": "Get the weather for a city", "input_schema": _CITY_SCHEMA}],
        **tool_choice,
    }
    response: Final = await anthropic_count_tokens(
        _json_request(body, "python-httpx/0.28.1"), Response(), UserAPIKeyAuth()
    )
    assert isinstance(response, dict)
    return response["input_tokens"]


async def _responses_route_count(tool_choice: Mapping[str, JsonValue]) -> int:
    from litellm.proxy.response_api_endpoints.endpoints import responses_input_tokens

    body: Final = {
        "model": "no-count-api",
        "input": _TOOL_CHOICE_QUESTION,
        "tools": [
            {
                "type": "function",
                "name": "get_weather",
                "description": "Get the weather for a city",
                "parameters": _CITY_SCHEMA,
            }
        ],
        **tool_choice,
    }
    response: Final = await responses_input_tokens(
        request=_json_request(body, "python-httpx/0.28.1"),
        fastapi_response=Response(),
        general_settings=MappingProxyType({}),
        token_counter=count_request_tokens,
        llm_router=litellm.proxy.proxy_server.llm_router,
        user_api_key_dict=UserAPIKeyAuth(),
        response_id_security=None,
        managed_files=None,
    )
    assert isinstance(response, dict)
    return response["input_tokens"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_count", "tool_choice"),
    [
        (_utils_route_count, {"type": "function", "function": {"name": "get_weather"}}),
        (_utils_route_count, "none"),
        (_messages_route_count, {"type": "tool", "name": "get_weather"}),
        (_messages_route_count, {"type": "none"}),
        (_responses_route_count, {"type": "function", "name": "get_weather"}),
        (_responses_route_count, "none"),
    ],
    ids=["utils-named", "utils-none", "messages-named", "messages-none", "responses-named", "responses-none"],
)
async def test_count_routes_without_a_count_api_count_the_tool_choice_like_token_counter(
    monkeypatch: pytest.MonkeyPatch,
    route_count: Callable[[Mapping[str, JsonValue]], Coroutine[None, None, int]],
    tool_choice: JsonValue,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _tool_choice_router())
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())
    question: Final = [{"role": "user", "content": _TOOL_CHOICE_QUESTION}]
    sdk_added: Final = litellm.token_counter(
        model=_TOOL_CHOICE_MODEL, messages=question, tools=[_CHAT_WEATHER_TOOL], tool_choice=tool_choice
    ) - litellm.token_counter(model=_TOOL_CHOICE_MODEL, messages=question, tools=[_CHAT_WEATHER_TOOL])

    route_added: Final = await route_count({"tool_choice": tool_choice}) - await route_count({})

    assert route_added == sdk_added > 0


_AZURE_GROK_PARAMS: Final = {"api_base": "https://example.services.ai.azure.com", "api_key": "sk-test"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment", "served_by_xai"),
    [
        ({"litellm_params": {"model": "xai/grok-4-1-fast-reasoning", "api_key": "sk-test"}}, True),
        ({"litellm_params": {"model": "openrouter/x-ai/grok-4.3", "api_key": "sk-test"}}, True),
        (
            {"litellm_params": {"model": "openai/grok-4.3", "api_base": "https://api.x.ai/v1", "api_key": "sk-test"}},
            True,
        ),
        ({"litellm_params": {"model": "perplexity/xai/grok-4.3", "api_key": "sk-test"}}, True),
        ({"litellm_params": {"model": "bedrock_mantle/xai.grok-4.3", "aws_region_name": "us-east-1"}}, False),
        ({"litellm_params": {"model": "openai/grok-4.3", "api_base": "http://[bad", "api_key": "sk-test"}}, False),
        (
            {
                "litellm_params": {"model": "azure_ai/grok-4-1", **_AZURE_GROK_PARAMS},
                "model_info": {"base_model": "azure_ai/grok-4-1-fast-reasoning"},
            },
            False,
        ),
        (
            {
                "litellm_params": {"model": "azure_ai/grok-4-1", **_AZURE_GROK_PARAMS},
                "model_info": {
                    "base_model": "azure_ai/grok-4-1-fast-reasoning",
                    "token_count_model": {"model": "grok-4-1-fast-reasoning", "litellm_provider": "xai"},
                },
            },
            False,
        ),
        ({"litellm_params": {"model": "azure_ai/grok-4-1-fast-reasoning", **_AZURE_GROK_PARAMS}}, False),
        ({"litellm_params": {"model": "grok-4.3", "custom_llm_provider": "azure_ai", **_AZURE_GROK_PARAMS}}, False),
        (
            {
                "litellm_params": {
                    "model": "vertex_ai/xai/grok-4.3",
                    "vertex_project": "test-project",
                    "vertex_location": "global",
                }
            },
            False,
        ),
    ],
)
async def test_utils_token_counter_counts_xai_tool_choice_costs_only_on_grok_hosts_that_bill_them(
    monkeypatch: pytest.MonkeyPatch, deployment: dict[str, dict[str, str]], served_by_xai: bool
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "xai-env-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "llm_router", Router(model_list=[{"model_name": "grok", **deployment}])
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())
    named: Final = {"tool_choice": {"type": "function", "function": {"name": "get_weather"}}}
    question: Final = [{"role": "user", "content": _TOOL_CHOICE_QUESTION}]
    sdk_added: Final = litellm.token_counter(
        model="xai/grok-4.3", messages=question, tools=[_CHAT_WEATHER_TOOL], **named
    ) - litellm.token_counter(model="xai/grok-4.3", messages=question, tools=[_CHAT_WEATHER_TOOL])

    with respx.mock:
        respx.post("https://api.x.ai/v1/tokenize-text").mock(return_value=_xai_token_ids(11))
        route_added: Final = await _utils_route_count(named, "grok") - await _utils_route_count({}, "grok")

    assert route_added == (sdk_added if served_by_xai else 0)
    assert sdk_added > 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment", "served_by_xai"),
    [
        ({"litellm_params": {"model": "xai/grok-4.3", "api_key": "xai-deployment-key"}}, True),
        (
            {
                "litellm_params": {"model": "azure_ai/grok-4-1", **_AZURE_GROK_PARAMS},
                "model_info": {
                    "base_model": "azure_ai/grok-4-1-fast-reasoning",
                    "token_count_model": {"model": "grok-4-1-fast-reasoning", "litellm_provider": "xai"},
                },
            },
            False,
        ),
    ],
)
async def test_xai_provider_count_adds_the_tool_choice_tokens_only_when_xai_serves_the_model(
    monkeypatch: pytest.MonkeyPatch, deployment: dict[str, dict[str, str]], served_by_xai: bool
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "xai-env-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "llm_router", Router(model_list=[{"model_name": "grok", **deployment}])
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())
    named: Final = {"tool_choice": {"type": "function", "function": {"name": "get_weather"}}}
    question: Final = [{"role": "user", "content": _TOOL_CHOICE_QUESTION}]
    sdk_added: Final = litellm.token_counter(
        model="xai/grok-4.3", messages=question, tools=[_CHAT_WEATHER_TOOL], **named
    ) - litellm.token_counter(model="xai/grok-4.3", messages=question, tools=[_CHAT_WEATHER_TOOL])

    with respx.mock:
        route: Final = respx.post("https://api.x.ai/v1/tokenize-text").mock(return_value=_xai_token_ids(11))
        with_choice: Final = await _utils_route_count(named, "grok", call_endpoint=True)
        without_choice: Final = await _utils_route_count({}, "grok", call_endpoint=True)

    assert route.call_count == 2
    assert with_choice - without_choice == (sdk_added if served_by_xai else 0)
    assert sdk_added > 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_count", "tool_choice"),
    [
        (lambda choice: _utils_route_count(choice, call_endpoint=True), "none"),
        (_messages_route_count, {"type": "none"}),
    ],
    ids=["utils", "messages"],
)
@pytest.mark.parametrize(
    ("deployment", "host_drops_tools"),
    [
        (
            {
                **_AZURE_GROK,
                "model_info": {"token_count_model": {"model": "grok-4-1-fast-reasoning", "litellm_provider": "xai"}},
            },
            True,
        ),
        (
            {
                **_AZURE_GROK,
                "litellm_params": {**_AZURE_GROK["litellm_params"], "additional_drop_params": ["tool_choice"]},
                "model_info": {"token_count_model": {"model": "grok-4-1-fast-reasoning", "litellm_provider": "xai"}},
            },
            False,
        ),
        ({"litellm_params": {"model": "xai/grok-4.3", "api_key": "xai-deployment-key"}}, False),
    ],
    ids=["azure", "azure-dropping-tool-choice", "xai"],
)
async def test_tool_choice_none_counts_without_tools_only_where_the_host_drops_them(
    monkeypatch: pytest.MonkeyPatch,
    route_count: Callable[[Mapping[str, JsonValue]], Coroutine[None, None, int]],
    tool_choice: JsonValue,
    deployment: Mapping[str, object],
    host_drops_tools: bool,
) -> None:
    monkeypatch.setenv("XAI_API_KEY", "xai-env-key")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "llm_router", Router(model_list=[{**deployment, "model_name": "no-count-api"}])
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())
    served_model: Final = deployment["litellm_params"]
    assert isinstance(served_model, dict)
    framing: Final = _cost_map_framing(served_model["model"])

    with respx.mock:
        route: Final = respx.post("https://api.x.ai/v1/tokenize-text").mock(return_value=_xai_token_ids(11))
        counted: Final = await route_count({"tool_choice": tool_choice})

    sent_tools: Final = "get_weather" in json.loads(route.calls.last.request.content)["text"]
    assert sent_tools is not host_drops_tools
    assert (counted == 11 + REPLY_PRIMER_TOKENS + framing) is host_drops_tools


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment", "host_drops_tools"),
    [
        (_AZURE_GROK, True),
        (
            {
                **_AZURE_GROK,
                "litellm_params": {**_AZURE_GROK["litellm_params"], "additional_drop_params": ["tool_choice"]},
            },
            False,
        ),
        ({"litellm_params": {"model": "xai/grok-4.3", "api_key": "xai-deployment-key"}}, False),
        ({"litellm_params": {"model": "bedrock_mantle/xai.grok-4.3", "aws_region_name": "us-east-1"}}, True),
        ({"litellm_params": {"model": "perplexity/xai/grok-4.3", "api_key": "sk-test"}}, False),
    ],
    ids=["azure", "azure-dropping-tool-choice", "xai", "mantle", "perplexity"],
)
async def test_local_tool_choice_none_count_leaves_out_tools_only_where_the_host_drops_them(
    monkeypatch: pytest.MonkeyPatch, deployment: Mapping[str, object], host_drops_tools: bool
) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "llm_router", Router(model_list=[{**deployment, "model_name": "no-count-api"}])
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())

    with_tools: Final = await _utils_route_count({"tool_choice": "none"})
    without_tools: Final = await token_counter(
        request=TokenCountRequest(
            model="no-count-api", messages=[{"role": "user", "content": _TOOL_CHOICE_QUESTION}]
        ),
        http_request=_json_request({}, "python-httpx/0.28.1"),
        fastapi_response=Response(),
        user_api_key_dict=UserAPIKeyAuth(),
        call_endpoint=False,
    )

    assert (with_tools == without_tools.total_tokens) is host_drops_tools


def _litellm_warnings(caplog: pytest.LogCaptureFixture) -> tuple[str, ...]:
    return tuple(record.getMessage() for record in caplog.records if record.name == verbose_logger.name)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_count", "tool_choice"),
    [(_utils_route_count, "none"), (_messages_route_count, {"type": "none"}), (_responses_route_count, "none")],
    ids=["utils", "messages", "responses"],
)
@pytest.mark.parametrize("model", ["chatgpt/gpt-6.1-sol", "github_copilot/kimi-k3"])
async def test_count_routes_leave_the_provider_login_alone_when_counting_a_tool_choice(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    route_count: Callable[[Mapping[str, JsonValue]], Coroutine[None, None, int]],
    tool_choice: JsonValue,
    model: str,
) -> None:
    (tmp_path / "auth.json").write_text("not a saved login")
    monkeypatch.setenv("CHATGPT_TOKEN_DIR", str(tmp_path))
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(tmp_path))
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(model_list=[{"model_name": "no-count-api", "litellm_params": {"model": model}}]),
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())

    with caplog.at_level(logging.WARNING, logger=verbose_logger.name):
        without_choice: Final = await route_count({})
        warnings_without_choice: Final = _litellm_warnings(caplog)
        caplog.clear()
        with_choice: Final = await route_count({"tool_choice": tool_choice})

    assert with_choice > without_choice
    assert _litellm_warnings(caplog) == warnings_without_choice


def _nested_json(depth: int) -> JsonValue:
    return "none" if depth == 0 else {"nested": _nested_json(depth - 1)}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_count", "field"),
    [
        (_utils_route_count, "tool_choice"),
        (_utils_route_count, "additional_drop_params"),
        (_messages_route_count, "tool_choice"),
        (_messages_route_count, "thinking"),
        (_responses_route_count, "tool_choice"),
    ],
    ids=["utils-tool-choice", "utils-drop-params", "messages-tool-choice", "messages-thinking", "responses-tool-choice"],
)
async def test_count_routes_skip_a_value_nested_too_deep_to_validate(
    monkeypatch: pytest.MonkeyPatch,
    route_count: Callable[[Mapping[str, JsonValue]], Coroutine[None, None, int]],
    field: str,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _tool_choice_router())
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())

    assert await route_count({field: _nested_json(300)}) == await route_count({})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_count", "tool_choice"),
    [(_utils_route_count, "none"), (_messages_route_count, {"type": "none"}), (_responses_route_count, "none")],
    ids=["utils", "messages", "responses"],
)
@pytest.mark.parametrize(
    ("drop_params", "counts_choice"),
    [({"additional_drop_params": ["tool_choice"]}, False), ({"drop_params": True}, True)],
    ids=["tool-choice-dropped", "only-unsupported-dropped"],
)
async def test_count_routes_count_no_tool_choice_the_deployment_drops(
    monkeypatch: pytest.MonkeyPatch,
    route_count: Callable[[Mapping[str, JsonValue]], Coroutine[None, None, int]],
    tool_choice: JsonValue,
    drop_params: dict[str, JsonValue],
    counts_choice: bool,
) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "no-count-api",
                    "litellm_params": {"model": f"groq/{_TOOL_CHOICE_MODEL}", "api_key": "sk-test", **drop_params},
                }
            ]
        ),
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())

    route_added: Final = await route_count({"tool_choice": tool_choice}) - await route_count({})

    assert (route_added > 0) == counts_choice


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_count", "tool_choice"),
    [(_utils_route_count, "none"), (_messages_route_count, {"type": "none"}), (_responses_route_count, "none")],
    ids=["utils", "messages", "responses"],
)
@pytest.mark.parametrize(
    ("dropped", "counts_choice"),
    [(["tool_choice"], False), (["temperature"], True)],
    ids=["tool-choice-dropped", "other-param-dropped"],
)
async def test_count_routes_count_no_tool_choice_the_request_drops(
    monkeypatch: pytest.MonkeyPatch,
    route_count: Callable[[Mapping[str, JsonValue]], Coroutine[None, None, int]],
    tool_choice: JsonValue,
    dropped: list[JsonValue],
    counts_choice: bool,
) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "no-count-api",
                    "litellm_params": {"model": f"groq/{_TOOL_CHOICE_MODEL}", "api_key": "sk-test"},
                }
            ]
        ),
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())
    drop_list: Final = {"additional_drop_params": dropped}

    route_added: Final = await route_count({"tool_choice": tool_choice, **drop_list}) - await route_count(drop_list)

    assert (route_added > 0) == counts_choice


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route_count", [_utils_route_count, _messages_route_count, _responses_route_count], ids=["utils", "messages", "responses"]
)
@pytest.mark.parametrize("drops_in_request", [False, True], ids=["deployment-drops", "request-drops"])
async def test_count_routes_leave_out_the_tools_additional_drop_params_drops(
    monkeypatch: pytest.MonkeyPatch,
    route_count: Callable[[Mapping[str, JsonValue]], Coroutine[None, None, int]],
    drops_in_request: bool,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())

    async def count_dropping(dropped: str) -> int:
        drop_list: Final[dict[str, JsonValue]] = {"additional_drop_params": [dropped]}
        deployment: Final[dict[str, JsonValue]] = {"model": f"groq/{_TOOL_CHOICE_MODEL}", "api_key": "sk-test"}
        monkeypatch.setattr(
            litellm.proxy.proxy_server,
            "llm_router",
            Router(
                model_list=[
                    {
                        "model_name": "no-count-api",
                        "litellm_params": deployment if drops_in_request else {**deployment, **drop_list},
                    }
                ]
            ),
        )
        return await route_count(drop_list if drops_in_request else {})

    assert await count_dropping("tools") < await count_dropping("temperature")


@pytest.mark.asyncio
async def test_google_count_tokens_keeps_the_tools_generate_content_sends_despite_additional_drop_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.google_endpoints.endpoints import google_count_tokens

    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())
    body: Final[dict[str, JsonValue]] = {
        "contents": [{"role": "user", "parts": [{"text": _TOOL_CHOICE_QUESTION}]}],
        "tools": [
            {
                "functionDeclarations": [
                    {"name": "get_weather", "description": "Get the weather for a city", "parameters": _CITY_SCHEMA}
                ]
            }
        ],
    }

    async def count_dropping(dropped: str) -> int:
        monkeypatch.setattr(
            litellm.proxy.proxy_server,
            "llm_router",
            Router(
                model_list=[
                    {
                        "model_name": "no-count-api",
                        "litellm_params": {
                            "model": f"groq/{_TOOL_CHOICE_MODEL}",
                            "api_key": "sk-test",
                            "additional_drop_params": [dropped],
                        },
                    }
                ]
            ),
        )
        response: Final = await google_count_tokens(
            _json_request(body, "python-httpx/0.28.1"), "no-count-api", Response(), UserAPIKeyAuth()
        )
        assert isinstance(response, dict)
        return response["totalTokens"]

    assert await count_dropping("tools") == await count_dropping("temperature")


@pytest.mark.asyncio
async def test_utils_token_counter_counts_a_bare_prompt_with_a_tool_choice_like_the_prompt_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _tool_choice_router())

    with_choice: Final = await token_counter(
        request=TokenCountRequest(model="no-count-api", prompt=_TOOL_CHOICE_QUESTION, tool_choice="required"),
        http_request=_json_request({}, "python-httpx/0.28.1"),
        fastapi_response=Response(),
        user_api_key_dict=UserAPIKeyAuth(),
    )
    prompt_alone: Final = await token_counter(
        request=TokenCountRequest(model="no-count-api", prompt=_TOOL_CHOICE_QUESTION),
        http_request=_json_request({}, "python-httpx/0.28.1"),
        fastapi_response=Response(),
        user_api_key_dict=UserAPIKeyAuth(),
    )

    assert (with_choice.error, with_choice.total_tokens) == (False, prompt_alone.total_tokens)


def _v41_deployment() -> CountedDeployment:
    return CountedDeployment(
        model="deepseek-v4-1-flash-1017",
        custom_llm_provider="mistral",
        params={},
        model_info=None,
        base_model=None,
        model_group=None,
        drop_params=True,
        additional_drop_params=(),
        allowed_openai_params=(),
        thinks_by_default=True,
        host_switches=ALL_THINKING_SWITCHES,
        responses_host_switches=DEFAULT_RESPONSES_THINKING_SWITCHES,
    )


async def _thinking_state(settings: TokenCountSettings, deployment: Callable[[], CountedDeployment]) -> object:
    return await _thinks_when_counted(settings, lambda: ChatCount(params={}), deployment)


async def _sent_effort_counter(settings: TokenCountSettings, deployment: Callable[[], CountedDeployment]) -> object:
    counter: Final = MistralTokenCounter()
    sent: Final = await _counter_with_sent_effort(
        counter, settings, lambda: ChatCount(params={"reasoning_effort": "high"}), deployment
    )
    return sent is not counter


@pytest.mark.parametrize("resolve", [_thinking_state, _sent_effort_counter])
def test_a_count_resolves_what_the_host_gets_without_holding_the_event_loop_or_the_default_executor(
    resolve: Callable[[TokenCountSettings, Callable[[], CountedDeployment]], Coroutine[object, object, object]],
) -> None:
    settings: Final = TokenCountSettings(
        framing=None,
        count_model=None,
        thinking=ThinkingFraming(thinking=24, not_thinking=0, thinks_by_default=True),
    )
    count_started: Final = threading.Event()
    release_count: Final = threading.Event()

    def held_v41_deployment() -> CountedDeployment:
        count_started.set()
        release_count.wait(timeout=30)
        return _v41_deployment()

    async def count_beside_a_chat_job_on_a_one_thread_default_pool() -> tuple[object, bool, bool]:
        loop: Final = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        count: Final = asyncio.ensure_future(resolve(settings, held_v41_deployment))
        chat_job_ran_while_the_count_was_held: Final = await loop.run_in_executor(
            None, lambda: count_started.wait(timeout=30) and not release_count.is_set()
        )
        loop_ran_while_the_count_was_held: Final = not count.done()
        release_count.set()
        return await count, chat_job_ran_while_the_count_was_held, loop_ran_while_the_count_was_held

    assert asyncio.run(count_beside_a_chat_job_on_a_one_thread_default_pool()) == (True, True, True)


_PDF_BLIND_MODEL: Final = "azure_ai/DeepSeek-V4-Flash-0731"
_PDF_PAGE: Final = base64.b64encode(b"%PDF-1.4 a one-page invoice that lists every line item and its total").decode()
_PDF_QUESTION: Final[dict[str, JsonValue]] = {"type": "text", "text": "What is the invoice total?"}


def _pdf_blind_router(model_info: Mapping[str, JsonValue]) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "pdf-blind",
                "litellm_params": {
                    "model": _PDF_BLIND_MODEL,
                    "api_base": "https://pdf-blind.eastus2.models.ai.azure.com",
                    "api_key": "test-key",
                    "drop_params": True,
                },
                "model_info": dict(model_info),
            }
        ]
    )


async def _anthropic_input_tokens(content: Sequence[Mapping[str, JsonValue]]) -> JSONResponse | dict[str, JsonValue]:
    body: Final = {"model": "pdf-blind", "messages": [{"role": "user", "content": list(content)}]}
    return await anthropic_count_tokens(_json_request(body, "python-httpx/0.28.1"), Response(), UserAPIKeyAuth())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("document", "model_info", "document_counted"),
    (
        pytest.param("application/pdf", {}, False, id="pdf_the_model_cannot_read"),
        pytest.param("application/pdf", {"supports_pdf_input": True}, True, id="pdf_the_deployment_declares_readable"),
        pytest.param("text/plain", {}, True, id="plain_text_document"),
    ),
)
async def test_anthropic_count_tokens_counts_a_document_only_when_inference_sends_it_under_drop_params(
    monkeypatch: pytest.MonkeyPatch, document: str, model_info: Mapping[str, JsonValue], document_counted: bool
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _pdf_blind_router(model_info))
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())
    attachment: Final[dict[str, JsonValue]] = {
        "type": "document",
        "source": {"type": "base64", "media_type": document, "data": _PDF_PAGE},
    }

    with_document: Final = await _anthropic_input_tokens((attachment, _PDF_QUESTION))
    question_alone: Final = await _anthropic_input_tokens((_PDF_QUESTION,))

    assert isinstance(with_document, dict) and isinstance(question_alone, dict)
    assert isinstance(with_document["input_tokens"], int) and isinstance(question_alone["input_tokens"], int)
    assert (with_document["input_tokens"] > question_alone["input_tokens"]) is document_counted
    assert document_counted or with_document == question_alone


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_info", "pdf_counted"),
    (
        pytest.param({}, False, id="pdf_the_model_cannot_read"),
        pytest.param({"supports_pdf_input": True}, True, id="pdf_the_deployment_declares_readable"),
    ),
)
async def test_utils_token_counter_counts_a_pdf_file_part_only_when_inference_sends_it_under_drop_params(
    monkeypatch: pytest.MonkeyPatch, model_info: Mapping[str, JsonValue], pdf_counted: bool
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _pdf_blind_router(model_info))
    pdf_part: Final[dict[str, JsonValue]] = {
        "type": "file",
        "file": {"filename": "invoice.pdf", "file_data": f"data:application/pdf;base64,{_PDF_PAGE}"},
    }

    async def total_tokens(content: Sequence[Mapping[str, JsonValue]]) -> int:
        counted: Final = await token_counter(
            request=TokenCountRequest(model="pdf-blind", messages=[{"role": "user", "content": list(content)}]),
            http_request=_json_request({}, "python-httpx/0.28.1"),
            fastapi_response=Response(),
            user_api_key_dict=UserAPIKeyAuth(),
        )
        return counted.total_tokens

    assert (await total_tokens((pdf_part, _PDF_QUESTION)) > await total_tokens((_PDF_QUESTION,))) is pdf_counted


@pytest.mark.asyncio
async def test_anthropic_count_tokens_rejects_a_pdf_only_turn_the_model_cannot_read_like_inference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _pdf_blind_router({}))
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())
    attachment: Final[dict[str, JsonValue]] = {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": _PDF_PAGE},
    }

    rejected: Final = await _anthropic_input_tokens((attachment,))

    assert isinstance(rejected, JSONResponse) and rejected.status_code == 400
    assert "no user message is left once the PDF is dropped" in bytes(rejected.body).decode()


@pytest.mark.asyncio
@pytest.mark.parametrize(("allowed_openai_params", "tools_counted"), ((None, False), (["tools", "tool_choice"], True)))
async def test_utils_token_counter_counts_tools_only_when_inference_sends_them_under_drop_params(
    monkeypatch: pytest.MonkeyPatch, allowed_openai_params: list[str] | None, tools_counted: bool
) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "no-tools",
                    "litellm_params": {
                        "model": "bedrock/us.deepseek.r1-v1:0",
                        "aws_region_name": "us-west-2",
                        "drop_params": True,
                        "allowed_openai_params": allowed_openai_params,
                    },
                }
            ]
        ),
    )
    question: Final = [{"role": "user", "content": "What is the weather in Paris?"}]
    weather_tool: Final[dict[str, JsonValue]] = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Look up the current weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }

    async def total_tokens(request: TokenCountRequest) -> int:
        counted: Final = await token_counter(
            request=request,
            http_request=_json_request({}, "python-httpx/0.28.1"),
            fastapi_response=Response(),
            user_api_key_dict=UserAPIKeyAuth(),
        )
        return counted.total_tokens

    with_tools: Final = await total_tokens(
        TokenCountRequest(model="no-tools", messages=question, tools=[weather_tool], tool_choice="required")
    )
    question_alone: Final = await total_tokens(TokenCountRequest(model="no-tools", messages=question))

    assert (with_tools > question_alone) is tools_counted
    assert tools_counted or with_tools == question_alone


async def _utils_total_tokens(request: TokenCountRequest) -> int:
    counted: Final = await token_counter(
        request=request,
        http_request=_json_request({}, "python-httpx/0.28.1"),
        fastapi_response=Response(),
        user_api_key_dict=UserAPIKeyAuth(),
    )
    return counted.total_tokens


def _dropping_router(litellm_params: Mapping[str, JsonValue]) -> Router:
    return Router(model_list=[{"model_name": "counted", "litellm_params": {**litellm_params, "drop_params": True}}])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("api_base", "tools_counted"),
    (
        pytest.param("https://agent-count.ondigitalocean.app/api/v1", False, id="agent_endpoint_drops_tools"),
        pytest.param(None, True, id="serverless_endpoint_keeps_tools"),
    ),
)
async def test_utils_token_counter_drops_the_tools_an_api_base_rejects_like_inference(
    monkeypatch: pytest.MonkeyPatch, api_base: str | None, tools_counted: bool
) -> None:
    monkeypatch.delenv("GRADIENT_AI_AGENT_ENDPOINT", raising=False)
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        _dropping_router(
            {
                "model": "gradient_ai/llama3.3-70b-instruct",
                "api_key": "test-key",
                **({} if api_base is None else {"api_base": api_base}),
            }
        ),
    )

    with_tools: Final = await _utils_total_tokens(
        TokenCountRequest(model="counted", messages=[_PARIS_WEATHER_TURN], tools=[_CHAT_WEATHER_TOOL])
    )
    question_alone: Final = await _utils_total_tokens(TokenCountRequest(model="counted", messages=[_PARIS_WEATHER_TURN]))

    assert (with_tools > question_alone) is tools_counted


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_api_base", "tools_counted"),
    (
        pytest.param({}, False, id="deployment_agent_endpoint_drops_tools"),
        pytest.param({"api_base": "https://inference.do-ai.run"}, True, id="request_serverless_endpoint_keeps_tools"),
    ),
)
async def test_responses_count_reads_the_api_base_a_request_overrides_like_inference(
    monkeypatch: pytest.MonkeyPatch, request_api_base: Mapping[str, JsonValue], tools_counted: bool
) -> None:
    from litellm.proxy.response_api_endpoints.endpoints import responses_input_tokens

    monkeypatch.delenv("GRADIENT_AI_AGENT_ENDPOINT", raising=False)
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        _dropping_router(
            {
                "model": "gradient_ai/llama3.3-70b-instruct",
                "api_key": "test-key",
                "api_base": "https://agent-count.ondigitalocean.app/api/v1",
            }
        ),
    )
    weather_tool: Final[dict[str, JsonValue]] = {
        "type": "function",
        "name": "get_weather",
        "description": "Get the weather for a city",
        "parameters": _CITY_SCHEMA,
    }

    async def input_tokens(tools: Mapping[str, JsonValue]) -> int:
        counted: Final = await responses_input_tokens(
            request=_json_request(
                {"model": "counted", "input": "What is the weather in Paris?", **tools, **request_api_base},
                "python-httpx/0.28.1",
            ),
            fastapi_response=Response(),
            general_settings=MappingProxyType({}),
            token_counter=count_request_tokens,
            llm_router=litellm.proxy.proxy_server.llm_router,
            user_api_key_dict=UserAPIKeyAuth(),
            response_id_security=None,
            managed_files=None,
        )
        assert isinstance(counted, dict) and isinstance(counted["input_tokens"], int)
        return counted["input_tokens"]

    with_tools: Final = await input_tokens({"tools": [weather_tool]})
    question_alone: Final = await input_tokens({})

    assert (with_tools > question_alone) is tools_counted


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "tools_counted"),
    (
        pytest.param("perplexity/perplexity/sonar", True, id="agent_api_id_keeps_tools"),
        pytest.param("perplexity/sonar", False, id="sonar_chat_id_drops_tools"),
    ),
)
async def test_utils_token_counter_keeps_the_tools_inference_sends_to_the_perplexity_agent_api(
    monkeypatch: pytest.MonkeyPatch, model: str, tools_counted: bool
) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server, "llm_router", _dropping_router({"model": model, "api_key": "test-key"})
    )

    with_tools: Final = await _utils_total_tokens(
        TokenCountRequest(model="counted", messages=[_PARIS_WEATHER_TURN], tools=[_CHAT_WEATHER_TOOL])
    )
    question_alone: Final = await _utils_total_tokens(TokenCountRequest(model="counted", messages=[_PARIS_WEATHER_TURN]))

    assert (with_tools > question_alone) is tools_counted


async def _responses_input_tokens(
    content: Sequence[Mapping[str, JsonValue]], previous_response_id: str | None = None
) -> int:
    from litellm.proxy.response_api_endpoints.endpoints import responses_input_tokens

    follow_up: Final = {} if previous_response_id is None else {"previous_response_id": previous_response_id}
    counted: Final = await responses_input_tokens(
        request=_json_request(
            {"model": "pdf-blind", "input": [{"role": "user", "content": list(content)}], **follow_up},
            "python-httpx/0.28.1",
        ),
        fastapi_response=Response(),
        general_settings=MappingProxyType({}),
        token_counter=count_request_tokens,
        llm_router=litellm.proxy.proxy_server.llm_router,
        user_api_key_dict=UserAPIKeyAuth(),
        response_id_security=None,
        managed_files=None,
    )
    assert isinstance(counted, dict) and isinstance(counted["input_tokens"], int)
    return counted["input_tokens"]


_RESPONSES_PDF: Final[dict[str, JsonValue]] = {
    "type": "input_file",
    "filename": "invoice.pdf",
    "file_data": f"data:application/pdf;base64,{_PDF_PAGE}",
}
_RESPONSES_QUESTION: Final[dict[str, JsonValue]] = {"type": "input_text", "text": "What is the invoice total?"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_info", "pdf_counted"),
    (
        pytest.param({}, False, id="pdf_the_model_cannot_read"),
        pytest.param({"supports_pdf_input": True}, True, id="pdf_the_deployment_declares_readable"),
    ),
)
async def test_responses_input_tokens_counts_a_pdf_only_when_the_bridged_inference_sends_it_under_drop_params(
    monkeypatch: pytest.MonkeyPatch, model_info: Mapping[str, JsonValue], pdf_counted: bool
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _pdf_blind_router(model_info))

    with_pdf: Final = await _responses_input_tokens((_RESPONSES_PDF, _RESPONSES_QUESTION))
    question_alone: Final = await _responses_input_tokens((_RESPONSES_QUESTION,))

    assert (with_pdf > question_alone) is pdf_counted
    assert pdf_counted or with_pdf == question_alone


@pytest.mark.asyncio
async def test_responses_input_tokens_rejects_a_pdf_only_turn_the_model_cannot_read_like_inference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _pdf_blind_router({}))

    with pytest.raises(ProxyException) as rejected:
        await _responses_input_tokens((_RESPONSES_PDF,))

    assert (rejected.value.code, rejected.value.param) == ("400", "input")
    assert "no user message is left once the PDF is dropped" in rejected.value.message


def _stored_responses_turn(user_input: JsonValue) -> dict[str, JsonValue]:
    return {
        "request_id": "chatcmpl-stored",
        "call_type": "aresponses",
        "session_id": "session-1",
        "proxy_server_request": {"input": user_input, "model": "pdf-blind"},
        "response": {
            "id": "chatcmpl-stored",
            "object": "chat.completion",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "The total is $42."}, "finish_reason": "stop"}
            ],
        },
        "status": "success",
    }


@dataclass(frozen=True, slots=True)
class _StoredSpendLogs:
    rows: tuple[Mapping[str, JsonValue], ...]

    async def query_raw(self, *_: object) -> tuple[Mapping[str, JsonValue], ...]:
        return self.rows


def _store_responses_turn(monkeypatch: pytest.MonkeyPatch, user_input: JsonValue) -> None:
    stored: Final = _StoredSpendLogs((_stored_responses_turn(user_input),))
    monkeypatch.setattr(litellm.proxy.proxy_server, "prisma_client", SimpleNamespace(db=stored))


@pytest.mark.asyncio
async def test_responses_input_tokens_counts_a_follow_up_whose_only_new_input_is_a_pdf_the_model_cannot_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _store_responses_turn(monkeypatch, "What is the invoice total?")

    async def follow_up_tokens(model_info: Mapping[str, JsonValue]) -> int:
        monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _pdf_blind_router(model_info))
        return await _responses_input_tokens((_RESPONSES_PDF,), previous_response_id="chatcmpl-stored")

    pdf_dropped: Final = await follow_up_tokens({})
    pdf_read: Final = await follow_up_tokens({"supports_pdf_input": True})

    assert pdf_dropped < pdf_read


def _pdf_blind_claude_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "pdf-blind",
                "litellm_params": {
                    "model": "anthropic/claude-zeta-9",
                    "api_key": "test-key",
                    "api_base": "https://count-tokens.test",
                    "drop_params": True,
                },
                "model_info": {"supports_pdf_input": False},
            }
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored_input", "rejected"),
    (
        pytest.param("What is the invoice total?", False, id="stored-turn-asks-a-question"),
        pytest.param([{"role": "user", "content": [_RESPONSES_PDF]}], True, id="stored-turn-was-only-a-pdf"),
    ),
)
async def test_bridged_responses_count_drops_pdfs_from_the_whole_conversation_like_inference(
    monkeypatch: pytest.MonkeyPatch, stored_input: JsonValue, rejected: bool
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _pdf_blind_claude_router())
    _store_responses_turn(monkeypatch, stored_input)
    bodies: Final[list[str]] = []  # mutable-ok: collects what the mock peer receives

    def count_peer(request: httpx.Request) -> httpx.Response:
        bodies.append(request.content.decode())
        return httpx.Response(200, json={"input_tokens": 77}, request=request)

    with patch.object(
        anthropic_count_tokens_handler,
        "get_async_httpx_client",
        return_value=AsyncHTTPHandler(transport=httpx.MockTransport(count_peer)),
    ):
        if rejected:
            with pytest.raises(ProxyException) as refused:
                await _responses_input_tokens((_RESPONSES_PDF,), previous_response_id="chatcmpl-stored")
            assert (refused.value.code, refused.value.param) == ("400", "input")
            assert "no user message is left once the PDF is dropped" in refused.value.message
            assert bodies == []
            return
        counted: Final = await _responses_input_tokens((_RESPONSES_PDF,), previous_response_id="chatcmpl-stored")

    assert counted == 77
    (body,) = bodies
    assert "What is the invoice total?" in body and "The total is $42." in body
    assert _PDF_PAGE not in body


class _CountsLocally(BaseTokenCounter):
    def should_use_token_counting_api(self, custom_llm_provider: str | None = None) -> bool:
        return True

    async def count_tokens(
        self,
        model_to_use: str,
        messages: object,
        contents: object,
        deployment: object = None,
        request_model: str = "",
        tools: object = None,
        system: object = None,
        messages_format: TokenCountMessagesFormat = "openai",
        output_format: JsonValue = None,
        context_management: object = None,
        chat_params: object = None,
        count_options: object = None,
    ) -> TokenCountResponse | None:
        return None


def _tool_drop_router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "r1-tools-with-reasoning",
                "litellm_params": {
                    "model": "bedrock/chat_completions/us.deepseek.r1-v1:0",
                    "aws_region_name": "us-west-2",
                    "drop_params": True,
                },
                "model_info": {"supports_bedrock_runtime_chat_completions_tools_with_reasoning": True},
            },
            *(
                {
                    "model_name": model_name,
                    "litellm_params": {"model": model, "aws_region_name": "us-west-2", "drop_params": True, **params},
                }
                for model_name, model, params in (
                    ("r1-converse", "bedrock/us.deepseek.r1-v1:0", {}),
                    ("r1-chat-completions", "bedrock/chat_completions/us.deepseek.r1-v1:0", {}),
                    (
                        "r1-reasoning-off",
                        "bedrock/chat_completions/us.deepseek.r1-v1:0",
                        {"reasoning_effort": "none"},
                    ),
                    (
                        "r1-profile",
                        "bedrock/chat_completions/us.deepseek.r1-v1:0",
                        {"model_id": "arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/r1"},
                    ),
                    (
                        "r1-reasoning-off-dropped-top-k",
                        "bedrock/chat_completions/us.deepseek.r1-v1:0",
                        {"reasoning_effort": "none", "top_k": 5, "additional_drop_params": ["top_k"]},
                    ),
                    (
                        "r1-reasoning-off-top-k",
                        "bedrock/chat_completions/us.deepseek.r1-v1:0",
                        {"reasoning_effort": "none", "top_k": 5},
                    ),
                    ("ollama-llama", "ollama/llama3.2", {}),
                    ("lemonade-model", "lemonade/some-model", {}),
                )
            ),
        ]
    )


_WEATHER_PARAMETERS: Final[dict[str, JsonValue]] = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}
_WEATHER_QUESTION: Final = "What is the weather in Paris?"


async def _utils_count(model: str, fields: Mapping[str, JsonValue], with_tools: bool) -> int:
    tool: Final[dict[str, JsonValue]] = {
        "type": "function",
        "function": {"name": "get_weather", "description": "Look up the weather", "parameters": _WEATHER_PARAMETERS},
    }
    counted: Final = await token_counter(
        request=TokenCountRequest.model_validate(
            {
                "model": model,
                "messages": [{"role": "user", "content": _WEATHER_QUESTION}],
                **({"tools": [tool]} if with_tools else {}),
                **fields,
            }
        ),
        http_request=_json_request({}, "python-httpx/0.28.1"),
        fastapi_response=Response(),
        user_api_key_dict=UserAPIKeyAuth(),
    )
    return counted.total_tokens


async def _anthropic_count(model: str, fields: Mapping[str, JsonValue], with_tools: bool) -> int:
    tool: Final[dict[str, JsonValue]] = {
        "name": "get_weather",
        "description": "Look up the weather",
        "input_schema": _WEATHER_PARAMETERS,
    }
    body: Final = {
        "model": model,
        "messages": [{"role": "user", "content": _WEATHER_QUESTION}],
        **({"tools": [tool]} if with_tools else {}),
        **fields,
    }
    counted: Final = await anthropic_count_tokens(_json_request(body, "python-httpx/0.28.1"), Response(), UserAPIKeyAuth())
    assert isinstance(counted, dict) and isinstance(counted["input_tokens"], int)
    return counted["input_tokens"]


async def _responses_api_count(model: str, fields: Mapping[str, JsonValue], with_tools: bool) -> int:
    from litellm.proxy.response_api_endpoints.endpoints import responses_input_tokens

    tool: Final[dict[str, JsonValue]] = {
        "type": "function",
        "name": "get_weather",
        "description": "Look up the weather",
        "parameters": _WEATHER_PARAMETERS,
    }
    body: Final = {"model": model, "input": _WEATHER_QUESTION, **({"tools": [tool]} if with_tools else {}), **fields}
    counted: Final = await responses_input_tokens(
        request=_json_request(body, "python-httpx/0.28.1"),
        fastapi_response=Response(),
        general_settings=MappingProxyType({}),
        token_counter=count_request_tokens,
        llm_router=litellm.proxy.proxy_server.llm_router,
        user_api_key_dict=UserAPIKeyAuth(),
        response_id_security=None,
        managed_files=None,
    )
    assert isinstance(counted, dict) and isinstance(counted["input_tokens"], int)
    return counted["input_tokens"]


_ROUTE_COUNTS: Final = MappingProxyType(
    {"utils": _utils_count, "anthropic": _anthropic_count, "responses": _responses_api_count}
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "model", "fields", "tools_counted"),
    (
        pytest.param("utils", "r1-converse", {}, False, id="utils_converse_cannot_call_tools"),
        *(
            pytest.param(route, "r1-converse", {"allowed_openai_params": ["tools"]}, True, id=f"{route}_allowed_tools")
            for route in ("utils", "anthropic", "responses")
        ),
        pytest.param("utils", "r1-chat-completions", {"reasoning_effort": "none"}, True, id="utils_reasoning_off"),
        pytest.param("utils", "r1-chat-completions", {"reasoning_effort": "high"}, False, id="utils_reasoning_on"),
        pytest.param(
            "anthropic", "r1-chat-completions", {"thinking": {"type": "disabled"}}, True, id="anthropic_thinking_off"
        ),
        pytest.param(
            "anthropic",
            "r1-chat-completions",
            {"thinking": {"type": "enabled", "budget_tokens": 2048}},
            False,
            id="anthropic_thinking_on",
        ),
        pytest.param(
            "responses", "r1-chat-completions", {"reasoning": {"effort": "none"}}, True, id="responses_reasoning_off"
        ),
        pytest.param(
            "responses", "r1-chat-completions", {"reasoning": {"effort": "high"}}, False, id="responses_reasoning_on"
        ),
        pytest.param("responses", "r1-chat-completions", {"reasoning": "none"}, True, id="responses_reasoning_str_off"),
        *(
            pytest.param(route, "ollama-llama", {}, True, id=f"{route}_ollama_puts_tools_in_the_prompt")
            for route in ("utils", "anthropic", "responses")
        ),
        pytest.param("utils", "lemonade-model", {}, True, id="utils_provider_without_a_params_list_keeps_tools"),
        *(
            pytest.param(route, "r1-reasoning-off", {}, True, id=f"{route}_deployment_reasoning_off")
            for route in ("utils", "anthropic", "responses")
        ),
        pytest.param(
            "utils", "r1-reasoning-off", {"reasoning_effort": "high"}, False, id="utils_request_reasoning_overrides"
        ),
        pytest.param(
            "utils", "r1-profile", {"reasoning_effort": "none"}, False, id="utils_deployment_model_id_needs_converse"
        ),
        pytest.param(
            "utils", "r1-reasoning-off-dropped-top-k", {}, True, id="utils_deployment_drops_its_converse_only_param"
        ),
        pytest.param("utils", "r1-reasoning-off-top-k", {}, False, id="utils_converse_only_param_needs_converse"),
        *(
            pytest.param(
                route,
                "r1-reasoning-off-top-k",
                {"additional_drop_params": ["top_k"]},
                True,
                id=f"{route}_request_drops_the_converse_only_param",
            )
            for route in ("utils", "anthropic", "responses")
        ),
        pytest.param(
            "utils",
            "r1-tools-with-reasoning",
            {"reasoning_effort": "high"},
            True,
            id="utils_deployment_sends_tools_with_reasoning",
        ),
    ),
)
async def test_count_routes_keep_tools_exactly_when_inference_sends_them_under_drop_params(
    monkeypatch: pytest.MonkeyPatch, route: str, model: str, fields: Mapping[str, JsonValue], tools_counted: bool
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _tool_drop_router())
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "_get_provider_token_counter",
        lambda deployment, model: (_CountsLocally(), model, "bedrock"),
    )
    count: Final = _ROUTE_COUNTS[route]

    with_tools: Final = await count(model, fields, True)
    question_alone: Final = await count(model, fields, False)

    assert (with_tools > question_alone) is tools_counted
    assert tools_counted or with_tools == question_alone


@pytest.mark.asyncio
@pytest.mark.parametrize(("drop_params", "pdf_counted"), ((None, True), (True, False)))
async def test_responses_input_tokens_drops_an_unreadable_pdf_when_the_request_sets_drop_params(
    monkeypatch: pytest.MonkeyPatch, drop_params: bool | None, pdf_counted: bool
) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "pdf-blind",
                    "litellm_params": {
                        "model": _PDF_BLIND_MODEL,
                        "api_base": "https://pdf-blind.eastus2.models.ai.azure.com",
                        "api_key": "test-key",
                    },
                }
            ]
        ),
    )
    fields: Final = {} if drop_params is None else {"drop_params": drop_params}

    async def total_tokens(content: Sequence[Mapping[str, JsonValue]]) -> int:
        return await _responses_api_count(
            "pdf-blind", {"input": [{"role": "user", "content": list(content)}], **fields}, False
        )

    with_pdf: Final = await total_tokens((_RESPONSES_PDF, _RESPONSES_QUESTION))
    question_alone: Final = await total_tokens((_RESPONSES_QUESTION,))

    assert (with_pdf > question_alone) is pdf_counted


async def _utils_pdf_count(user_agent: str, fields: Mapping[str, JsonValue], with_pdf: bool) -> int:
    pdf_part: Final[dict[str, JsonValue]] = {
        "type": "file",
        "file": {"filename": "invoice.pdf", "file_data": f"data:application/pdf;base64,{_PDF_PAGE}"},
    }
    content: Final = [*((pdf_part,) if with_pdf else ()), _PDF_QUESTION]
    counted: Final = await token_counter(
        request=TokenCountRequest.model_validate(
            {"model": "pdf-blind", "messages": [{"role": "user", "content": content}], **fields}
        ),
        http_request=_json_request({}, user_agent),
        fastapi_response=Response(),
        user_api_key_dict=UserAPIKeyAuth(),
    )
    return counted.total_tokens


async def _responses_pdf_count(user_agent: str, fields: Mapping[str, JsonValue], with_pdf: bool) -> int:
    from litellm.proxy.response_api_endpoints.endpoints import responses_input_tokens

    content: Final = [*((_RESPONSES_PDF,) if with_pdf else ()), _RESPONSES_QUESTION]
    counted: Final = await responses_input_tokens(
        request=_json_request(
            {"model": "pdf-blind", "input": [{"role": "user", "content": content}], **fields}, user_agent
        ),
        fastapi_response=Response(),
        general_settings=MappingProxyType({}),
        token_counter=count_request_tokens,
        llm_router=litellm.proxy.proxy_server.llm_router,
        user_api_key_dict=UserAPIKeyAuth(),
        response_id_security=None,
        managed_files=None,
    )
    assert isinstance(counted, dict) and isinstance(counted["input_tokens"], int)
    return counted["input_tokens"]


async def _google_pdf_count(user_agent: str, fields: Mapping[str, JsonValue], with_pdf: bool) -> int:
    from litellm.proxy.google_endpoints.endpoints import google_count_tokens

    pdf_part: Final[dict[str, JsonValue]] = {"inlineData": {"mimeType": "application/pdf", "data": _PDF_PAGE}}
    parts: Final = [*((pdf_part,) if with_pdf else ()), {"text": "What is the invoice total?"}]
    counted: Final = await google_count_tokens(
        _json_request({"contents": [{"role": "user", "parts": parts}], **fields}, user_agent),
        "pdf-blind",
        Response(),
        UserAPIKeyAuth(),
    )
    assert isinstance(counted, dict)
    return counted["totalTokens"]


async def _anthropic_pdf_count(user_agent: str, fields: Mapping[str, JsonValue], with_pdf: bool) -> int:
    document: Final[dict[str, JsonValue]] = {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": _PDF_PAGE},
    }
    content: Final = [*((document,) if with_pdf else ()), _PDF_QUESTION]
    counted: Final = await anthropic_count_tokens(
        _json_request({"model": "pdf-blind", "messages": [{"role": "user", "content": content}], **fields}, user_agent),
        Response(),
        UserAPIKeyAuth(),
    )
    assert isinstance(counted, dict) and isinstance(counted["input_tokens"], int)
    return counted["input_tokens"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pdf_count",
    (_utils_pdf_count, _responses_pdf_count, _google_pdf_count, _anthropic_pdf_count),
    ids=("utils", "responses", "google", "anthropic"),
)
@pytest.mark.parametrize(
    ("user_agent", "fields", "pdf_counted"),
    (
        pytest.param("codex_cli_rs/0.98.0", {}, False, id="agentic_cli_defaults_drop_params_on"),
        pytest.param("codex_cli_rs/0.98.0", {"drop_params": False}, True, id="caller_drop_params_wins"),
        pytest.param("python-httpx/0.28.1", {}, True, id="other_clients_keep_drop_params_off"),
        pytest.param("python-httpx/0.28.1", {"drop_params": True}, False, id="caller_sets_drop_params"),
        pytest.param("codex_cli_rs/0.98.0", {"best_effort": False}, True, id="caller_best_effort_wins"),
        pytest.param("python-httpx/0.28.1", {"best_effort": True}, False, id="caller_sets_best_effort"),
    ),
)
async def test_count_routes_drop_an_unreadable_pdf_when_inference_drops_it_for_the_caller(
    monkeypatch: pytest.MonkeyPatch,
    pdf_count: Callable[[str, Mapping[str, JsonValue], bool], Coroutine[None, None, int]],
    user_agent: str,
    fields: Mapping[str, JsonValue],
    pdf_counted: bool,
) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "pdf-blind",
                    "litellm_params": {
                        "model": _PDF_BLIND_MODEL,
                        "api_base": "https://pdf-blind.eastus2.models.ai.azure.com",
                        "api_key": "test-key",
                    },
                }
            ]
        ),
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())

    with_pdf: Final = await pdf_count(user_agent, fields, True)
    question_alone: Final = await pdf_count(user_agent, fields, False)

    assert (with_pdf > question_alone) is pdf_counted


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("pdf_count", "fields", "pdf_counted"),
    (
        pytest.param(_utils_pdf_count, {}, False, id="utils_deployment_drops"),
        pytest.param(_utils_pdf_count, {"drop_params": None}, True, id="utils_null_overrides"),
        pytest.param(_responses_pdf_count, {}, False, id="responses_deployment_drops"),
        pytest.param(_responses_pdf_count, {"drop_params": None}, True, id="responses_null_overrides"),
        pytest.param(_google_pdf_count, {}, False, id="google_deployment_drops"),
        pytest.param(_google_pdf_count, {"drop_params": None}, True, id="google_null_overrides"),
        pytest.param(_google_pdf_count, {"drop_params": "maybe"}, True, id="google_non_flag_overrides"),
        pytest.param(_anthropic_pdf_count, {}, False, id="anthropic_deployment_drops"),
        pytest.param(_anthropic_pdf_count, {"drop_params": None}, True, id="anthropic_null_overrides"),
    ),
)
async def test_count_routes_let_a_body_drop_params_override_the_deployments_like_inference(
    monkeypatch: pytest.MonkeyPatch,
    pdf_count: Callable[[str, Mapping[str, JsonValue], bool], Coroutine[None, None, int]],
    fields: Mapping[str, JsonValue],
    pdf_counted: bool,
) -> None:
    monkeypatch.setattr(
        litellm.proxy.proxy_server,
        "llm_router",
        Router(
            model_list=[
                {
                    "model_name": "pdf-blind",
                    "litellm_params": {
                        "model": _PDF_BLIND_MODEL,
                        "api_base": "https://pdf-blind.eastus2.models.ai.azure.com",
                        "api_key": "test-key",
                        "drop_params": True,
                    },
                }
            ]
        ),
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())

    with_pdf: Final = await pdf_count("python-httpx/0.28.1", fields, True)
    question_alone: Final = await pdf_count("python-httpx/0.28.1", fields, False)

    assert (with_pdf > question_alone) is pdf_counted


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("last_turn", "rejected"),
    (
        pytest.param([], True, id="only_a_tool_result"),
        pytest.param([{"type": "text", "text": "Now summarize it."}], False, id="tool_result_and_text"),
    ),
)
async def test_anthropic_count_tokens_rejects_a_pdf_only_first_turn_followed_by_a_tool_result_like_inference(
    monkeypatch: pytest.MonkeyPatch, last_turn: list[dict[str, JsonValue]], rejected: bool
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", _pdf_blind_router({}))
    monkeypatch.setattr(litellm.proxy.proxy_server, "proxy_config", litellm.proxy.proxy_server.ProxyConfig())
    attachment: Final[dict[str, JsonValue]] = {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": _PDF_PAGE},
    }
    body: Final = {
        "model": "pdf-blind",
        "messages": [
            {"role": "user", "content": [attachment]},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "toolu_1", "name": "get_total", "input": {}}],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "42 dollars"}, *last_turn],
            },
        ],
    }

    counted: Final = await anthropic_count_tokens(_json_request(body, "python-httpx/0.28.1"), Response(), UserAPIKeyAuth())

    assert isinstance(counted, JSONResponse) is rejected
    assert not isinstance(counted, JSONResponse) or "no user message is left" in bytes(counted.body).decode()


@pytest.mark.asyncio
async def test_pdf_check_keeps_the_event_loop_serving_while_a_hugging_face_lookup_is_slow() -> None:
    loop_served: Final = threading.Event()
    hub_saw_the_loop_serve: Final = threading.Event()

    async def serve() -> None:
        loop_served.set()

    def slow_hub(request: httpx.Request) -> httpx.Response:
        if loop_served.wait(timeout=5):
            hub_saw_the_loop_serve.set()
        return httpx.Response(404)

    pdf_turn: Final = {
        "role": "user",
        "content": [
            {"type": "file", "file": {"filename": "invoice.pdf", "file_data": f"data:application/pdf;base64,{_PDF_PAGE}"}},
            _PDF_QUESTION,
        ],
    }
    with respx.mock(assert_all_called=True) as hub:
        hub.get(url__regex=r"^https://huggingface\.co/.+/raw/main/config\.json$").mock(side_effect=slow_hub)
        server: Final = asyncio.create_task(serve())
        kept: Final = await pdf_free_messages(
            (pdf_turn,),
            "openai",
            DroppingCompletionTarget("pdf-org/pdf-reader-7b", "huggingface", None, None, {}),
            continues_conversation=False,
        )
        await server

    assert kept is None
    assert hub_saw_the_loop_serve.is_set()


_AZURE_BASE: Final = "https://unused.openai.azure.com"
_AZURE_RULES: Final = "\n".join(f"Rule {line}: answer the question in plain words." for line in range(40))
_AZURE_GENERATED: Final = {
    "id": "resp_azure_rules",
    "object": "response",
    "created_at": 1,
    "status": "completed",
    "model": "gpt-5.1-codex",
    "output": [
        {
            "id": "msg_azure_rules",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "QA_OK", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11},
}


def _azure_deployment(
    model: str, model_info: Mapping[str, object], configured: Mapping[str, object] = MappingProxyType({})
) -> dict[str, object]:
    return {
        "model_name": "azure-rules",
        "litellm_params": {
            "model": model,
            "api_key": "<API_KEY>",
            "api_base": _AZURE_BASE,
            "api_version": "2025-04-01-preview",
            **configured,
        },
        "model_info": dict(model_info),
    }


async def _azure_generated_instructions(
    monkeypatch: pytest.MonkeyPatch, deployment: dict[str, object], requested: Mapping[str, JsonValue]
) -> str | None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(model_list=[deployment], num_retries=0)
    with respx.mock:
        generation: Final = respx.post(url__startswith=f"{_AZURE_BASE}/openai/responses").mock(
            return_value=httpx.Response(200, json=_AZURE_GENERATED)
        )
        await router.aanthropic_messages(
            model="azure-rules",
            max_tokens=64,
            system="Be brief.",
            messages=[{"role": "user", "content": "hi"}],
            **requested,
        )
    body: Final = json.loads(generation.calls.last.request.content)
    instructions: Final = body.get("instructions") if isinstance(body, dict) else None
    assert instructions is None or isinstance(instructions, str)
    return instructions


async def _azure_counted_tokens(
    monkeypatch: pytest.MonkeyPatch, deployment: dict[str, object], requested: Mapping[str, JsonValue]
) -> object:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", Router(model_list=[deployment]))
    response: Final = await anthropic_count_tokens(
        _json_request(
            {
                "model": "azure-rules",
                "system": "Be brief.",
                "messages": [{"role": "user", "content": "hi"}],
                **requested,
            },
            "python-httpx/0.28.1",
        ),
        Response(),
        UserAPIKeyAuth(),
    )
    assert isinstance(response, dict) and response["litellm_count_source"] == "local_estimate"
    return response["input_tokens"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "model_info"),
    [
        ("azure/gpt-5.1-codex-2025-11-13", {}),
        ("azure/gpt-4o", {"mode": "responses"}),
        ("azure/gpt-5.1-codex-2025-11-13", {"deferred_tools": "native"}),
    ],
    ids=["responses_only_model", "pinned_to_responses", "messages_to_responses_bridge"],
)
@pytest.mark.parametrize(
    ("configured", "requested"),
    [
        ({}, {"instructions": _AZURE_RULES}),
        ({}, {"extra_body": {"instructions": _AZURE_RULES}}),
        ({"instructions": _AZURE_RULES}, {}),
        ({}, {"instructions": _AZURE_RULES, "additional_drop_params": ["instructions"]}),
        ({"additional_drop_params": ["instructions"]}, {"instructions": _AZURE_RULES}),
        ({}, {"extra_body": {"instructions": _AZURE_RULES}, "additional_drop_params": ["instructions"]}),
        ({}, {"extra_body": {"instructions": _AZURE_RULES}, "additional_drop_params": ["extra_body.instructions"]}),
        ({}, {"instructions": "Be kind.", "extra_body": {"instructions": _AZURE_RULES}}),
        ({"instructions": "Be kind."}, {"extra_body": {"instructions": _AZURE_RULES}}),
    ],
)
async def test_azure_responses_count_estimates_the_instructions_generation_sends(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    model_info: Mapping[str, object],
    configured: Mapping[str, object],
    requested: Mapping[str, JsonValue],
) -> None:
    sent: Final = await _azure_generated_instructions(
        monkeypatch, _azure_deployment(model, model_info, configured), requested
    )
    bare: Final = _azure_deployment(model, model_info)

    counted: Final = await _azure_counted_tokens(
        monkeypatch, _azure_deployment(model, model_info, configured), requested
    )
    plain: Final = await _azure_counted_tokens(monkeypatch, bare, {})
    expected: Final = (
        plain
        if sent is None
        else await _azure_counted_tokens(monkeypatch, bare, {"instructions": sent})
    )

    assert isinstance(counted, int) and isinstance(plain, int)
    assert (counted, counted > plain) == (expected, sent is not None)


@pytest.mark.asyncio
async def test_azure_chat_count_leaves_out_the_instructions_chat_completions_does_not_take(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment: Final = _azure_deployment("azure/gpt-4o", {})

    assert await _azure_counted_tokens(
        monkeypatch, deployment, {"instructions": _AZURE_RULES}
    ) == await _azure_counted_tokens(monkeypatch, deployment, {})


_AZURE_OVER_CAP_RULES: Final = "\n".join((_AZURE_RULES,) * (RESPONSES_INSTRUCTIONS_MAX_LENGTH // len(_AZURE_RULES) + 1))


@pytest.mark.asyncio
async def test_azure_responses_count_keeps_instructions_the_length_cap_moves_into_input_past_the_drop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model: Final = "azure/gpt-5.1-codex-2025-11-13"
    model_info: Final = {"deferred_tools": "native"}
    requested: Final[Mapping[str, JsonValue]] = {"instructions": _AZURE_OVER_CAP_RULES}
    kept: Final = _azure_deployment(model, model_info, {"truncation": "auto"})
    dropped: Final = _azure_deployment(
        model, model_info, {"truncation": "auto", "additional_drop_params": ["instructions"]}
    )

    counted_with_drop: Final = await _azure_counted_tokens(monkeypatch, dropped, requested)
    counted_without_drop: Final = await _azure_counted_tokens(monkeypatch, kept, requested)
    plain: Final = await _azure_counted_tokens(monkeypatch, kept, {})

    assert isinstance(counted_with_drop, int) and isinstance(plain, int)
    assert counted_with_drop == counted_without_drop
    assert counted_with_drop > plain + len(_AZURE_OVER_CAP_RULES) // 8


async def _azure_utils_counted_tokens(
    monkeypatch: pytest.MonkeyPatch, deployment: dict[str, object], messages: Sequence[Mapping[str, str]]
) -> int:
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", Router(model_list=[deployment]))
    response: Final = await count_request_tokens(
        request=TokenCountRequest(model="azure-rules", messages=[dict(message) for message in messages]),
        call_endpoint=True,
    )
    assert response.count_source == "local_estimate"
    return response.total_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_info", "configured", "counts_rules"),
    [
        ({"mode": "responses"}, {"instructions": _AZURE_RULES}, True),
        ({"mode": "responses"}, {"extra_body": {"instructions": _AZURE_RULES}}, True),
        ({"mode": "responses"}, {"instructions": _AZURE_RULES, "additional_drop_params": ["instructions"]}, False),
        ({}, {"instructions": _AZURE_RULES}, False),
    ],
    ids=["responses_top_level", "responses_nested", "responses_dropped", "chat_completions"],
)
async def test_utils_count_estimates_the_deployment_instructions_the_chat_to_responses_bridge_sends(
    monkeypatch: pytest.MonkeyPatch,
    model_info: Mapping[str, object],
    configured: Mapping[str, object],
    counts_rules: bool,
) -> None:
    messages: Final = ({"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"})
    bare: Final = _azure_deployment("azure/gpt-4o", model_info)

    counted: Final = await _azure_utils_counted_tokens(
        monkeypatch, _azure_deployment("azure/gpt-4o", model_info, configured), messages
    )
    expected: Final = await _azure_utils_counted_tokens(
        monkeypatch, bare, ({"role": "system", "content": _AZURE_RULES}, *messages) if counts_rules else messages
    )

    assert counted == expected


@pytest.mark.asyncio
async def test_utils_count_estimates_a_deployment_with_instructions_and_a_malformed_api_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment: Final = {
        "model_name": "malformed-base",
        "litellm_params": {
            "model": "openai/gpt-6.2-sol",
            "api_key": "<API_KEY>",
            "api_base": "http://[bad",
            "instructions": _AZURE_RULES,
        },
        "model_info": {"mode": "responses"},
    }
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", Router(model_list=[deployment]))

    response: Final = await count_request_tokens(
        request=TokenCountRequest(model="malformed-base", messages=[{"role": "user", "content": "hi"}]),
        call_endpoint=False,
    )

    assert response.total_tokens > 0


_AZURE_WEATHER_TOOL: Final = {
    "name": "get_weather",
    "description": "Look up the weather in a city.",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
}
_AZURE_CHAT_GENERATED: Final = {
    "id": "chatcmpl_azure_rules",
    "object": "chat.completion",
    "created": 1,
    "model": "gpt-6.1-sol",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "QA_OK"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
}
_STOPS_AT_END: Final[Mapping[str, JsonValue]] = {"stop_sequences": ["END"]}


async def _azure_generation(
    monkeypatch: pytest.MonkeyPatch, deployment: dict[str, object], requested: Mapping[str, JsonValue]
) -> tuple[bool, str | None]:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(model_list=[deployment], num_retries=0)
    with respx.mock:
        responses: Final = respx.post(url__regex=rf"^{_AZURE_BASE}/openai/(v1/)?responses").mock(
            return_value=httpx.Response(200, json=_AZURE_GENERATED)
        )
        respx.post(url__regex=rf"^{_AZURE_BASE}/openai/.*chat/completions").mock(
            return_value=httpx.Response(200, json=_AZURE_CHAT_GENERATED)
        )
        await router.aanthropic_messages(
            model="azure-rules",
            max_tokens=64,
            system="Be brief.",
            messages=[{"role": "user", "content": "hi"}],
            **requested,
        )
    if not responses.called:
        return False, None
    body: Final = json.loads(responses.calls.last.request.content)
    instructions: Final = body.get("instructions") if isinstance(body, dict) else None
    assert instructions is None or isinstance(instructions, str)
    return True, instructions


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "requested", "reaches_responses"),
    [
        ("azure/gpt-6.1-sol", {"tools": [_AZURE_WEATHER_TOOL]}, True),
        ("azure/gpt-5.5", {"tools": [_AZURE_WEATHER_TOOL], "thinking": {"type": "enabled", "budget_tokens": 2048}}, True),
        ("azure/gpt-5.5", {"tools": [_AZURE_WEATHER_TOOL]}, False),
        ("azure/gpt-5.5", {"tools": [_AZURE_WEATHER_TOOL], "reasoning_effort": "low"}, True),
        ("azure/gpt-5.5", {"reasoning_effort": "low", "reasoning_summary": "auto"}, True),
        ("azure/gpt-6.1-sol", {}, False),
    ],
    ids=[
        "function_tool",
        "function_tool_while_thinking",
        "function_tool_without_effort",
        "function_tool_with_top_level_effort",
        "top_level_reasoning_summary",
        "no_tool",
    ],
)
async def test_azure_chat_count_estimates_the_deployment_instructions_a_tool_request_takes_to_responses(
    monkeypatch: pytest.MonkeyPatch, model: str, requested: Mapping[str, JsonValue], reaches_responses: bool
) -> None:
    deployment: Final = _azure_deployment(model, {}, {"instructions": _AZURE_RULES})
    bare: Final = _azure_deployment(model, {})

    generated: Final = await _azure_generation(monkeypatch, deployment, requested)
    counted: Final = await _azure_counted_tokens(monkeypatch, deployment, requested)
    plain: Final = await _azure_counted_tokens(monkeypatch, bare, requested)
    expected: Final = (
        await _azure_counted_tokens(monkeypatch, bare, {**requested, "instructions": _AZURE_RULES})
        if reaches_responses
        else plain
    )

    assert generated == ((True, _AZURE_RULES) if reaches_responses else (False, None))
    assert isinstance(counted, int) and isinstance(plain, int)
    assert (counted, counted > plain) == (expected, reaches_responses)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested",
    [
        {**_STOPS_AT_END, "instructions": "Be kind.", "extra_body": {"instructions": _AZURE_RULES}},
        {
            **_STOPS_AT_END,
            "extra_body": {"instructions": _AZURE_RULES},
            "additional_drop_params": ["extra_body.instructions"],
        },
    ],
    ids=["top_level_wins", "nested_dropped"],
)
async def test_azure_count_estimates_the_instructions_the_chat_route_stop_sequences_take_sends(
    monkeypatch: pytest.MonkeyPatch, requested: Mapping[str, JsonValue]
) -> None:
    deployment: Final = _azure_deployment(
        "azure/gpt-5.1-codex-2025-11-13", {"deferred_tools": "native"}, {"drop_params": True}
    )

    reached, sent = await _azure_generation(monkeypatch, deployment, requested)
    counted: Final = await _azure_counted_tokens(monkeypatch, deployment, requested)
    expected: Final = await _azure_counted_tokens(
        monkeypatch, deployment, {**_STOPS_AT_END, **({} if sent is None else {"instructions": sent})}
    )

    assert reached
    assert counted == expected


@pytest.mark.asyncio
async def test_azure_count_leaves_out_caller_instructions_when_stop_sequences_send_generation_to_chat_completions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment: Final = _azure_deployment("azure/gpt-6.1-sol", {"deferred_tools": "native"}, {"drop_params": True})
    requested: Final = {**_STOPS_AT_END, "instructions": _AZURE_RULES}

    generated: Final = await _azure_generation(monkeypatch, deployment, requested)

    assert generated == (False, None)
    assert await _azure_counted_tokens(monkeypatch, deployment, requested) == await _azure_counted_tokens(
        monkeypatch, deployment, _STOPS_AT_END
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_info", "counts_rules"),
    [({"mode": "responses"}, True), ({}, False)],
    ids=["responses", "chat_completions"],
)
async def test_utils_count_estimates_the_callers_instructions_the_chat_to_responses_bridge_sends(
    monkeypatch: pytest.MonkeyPatch, model_info: Mapping[str, object], counts_rules: bool
) -> None:
    messages: Final = ({"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"})
    deployment: Final = _azure_deployment("azure/gpt-4o", model_info)
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", Router(model_list=[deployment]))

    counted: Final = await token_counter(
        request=TokenCountRequest(
            model="azure-rules", messages=[dict(message) for message in messages], instructions=_AZURE_RULES
        ),
        http_request=_json_request({}, "python-httpx/0.28.1"),
        fastapi_response=Response(),
        user_api_key_dict=UserAPIKeyAuth(),
        call_endpoint=True,
    )
    expected: Final = await _azure_utils_counted_tokens(
        monkeypatch, deployment, ({"role": "system", "content": _AZURE_RULES}, *messages) if counts_rules else messages
    )

    assert counted.total_tokens == expected


_OPENAI_WEATHER_TOOL: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Look up the weather in a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}
_OPENAI_RULES_MESSAGES: Final = ({"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"})


def _system_items(body: Mapping[str, object]) -> list[object]:
    sent_input: Final = body["input"]
    assert isinstance(sent_input, list)
    return [item for item in sent_input if isinstance(item, dict) and item.get("role") == "system"]


def _openai_rules_deployment(configured: Mapping[str, object]) -> dict[str, object]:
    return {
        "model_name": "openai-rules",
        "litellm_params": {"model": "openai/gpt-6.2-sol", "api_key": "<API_KEY>", **configured},
    }


async def _utils_openai_count_body(
    monkeypatch: pytest.MonkeyPatch, deployment: dict[str, object], request: TokenCountRequest
) -> object:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", Router(model_list=[deployment]))
    with respx.mock:
        route: Final = respx.post("https://api.openai.com/v1/responses/input_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 9})
        )
        await token_counter(
            request=request,
            http_request=_json_request({}, "python-httpx/0.28.1"),
            fastapi_response=Response(),
            user_api_key_dict=UserAPIKeyAuth(),
            call_endpoint=True,
        )
    return json.loads(route.calls.last.request.content)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "requested"),
    [
        ({"instructions": _AZURE_RULES}, {}),
        ({}, {"instructions": _AZURE_RULES}),
        ({"instructions": "Be kind."}, {"instructions": _AZURE_RULES}),
        ({}, {"instructions": _AZURE_RULES, "additional_drop_params": ["instructions"]}),
    ],
    ids=["deployment", "caller", "caller_over_deployment", "caller_dropped"],
)
async def test_utils_count_sends_the_instructions_a_tool_request_takes_through_the_chat_bridge(
    monkeypatch: pytest.MonkeyPatch, configured: Mapping[str, object], requested: Mapping[str, JsonValue]
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    deployment: Final = _openai_rules_deployment(configured)
    with respx.mock:
        generation: Final = respx.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=_AZURE_GENERATED)
        )
        await Router(model_list=[deployment], num_retries=0).acompletion(
            model="openai-rules",
            messages=[dict(message) for message in _OPENAI_RULES_MESSAGES],
            tools=[_OPENAI_WEATHER_TOOL],
            **requested,
        )
    generated: Final = json.loads(generation.calls.last.request.content)

    counted: Final = await _utils_openai_count_body(
        monkeypatch,
        deployment,
        TokenCountRequest.model_validate(
            {
                "model": "openai-rules",
                "messages": [dict(message) for message in _OPENAI_RULES_MESSAGES],
                "tools": [_OPENAI_WEATHER_TOOL],
                **requested,
            }
        ),
    )

    assert isinstance(counted, dict)
    assert (counted.get("instructions"), _system_items(counted)) == (
        generated.get("instructions"),
        _system_items(generated),
    )


@pytest.mark.asyncio
async def test_utils_count_leaves_out_caller_instructions_when_the_chat_goes_to_chat_completions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deployment: Final = _openai_rules_deployment({})
    messages: Final = [dict(message) for message in _OPENAI_RULES_MESSAGES]

    with_rules: Final = await _utils_openai_count_body(
        monkeypatch,
        deployment,
        TokenCountRequest(model="openai-rules", messages=messages, instructions=_AZURE_RULES),
    )

    assert with_rules == await _utils_openai_count_body(
        monkeypatch, deployment, TokenCountRequest(model="openai-rules", messages=messages)
    )


async def _responses_count(
    monkeypatch: pytest.MonkeyPatch, deployment: dict[str, object], body: Mapping[str, JsonValue]
) -> tuple[object, object]:
    from litellm.proxy.response_api_endpoints.endpoints import responses_input_tokens

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", Router(model_list=[deployment]))
    with respx.mock:
        route: Final = respx.post("https://api.openai.com/v1/responses/input_tokens").mock(
            return_value=httpx.Response(200, json={"input_tokens": 9})
        )
        result: Final = await responses_input_tokens(
            request=_json_request(dict(body), "python-httpx/0.28.1"),
            fastapi_response=Response(),
            general_settings=MappingProxyType({}),
            token_counter=count_request_tokens,
            llm_router=litellm.proxy.proxy_server.llm_router,
            user_api_key_dict=UserAPIKeyAuth(),
            response_id_security=None,
            managed_files=None,
        )
    return result, json.loads(route.calls.last.request.content) if route.called else None


async def _responses_generated_instructions(
    monkeypatch: pytest.MonkeyPatch, deployment: dict[str, object], url: str, requested: Mapping[str, JsonValue]
) -> object:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock:
        generation: Final = respx.post(url__regex=url).mock(return_value=httpx.Response(200, json=_AZURE_GENERATED))
        await Router(model_list=[deployment], num_retries=0).aresponses(
            model=str(deployment["model_name"]), input="hi", **requested
        )
    body: Final = json.loads(generation.calls.last.request.content)
    return body.get("instructions") if isinstance(body, dict) else None


_DEPLOYMENT_RESPONSES_INSTRUCTIONS: Final = [
    ({"instructions": _AZURE_RULES}, {}),
    ({"extra_body": {"instructions": _AZURE_RULES}}, {}),
    ({"instructions": _AZURE_RULES}, {"extra_body": {"instructions": "Be kind."}}),
    ({"instructions": "Be kind."}, {"instructions": _AZURE_RULES}),
    ({"instructions": _AZURE_RULES, "additional_drop_params": ["instructions"]}, {}),
    ({"extra_body": {"instructions": _AZURE_RULES}, "additional_drop_params": ["instructions"]}, {}),
    ({}, {"instructions": "Be kind.", "extra_body": {"instructions": _AZURE_RULES}}),
    ({"additional_drop_params": ["instructions"]}, {"instructions": _AZURE_RULES}),
]
_DEPLOYMENT_RESPONSES_INSTRUCTIONS_IDS: Final = [
    "deployment",
    "deployment_nested",
    "caller_nested_over_deployment",
    "caller_over_deployment",
    "deployment_dropped",
    "deployment_nested_survives_drop",
    "caller_nested_over_caller",
    "caller_dropped",
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "requested"), _DEPLOYMENT_RESPONSES_INSTRUCTIONS, ids=_DEPLOYMENT_RESPONSES_INSTRUCTIONS_IDS
)
async def test_responses_input_tokens_sends_the_deployment_instructions_responses_generation_sends(
    monkeypatch: pytest.MonkeyPatch, configured: Mapping[str, object], requested: Mapping[str, JsonValue]
) -> None:
    deployment: Final = _openai_rules_deployment(configured)

    generated: Final = await _responses_generated_instructions(
        monkeypatch, deployment, r"^https://api\.openai\.com/v1/responses$", requested
    )
    _, counted = await _responses_count(monkeypatch, deployment, {"model": "openai-rules", "input": "hi", **requested})

    assert isinstance(counted, dict)
    assert counted.get("instructions") == generated


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "requested"), _DEPLOYMENT_RESPONSES_INSTRUCTIONS, ids=_DEPLOYMENT_RESPONSES_INSTRUCTIONS_IDS
)
async def test_responses_input_tokens_estimates_the_deployment_instructions_responses_generation_sends(
    monkeypatch: pytest.MonkeyPatch, configured: Mapping[str, object], requested: Mapping[str, JsonValue]
) -> None:
    deployment: Final = _azure_deployment("azure/gpt-6.1-sol", {}, configured)
    bare: Final = _azure_deployment("azure/gpt-6.1-sol", {})

    generated: Final = await _responses_generated_instructions(
        monkeypatch, deployment, rf"^{_AZURE_BASE}/openai/(v1/)?responses", requested
    )
    counted, _ = await _responses_count(monkeypatch, deployment, {"model": "azure-rules", "input": "hi", **requested})
    plain, _ = await _responses_count(monkeypatch, bare, {"model": "azure-rules", "input": "hi"})
    expected, _ = await _responses_count(
        monkeypatch,
        bare,
        {"model": "azure-rules", "input": "hi", **({} if generated is None else {"instructions": generated})},
    )

    assert isinstance(counted, dict) and isinstance(plain, dict) and isinstance(expected, dict)
    assert counted["litellm_count_source"] == "local_estimate"
    assert (counted["input_tokens"], counted["input_tokens"] > plain["input_tokens"]) == (
        expected["input_tokens"],
        generated is not None,
    )


async def _chat_bridge_generated_instructions(
    monkeypatch: pytest.MonkeyPatch, deployment: dict[str, object], requested: Mapping[str, JsonValue]
) -> object:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    with respx.mock:
        generation: Final = respx.post(url__regex=rf"^{_AZURE_BASE}/openai/.*chat/completions").mock(
            return_value=httpx.Response(200, json=_AZURE_CHAT_GENERATED)
        )
        await Router(model_list=[deployment], num_retries=0).aresponses(
            model=str(deployment["model_name"]), input="hi", **requested
        )
    first: Final = json.loads(generation.calls.last.request.content)["messages"][0]
    return first["content"] if first["role"] == "system" else None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "requested"),
    [
        ({"instructions": _AZURE_RULES}, {}),
        ({"instructions": _AZURE_RULES, "additional_drop_params": ["instructions"]}, {}),
        ({}, {"instructions": _AZURE_RULES}),
        ({"additional_drop_params": ["instructions"]}, {"instructions": _AZURE_RULES}),
        ({}, {"extra_body": {"instructions": _AZURE_RULES}}),
    ],
    ids=["deployment", "deployment_dropped", "caller", "caller_dropped", "caller_nested"],
)
async def test_responses_input_tokens_estimates_the_instructions_the_chat_bridge_sends(
    monkeypatch: pytest.MonkeyPatch, configured: Mapping[str, object], requested: Mapping[str, JsonValue]
) -> None:
    bridged: Final = {"use_chat_completions_api": True}
    deployment: Final = _azure_deployment("azure/gpt-6.1-sol", {}, {**bridged, **configured})
    bare: Final = _azure_deployment("azure/gpt-6.1-sol", {}, bridged)

    generated: Final = await _chat_bridge_generated_instructions(monkeypatch, deployment, requested)
    counted, _ = await _responses_count(monkeypatch, deployment, {"model": "azure-rules", "input": "hi", **requested})
    plain, _ = await _responses_count(monkeypatch, bare, {"model": "azure-rules", "input": "hi"})
    expected, _ = await _responses_count(
        monkeypatch,
        bare,
        {"model": "azure-rules", "input": "hi", **({} if generated is None else {"instructions": generated})},
    )

    assert isinstance(counted, dict) and isinstance(plain, dict) and isinstance(expected, dict)
    assert counted["litellm_count_source"] == "local_estimate"
    assert (counted["input_tokens"], counted["input_tokens"] > plain["input_tokens"]) == (
        expected["input_tokens"],
        generated is not None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested", "pdf_counted"),
    (
        pytest.param(_STOPS_AT_END, False, id="stop_sequences_take_chat_completions"),
        pytest.param({}, True, id="native_deferred_tools_take_responses"),
    ),
)
async def test_messages_count_drops_an_unreadable_pdf_only_on_the_route_stop_sequences_send_generation_to(
    monkeypatch: pytest.MonkeyPatch, requested: Mapping[str, JsonValue], pdf_counted: bool
) -> None:
    deployment: Final = _azure_deployment(
        "azure/gpt-6.1-sol", {"deferred_tools": "native", "supports_pdf_input": False}, {"drop_params": True}
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", Router(model_list=[deployment]))
    pdf: Final[dict[str, JsonValue]] = {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": _PDF_PAGE},
    }

    async def input_tokens(content: Sequence[Mapping[str, JsonValue]]) -> object:
        body: Final = {"model": "azure-rules", "messages": [{"role": "user", "content": list(content)}], **requested}
        counted: Final = await anthropic_count_tokens(
            _json_request(body, "python-httpx/0.28.1"), Response(), UserAPIKeyAuth()
        )
        assert isinstance(counted, dict)
        return counted["input_tokens"]

    with_pdf: Final = await input_tokens((pdf, _PDF_QUESTION))
    question_alone: Final = await input_tokens((_PDF_QUESTION,))

    assert isinstance(with_pdf, int) and isinstance(question_alone, int)
    assert (with_pdf > question_alone) is pdf_counted


_MANTLE_US_EAST_1_COUNT_URL: Final = "https://bedrock-mantle.us-east-1.api.aws/anthropic/v1/messages/count_tokens"
_AWS_TEST_CREDENTIALS: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {"aws_access_key_id": "<AWS_ACCESS_KEY_ID>", "aws_secret_access_key": "<AWS_SECRET_ACCESS_KEY>"}
)
_PARIS_WEATHER_TURN: Final[dict[str, JsonValue]] = {"role": "user", "content": "What is the weather in Paris?"}


@pytest.fixture
def no_ambient_aws_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "AWS_BEARER_TOKEN_BEDROCK",
        "BEDROCK_MANTLE_API_KEY",
        "BEDROCK_MANTLE_API_BASE",
        "BEDROCK_MANTLE_REGION",
        "AWS_REGION_NAME",
        "AWS_REGION",
        "AWS_PROFILE",
    ):
        monkeypatch.delenv(name, raising=False)


async def _count_through_route(route: str, request_body: Mapping[str, JsonValue]) -> object:
    from litellm.proxy.google_endpoints.endpoints import google_count_tokens
    from litellm.proxy.response_api_endpoints.endpoints import responses_input_tokens

    request: Final = _json_request({**request_body, "model": "counted"}, "python-httpx/0.28.1")
    if route == "responses":
        return await responses_input_tokens(
            request=request,
            fastapi_response=Response(),
            general_settings=MappingProxyType({}),
            token_counter=count_request_tokens,
            llm_router=litellm.proxy.proxy_server.llm_router,
            user_api_key_dict=UserAPIKeyAuth(),
            response_id_security=None,
            managed_files=None,
        )
    if route == "google":
        return await google_count_tokens(request, "counted", Response(), UserAPIKeyAuth())
    return await anthropic_count_tokens(request, Response(), UserAPIKeyAuth())


async def _count_on_one_bedrock_deployment(
    monkeypatch: pytest.MonkeyPatch,
    litellm_params: Mapping[str, JsonValue],
    request_body: Mapping[str, JsonValue],
    peer_reply: Mapping[str, JsonValue],
    route: str = "messages",
    model_info: Mapping[str, JsonValue] | None = None,
    peer_status: int = 200,
) -> tuple[object, tuple[httpx.Request, ...]]:
    peer: Final = _CountTokensPeer(peer_reply, peer_status)
    client: Final = AsyncHTTPHandler(transport=httpx.MockTransport(peer))
    deployment: Final = {
        "model_name": "counted",
        "litellm_params": dict(litellm_params),
        **({} if model_info is None else {"model_info": dict(model_info)}),
    }
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", Router(model_list=[deployment]))
    with (
        patch.object(bedrock_count_tokens_http, "get_async_httpx_client", return_value=client),
        patch.object(bedrock_mantle_count_tokens_http, "get_async_httpx_client", return_value=client),
    ):
        response: Final = await _count_through_route(route, request_body)
    return response, peer.requests


@pytest.mark.usefixtures("checked_in_cost_map", "no_ambient_aws_settings")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("litellm_params", "mantle_api_key", "expected_url", "expected_authorization", "count_model"),
    [
        (
            {
                **_AWS_TEST_CREDENTIALS,
                "model": "bedrock_mantle/anthropic.claude-opus-5-5",
                "aws_region_name": "us-east-1",
            },
            None,
            _MANTLE_US_EAST_1_COUNT_URL,
            "/us-east-1/bedrock/aws4_request",
            "anthropic.claude-opus-5-5",
        ),
        (
            {
                **_AWS_TEST_CREDENTIALS,
                "model": "bedrock_mantle/us.anthropic.claude-opus-5-5",
                "aws_region_name": "us-east-1",
            },
            None,
            _MANTLE_US_EAST_1_COUNT_URL,
            "/us-east-1/bedrock/aws4_request",
            "anthropic.claude-opus-5-5",
        ),
        (
            {
                **_AWS_TEST_CREDENTIALS,
                "model": "bedrock_mantle/anthropic.claude-opus-5-5",
                "aws_region_name": "us-west-2",
            },
            None,
            "https://bedrock-mantle.us-west-2.api.aws/anthropic/v1/messages/count_tokens",
            "/us-west-2/bedrock/aws4_request",
            "anthropic.claude-opus-5-5",
        ),
        (
            {
                **_AWS_TEST_CREDENTIALS,
                "model": "bedrock_mantle/anthropic.claude-haiku-4-5",
                "aws_region_name": "us-west-2",
            },
            None,
            "https://bedrock-mantle.us-west-2.api.aws/anthropic/v1/messages/count_tokens",
            "/us-west-2/bedrock/aws4_request",
            "anthropic.claude-haiku-4-5",
        ),
        (
            {**_AWS_TEST_CREDENTIALS, "model": "bedrock_mantle/us-gov-west-1/anthropic.claude-opus-5-5"},
            None,
            "https://bedrock-mantle.us-gov-west-1.api.aws/anthropic/v1/messages/count_tokens",
            "/us-gov-west-1/bedrock/aws4_request",
            "anthropic.claude-opus-5-5",
        ),
        (
            {
                **_AWS_TEST_CREDENTIALS,
                "model": "bedrock_mantle/us-gov-west-1/anthropic.claude-opus-5-5",
                "aws_region_name": "us-gov-west-1",
            },
            None,
            "https://bedrock-mantle.us-gov-west-1.api.aws/anthropic/v1/messages/count_tokens",
            "/us-gov-west-1/bedrock/aws4_request",
            "anthropic.claude-opus-5-5",
        ),
        (
            {
                **_AWS_TEST_CREDENTIALS,
                "model": "bedrock_mantle/anthropic.claude-unlisted-test-model",
                "api_base": "https://bedrock-mantle.us-west-2.api.aws/openai/v1",
            },
            None,
            "https://bedrock-mantle.us-west-2.api.aws/anthropic/v1/messages/count_tokens",
            "/us-west-2/bedrock/aws4_request",
            None,
        ),
        (
            {
                **_AWS_TEST_CREDENTIALS,
                "model": "bedrock_mantle/anthropic.claude-unlisted-test-model",
                "api_base": "https://bedrock-mantle.eu-west-1.api.aws/v1",
            },
            None,
            "https://bedrock-mantle.eu-west-1.api.aws/anthropic/v1/messages/count_tokens",
            "/eu-west-1/bedrock/aws4_request",
            None,
        ),
        (
            {
                **_AWS_TEST_CREDENTIALS,
                "model": "bedrock_mantle/anthropic.claude-opus-5-5",
                "api_base": "https://mantle.internal.example.com/v1",
                "aws_region_name": "us-east-1",
            },
            None,
            "https://mantle.internal.example.com/anthropic/v1/messages/count_tokens",
            "/us-east-1/bedrock/aws4_request",
            "anthropic.claude-opus-5-5",
        ),
        (
            {
                **_AWS_TEST_CREDENTIALS,
                "model": "bedrock_mantle/anthropic.claude-opus-5-5",
                "api_base": "https://mantle.internal.example.com/v1",
                "aws_region_name": "us-west-2",
            },
            None,
            "https://mantle.internal.example.com/anthropic/v1/messages/count_tokens",
            "/us-west-2/bedrock/aws4_request",
            "anthropic.claude-opus-5-5",
        ),
        (
            {
                "model": "bedrock_mantle/anthropic.claude-opus-5-5",
                "aws_region_name": "us-east-1",
                "api_key": "<MANTLE_API_KEY>",
            },
            None,
            _MANTLE_US_EAST_1_COUNT_URL,
            "Bearer <MANTLE_API_KEY>",
            "anthropic.claude-opus-5-5",
        ),
        (
            {"model": "bedrock_mantle/anthropic.claude-opus-5-5", "aws_region_name": "us-east-1"},
            "<BEDROCK_MANTLE_API_KEY>",
            _MANTLE_US_EAST_1_COUNT_URL,
            "Bearer <BEDROCK_MANTLE_API_KEY>",
            "anthropic.claude-opus-5-5",
        ),
    ],
    ids=[
        "opus-pinned-sigv4",
        "us-opus",
        "opus-in-its-region",
        "haiku-in-its-region",
        "us-gov-region-prefix",
        "us-gov-region-name",
        "unlisted-claude-public-host-openai-v1",
        "unlisted-claude-public-host-v1",
        "custom-host",
        "custom-host-in-its-region",
        "api-key",
        "bedrock-mantle-api-key-env",
    ],
)
async def test_messages_count_on_a_bedrock_mantle_claude_deployment_is_one_count_where_its_inference_goes(
    monkeypatch: pytest.MonkeyPatch,
    litellm_params: Mapping[str, JsonValue],
    mantle_api_key: str | None,
    expected_url: str,
    expected_authorization: str,
    count_model: str | None,
) -> None:
    if mantle_api_key is not None:
        monkeypatch.setenv("BEDROCK_MANTLE_API_KEY", mantle_api_key)

    response, sent = await _count_on_one_bedrock_deployment(
        monkeypatch, litellm_params, {"messages": [_PARIS_WEATHER_TURN]}, {"input_tokens": 27}
    )

    assert response == (
        {"input_tokens": 27, "litellm_count_source": "provider"}
        if count_model is None
        else {"input_tokens": 27, "litellm_count_source": "token_count_model", "litellm_count_model": count_model}
    )
    assert [str(request.url) for request in sent] == [expected_url]
    assert expected_authorization in sent[0].headers["Authorization"]


@pytest.mark.usefixtures("checked_in_cost_map", "no_ambient_aws_settings")
@pytest.mark.asyncio
@pytest.mark.parametrize("failed_status", [400, 401, 403, 404, 429, 500, 503])
@pytest.mark.parametrize(
    "model_info",
    [None, {"token_count_model": {"model": "anthropic.claude-opus-5-5", "litellm_provider": "bedrock_mantle"}}],
    ids=["no-count-model", "configured-count-model"],
)
async def test_a_bedrock_mantle_claude_count_mantle_cannot_answer_falls_back_to_the_local_estimate_it_answered_before(
    monkeypatch: pytest.MonkeyPatch, failed_status: int, model_info: Mapping[str, JsonValue] | None
) -> None:
    response, sent = await _count_on_one_bedrock_deployment(
        monkeypatch,
        {**_AWS_TEST_CREDENTIALS, "model": "bedrock_mantle/anthropic.claude-opus-5-5", "aws_region_name": "us-east-1"},
        {"messages": [_PARIS_WEATHER_TURN]},
        {"message": "Mantle could not count"},
        model_info=model_info,
        peer_status=failed_status,
    )

    assert [str(request.url) for request in sent] == [_MANTLE_US_EAST_1_COUNT_URL]
    assert isinstance(response, dict)
    assert response["litellm_count_source"] == "local_estimate"
    assert response["input_tokens"] > 0


@pytest.mark.usefixtures("checked_in_cost_map", "no_ambient_aws_settings")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("timeout_params", "expected_read_timeout"),
    [({}, 30.0), ({"timeout": 5}, 5.0)],
    ids=["no-deployment-timeout", "shorter-deployment-timeout"],
)
async def test_a_bedrock_mantle_claude_count_waits_on_mantle_no_longer_than_30_seconds_or_the_deployment_timeout(
    monkeypatch: pytest.MonkeyPatch, timeout_params: Mapping[str, JsonValue], expected_read_timeout: float
) -> None:
    _, sent = await _count_on_one_bedrock_deployment(
        monkeypatch,
        {
            **_AWS_TEST_CREDENTIALS,
            "model": "bedrock_mantle/anthropic.claude-opus-5-5",
            "aws_region_name": "us-east-1",
            **timeout_params,
        },
        {"messages": [_PARIS_WEATHER_TURN]},
        {"input_tokens": 27},
    )

    assert [request.extensions["timeout"]["read"] for request in sent] == [expected_read_timeout]


@pytest.mark.usefixtures("checked_in_cost_map", "no_ambient_aws_settings")
@pytest.mark.asyncio
async def test_messages_count_on_a_bedrock_mantle_deployment_uses_its_runtime_count_model_on_bedrock_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, sent = await _count_on_one_bedrock_deployment(
        monkeypatch,
        {
            **_AWS_TEST_CREDENTIALS,
            "model": "bedrock_mantle/anthropic.claude-haiku-4-5",
            "api_base": "https://bedrock-mantle.us-east-1.api.aws/v1",
            "aws_region_name": "us-east-1",
        },
        {"messages": [_PARIS_WEATHER_TURN]},
        {"inputTokens": 27},
        model_info={
            "token_count_model": {"model": "anthropic.claude-haiku-4-5-20251001-v1:0", "litellm_provider": "bedrock"}
        },
    )

    assert response == {
        "input_tokens": 27,
        "litellm_count_source": "token_count_model",
        "litellm_count_model": "anthropic.claude-haiku-4-5-20251001-v1:0",
    }
    assert [(request.url.host, request.url.path) for request in sent] == [
        ("bedrock-runtime.us-east-1.amazonaws.com", "/model/anthropic.claude-haiku-4-5-20251001-v1:0/count-tokens")
    ]


@pytest.mark.usefixtures("checked_in_cost_map", "no_ambient_aws_settings")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_fields",
    [
        {},
        {"tools": [_READ_FILE_TOOL]},
        {"thinking": {"type": "adaptive", "display": "updates"}},
    ],
    ids=["plain", "tools", "thinking"],
)
async def test_bedrock_mantle_deployment_sends_mantle_the_count_a_bedrock_deployment_sends_for_the_same_model(
    monkeypatch: pytest.MonkeyPatch, request_fields: Mapping[str, JsonValue]
) -> None:
    request_body: Final = {"messages": [_PARIS_WEATHER_TURN], "system": "Be concise.", **request_fields}

    counts: Final = [
        await _count_on_one_bedrock_deployment(
            monkeypatch,
            {**_AWS_TEST_CREDENTIALS, "model": model, "aws_region_name": "us-east-1"},
            request_body,
            {"input_tokens": 27},
        )
        for model in ("bedrock_mantle/anthropic.claude-opus-5-5", "bedrock/us.anthropic.claude-opus-5-5")
    ]

    (mantle_response, mantle_sent), (bedrock_response, bedrock_sent) = counts
    assert (
        mantle_response
        == bedrock_response
        == {
            "input_tokens": 27,
            "litellm_count_source": "token_count_model",
            "litellm_count_model": "anthropic.claude-opus-5-5",
        }
    )
    assert [str(request.url) for request in (*mantle_sent, *bedrock_sent)] == [_MANTLE_US_EAST_1_COUNT_URL] * 2
    mantle_body: Final = json.loads(mantle_sent[0].content)
    assert mantle_body == json.loads(bedrock_sent[0].content)
    assert {"messages", "system", *request_fields} <= mantle_body.keys()
    assert [
        (request.headers.get("anthropic-version"), request.headers.get("anthropic-beta"))
        for request in (*mantle_sent, *bedrock_sent)
    ] == [(mantle_sent[0].headers.get("anthropic-version"), mantle_sent[0].headers.get("anthropic-beta"))] * 2


@pytest.mark.usefixtures("checked_in_cost_map", "no_ambient_aws_settings")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "request_body", "count_field"),
    [
        ("responses", {"input": "What is the weather in Paris?"}, "input_tokens"),
        (
            "google",
            {"contents": [{"role": "user", "parts": [{"text": "What is the weather in Paris?"}]}]},
            "totalTokens",
        ),
    ],
    ids=["responses", "google"],
)
async def test_responses_and_google_counts_on_a_bedrock_mantle_claude_deployment_are_counted_once_on_mantle(
    monkeypatch: pytest.MonkeyPatch, route: str, request_body: Mapping[str, JsonValue], count_field: str
) -> None:
    response, sent = await _count_on_one_bedrock_deployment(
        monkeypatch,
        {**_AWS_TEST_CREDENTIALS, "model": "bedrock_mantle/anthropic.claude-opus-5-5", "aws_region_name": "us-east-1"},
        request_body,
        {"input_tokens": 27},
        route,
    )

    assert [str(request.url) for request in sent] == [_MANTLE_US_EAST_1_COUNT_URL]
    assert json.loads(sent[0].content)["messages"] == [_PARIS_WEATHER_TURN]
    assert isinstance(response, dict)
    assert (response[count_field], response["litellm_count_source"]) == (27, "token_count_model")


@pytest.mark.usefixtures("checked_in_cost_map", "no_ambient_aws_settings")
@pytest.mark.asyncio
async def test_non_claude_bedrock_mantle_deployment_keeps_its_local_estimate_on_the_messages_count_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response, sent = await _count_on_one_bedrock_deployment(
        monkeypatch,
        {**_AWS_TEST_CREDENTIALS, "model": _MANTLE_GROK_4_3, "aws_region_name": "us-east-1"},
        {"messages": [_PARIS_WEATHER_TURN]},
        {"input_tokens": 27},
    )

    assert sent == ()
    assert isinstance(response, dict)
    assert response["litellm_count_source"] == "local_estimate"


_PERSISTENT_SETTING: Final = {"experimental": {"persistent": {"deadline": "24h"}}}
_CHAT_ANSWER: Final = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-6.3-astra",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
_RESPONSES_ANSWER: Final = {
    "id": "resp_1",
    "object": "response",
    "created_at": 0,
    "status": "completed",
    "model": "gpt-6.3-astra",
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "hi", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
}


def _sends_clock(body: Mapping[str, object]) -> bool:
    tools: Final = body.get("tools")
    return isinstance(tools, list) and any(isinstance(tool, dict) and tool.get("type") == "clock" for tool in tools)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment_params", "caller_effort"),
    [
        ({}, {}),
        ({}, {"reasoning_effort": None}),
        ({}, {"extra_body": {"reasoning": {"effort": "low"}}}),
        ({}, {"extra_body": {"reasoning": None}}),
        ({"extra_body": {"reasoning": None}}, {}),
    ],
    ids=(
        "deployment-effort",
        "explicit-null-effort",
        "client-extra-body-reasoning",
        "client-null-extra-body-reasoning",
        "deployment-null-extra-body-reasoning",
    ),
)
async def test_chat_count_sends_the_persistent_setup_only_when_chat_inference_sends_it(
    monkeypatch: pytest.MonkeyPatch,
    deployment_params: Mapping[str, Mapping[str, None]],
    caller_effort: Mapping[str, object],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    router: Final = Router(
        model_list=[
            {
                "model_name": "astra",
                "litellm_params": {
                    "model": "openai/gpt-6.3-astra",
                    "api_key": "<API_KEY>",
                    "reasoning_effort": _PERSISTENT_SETTING,
                    **deployment_params,
                },
            }
        ]
    )
    monkeypatch.setattr(litellm.proxy.proxy_server, "llm_router", router)
    messages: Final = [{"role": "user", "content": "hello"}]
    with respx.mock:
        chat: Final = respx.post("https://api.openai.com/v1/chat/completions").mock(
            return_value=httpx.Response(200, json=_CHAT_ANSWER)
        )
        responses: Final = respx.post("https://api.openai.com/v1/responses").mock(
            return_value=httpx.Response(200, json=_RESPONSES_ANSWER)
        )
        await router.acompletion(model="astra", messages=messages, **caller_effort)
        count: Final = respx.post("https://api.openai.com/v1/responses/input_tokens").mock(
            return_value=httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 9})
        )
        await token_counter(
            request=TokenCountRequest(model="astra", messages=messages, **caller_effort),
            call_endpoint=True,
            http_request=_json_request({}, "python-httpx/0.28.1"),
            fastapi_response=Response(),
            user_api_key_dict=UserAPIKeyAuth(),
        )
    inference_sent: Final = json.loads((responses if responses.called else chat).calls.last.request.content)
    counted: Final = json.loads(count.calls.last.request.content)
    sent_reasoning: Final = inference_sent.get("reasoning")

    assert counted.get("reasoning") == (sent_reasoning if requests_persistent_reasoning(sent_reasoning) else None)
    assert _sends_clock(counted) is _sends_clock(inference_sent)
