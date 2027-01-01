"""
Characterization of the generic endpoints (Responses API and its get/delete/cancel/compact/input
items, Google GenAI, OCR, search, decisions, video, containers, skills, interactions, managed
agents, realtime, fine-tuning, files, image edit, LLM pass-through, vector stores,
guardrails): which host op each reaches, the kwargs the core builds, and how an id in the request
pins the deployment.

The Python core binds litellm's own functions for some of these endpoints instead of going through
``host.invoke``; the ``host`` fixture replaces those functions with recording stand-ins (see
``endpoints_helpers.py``), so every call shows up in ``host.calls``.
"""

import asyncio
import re
import inspect
import uuid
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Final

import httpx
import pytest
from fastapi import HTTPException

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.constants import (
    REALTIME_SESSION_ENDED_ABNORMALLY_KEY,
    REALTIME_SESSION_FAILURE_LOGGED_KEY,
    REALTIME_SESSION_REFUSAL_KEY,
    REALTIME_SESSION_SUCCESS_LOGGED_KEY,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
from litellm.litellm_core_utils.model_latest_aliases import get_model_latest_aliases
from litellm.redis.stores.connection import RedisStores
from litellm.redis.stores.router_usage import RouterUsage, RouterUsageStore, UsageCounter
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.proxy._types import UserAPIKeyAuth
from litellm.router_core import RouterCore
from litellm.router_utils import cooldown_handlers
from litellm.types.videos.utils import encode_video_id_with_provider
from tests.unit.test_router.core.endpoints_helpers import EndpointHost, patch_direct_endpoints
from tests.unit.test_router.core.retries_health_helpers import cooled_down, fresh, provider_status_error
from tests.unit.test_router.core.scripted_host import ScriptedHost, deployment, rust_core

MESSAGES: Final = [{"role": "user", "content": "hi"}]
MakeCore = Callable[..., RouterCore]


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch) -> EndpointHost:
    endpoint_host: Final = EndpointHost()
    patch_direct_endpoints(monkeypatch, endpoint_host)
    return endpoint_host


async def _call(core: RouterCore, endpoint: str, request: Mapping[str, object]) -> object:
    result: Final = getattr(core, endpoint)(**request)
    return await result if inspect.isawaitable(result) else result


def _bucket(kwargs: Mapping[str, object], name: str) -> Mapping[str, object]:
    bucket: Final = kwargs[name]
    assert isinstance(bucket, Mapping)
    return bucket


# endpoint -> (recorded op, request without model)
ROUTED_ASYNC: Final[dict[str, tuple[str, dict[str, object]]]] = {
    "aresponses": ("aresponses", {"input": "hi"}),
    "agenerate_content": ("agenerate_content", {"contents": []}),
    "agenerate_content_stream": ("agenerate_content_stream", {"contents": []}),
    "afile_delete": ("afile_delete", {"file_id": "f1"}),
    "afile_content": ("afile_content", {"file_id": "f1"}),
    "afile_list": ("afile_list", {}),
    "aget_responses": ("aget_responses", {"response_id": "resp_plain"}),
    "acancel_responses": ("acancel_responses", {"response_id": "resp_plain"}),
    "acompact_responses": ("acompact_responses", {"response_id": "resp_plain"}),
    "adelete_responses": ("adelete_responses", {"response_id": "resp_plain"}),
    "alist_input_items": ("alist_input_items", {"response_id": "resp_plain"}),
    "acreate_realtime_client_secret": ("acreate_realtime_client_secret", {}),
    "arealtime_calls": ("arealtime_calls", {}),
    "acreate_realtime_transcription_session": ("acreate_realtime_transcription_session", {}),
    "acreate_realtime_translation_client_secret": ("acreate_realtime_translation_client_secret", {}),
    "arealtime_translation_calls": ("arealtime_translation_calls", {}),
    "acreate_fine_tuning_job": ("acreate_fine_tuning_job", {"training_file": "f"}),
    "acancel_fine_tuning_job": ("acancel_fine_tuning_job", {"fine_tuning_job_id": "j"}),
    "alist_fine_tuning_jobs": ("alist_fine_tuning_jobs", {}),
    "aretrieve_fine_tuning_job": ("aretrieve_fine_tuning_job", {"fine_tuning_job_id": "j"}),
    "aimage_edit": ("aimage_edit", {"image": b"x", "prompt": "p"}),
    "allm_passthrough_route": ("allm_passthrough_route", {"method": "POST", "endpoint": "/v1/x"}),
    "aocr": ("aocr", {"document": {}}),
    "adecisions": ("adecisions", {}),
    "asystemone": ("asystemone", {}),
    "aextraction": ("aextraction", {}),
    "avideo_generation": ("avideo_generation", {"prompt": "p"}),
    "avideo_list": ("avideo_list", {}),
    "avideo_status": ("avideo_status", {"video_id": "v"}),
    "avideo_content": ("avideo_content", {"video_id": "v"}),
    "avideo_remix": ("avideo_remix", {"video_id": "v", "prompt": "p"}),
    "avideo_create_character": ("avideo_create_character", {}),
    "avideo_get_character": ("avideo_get_character", {}),
    "avideo_edit": ("avideo_edit", {"video_id": "v"}),
    "avideo_extension": ("avideo_extension", {"video_id": "v"}),
    "acreate_container": ("acreate_container", {"name": "c"}),
    "alist_containers": ("alist_containers", {}),
    "aretrieve_container": ("aretrieve_container", {"container_id": "cntr_native"}),
    "adelete_container": ("adelete_container", {"container_id": "cntr_native"}),
    "aupload_container_file": ("aupload_container_file", {"container_id": "cntr_native", "file": b"x"}),
    "alist_container_files": ("alist_container_files", {"container_id": "cntr_native"}),
    "aretrieve_container_file": ("aretrieve_container_file", {"container_id": "cntr_native", "file_id": "f"}),
    "adelete_container_file": ("adelete_container_file", {"container_id": "cntr_native", "file_id": "f"}),
    "aretrieve_container_file_content": (
        "aretrieve_container_file_content",
        {"container_id": "cntr_native", "file_id": "f"},
    ),
    "acreate_skill": ("acreate_skill", {}),
    "alist_skills": ("alist_skills", {}),
    "aget_skill": ("aget_skill", {"skill_id": "s"}),
    "adelete_skill": ("adelete_skill", {"skill_id": "s"}),
    "acreate_interaction": ("interactions.acreate", {"input": "x"}),
    "avector_store_search": ("vs.asearch", {"vector_store_id": "v", "query": "q"}),
    "avector_store_retrieve": ("vs.aretrieve", {"vector_store_id": "v"}),
    "avector_store_list": ("vs.alist", {}),
    "avector_store_update": ("vs.aupdate", {"vector_store_id": "v"}),
    "avector_store_delete": ("vs.adelete", {"vector_store_id": "v"}),
    "avector_store_file_create": ("vsf.acreate", {"vector_store_id": "v", "file_id": "f"}),
    "avector_store_file_list": ("vsf.alist", {"vector_store_id": "v"}),
    "avector_store_file_retrieve": ("vsf.aretrieve", {"vector_store_id": "v", "file_id": "f"}),
    "avector_store_file_content": ("vsf.aretrieve_content", {"vector_store_id": "v", "file_id": "f"}),
    "avector_store_file_update": ("vsf.aupdate", {"vector_store_id": "v", "file_id": "f"}),
    "avector_store_file_delete": ("vsf.adelete", {"vector_store_id": "v", "file_id": "f"}),
}

ROUTED_SYNC: Final[dict[str, tuple[str, dict[str, object]]]] = {
    "responses": ("responses", {"input": "hi"}),
    "generate_content": ("generate_content", {"contents": []}),
    "generate_content_stream": ("generate_content_stream", {"contents": []}),
    "ocr": ("ocr", {"document": {}}),
    "decisions": ("decisions", {}),
    "systemone": ("systemone", {}),
    "extraction": ("extraction", {}),
    "video_generation": ("video_generation", {"prompt": "p"}),
    "video_list": ("video_list", {}),
    "video_status": ("video_status", {"video_id": "v"}),
    "video_content": ("video_content", {"video_id": "v"}),
    "video_remix": ("video_remix", {"video_id": "v", "prompt": "p"}),
    "create_container": ("create_container", {"name": "c"}),
    "list_containers": ("list_containers", {}),
    "retrieve_container": ("retrieve_container", {"container_id": "c"}),
    "delete_container": ("delete_container", {"container_id": "c"}),
    "vector_store_search": ("vs.search", {"vector_store_id": "v", "query": "q"}),
    "vector_store_create": ("vs.create", {"name": "v"}),
    "vector_store_retrieve": ("vs.retrieve", {"vector_store_id": "v"}),
    "vector_store_list": ("vs.list", {}),
    "vector_store_update": ("vs.update", {"vector_store_id": "v"}),
    "vector_store_delete": ("vs.delete", {"vector_store_id": "v"}),
}


@pytest.mark.parametrize("endpoint", sorted(ROUTED_ASYNC))
async def test_async_generic_endpoint_routes_to_the_group_deployment_with_litellm_metadata(
    make_core: MakeCore, host: EndpointHost, endpoint: str
):
    op, request = ROUTED_ASYNC[endpoint]
    core: Final = make_core(model_list=[deployment("g", "d1", api_base="https://d1.example")])
    response: Final = await _call(core, endpoint, {"model": "g", **request})
    assert [call.op for call in host.calls] == [op]
    call: Final = host.calls[0]
    assert (call.model, call.deployment_id, call.kwargs["api_base"], call.kwargs["custom_llm_provider"]) == (
        "openai/d1",
        "d1",
        "https://d1.example",
        "openai",
    )
    metadata: Final = _bucket(call.kwargs, "litellm_metadata")
    assert (metadata["model_group"], metadata["deployment"]) == ("g", "openai/d1")
    assert "metadata" not in call.kwargs
    assert response._hidden_params["model_id"] == "d1"  # pyright: ignore[reportAttributeAccessIssue]  # the scripted response
    assert response._hidden_params["additional_headers"]["x-litellm-model-group"] == "g"  # pyright: ignore[reportAttributeAccessIssue]  # the scripted response


@pytest.mark.parametrize("endpoint", sorted(ROUTED_SYNC))
async def test_sync_generic_endpoint_routes_to_the_group_deployment_and_returns_the_response(
    make_core: MakeCore, host: EndpointHost, endpoint: str
):
    op, request = ROUTED_SYNC[endpoint]
    core: Final = make_core(model_list=[deployment("g", "d1", api_base="https://d1.example")])
    response: Final = getattr(core, endpoint)(model="g", **request)
    assert not inspect.isawaitable(response)
    assert [call.op for call in host.calls] == [op]
    call: Final = host.calls[0]
    assert (call.model, call.deployment_id, call.kwargs["api_base"], call.kwargs["custom_llm_provider"]) == (
        "openai/d1",
        "d1",
        "https://d1.example",
        "openai",
    )
    assert _bucket(call.kwargs, "litellm_metadata")["model_group"] == "g"
    assert response is not None


@pytest.mark.parametrize("endpoint", ["ocr", "generate_content", "video_generation"])
async def test_sync_generic_endpoints_set_no_routing_hidden_params(
    make_core: MakeCore, host: EndpointHost, endpoint: str
):
    _, request = ROUTED_SYNC[endpoint]
    core: Final = make_core(model_list=[deployment("g", "d1")])
    response: Final = getattr(core, endpoint)(model="g", **request)
    assert response._hidden_params == {}


@pytest.mark.parametrize("endpoint", ["ocr", "video_generation"])
async def test_sync_generic_endpoints_are_not_retried(make_core: MakeCore, host: EndpointHost, endpoint: str):
    host.answer("openai/d1", litellm.InternalServerError(message="boom", llm_provider="openai", model="d1"))
    _, request = ROUTED_SYNC[endpoint]
    core: Final = make_core(model_list=[deployment("g", "d1")], num_retries=3)
    with pytest.raises(litellm.InternalServerError):
        getattr(core, endpoint)(model="g", **request)
    assert len(host.calls) == 1


async def test_async_generic_endpoint_is_retried_with_the_router_num_retries(make_core: MakeCore, host: EndpointHost):
    host.answer("openai/d1", litellm.InternalServerError(message="boom", llm_provider="openai", model="d1"))
    core: Final = make_core(model_list=[deployment("g", "d1")], num_retries=2)
    with pytest.raises(litellm.InternalServerError):
        await core.aocr(model="g", document={})
    assert len(host.calls) == 3


def _fails(host: EndpointHost, deployment_id: str) -> None:
    host.answer(
        f"openai/{deployment_id}",
        litellm.InternalServerError(message="boom", llm_provider="openai", model=deployment_id),
    )


def _ocr_model_list() -> list[dict[str, object]]:  # mutable-ok: the Router takes a list
    return [
        deployment("document-ocr", "ocr", model_info={"mode": "ocr"}),
        deployment("chat-fallback", "chat", model_info={"mode": "chat"}),
        deployment("unset-fallback", "unset"),
        deployment("ocr-fallback", "ocr2", model_info={"mode": "ocr"}),
    ]


async def test_an_ocr_fallback_skips_a_group_configured_for_another_mode(make_core: MakeCore, host: EndpointHost):
    _fails(host, "ocr")
    _fails(host, "unset")
    core: Final = make_core(
        model_list=_ocr_model_list(),
        fallbacks=[{"document-ocr": ["chat-fallback", "unset-fallback", "ocr-fallback"]}],
        num_retries=0,
    )

    await core.aocr(model="document-ocr", document={})

    assert host.deployments_called() == ["ocr", "unset", "ocr2"]


@pytest.mark.parametrize(
    ("chat_fallbacks", "called"),
    [
        (({"chat-fallback": ["ocr-fallback"]},), ["ocr", "chat", "ocr2"]),
        (
            ({"chat-fallback": ["chat-fallback-2"]}, {"chat-fallback-2": ["ocr-fallback"]}),
            ["ocr", "chat", "chat2", "ocr2"],
        ),
    ],
    ids=["own-fallback", "through-another-chat-group"],
)
async def test_an_ocr_fallback_tries_a_chat_group_whose_own_fallbacks_reach_an_ocr_group(
    make_core: MakeCore,
    host: EndpointHost,
    chat_fallbacks: tuple[Mapping[str, list[str]], ...],  # mutable-ok: the fallbacks config shape
    called: list[str],  # mutable-ok: deployments_called returns a list
):
    _fails(host, "ocr")
    _fails(host, "chat")
    _fails(host, "chat2")
    core: Final = make_core(
        model_list=[*_ocr_model_list(), deployment("chat-fallback-2", "chat2", model_info={"mode": "chat"})],
        fallbacks=[{"document-ocr": ["chat-fallback"]}, *chat_fallbacks],
        num_retries=0,
    )

    await core.aocr(model="document-ocr", document={})

    assert host.deployments_called() == called


@pytest.mark.parametrize(
    "chat_fallback", ["chat-fallback-2", "ocr-fallback"], ids=["chat-only", "already-in-the-primary-chain"]
)
async def test_an_ocr_fallback_skips_a_chat_group_whose_own_fallbacks_reach_no_new_ocr_group(
    make_core: MakeCore, host: EndpointHost, chat_fallback: str
):
    _fails(host, "ocr")
    core: Final = make_core(
        model_list=[*_ocr_model_list(), deployment("chat-fallback-2", "chat2", model_info={"mode": "chat"})],
        fallbacks=[{"document-ocr": ["chat-fallback", "ocr-fallback"]}, {"chat-fallback": [chat_fallback]}],
        num_retries=0,
    )

    await core.aocr(model="document-ocr", document={})

    assert host.deployments_called() == ["ocr", "ocr2"]


async def test_an_ocr_fallback_still_tries_a_group_listing_a_chat_deployment_before_an_ocr_one(
    make_core: MakeCore, host: EndpointHost
):
    _fails(host, "ocr")
    core: Final = make_core(
        model_list=[
            deployment("document-ocr", "ocr", model_info={"mode": "ocr"}),
            deployment("mixed-fallback", "mixed-chat", model_info={"mode": "chat"}),
            deployment("mixed-fallback", "mixed-ocr", model_info={"mode": "ocr"}),
        ],
        fallbacks=[{"document-ocr": ["mixed-fallback"]}],
        num_retries=0,
    )

    await core.aocr(model="document-ocr", document={})

    assert host.deployments_called() in (["ocr", "mixed-chat"], ["ocr", "mixed-ocr"])


def _cost_map_chat_model() -> str:
    return next(
        name
        for name in sorted(litellm.open_ai_chat_completion_models)
        if litellm.model_cost.get(name, {}).get("mode") == "chat"
    )


async def test_an_ocr_fallback_skips_a_group_with_no_mode_whose_model_the_cost_map_lists_for_chat(
    make_core: MakeCore, host: EndpointHost
):
    _fails(host, "ocr")
    core: Final = make_core(
        model_list=[
            *_ocr_model_list(),
            deployment("priced-chat-fallback", "priced-chat", model=f"openai/{_cost_map_chat_model()}"),
        ],
        fallbacks=[{"document-ocr": ["priced-chat-fallback", "ocr-fallback"]}],
        num_retries=0,
    )

    await core.aocr(model="document-ocr", document={})

    assert host.deployments_called() == ["ocr", "ocr2"]


async def test_an_ocr_fallback_still_tries_a_group_whose_mode_is_blank(make_core: MakeCore, host: EndpointHost):
    _fails(host, "ocr")
    core: Final = make_core(
        model_list=[*_ocr_model_list(), deployment("blank-fallback", "blank", model_info={"mode": " "})],
        fallbacks=[{"document-ocr": ["blank-fallback"]}],
        num_retries=0,
    )

    await core.aocr(model="document-ocr", document={})

    assert host.deployments_called() == ["ocr", "blank"]


@pytest.mark.parametrize("mode", ["OCR", " ocr", "ocr "])
async def test_an_ocr_fallback_tries_a_group_whose_mode_says_ocr_in_any_case_or_spacing(
    make_core: MakeCore, host: EndpointHost, mode: str
):
    _fails(host, "ocr")
    core: Final = make_core(
        model_list=[*_ocr_model_list(), deployment("spelled-ocr-fallback", "spelled-ocr", model_info={"mode": mode})],
        fallbacks=[{"document-ocr": ["spelled-ocr-fallback"]}],
        num_retries=0,
    )

    await core.aocr(model="document-ocr", document={})

    assert host.deployments_called() == ["ocr", "spelled-ocr"]


@pytest.mark.parametrize("base_model_under", ["model_info", "litellm_params"])
async def test_an_ocr_fallback_skips_a_group_with_no_mode_whose_base_model_the_cost_map_lists_for_chat(
    make_core: MakeCore, host: EndpointHost, base_model_under: str
):
    _fails(host, "ocr")
    base_model: Final = f"openai/{_cost_map_chat_model()}"
    based_chat: Final = (
        deployment("based-chat-fallback", "based-chat", model_info={"base_model": base_model})
        if base_model_under == "model_info"
        else deployment("based-chat-fallback", "based-chat", base_model=base_model)
    )
    core: Final = make_core(
        model_list=[*_ocr_model_list(), based_chat],
        fallbacks=[{"document-ocr": ["based-chat-fallback", "ocr-fallback"]}],
        num_retries=0,
    )

    await core.aocr(model="document-ocr", document={})

    assert host.deployments_called() == ["ocr", "ocr2"]


def _cost_map_ocr_model() -> str:
    return next(
        name
        for name, row in sorted(litellm.model_cost.items())
        if row.get("mode") == "ocr" and name.startswith(f"{row.get('litellm_provider')}/")
    )


@pytest.mark.parametrize("base_model_under", ["model_info", "litellm_params"])
async def test_an_ocr_fallback_tries_a_group_whose_model_the_cost_map_lists_for_ocr_despite_a_chat_base_model(
    make_core: MakeCore, host: EndpointHost, base_model_under: str
):
    _fails(host, "ocr")
    ocr_model: Final = _cost_map_ocr_model()
    chat_base_model: Final = f"openai/{_cost_map_chat_model()}"
    chat_based_ocr: Final = (
        deployment(
            "chat-based-ocr-fallback", "chat-based-ocr", model=ocr_model, model_info={"base_model": chat_base_model}
        )
        if base_model_under == "model_info"
        else deployment("chat-based-ocr-fallback", "chat-based-ocr", model=ocr_model, base_model=chat_base_model)
    )
    core: Final = make_core(
        model_list=[*_ocr_model_list(), chat_based_ocr],
        fallbacks=[{"document-ocr": ["chat-based-ocr-fallback"]}],
        num_retries=0,
    )

    await core.aocr(model="document-ocr", document={})

    assert host.deployments_called() == ["ocr", "chat-based-ocr"]


@pytest.mark.parametrize("priced", [False, True], ids=["unpriced-model", "priced-ocr-model"])
async def test_an_ocr_fallback_tries_a_group_with_no_mode_when_another_group_labels_the_same_model_for_embeddings(
    make_core: MakeCore, host: EndpointHost, priced: bool
):
    shared_model: Final = _cost_map_ocr_model() if priced else f"openai/shared-{uuid.uuid4().hex}"
    _fails(host, "ocr")
    core: Final = make_core(
        model_list=[
            *_ocr_model_list(),
            deployment("shared-ocr-fallback", "shared-ocr", model=shared_model),
            deployment("shared-embedding", "shared-embedding", model=shared_model, model_info={"mode": "embedding"}),
        ],
        fallbacks=[{"document-ocr": ["shared-ocr-fallback"]}],
        num_retries=0,
    )

    await core.aocr(model="document-ocr", document={})

    assert host.deployments_called() == ["ocr", "shared-ocr"]


@pytest.mark.parametrize(
    "fallbacks",
    [
        ({"document-ocr": ["ocr2"]},),
        ({"document-ocr": ["any-chat-model"]}, {"any-chat-model": ["ocr2"]}),
    ],
    ids=["named-by-the-primary", "named-by-a-chat-groups-own-fallbacks"],
)
async def test_an_ocr_fallback_named_by_deployment_id_is_tried_beside_a_chat_catch_all(
    make_core: MakeCore, host: EndpointHost, fallbacks: tuple[dict[str, list[str]], ...]
):
    _fails(host, "ocr")
    _fails(host, "catch-all")
    core: Final = make_core(
        model_list=[*_ocr_model_list(), deployment("*", "catch-all", model_info={"mode": "chat"})],
        fallbacks=[*fallbacks],
        num_retries=0,
    )

    await core.aocr(model="document-ocr", document={})

    assert host.deployments_called()[-1] == "ocr2"


async def test_an_ocr_fallback_skips_a_chat_group_whose_name_is_also_an_ocr_deployments_id(
    make_core: MakeCore, host: EndpointHost
):
    _fails(host, "ocr")
    core: Final = make_core(
        model_list=[
            *_ocr_model_list(),
            deployment("shared-name", "shared-chat", model_info={"mode": "chat"}),
            deployment("other-ocr", "shared-name", model_info={"mode": "ocr"}),
        ],
        fallbacks=[{"document-ocr": ["shared-name", "ocr-fallback"]}],
        num_retries=0,
    )

    await core.aocr(model="document-ocr", document={})

    assert host.deployments_called() == ["ocr", "ocr2"]


async def test_an_ocr_fallback_tries_the_callers_team_model_that_shares_a_chat_groups_name(
    make_core: MakeCore, host: EndpointHost
):
    _fails(host, "ocr")
    core: Final = make_core(
        model_list=[
            *_ocr_model_list(),
            deployment(
                "team-t1-ocr",
                "team-ocr",
                model_info={"team_id": "T1", "team_public_model_name": "chat-fallback", "mode": "ocr"},
            ),
        ],
        fallbacks=[{"document-ocr": ["chat-fallback"]}],
        num_retries=0,
    )

    await core.aocr(model="document-ocr", document={}, metadata={"user_api_key_team_id": "T1"})

    assert host.deployments_called() == ["ocr", "team-ocr"]


@pytest.mark.parametrize(
    "routing",
    [
        {"model_group_alias": {"via-chat": "chat-fallback"}},
        {
            "routing_groups": [
                {"group_name": "via-chat", "models": ["chat-fallback"], "routing_strategy": "simple-shuffle"}
            ]
        },
    ],
    ids=["alias", "routing-group"],
)
async def test_an_ocr_fallback_through_a_name_routing_to_a_chat_group_tries_the_callers_team_model_under_it(
    make_core: MakeCore, host: EndpointHost, routing: dict[str, object]
):
    _fails(host, "ocr")
    core: Final = make_core(
        model_list=[
            *_ocr_model_list(),
            deployment(
                "team-t1-ocr",
                "team-ocr",
                model_info={"team_id": "T1", "team_public_model_name": "chat-fallback", "mode": "ocr"},
            ),
        ],
        fallbacks=[{"document-ocr": ["via-chat"]}],
        num_retries=0,
        **routing,
    )

    await core.aocr(model="document-ocr", document={}, metadata={"user_api_key_team_id": "T1"})

    assert host.deployments_called() == ["ocr", "team-ocr"]


async def test_an_ocr_fallback_skips_an_alias_of_a_chat_group(make_core: MakeCore, host: EndpointHost):
    _fails(host, "ocr")
    core: Final = make_core(
        model_list=_ocr_model_list(),
        model_group_alias={"chat-alias": "chat-fallback"},
        fallbacks=[{"document-ocr": ["chat-alias", "ocr-fallback"]}],
        num_retries=0,
    )

    await core.aocr(model="document-ocr", document={})

    assert host.deployments_called() == ["ocr", "ocr2"]


async def test_an_ocr_fallback_through_a_wildcard_route_is_checked_by_the_requested_model(
    make_core: MakeCore, host: EndpointHost
):
    chat_model: Final = f"openai/{_cost_map_chat_model()}"
    _fails(host, "ocr")
    host.answer(chat_model, litellm.InternalServerError(message="boom", llm_provider="openai", model=chat_model))
    core: Final = make_core(
        model_list=[*_ocr_model_list(), deployment("openai/*", "wildcard", model="openai/*")],
        fallbacks=[{"document-ocr": [chat_model, "openai/unknown-ocr"]}],
        num_retries=0,
    )

    await core.aocr(model="document-ocr", document={})

    assert host.deployments_called() == ["ocr", "wildcard"]


async def test_an_ocr_call_with_no_ocr_capable_fallback_says_why_the_fallback_was_skipped(
    make_core: MakeCore, host: EndpointHost
):
    host.set_dynamic(expose_router_debug_in_errors=True)
    _fails(host, "ocr")
    core: Final = make_core(
        model_list=_ocr_model_list(),
        fallbacks=[{"document-ocr": ["chat-fallback"]}],
        num_retries=0,
    )

    with pytest.raises(litellm.InternalServerError) as raised:
        await core.aocr(model="document-ocr", document={})

    assert host.deployments_called() == ["ocr"]
    assert str(raised.value).endswith(
        "LiteLLM: model group 'document-ocr' failed with the error above. "
        "Fallback to chat-fallback was skipped because it cannot serve this call type."
    )


async def test_an_ocr_fallback_to_a_name_with_no_deployments_is_not_reported_as_skipped(
    make_core: MakeCore, host: EndpointHost
):
    host.set_dynamic(expose_router_debug_in_errors=True)
    _fails(host, "ocr")
    core: Final = make_core(
        model_list=_ocr_model_list(),
        fallbacks=[{"document-ocr": ["no-such-group"]}],
        num_retries=0,
    )

    with pytest.raises(litellm.InternalServerError) as raised:
        await core.aocr(model="document-ocr", document={})

    assert "Fallback to no-such-group also failed" in str(raised.value)


async def test_a_chat_call_still_falls_back_to_a_group_configured_for_chat(make_core: MakeCore, host: EndpointHost):
    _fails(host, "a")
    core: Final = make_core(
        model_list=[
            deployment("a", "a", model_info={"mode": "chat"}),
            deployment("b", "b", model_info={"mode": "chat"}),
        ],
        fallbacks=[{"a": ["b"]}],
        num_retries=0,
    )

    await core.acompletion(model="a", messages=MESSAGES)

    assert host.deployments_called() == ["a", "b"]


@pytest.mark.parametrize(
    "endpoint",
    [
        "aadapter_generate_content",
        "video_create_character",
        "video_get_character",
        "video_edit",
        "video_extension",
        "upload_container_file",
        "list_container_files",
        "retrieve_container_file",
        "delete_container_file",
        "retrieve_container_file_content",
        "get_interaction",
        "delete_interaction",
        "cancel_interaction",
    ],
)
async def test_endpoints_without_a_dispatch_branch_resolve_to_none_without_calling_anything(
    make_core: MakeCore, host: EndpointHost, endpoint: str
):
    """These are wrapped by factory_function's async wrapper, which has no branch for them."""
    core: Final = make_core(model_list=[deployment("g", "d1")])
    result: Final = getattr(core, endpoint)(model="g", container_id="c", video_id="v", interaction_id="i")
    assert inspect.isawaitable(result)
    assert await result is None
    assert host.calls == []


async def test_sync_create_interaction_is_awaited_and_fails_with_type_error(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=[deployment("g", "d1")], num_retries=0)
    with pytest.raises(TypeError, match="can't be used in 'await' expression"):
        await core.create_interaction(model="g", input="x")
    assert [call.op for call in host.calls] == ["interactions.create"]


# --- request params, provider and timeouts ------------------------------------------------------


@pytest.mark.parametrize("endpoint", ["aocr", "ocr"])
async def test_generic_request_params_win_over_deployment_params(
    make_core: MakeCore, host: EndpointHost, endpoint: str
):
    core: Final = make_core(model_list=[deployment("g", "d1", temperature=0.1)])
    await _call(core, endpoint, {"model": "g", "document": {}, "temperature": 0.9})
    assert host.calls[0].kwargs["temperature"] == 0.9


async def test_generic_call_always_sends_the_deployment_model(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=[deployment("g", "d1")])
    await core.aocr(model="g", document={})
    assert host.calls[0].model == "openai/d1"


async def test_generic_call_sends_the_declared_custom_llm_provider(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=[deployment("g", "d1", model="my-model", custom_llm_provider="hosted_vllm")])
    await core.aocr(model="g", document={})
    assert (host.calls[0].model, host.calls[0].kwargs["custom_llm_provider"]) == ("my-model", "hosted_vllm")


@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [("aocr", 600.0), ("aresponses", 600.0), ("ocr", 6000.0), ("generate_content", 6000.0)],
)
async def test_generic_default_timeout_is_the_passthrough_default_for_async_and_the_process_setting_for_sync(
    make_core: MakeCore, host: EndpointHost, endpoint: str, expected: float
):
    core: Final = make_core(model_list=[deployment("g", "d1")])
    request: Final = {**(ROUTED_ASYNC.get(endpoint) or ROUTED_SYNC[endpoint])[1], "model": "g"}
    await _call(core, endpoint, request)
    assert host.calls[0].kwargs["timeout"] == expected


@pytest.mark.parametrize("endpoint", ["aocr", "ocr"])
async def test_generic_timeout_takes_the_router_timeout(make_core: MakeCore, host: EndpointHost, endpoint: str):
    core: Final = make_core(model_list=[deployment("g", "d1")], timeout=42)
    await _call(core, endpoint, {"model": "g", "document": {}})
    assert host.calls[0].kwargs["timeout"] == 42


@pytest.mark.parametrize(
    ("endpoint", "request_body"), [("aresponses", {"input": "hi"}), ("agenerate_content", {"contents": []})]
)
async def test_streaming_generic_call_sends_the_deployment_stream_timeout_as_timeout(
    make_core: MakeCore, host: EndpointHost, endpoint: str, request_body: dict[str, object]
):
    core: Final = make_core(model_list=[deployment("g", "d1", timeout=11, stream_timeout=3)])
    await _call(core, endpoint, {"model": "g", "stream": True, **request_body})
    sent: Final = host.calls[0].kwargs
    assert (sent["timeout"], sent["stream_timeout"]) == (3.0, 3.0)


async def test_non_streaming_aresponses_sends_the_deployment_timeout(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=[deployment("g", "d1", timeout=11, stream_timeout=3)])
    await core.aresponses(model="g", input="hi")
    assert host.calls[0].kwargs["timeout"] == 11.0


async def test_realtime_client_secret_session_model_follows_the_routed_deployment(
    make_core: MakeCore, host: EndpointHost
):
    core: Final = make_core(model_list=[deployment("g", "d1")])
    await core.acreate_realtime_client_secret(model="g", session={"model": "g", "type": "realtime"})
    assert host.calls[0].kwargs["session"] == {"model": "openai/d1", "type": "realtime"}


@pytest.mark.parametrize(
    ("session", "sent"),
    [
        (
            {"type": "transcription"},
            {"type": "transcription", "audio": {"input": {"transcription": {"model": "openai/d1"}}}},
        ),
        (
            {"type": "transcription", "input_audio_transcription": {"language": "en"}},
            {"type": "transcription", "input_audio_transcription": {"language": "en", "model": "openai/d1"}},
        ),
        ({"type": "realtime"}, {"type": "realtime"}),
    ],
    ids=["transcription-no-model", "transcription-flat-model", "realtime-no-model"],
)
async def test_a_transcription_session_with_no_model_follows_the_routed_deployment(
    make_core: MakeCore, host: EndpointHost, session: dict[str, object], sent: dict[str, object]
):
    core: Final = make_core(model_list=[deployment("g", "d1")])
    await core.acreate_realtime_translation_client_secret(model="g", session=session)
    assert host.calls[0].kwargs["session"] == sent


@pytest.mark.parametrize("endpoint", ["acreate_realtime_translation_client_secret", "arealtime_translation_calls"])
async def test_a_realtime_translation_endpoint_keeps_the_callers_client(
    make_core: MakeCore, host: EndpointHost, endpoint: str
):
    core: Final = make_core(model_list=[deployment("g", "d1")])
    client: Final = object()
    await _call(core, endpoint, {"model": "g", "client": client})
    assert host.calls[0].kwargs["client"] is client


def _realtime_session_logging(details: Mapping[str, object]) -> LiteLLMLogging:
    session_logging: Final = LiteLLMLogging(
        model="gpt-realtime-2.1",
        messages=[],
        stream=False,
        call_type="_arealtime",
        start_time=datetime.now(),
        litellm_call_id=str(uuid.uuid4()),
        function_id="realtime-session",
    )
    session_logging.model_call_details.update(details)
    return session_logging


@pytest.mark.parametrize(
    ("details", "counted"),
    [
        ({REALTIME_SESSION_SUCCESS_LOGGED_KEY: True}, 1),
        ({}, None),
        ({REALTIME_SESSION_SUCCESS_LOGGED_KEY: True, REALTIME_SESSION_ENDED_ABNORMALLY_KEY: True}, None),
    ],
    ids=["clean-session", "no-success-logged", "ended-abnormally"],
)
async def test_a_realtime_session_counts_a_deployment_success_only_when_it_ended_cleanly(
    make_core: MakeCore, host: EndpointHost, details: dict[str, object], counted: int | None
):
    core: Final = make_core(model_list=[deployment("g", "d1")], num_retries=0)
    await core._arealtime(model="g", litellm_logging_obj=_realtime_session_logging(details))
    assert core.health().store.get_cache("d1:successes", local_only=True) == counted


async def test_a_realtime_session_refused_for_a_rejected_key_cools_its_deployment_down(
    make_core: MakeCore, host: EndpointHost
):
    core: Final = make_core(model_list=[deployment("g", "d1"), deployment("g", "d2")], num_retries=0)
    rejected_key: Final = litellm.AuthenticationError(
        message="Incorrect API key provided", llm_provider="openai", model="gpt-realtime-2.1"
    )
    await core._arealtime(
        model="g",
        litellm_logging_obj=_realtime_session_logging(
            {REALTIME_SESSION_FAILURE_LOGGED_KEY: True, REALTIME_SESSION_REFUSAL_KEY: rejected_key}
        ),
    )
    for _ in range(20):
        await core._arealtime(
            model="g", litellm_logging_obj=_realtime_session_logging({REALTIME_SESSION_SUCCESS_LOGGED_KEY: True})
        )
    refused_deployment: Final = host.calls[0].deployment_id
    assert refused_deployment in {"d1", "d2"}
    assert refused_deployment not in {call.deployment_id for call in host.calls[1:]}


async def test_a_realtime_session_refused_for_a_rejected_key_fires_the_cooldown_event(
    make_core: MakeCore, host: EndpointHost, monkeypatch: pytest.MonkeyPatch
):
    fired: Final[list[tuple[str, object, object]]] = []  # mutable-ok: appended as the events fire

    async def record(ctx: object, deployment_id: str, exception_status: object, cooldown_time: object) -> None:
        fired.append((deployment_id, exception_status, cooldown_time))

    monkeypatch.setattr(cooldown_handlers, "router_cooldown_event_callback", record)
    core: Final = make_core(model_list=[deployment("g", "d1"), deployment("g", "d2")], num_retries=0, cooldown_time=7)
    rejected_key: Final = litellm.AuthenticationError(
        message="Incorrect API key provided", llm_provider="openai", model="gpt-realtime-2.1"
    )
    await core._arealtime(
        model="g",
        litellm_logging_obj=_realtime_session_logging(
            {REALTIME_SESSION_FAILURE_LOGGED_KEY: True, REALTIME_SESSION_REFUSAL_KEY: rejected_key}
        ),
    )
    for _ in range(20):
        await asyncio.sleep(0)

    assert fired == [(host.calls[0].deployment_id, 401, 7)]


class _RefusingUsage(RouterUsageStore):
    async def increment(self, counter: UsageCounter, value: float, ttl: int) -> float | None:
        raise ConnectionError("the usage store is down")


class _RefusingUsageHost(EndpointHost):
    __slots__ = ()

    def router_usage(self, redis: RedisStores) -> RouterUsage:
        return _RefusingUsage(redis.router_usage())


async def test_a_refused_realtime_session_whose_failure_cannot_be_recorded_still_ends_normally(
    monkeypatch: pytest.MonkeyPatch,
):
    refusing_host: Final = _RefusingUsageHost()
    patch_direct_endpoints(monkeypatch, refusing_host)
    core: Final = rust_core(refusing_host, model_list=[deployment("g", "d1", rpm=5)], num_retries=0)
    rejected_key: Final = litellm.AuthenticationError(
        message="Incorrect API key provided", llm_provider="openai", model="gpt-realtime-2.1"
    )
    await core._arealtime(
        model="g",
        litellm_logging_obj=_realtime_session_logging(
            {REALTIME_SESSION_FAILURE_LOGGED_KEY: True, REALTIME_SESSION_REFUSAL_KEY: rejected_key}
        ),
    )
    assert refusing_host.deployments_called() == ["d1"]


async def test_generic_endpoint_with_an_unknown_group_raises_without_calling_the_host(
    make_core: MakeCore, host: EndpointHost
):
    core: Final = make_core(model_list=[deployment("g", "d1")])
    with pytest.raises(litellm.BadRequestError, match="model=nope"):
        await core.agenerate_content(model="nope", contents=[])
    assert host.calls == []


# --- Responses API ids pin the deployment -----------------------------------------------------

TWO_DEPLOYMENTS: Final = [deployment("g", "d1"), deployment("g", "d2")]
ENCODED_RESPONSE_ID: Final = ResponsesAPIRequestUtils._build_responses_api_response_id("openai", "d2", "resp_abc")  # pyright: ignore[reportPrivateUsage]  # litellm's encoder


@pytest.mark.parametrize(
    "endpoint", ["aget_responses", "acancel_responses", "acompact_responses", "adelete_responses", "alist_input_items"]
)
async def test_a_litellm_response_id_pins_the_deployment_it_encodes(
    make_core: MakeCore, host: EndpointHost, endpoint: str
):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    for _ in range(5):
        await _call(core, endpoint, {"response_id": ENCODED_RESPONSE_ID})
    assert host.deployments_called() == ["d2"] * 5


def _end_user_or_project_held_to_group_g() -> UserAPIKeyAuth:
    caller: Final = UserAPIKeyAuth(api_key="hashed-key")
    caller.apply_object_model_scopes((("G",),))
    return caller


_CALLERS_HELD_TO_GROUP_G: Final = [
    pytest.param(_end_user_or_project_held_to_group_g(), id="end-user-or-project"),
    pytest.param(UserAPIKeyAuth(api_key="hashed-key").with_customer_model_scopes((("G",),)), id="customer"),
]
_GROUPED_AND_UNGROUPED: Final = [
    deployment("g", "d1", model_info={"access_groups": ["G"]}),
    deployment("g", "d2"),
]


@pytest.mark.parametrize("caller", _CALLERS_HELD_TO_GROUP_G)
@pytest.mark.parametrize("endpoint", ["aget_responses", "alist_input_items", "adelete_responses"])
async def test_a_caller_held_to_a_group_still_reads_a_response_stored_outside_it(
    make_core: MakeCore, host: EndpointHost, endpoint: str, caller: UserAPIKeyAuth
):
    core: Final = make_core(model_list=_GROUPED_AND_UNGROUPED)

    await _call(core, endpoint, {"response_id": ENCODED_RESPONSE_ID, "metadata": {"user_api_key_auth": caller}})

    assert host.deployments_called() == ["d2"]


_STORED_RESOURCE_CALLS: Final = [
    pytest.param("avector_store_retrieve", id="vector-store-retrieve"),
    pytest.param("avector_store_update", id="vector-store-update"),
    pytest.param("avector_store_delete", id="vector-store-delete"),
    pytest.param("avector_store_list", id="vector-store-list"),
    pytest.param("avector_store_file_create", id="vector-store-file-attach"),
    pytest.param("avector_store_file_list", id="vector-store-file-list"),
    pytest.param("avector_store_file_retrieve", id="vector-store-file-retrieve"),
    pytest.param("avector_store_file_content", id="vector-store-file-content"),
    pytest.param("avector_store_file_update", id="vector-store-file-update"),
    pytest.param("avector_store_file_delete", id="vector-store-file-delete"),
    pytest.param("aget_interaction", id="interaction-get"),
    pytest.param("acancel_interaction", id="interaction-cancel"),
    pytest.param("adelete_interaction", id="interaction-delete"),
    pytest.param("aupload_container_file", id="container-file-upload"),
]
_INTERACTION_CALLS: Final = frozenset({"aget_interaction", "acancel_interaction", "adelete_interaction"})


@pytest.mark.parametrize("endpoint", _STORED_RESOURCE_CALLS)
async def test_a_caller_held_to_a_group_reaches_a_stored_resource_on_the_deployment_holding_it(
    make_core: MakeCore, host: EndpointHost, endpoint: str
):
    core: Final = make_core(model_list=_GROUPED_AND_UNGROUPED)
    request: Final = {"interaction_id": "i"} if endpoint in _INTERACTION_CALLS else ROUTED_ASYNC[endpoint][1]

    await _call(
        core,
        endpoint,
        {**request, "model": "d2", "metadata": {"user_api_key_auth": _end_user_or_project_held_to_group_g()}},
    )

    assert host.deployments_called() == ["d2"]


@pytest.mark.parametrize("caller", _CALLERS_HELD_TO_GROUP_G)
async def test_a_caller_held_to_a_group_creates_a_response_on_its_group(
    make_core: MakeCore, host: EndpointHost, caller: UserAPIKeyAuth
):
    core: Final = make_core(model_list=_GROUPED_AND_UNGROUPED)

    for _ in range(5):
        await core.aresponses(model="g", input="hi", metadata={"user_api_key_auth": caller})

    assert host.deployments_called() == ["d1"] * 5


async def test_a_litellm_response_id_overrides_the_request_model(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    for _ in range(5):
        await core.adelete_responses(response_id=ENCODED_RESPONSE_ID, model="g")
    assert host.deployments_called() == ["d2"] * 5
    assert _bucket(host.calls[0].kwargs, "litellm_metadata")["model_group"] == "d2"


async def test_the_response_id_reaches_the_host_still_encoded(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    await core.aget_responses(response_id=ENCODED_RESPONSE_ID)
    assert host.calls[0].kwargs["response_id"] == ENCODED_RESPONSE_ID


async def test_a_plain_response_id_without_a_model_fails_with_type_error(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    with pytest.raises(TypeError, match="missing 1 required positional argument: 'model'"):
        await core.aget_responses(response_id="resp_plain")
    assert host.calls == []


@pytest.mark.parametrize("endpoint", ["aget_responses", "acancel_responses", "adelete_responses", "alist_input_items"])
@pytest.mark.parametrize("response_id", ["resp_00000000000000000000000000000000", "invalid-response-id-xyz"])
async def test_a_response_id_that_names_no_deployment_is_not_found(
    make_core: MakeCore, host: EndpointHost, endpoint: str, response_id: str
):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    with pytest.raises(litellm.NotFoundError) as raised:
        await _call(core, endpoint, {"response_id": response_id, "model": None})
    assert raised.value.status_code == 404
    assert response_id in raised.value.message
    assert "cannot tell which deployment holds this response id" in raised.value.message
    assert host.calls == []


class _RecordingLoggingObject:
    def __init__(self) -> None:
        self.dispatched: list[dict[str, object]] = []  # mutable-ok: the dispatches, in order

    async def dispatch_failure_handlers(self, **kwargs: object) -> None:  # kwargs-ok: the dispatch arguments
        self.dispatched.append(kwargs)


@pytest.mark.parametrize("endpoint", ["aget_responses", "acancel_responses", "adelete_responses", "alist_input_items"])
async def test_failure_callbacks_get_the_not_found_error_the_caller_gets_for_a_response_id_that_names_no_deployment(
    make_core: MakeCore, endpoint: str
):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    logging_obj: Final = _RecordingLoggingObject()
    request: Final = {"response_id": "resp_plain", "model": None, "litellm_logging_obj": logging_obj}
    with pytest.raises(litellm.NotFoundError) as raised:
        await _call(core, endpoint, request)
    for _ in range(3):
        await asyncio.sleep(0)
    logged: Final = [dispatched["exception"] for dispatched in logging_obj.dispatched]
    assert logged == [raised.value], f"callbacks saw {logged!r}, the caller got {raised.value!r}"


@pytest.mark.parametrize("endpoint", ["aget_responses", "acancel_responses", "adelete_responses", "alist_input_items"])
async def test_a_response_id_that_encodes_a_removed_deployment_stays_a_bad_request(
    make_core: MakeCore, host: EndpointHost, endpoint: str
):
    core: Final = make_core(model_list=[deployment("g", "d1")])
    with pytest.raises(litellm.BadRequestError, match="model=d2"):
        await _call(core, endpoint, {"response_id": ENCODED_RESPONSE_ID, "model": None})
    assert host.calls == []


async def test_a_plain_response_id_still_reaches_the_default_fallback(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS, default_fallbacks=["g"])
    await core.aget_responses(response_id="resp_plain", model=None)
    assert len(host.deployments_called()) == 1, host.calls


async def test_a_default_fallback_that_names_no_deployment_stays_a_bad_request(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS, default_fallbacks=["missing"])
    with pytest.raises(litellm.BadRequestError, match="model=missing"):
        await core.aget_responses(response_id="resp_plain", model=None)
    assert host.calls == []


async def test_compacting_without_a_model_or_response_id_stays_a_bad_request(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    with pytest.raises(litellm.BadRequestError, match="model=None"):
        await core.acompact_responses(input="hi", model=None)
    assert host.calls == []


async def test_compacting_without_a_model_but_with_a_stray_response_id_stays_a_bad_request(
    make_core: MakeCore, host: EndpointHost
):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    with pytest.raises(litellm.BadRequestError, match="model=None"):
        await core.acompact_responses(input="hi", model=None, response_id="resp_plain")
    assert host.calls == []


async def test_a_bad_request_from_the_provider_behind_a_default_fallback_stays_a_bad_request(
    make_core: MakeCore, host: EndpointHost
):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS, default_fallbacks=["g"], num_retries=0)
    host.answer("openai/d1", litellm.BadRequestError(message="bad include", llm_provider="openai", model="d1"))
    host.answer("openai/d2", litellm.BadRequestError(message="bad include", llm_provider="openai", model="d2"))
    with pytest.raises(litellm.BadRequestError, match="bad include"):
        await core.aget_responses(response_id="resp_plain", model=None)


@pytest.mark.parametrize("retrieval_query_param", ["retrievalQuery", "retrieval_query"])
@pytest.mark.parametrize("endpoint", ["avector_store_search", "vector_store_search"])
async def test_a_deployments_raw_retrieval_query_never_reaches_a_routed_vector_store_search(
    make_core: MakeCore, host: EndpointHost, endpoint: str, retrieval_query_param: str
):
    from_deployment: Final = {"text": "from the deployment"}
    core: Final = make_core(
        model_list=[
            deployment(
                "g",
                "d1",
                **{
                    retrieval_query_param: from_deployment,
                    "extra_body": {retrieval_query_param: from_deployment, "kept": 1},
                },
            )
        ]
    )

    await _call(core, endpoint, {"model": "g", "vector_store_id": "v", "query": "q"})

    sent: Final = host.calls[0].kwargs
    assert retrieval_query_param not in sent
    assert sent["extra_body"] == {"kept": 1}


# --- container ids ------------------------------------------------------------------------

ENCODED_CONTAINER_ID: Final = ResponsesAPIRequestUtils.build_container_id("azure", "d2", "cntr_upstream")


async def test_a_litellm_container_id_pins_its_deployment_and_is_sent_decoded(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    for _ in range(5):
        await core.aretrieve_container(container_id=ENCODED_CONTAINER_ID)
    assert host.deployments_called() == ["d2"] * 5
    assert {call.kwargs["container_id"] for call in host.calls} == {"cntr_upstream"}


async def test_a_routed_container_call_sends_the_deployment_provider_not_the_decoded_one(
    make_core: MakeCore, host: EndpointHost
):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    await core.aretrieve_container(container_id=ENCODED_CONTAINER_ID, custom_llm_provider="openai")
    assert host.calls[0].kwargs["custom_llm_provider"] == "openai"


async def test_a_native_container_id_routes_by_the_forwarded_model_id(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    for _ in range(5):
        await core.aretrieve_container(container_id="cntr_native", model_id=" d1 ")
    assert host.deployments_called() == ["d1"] * 5
    assert host.calls[0].kwargs["container_id"] == "cntr_native"


async def test_a_native_container_id_without_a_model_calls_the_handler_directly(
    make_core: MakeCore, host: EndpointHost
):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    await core.aretrieve_container(container_id="cntr_native", custom_llm_provider="azure")
    call: Final = host.calls[0]
    assert (call.deployment_id, call.kwargs["container_id"], call.kwargs["custom_llm_provider"]) == (
        None,
        "cntr_native",
        "azure",
    )
    assert "litellm_metadata" not in call.kwargs


async def test_create_container_with_an_unknown_model_passes_through_with_that_model(
    make_core: MakeCore, host: EndpointHost
):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    await core.acreate_container(name="c", model="not-a-group")
    call: Final = host.calls[0]
    assert (call.op, call.model, call.deployment_id) == ("acreate_container", "not-a-group", None)


async def test_create_container_without_a_model_calls_the_handler_directly(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    await core.acreate_container(name="c")
    call: Final = host.calls[0]
    assert (call.op, call.deployment_id, "model" in call.kwargs) == ("acreate_container", None, False)


# --- video ids -----------------------------------------------------------------------------

ENCODED_VIDEO_ID: Final = encode_video_id_with_provider("video_up", "openai", model_id="d2", deployment_id="d2")


@pytest.mark.parametrize(
    "endpoint", ["avideo_status", "avideo_content", "avideo_remix", "avideo_edit", "avideo_extension"]
)
async def test_a_litellm_video_id_pins_the_deployment_that_created_it(
    make_core: MakeCore, host: EndpointHost, endpoint: str
):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    for _ in range(6):
        await _call(core, endpoint, {"model": "g", "video_id": ENCODED_VIDEO_ID, "prompt": "p"})
    assert host.deployments_called() == ["d2"] * 6


async def test_a_video_id_on_a_video_generation_call_does_not_pin(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    for _ in range(30):
        await core.avideo_generation(model="g", prompt="p", video_id=ENCODED_VIDEO_ID)
    assert set(host.deployments_called()) == {"d1", "d2"}


async def test_sync_video_status_pins_the_deployment_of_the_video_id(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    for _ in range(6):
        core.video_status(model="g", video_id=ENCODED_VIDEO_ID)
    assert host.deployments_called() == ["d2"] * 6


# --- LLM pass-through ----------------------------------------------------------------------


async def test_llm_passthrough_with_an_unknown_model_calls_the_handler_with_that_model(
    make_core: MakeCore, host: EndpointHost
):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    await core.allm_passthrough_route(model="not-a-group", method="POST", endpoint="/model/not-a-group/invoke")
    call: Final = host.calls[0]
    assert (call.model, call.deployment_id, call.kwargs["endpoint"]) == (
        "not-a-group",
        None,
        "/model/not-a-group/invoke",
    )


class _RefusesEveryDeployment(CustomLogger):
    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: list[dict[str, object]],
        messages: object,
        request_kwargs: object = None,
        parent_otel_span: object = None,
    ) -> list[dict[str, object]]:
        raise HTTPException(429, "capacity_limit", headers={"Retry-After": "7"})


async def test_llm_passthrough_raises_a_deployment_filter_refusal_without_calling_the_handler(
    make_core: MakeCore, host: EndpointHost
) -> None:
    host.lists["callbacks"].append(_RefusesEveryDeployment())
    core: Final = make_core(model_list=[deployment("g", "d1")], num_retries=0)

    with pytest.raises(HTTPException) as raised:
        await core.allm_passthrough_route(model="g", method="POST", endpoint="/v1/chat/completions")  # pyright: ignore[reportAttributeAccessIssue]  # every core serves the pass-through

    assert (raised.value.status_code, raised.value.detail, raised.value.headers, host.calls) == (
        429,
        "capacity_limit",
        {"Retry-After": "7"},
        [],
    )


async def test_llm_passthrough_with_an_unknown_model_still_calls_the_handler_when_a_filter_refuses_known_groups(
    make_core: MakeCore, host: EndpointHost
) -> None:
    host.lists["callbacks"].append(_RefusesEveryDeployment())
    core: Final = make_core(model_list=[deployment("g", "d1")], num_retries=0, fallbacks=[{"g": ["not-a-group"]}])

    await core.allm_passthrough_route(model="g", method="POST", endpoint="/v1/chat/completions")  # pyright: ignore[reportAttributeAccessIssue]  # every core serves the pass-through

    assert [(call.model, call.deployment_id) for call in host.calls] == [("not-a-group", None)]


async def test_a_container_call_naming_a_group_still_calls_the_handler_when_a_filter_refuses_the_group(
    make_core: MakeCore, host: EndpointHost
) -> None:
    host.lists["callbacks"].append(_RefusesEveryDeployment())
    core: Final = make_core(model_list=[deployment("g", "d1")], num_retries=0)

    await core.alist_containers(model="g")

    assert [(call.op, call.model, call.deployment_id) for call in host.calls] == [("alist_containers", "g", None)]


async def test_llm_passthrough_rewrites_the_group_name_in_the_endpoint_to_the_provider_model(
    make_core: MakeCore, host: EndpointHost
):
    core: Final = make_core(model_list=[deployment("g", "d1", model="bedrock/us.anthropic.claude")])
    await core.allm_passthrough_route(model="g", method="POST", endpoint="/model/g/invoke")
    call: Final = host.calls[0]
    assert (call.model, call.kwargs["endpoint"], call.kwargs["custom_llm_provider"]) == (
        "bedrock/us.anthropic.claude",
        "/model/us.anthropic.claude/invoke",
        "bedrock",
    )


@pytest.mark.parametrize("status", [400, 401, 403, 404, 408, 422, 500, 503])
async def test_a_pass_through_error_that_is_no_rate_limit_is_retried_and_cools_no_deployment(
    make_core: MakeCore, host: EndpointHost, status: int
) -> None:
    core: Final = make_core(model_list=[deployment("g", "a"), deployment("g", "b")], num_retries=1, allowed_fails=0)
    host.answer("*", fresh(provider_status_error(status)), None)

    await core.allm_passthrough_route(model="g", method="POST", endpoint="/v1/chat/completions")  # pyright: ignore[reportAttributeAccessIssue]  # every core serves the pass-through

    assert (len(host.deployments_called()), list(cooled_down(core, ["a", "b"]))) == (2, [])


async def test_a_pass_through_rate_limit_cools_the_deployment_that_answered_it(
    make_core: MakeCore, host: EndpointHost
) -> None:
    core: Final = make_core(model_list=[deployment("g", "a"), deployment("g", "b")], num_retries=0, allowed_fails=0)
    host.answer("*", fresh(provider_status_error(429)))

    with pytest.raises(httpx.HTTPStatusError):
        await core.allm_passthrough_route(model="g", method="POST", endpoint="/v1/chat/completions")  # pyright: ignore[reportAttributeAccessIssue]  # every core serves the pass-through

    assert list(cooled_down(core, ["a", "b"])) == host.deployments_called()


@pytest.mark.parametrize(
    "model, endpoint, expected",
    [
        (
            "bedrock/invoke/us.anthropic.claude-sonnet-5-5",
            "/model/g/invoke-with-response-stream",
            "/model/us.anthropic.claude-sonnet-5-5/invoke-with-response-stream",
        ),
        (
            "bedrock/converse/us.anthropic.claude-sonnet-5-5",
            "/model/g/converse-stream",
            "/model/us.anthropic.claude-sonnet-5-5/converse-stream",
        ),
        ("hosted_vllm/openai/gpt-oss-20b", "/v1/models/g", "/v1/models/openai/gpt-oss-20b"),
    ],
)
async def test_llm_passthrough_sends_the_provider_model_id_without_a_bedrock_route_marker(
    make_core: MakeCore, host: EndpointHost, model: str, endpoint: str, expected: str
):
    core: Final = make_core(model_list=[deployment("g", "d1", model=model)])
    await core.allm_passthrough_route(model="g", method="POST", endpoint=endpoint)
    assert host.calls[0].kwargs["endpoint"] == expected


@pytest.mark.parametrize("route", ["bedrock/", "bedrock/invoke/", "bedrock/converse/"])
async def test_llm_passthrough_drops_the_region_path_from_a_bedrock_model(
    make_core: MakeCore, host: EndpointHost, route: str
):
    core: Final = make_core(
        model_list=[deployment("g", "d1", model=f"{route}us-west-2/us.anthropic.claude-sonnet-5-5")]
    )
    await core.allm_passthrough_route(model="g", method="POST", endpoint="/model/g/invoke")
    assert host.calls[0].kwargs["endpoint"] == "/model/us.anthropic.claude-sonnet-5-5/invoke"


@pytest.mark.parametrize(
    "model, expected",
    [
        (
            "bedrock/llama/arn:aws:bedrock:us-east-1:123456789012:imported-model/abc123def456",
            "/model/arn:aws:bedrock:us-east-1:123456789012:imported-model%2Fabc123def456/invoke",
        ),
        (
            "bedrock/invoke/arn:aws:bedrock:us-east-1:123456789012:custom-model-deployment/abc123def456",
            "/model/arn:aws:bedrock:us-east-1:123456789012:custom-model-deployment%2Fabc123def456/invoke",
        ),
        (
            "bedrock/us-west-2/arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/abc123",
            "/model/arn:aws:bedrock:us-west-2:123456789012:application-inference-profile%2Fabc123/invoke",
        ),
    ],
)
async def test_llm_passthrough_sends_a_bedrock_arn_model_as_one_path_segment_without_its_spec_marker(
    make_core: MakeCore, host: EndpointHost, model: str, expected: str
):
    core: Final = make_core(model_list=[deployment("g", "d1", model=model)])
    await core.allm_passthrough_route(model="g", method="POST", endpoint="/model/g/invoke")
    assert host.calls[0].kwargs["endpoint"] == expected


@pytest.mark.parametrize("route", ["bedrock/", "bedrock/invoke/", "bedrock/converse/"])
async def test_llm_passthrough_sends_the_cost_map_target_of_a_bedrock_latest_alias(
    make_core: MakeCore, host: EndpointHost, route: str
):
    target: Final = get_model_latest_aliases()["bedrock"]["claude-haiku-latest"]
    core: Final = make_core(model_list=[deployment("g", "d1", model=f"{route}claude-haiku-latest")])
    await core.allm_passthrough_route(model="g", method="POST", endpoint="/model/g/invoke")
    assert host.calls[0].kwargs["endpoint"] == f"/model/{target}/invoke"


async def test_llm_passthrough_sends_a_callback_routed_model_with_no_provider_as_written(
    make_core: MakeCore, host: EndpointHost
):
    core: Final = make_core(model_list=[deployment("g", "d1", model="arize/my-prompt")])
    await core.allm_passthrough_route(model="g", method="POST", endpoint="/model/g/invoke")
    assert host.calls[0].kwargs["endpoint"] == "/model/arize/my-prompt/invoke"


async def test_llm_passthrough_forwards_the_request_client(make_core: MakeCore, host: EndpointHost):
    client: Final = object()
    core: Final = make_core(model_list=[deployment("g", "d1")])
    await core.allm_passthrough_route(model="g", method="POST", endpoint="/v1/x", client=client)
    assert host.calls[0].kwargs["client"] is client


# --- interactions and managed agents ----------------------------------------------------------


async def test_interactions_get_without_a_model_calls_the_handler_with_the_given_provider(
    make_core: MakeCore, host: EndpointHost
):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    await core.aget_interaction(interaction_id="i", custom_llm_provider="vertex_ai")
    call: Final = host.calls[0]
    assert (call.op, call.deployment_id, call.kwargs["custom_llm_provider"]) == ("interactions.aget", None, "vertex_ai")


@pytest.mark.parametrize("endpoint", ["aget_interaction", "adelete_interaction", "acancel_interaction"])
async def test_interactions_default_to_the_gemini_provider(make_core: MakeCore, host: EndpointHost, endpoint: str):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    await _call(core, endpoint, {"interaction_id": "i"})
    assert host.calls[0].kwargs["custom_llm_provider"] == "gemini"


async def test_interaction_with_an_agent_named_as_the_model_is_not_routed(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=[deployment("ag", "d1")])
    await core.acreate_interaction(agent="ag", model="ag", input="x")
    call: Final = host.calls[0]
    assert (call.deployment_id, call.kwargs["model"], call.kwargs["custom_llm_provider"]) == (None, None, "gemini")


@pytest.mark.parametrize(
    ("endpoint", "op"),
    [
        ("acreate_agent", "agents.acreate"),
        ("alist_agents", "agents.alist"),
        ("aget_agent", "agents.aget"),
        ("adelete_agent", "agents.adelete"),
        ("alist_agent_versions", "agents.alist_versions"),
        ("create_agent", "agents.create"),
        ("list_agents", "agents.list"),
        ("get_agent", "agents.get"),
        ("delete_agent", "agents.delete"),
        ("list_agent_versions", "agents.list_versions"),
    ],
)
async def test_managed_agent_endpoints_call_the_handler_directly_with_gemini_by_default(
    make_core: MakeCore, host: EndpointHost, endpoint: str, op: str
):
    core: Final = make_core(model_list=[deployment("g", "d1")])
    await _call(core, endpoint, {"name": "a", "model": "g"})
    call: Final = host.calls[0]
    assert (call.op, call.deployment_id, call.kwargs["custom_llm_provider"], call.kwargs["model"]) == (
        op,
        None,
        "gemini",
        "g",
    )


@pytest.mark.parametrize("endpoint", ["acreate_agent", "create_agent"])
async def test_managed_agent_endpoints_keep_the_given_provider(make_core: MakeCore, host: EndpointHost, endpoint: str):
    core: Final = make_core(model_list=[deployment("g", "d1")])
    await _call(core, endpoint, {"name": "a", "custom_llm_provider": "vertex_ai"})
    assert host.calls[0].kwargs["custom_llm_provider"] == "vertex_ai"


# --- vector stores ---------------------------------------------------------------------------


async def test_vector_store_search_without_a_model_gets_the_router_and_overrides_a_client_router(
    make_core: MakeCore, host: EndpointHost
):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    await core.avector_store_search(vector_store_id="v", query="q", router="client-value")
    call: Final = host.calls[0]
    assert (call.op, call.deployment_id, call.kwargs["router"]) == ("vs.asearch", None, core)
    assert "_direct_vector_store_embedding_executor" in call.kwargs


async def test_sync_vector_store_search_without_a_model_gets_the_router(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    core.vector_store_search(vector_store_id="v", query="q")
    assert host.calls[0].kwargs["router"] is core


async def test_routed_vector_store_search_gets_the_embedding_executor_but_not_the_router(
    make_core: MakeCore, host: EndpointHost
):
    core: Final = make_core(model_list=[deployment("g", "d1")])
    await core.avector_store_search(model="g", vector_store_id="v", query="q")
    sent: Final = host.calls[0].kwargs
    assert ("router" in sent, "_direct_vector_store_embedding_executor" in sent) == (False, True)


async def test_vector_store_retrieve_without_a_model_calls_the_handler_directly(
    make_core: MakeCore, host: EndpointHost
):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    await core.avector_store_retrieve(vector_store_id="v", custom_llm_provider="openai")
    call: Final = host.calls[0]
    assert (call.deployment_id, call.kwargs["custom_llm_provider"], "router" in call.kwargs) == (None, "openai", False)


async def test_sync_vector_store_create_without_a_model_passes_the_provider(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=TWO_DEPLOYMENTS)
    core.vector_store_create(name="v", custom_llm_provider="openai")
    call: Final = host.calls[0]
    assert (call.op, call.deployment_id, call.kwargs["custom_llm_provider"]) == ("vs.create", None, "openai")


@pytest.mark.parametrize(
    ("endpoint", "op"),
    [
        ("vector_store_file_create", "vsf.create"),
        ("vector_store_file_list", "vsf.list"),
        ("vector_store_file_retrieve", "vsf.retrieve"),
        ("vector_store_file_content", "vsf.retrieve_content"),
        ("vector_store_file_update", "vsf.update"),
        ("vector_store_file_delete", "vsf.delete"),
    ],
)
async def test_sync_vector_store_file_endpoints_never_route_even_with_a_model(
    make_core: MakeCore, host: EndpointHost, endpoint: str, op: str
):
    core: Final = make_core(model_list=[deployment("g", "d1")])
    getattr(core, endpoint)(model="g", vector_store_id="v", file_id="f")
    call: Final = host.calls[0]
    assert (call.op, call.model, call.deployment_id, call.kwargs["custom_llm_provider"], call.kwargs["client"]) == (
        op,
        "g",
        None,
        None,
        None,
    )


async def test_avector_store_create_with_a_model_routes_with_metadata_and_no_model_group(
    make_core: MakeCore, host: EndpointHost
):
    core: Final = make_core(model_list=[deployment("g", "d1", api_base="https://d1.example")])
    await core.avector_store_create(model="g", name="n")
    call: Final = host.calls[0]
    assert (call.op, call.model, call.deployment_id, call.kwargs["custom_llm_provider"]) == (
        "vs.acreate",
        "openai/d1",
        "d1",
        "openai",
    )
    metadata: Final = _bucket(call.kwargs, "metadata")
    assert (metadata["deployment"], "model_group" in metadata) == ("openai/d1", False)


async def test_avector_store_create_without_a_model_calls_the_handler_directly(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=[deployment("g", "d1")])
    await core.avector_store_create(model=None, name="n")
    call: Final = host.calls[0]
    assert (call.op, call.deployment_id) == ("vs.acreate", None)


async def test_avector_store_create_is_not_retried(make_core: MakeCore, host: EndpointHost):
    host.answer("openai/d1", litellm.InternalServerError(message="boom", llm_provider="openai", model="d1"))
    core: Final = make_core(model_list=[deployment("g", "d1")], num_retries=3)
    with pytest.raises(litellm.InternalServerError):
        await core.avector_store_create(model="g", name="n")
    assert len(host.calls) == 1


# --- search tools ---------------------------------------------------------------------------

SEARCH_TOOLS: Final = [{"search_tool_name": "s", "litellm_params": {"search_provider": "tavily", "api_key": "tk"}}]


async def test_asearch_calls_the_named_search_tool_with_its_litellm_params(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=[deployment("g", "d1")], search_tools=SEARCH_TOOLS)
    response: Final = await core.asearch(model="s", query="q")
    call: Final = host.calls[0]
    assert (call.op, call.kwargs["search_provider"], call.kwargs["api_key"], call.kwargs["query"]) == (
        "asearch",
        "tavily",
        "tk",
        "q",
    )
    assert _bucket(call.kwargs, "litellm_metadata")["model_group"] == "s"
    assert response._hidden_params["additional_headers"]["x-litellm-model-group"] == "s"  # pyright: ignore[reportAttributeAccessIssue]  # the scripted response


@pytest.mark.parametrize("sent", [None, "", "another-cred"])
async def test_asearch_keeps_the_tools_own_credential_name_over_the_requests(
    make_core: MakeCore, host: EndpointHost, sent: str | None
):
    tools: Final = [
        {"search_tool_name": "s", "litellm_params": {"search_provider": "tavily", "litellm_credential_name": "tool-cred"}}
    ]
    core: Final = make_core(model_list=[deployment("g", "d1")], search_tools=tools)
    await core.asearch(model="s", query="q", litellm_credential_name=sent)
    assert host.calls[0].kwargs["litellm_credential_name"] == "tool-cred"


@pytest.mark.parametrize("blank", [None, ""])
async def test_asearch_keeps_the_tools_own_aws_keys_over_blank_request_keys(
    make_core: MakeCore, host: EndpointHost, blank: str | None
):
    tools: Final = [
        {
            "search_tool_name": "s",
            "litellm_params": {
                "search_provider": "agentcore",
                "aws_access_key_id": "tool-key",
                "aws_secret_access_key": "tool-secret",
            },
        }
    ]
    core: Final = make_core(model_list=[deployment("g", "d1")], search_tools=tools)
    await core.asearch(model="s", query="q", aws_access_key_id=blank, aws_secret_access_key=blank)
    sent: Final = host.calls[0].kwargs
    assert (sent["aws_access_key_id"], sent["aws_secret_access_key"]) == ("tool-key", "tool-secret")


@pytest.mark.parametrize("blank", [None, ""])
async def test_asearch_never_mixes_the_tools_session_token_into_a_callers_own_key_pair(
    make_core: MakeCore, host: EndpointHost, blank: str | None
):
    tools: Final = [
        {
            "search_tool_name": "s",
            "litellm_params": {
                "search_provider": "agentcore",
                "aws_access_key_id": "tool-key",
                "aws_secret_access_key": "tool-secret",
                "aws_session_token": "tool-token",
            },
        }
    ]
    core: Final = make_core(model_list=[deployment("g", "d1")], search_tools=tools)
    await core.asearch(
        model="s",
        query="q",
        aws_access_key_id="caller-key",
        aws_secret_access_key="caller-secret",
        aws_session_token=blank,
    )
    sent: Final = host.calls[0].kwargs
    assert (sent["aws_access_key_id"], sent["aws_secret_access_key"]) == ("caller-key", "caller-secret")
    assert sent.get("aws_session_token") == blank


@pytest.mark.parametrize("blank", [None, ""])
async def test_asearch_keeps_the_tools_session_token_when_a_proxy_callers_key_pair_is_not_opted_in(
    make_core: MakeCore, host: EndpointHost, monkeypatch: pytest.MonkeyPatch, blank: str | None
):
    from litellm.proxy._types import UserAPIKeyAuth

    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    tools: Final = [
        {
            "search_tool_name": "s",
            "litellm_params": {
                "search_provider": "agentcore",
                "aws_access_key_id": "tool-key",
                "aws_secret_access_key": "tool-secret",
                "aws_session_token": "tool-token",
            },
        }
    ]
    core: Final = make_core(model_list=[deployment("g", "d1")], search_tools=tools)
    await core.asearch(
        model="s",
        query="q",
        aws_access_key_id="caller-key",
        aws_secret_access_key="caller-secret",
        aws_session_token=blank,
        metadata={"user_api_key_auth": UserAPIKeyAuth(api_key="<API_KEY>")},
    )
    sent: Final = host.calls[0].kwargs
    assert (sent["aws_access_key_id"], sent["aws_secret_access_key"], sent["aws_session_token"]) == (
        "tool-key",
        "tool-secret",
        "tool-token",
    )


async def test_asearch_with_an_unknown_tool_raises_value_error(make_core: MakeCore, host: EndpointHost):
    core: Final = make_core(model_list=[deployment("g", "d1")], search_tools=SEARCH_TOOLS, num_retries=0)
    with pytest.raises(ValueError, match=re.escape("Search tool 'g' not found in router.search_tools")):
        await core.asearch(model="g", query="q")
    assert host.calls == []


# --- guardrails ---------------------------------------------------------------------------

GUARDRAILS: Final = [{"guardrail_name": "gr", "litellm_params": {"guardrail": "presidio", "mode": "pre_call"}}]


async def test_aguardrail_runs_the_function_with_the_selected_guardrail(make_core: MakeCore, host: ScriptedHost):
    seen: Final[list[Mapping[str, object]]] = []

    async def guard(**kwargs: object) -> str:  # kwargs-ok: the guardrail's keyword payload
        seen.append(kwargs)
        return "verdict"

    core: Final = make_core(model_list=[deployment("g", "d1")], guardrail_list=GUARDRAILS)
    assert await core.aguardrail(guardrail_name="gr", original_function=guard, data={"x": 1}) == "verdict"
    assert sorted(seen[0]) == ["data", "litellm_metadata", "litellm_trace_id", "selected_guardrail"]
    assert seen[0]["selected_guardrail"] == GUARDRAILS[0]
    assert _bucket(seen[0], "litellm_metadata")["model_group"] == "gr"
    assert host.calls == []


async def test_aguardrail_with_an_unknown_name_raises_value_error(make_core: MakeCore, host: ScriptedHost):
    async def guard(**_kwargs: object) -> str:  # kwargs-ok: the guardrail's keyword payload
        return "verdict"

    core: Final = make_core(model_list=[deployment("g", "d1")], guardrail_list=GUARDRAILS, num_retries=0)
    with pytest.raises(ValueError, match="No guardrail found with name: nope"):
        await core.aguardrail(guardrail_name="nope", original_function=guard)


async def test_aguardrail_does_not_retry_a_failing_guardrail_function(make_core: MakeCore, host: ScriptedHost):
    """A guardrail name is no model group (model_group_size 0), so the router num_retries do not apply."""
    attempts: Final[list[int]] = []

    async def guard(**_kwargs: object) -> str:  # kwargs-ok: the guardrail's keyword payload
        attempts.append(1)
        raise litellm.InternalServerError(message="boom", llm_provider="", model="gr")

    core: Final = make_core(model_list=[deployment("g", "d1")], guardrail_list=GUARDRAILS, num_retries=2)
    with pytest.raises(litellm.InternalServerError, match="boom"):
        await core.aguardrail(guardrail_name="gr", original_function=guard)
    assert len(attempts) == 1
