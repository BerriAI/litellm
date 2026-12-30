from typing import Final, NoReturn

import pytest

import litellm
from litellm import Router
from litellm.proxy._types import LiteLLM_ObjectPermissionTable, UserAPIKeyAuth
from litellm.proxy.auth.fallback_model_access import (
    RouterFallbackAccessCheck,
    is_model_authorized_for_token,
    router_fallback_access_check,
)
from litellm.search import asearch


def _router() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "open-model",
                "litellm_params": {"model": "openai/open", "api_key": "k"},
                "model_info": {"access_groups": ["open-group"]},
            },
            {
                "model_name": "secret-model",
                "litellm_params": {"model": "openai/secret", "api_key": "k"},
                "model_info": {"access_groups": ["secret-group"]},
            },
        ]
    )


def _key_limited_to(access_group: str) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key="hashed", models=[access_group])


def _request_with_key(metadata_field: str = "metadata") -> dict:
    return {metadata_field: {"user_api_key_auth": _key_limited_to("open-group")}}


ENFORCED = RouterFallbackAccessCheck(is_enforced=lambda: True)
NOT_ENFORCED = RouterFallbackAccessCheck(is_enforced=lambda: False)


@pytest.mark.asyncio
async def test_is_model_authorized_for_token_follows_the_key_access_groups():
    router = _router()
    token = _key_limited_to("open-group")

    assert await is_model_authorized_for_token(model="open-model", valid_token=token, llm_router=router) is True
    assert await is_model_authorized_for_token(model="secret-model", valid_token=token, llm_router=router) is False


def _broken_access_group_lookup(*args: object, **kwargs: object) -> NoReturn:
    raise RuntimeError("access group store unavailable")


@pytest.mark.asyncio
async def test_is_model_authorized_for_token_fails_closed_when_the_lookup_breaks(monkeypatch: pytest.MonkeyPatch):
    router = _router()
    monkeypatch.setattr(type(router.registry()), "access_groups", _broken_access_group_lookup)

    assert (
        await is_model_authorized_for_token(
            model="open-model", valid_token=_key_limited_to("open-group"), llm_router=router
        )
        is False
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_field", ["metadata", "litellm_metadata"])
async def test_enforced_check_authorizes_the_key_carried_in_request_metadata(metadata_field: str):
    router = _router()
    request_kwargs = _request_with_key(metadata_field)

    assert await ENFORCED(model="open-model", request_kwargs=request_kwargs, ctx=router._core_ctx)
    assert not await ENFORCED(model="secret-model", request_kwargs=request_kwargs, ctx=router._core_ctx)


@pytest.mark.asyncio
async def test_enforced_check_does_not_restrict_requests_without_a_key():
    assert await ENFORCED(model="secret-model", request_kwargs={"metadata": {}}, ctx=_router()._core_ctx)


@pytest.mark.asyncio
async def test_check_allows_every_fallback_while_not_enforced():
    assert await NOT_ENFORCED(model="secret-model", request_kwargs=_request_with_key(), ctx=_router()._core_ctx)


@pytest.mark.asyncio
@pytest.mark.parametrize("check", [ENFORCED, NOT_ENFORCED], ids=["enforced", "not-enforced"])
@pytest.mark.parametrize("metadata_field", ["metadata", "litellm_metadata"])
async def test_customer_scope_still_restricts_configured_fallbacks(
    check: RouterFallbackAccessCheck, metadata_field: str
) -> None:
    router: Final = _router()
    token: Final = UserAPIKeyAuth(models=["open-model", "secret-model"]).with_customer_model_scopes((("open-group",),))
    request: Final = {metadata_field: {"user_api_key_auth": token}}
    assert await check(model="open-model", request_kwargs=request, ctx=router._core_ctx)
    assert not await check(model="secret-model", request_kwargs=request, ctx=router._core_ctx)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("general_settings", "expected"),
    [
        ({}, False),
        ({"enforce_fallback_model_access": False}, True),
        ({"enforce_fallback_model_access": "false"}, True),
        ({"enforce_fallback_model_access": True}, False),
        ({"enforce_fallback_model_access": "true"}, False),
    ],
)
async def test_proxy_check_reads_enforce_fallback_model_access_from_general_settings(
    monkeypatch: pytest.MonkeyPatch, general_settings: dict, expected: bool
):
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", general_settings)

    assert await router_fallback_access_check(
        model="open-model", request_kwargs=_request_with_key(), ctx=_router()._core_ctx
    )
    assert (
        await router_fallback_access_check(
            model="secret-model", request_kwargs=_request_with_key(), ctx=_router()._core_ctx
        )
        is expected
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("check", [ENFORCED, NOT_ENFORCED], ids=["enforced", "not-enforced"])
async def test_search_tool_fallback_target_follows_the_key_search_tool_grant(
    monkeypatch: pytest.MonkeyPatch, check: RouterFallbackAccessCheck
):
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    router = Router(
        model_list=[],
        search_tools=[
            {"search_tool_name": name, "litellm_params": {"search_provider": "tavily", "api_key": "k"}}
            for name in ("search-a", "search-b")
        ],
    )
    request_kwargs = {
        "original_generic_function": asearch,
        "litellm_metadata": {
            "user_api_key_auth": UserAPIKeyAuth(
                api_key="hashed",
                object_permission_id="op-key",
                object_permission=LiteLLM_ObjectPermissionTable(
                    object_permission_id="op-key", search_tools=["search-a"]
                ),
            )
        },
    }

    assert await check(model="search-a", request_kwargs=request_kwargs, ctx=router._core_ctx)
    assert not await check(model="search-b", request_kwargs=request_kwargs, ctx=router._core_ctx)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_kwargs, expected",
    [
        ({"original_generic_function": asearch}, True),
        ({}, False),
    ],
    ids=["search-request", "completion-request"],
)
async def test_fallback_named_like_both_a_model_and_a_search_tool_follows_the_request_kind(
    request_kwargs: dict, expected: bool
):
    router = Router(
        model_list=[
            {"model_name": "shared-name", "litellm_params": {"model": "openai/secret", "api_key": "k"}},
        ],
        search_tools=[
            {"search_tool_name": "shared-name", "litellm_params": {"search_provider": "tavily", "api_key": "k"}},
        ],
    )
    key = UserAPIKeyAuth(
        api_key="hashed",
        models=["open-model"],
        object_permission_id="op-key",
        object_permission=LiteLLM_ObjectPermissionTable(object_permission_id="op-key", search_tools=["shared-name"]),
    )

    allowed = await ENFORCED(
        model="shared-name",
        request_kwargs={**request_kwargs, "metadata": {"user_api_key_auth": key}},
        ctx=router._core_ctx,
    )

    assert allowed is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_field", ["metadata", "litellm_metadata"])
async def test_default_check_enforces_team_models_for_a_key_without_model_restrictions(
    monkeypatch: pytest.MonkeyPatch, metadata_field: str
) -> None:
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    router: Final = _router()
    token: Final = UserAPIKeyAuth(api_key="hashed", models=[], team_id="qa-team", team_models=["open-model"])
    request_kwargs: Final = {metadata_field: {"user_api_key_auth": token}}

    assert await router_fallback_access_check(model="open-model", request_kwargs=request_kwargs, ctx=router._core_ctx)
    assert not await router_fallback_access_check(
        model="secret-model", request_kwargs=request_kwargs, ctx=router._core_ctx
    )


@pytest.mark.asyncio
async def test_proxy_check_never_falls_back_to_a_model_name_holding_a_newline():
    router: Final = Router(
        model_list=[
            {"model_name": "primary", "litellm_params": {"model": "openai/primary", "api_key": "k"}},
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*", "api_key": "k", "mock_response": "fallback served"},
            },
        ],
        fallback_access_check=router_fallback_access_check,
    )
    messages: Final = [{"role": "user", "content": "hi"}]

    served: Final = await router.acompletion(
        model="primary", messages=messages, fallbacks=["openai/gpt-5.4-mini"], mock_testing_fallbacks=True
    )
    assert served.choices[0].message.content == "fallback served"
    with pytest.raises(litellm.InternalServerError):
        await router.acompletion(
            model="primary", messages=messages, fallbacks=["openai/gpt-5.4-mini\nfoo"], mock_testing_fallbacks=True
        )


@pytest.mark.asyncio
async def test_is_model_authorized_for_token_judges_a_fallback_by_the_model_it_is_served_as(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "model_alias_map", {"gpt-4o-mini": "claude-outside"})
    router: Final = Router(
        model_list=[
            {"model_name": "gpt-4o-mini", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "k"}},
            {"model_name": "claude-outside", "litellm_params": {"model": "anthropic/claude-haiku-5-5", "api_key": "k"}},
        ]
    )
    wildcard: Final = UserAPIKeyAuth(api_key="hashed", models=["openai/*"])
    alias_target_only: Final = UserAPIKeyAuth(api_key="hashed", models=["claude-outside"])

    assert await is_model_authorized_for_token(model="gpt-4o-mini", valid_token=wildcard, llm_router=router) is True
    assert await is_model_authorized_for_token(model="claude-outside", valid_token=wildcard, llm_router=router) is False
    assert (
        await is_model_authorized_for_token(model="gpt-4o-mini", valid_token=alias_target_only, llm_router=router)
        is False
    )
