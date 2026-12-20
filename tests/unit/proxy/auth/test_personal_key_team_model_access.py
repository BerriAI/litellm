from collections.abc import Iterator, Mapping
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import Request

import litellm
from litellm.proxy import proxy_server
from litellm.proxy._types import (
    LiteLLM_TeamTableCachedObj,
    LiteLLM_UserTable,
    LitellmUserRoles,
    ModelAccessDeniedProxyException,
    UserAPIKeyAuth,
)
from litellm.proxy.auth import auth_checks
from litellm.proxy.auth.auth_checks import can_key_call_resolved_model, common_checks
from litellm.proxy.utils import get_available_models_for_user

_TEAMS: Final[Mapping[str, LiteLLM_TeamTableCachedObj]] = {
    "team-a": LiteLLM_TeamTableCachedObj(team_id="team-a", models=["gpt-a", "shared"]),
    "team-b": LiteLLM_TeamTableCachedObj(team_id="team-b", models=["gpt-b", "shared"]),
    "team-open": LiteLLM_TeamTableCachedObj(team_id="team-open", models=[]),
    "team-blocked": LiteLLM_TeamTableCachedObj(team_id="team-blocked", models=["gpt-a"], blocked=True),
}

_ROUTER: Final = litellm.Router(
    model_list=[
        {
            "model_name": name,
            "model_info": {"access_groups": ["team-access"] if name == "gpt-a" else []},
            "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "fake-api-key"},
        }
        for name in ("gpt-a", "gpt-b", "shared", "gpt-c")
    ]
)


@pytest.fixture
def teams(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    async def _get_team_object(team_id: str, **_: object) -> LiteLLM_TeamTableCachedObj:
        if team_id not in _TEAMS:
            raise Exception(f"team {team_id} lookup failed")
        return _TEAMS[team_id]

    async def _no_membership(**_: object) -> None:
        return None

    monkeypatch.setattr(auth_checks, "get_team_object", _get_team_object)
    monkeypatch.setattr(auth_checks, "get_team_membership", _no_membership)
    yield


def _enable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", True)


async def _common_checks(
    model: str | list[str],
    user: LiteLLM_UserTable | None,
    token: UserAPIKeyAuth,
    fallbacks: tuple[str, ...] = (),
) -> bool:
    request_body: Final = {"model": model} | ({"fallbacks": list(fallbacks)} if fallbacks else {})
    return await common_checks(
        request_body=request_body,
        team_object=None,
        user_object=user,
        end_user_object=None,
        global_proxy_spend=None,
        general_settings={},
        route="/chat/completions",
        llm_router=_ROUTER,
        proxy_logging_obj=MagicMock(),
        valid_token=token,
        request=MagicMock(spec=Request),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, allowed",
    [
        ("gpt-a", True),
        ("gpt-b", True),
        ("shared", True),
        ("gpt-c", False),
    ],
)
async def test_personal_key_inherits_the_union_of_its_owner_team_models(
    monkeypatch: pytest.MonkeyPatch, teams: None, model: str, allowed: bool
) -> None:
    _enable(monkeypatch)
    user: Final = LiteLLM_UserTable(user_id="u1", teams=["team-a", "team-b"])
    token: Final = UserAPIKeyAuth(token="k1", user_id="u1")

    if allowed:
        assert await _common_checks(model, user, token) is True
    else:
        with pytest.raises(ModelAccessDeniedProxyException):
            await _common_checks(model, user, token)


@pytest.mark.asyncio
async def test_personal_key_without_teams_gets_no_models(monkeypatch: pytest.MonkeyPatch, teams: None) -> None:
    _enable(monkeypatch)
    with pytest.raises(ModelAccessDeniedProxyException):
        await _common_checks(
            "gpt-a", LiteLLM_UserTable(user_id="u1", teams=[]), UserAPIKeyAuth(token="k1", user_id="u1")
        )


@pytest.mark.asyncio
async def test_personal_key_denied_when_owner_not_loaded(monkeypatch: pytest.MonkeyPatch, teams: None) -> None:
    _enable(monkeypatch)
    with pytest.raises(ModelAccessDeniedProxyException):
        await _common_checks("gpt-a", None, UserAPIKeyAuth(token="k1", user_id="u1"))


@pytest.mark.asyncio
async def test_proxy_admin_personal_key_is_not_capped(monkeypatch: pytest.MonkeyPatch, teams: None) -> None:
    _enable(monkeypatch)
    user: Final = LiteLLM_UserTable(user_id="admin", teams=[], user_role=LitellmUserRoles.PROXY_ADMIN.value)
    token: Final = UserAPIKeyAuth(token="k1", user_id="admin", user_role=LitellmUserRoles.PROXY_ADMIN)
    assert await _common_checks("gpt-c", user, token) is True


@pytest.mark.asyncio
async def test_personal_key_unrestricted_when_flag_off(monkeypatch: pytest.MonkeyPatch, teams: None) -> None:
    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", False)
    user: Final = LiteLLM_UserTable(user_id="u1", teams=[])
    assert await _common_checks("gpt-c", user, UserAPIKeyAuth(token="k1", user_id="u1")) is True


@pytest.mark.asyncio
async def test_personal_key_fallbacks_are_capped_by_owner_teams(monkeypatch: pytest.MonkeyPatch, teams: None) -> None:
    _enable(monkeypatch)
    owner: Final = LiteLLM_UserTable(user_id="u1", teams=["team-a"])
    token: Final = UserAPIKeyAuth(token="k1", user_id="u1")

    with pytest.raises(ModelAccessDeniedProxyException) as exc_info:
        await _common_checks("gpt-a", owner, token, fallbacks=("gpt-c",))
    assert str(exc_info.value.code) == "403"
    assert await _common_checks("gpt-a", owner, token, fallbacks=("shared",)) is True


@pytest.mark.asyncio
async def test_personal_key_list_models_can_be_allowed_by_different_teams(
    monkeypatch: pytest.MonkeyPatch, teams: None
) -> None:
    _enable(monkeypatch)
    owner: Final = LiteLLM_UserTable(user_id="u1", teams=["team-a", "team-b"])
    token: Final = UserAPIKeyAuth(token="k1", user_id="u1")

    assert await _common_checks(["gpt-a", "gpt-b"], owner, token) is True


@pytest.mark.asyncio
async def test_personal_key_list_models_denies_the_unavailable_model(
    monkeypatch: pytest.MonkeyPatch, teams: None
) -> None:
    _enable(monkeypatch)
    owner: Final = LiteLLM_UserTable(user_id="u1", teams=["team-a", "team-b"])
    token: Final = UserAPIKeyAuth(token="k1", user_id="u1")

    with pytest.raises(ModelAccessDeniedProxyException) as exc_info:
        await _common_checks(["gpt-a", "gpt-c"], owner, token)

    assert exc_info.value.code == "403"
    assert "gpt-c" in exc_info.value.message


@pytest.mark.asyncio
async def test_personal_key_fallbacks_are_unchanged_when_flag_off(monkeypatch: pytest.MonkeyPatch, teams: None) -> None:
    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", False)
    owner: Final = LiteLLM_UserTable(user_id="u1", teams=["team-a"])
    token: Final = UserAPIKeyAuth(token="k1", user_id="u1")
    assert await _common_checks("gpt-a", owner, token, fallbacks=("gpt-c",)) is True


@pytest.mark.asyncio
async def test_personal_key_fallbacks_load_each_owner_team_once(monkeypatch: pytest.MonkeyPatch, teams: None) -> None:
    _enable(monkeypatch)
    get_team: Final = AsyncMock(wraps=auth_checks.get_team_object)
    monkeypatch.setattr(auth_checks, "get_team_object", get_team)
    owner: Final = LiteLLM_UserTable(user_id="u1", teams=["team-a", "team-b"])
    token: Final = UserAPIKeyAuth(token="k1", user_id="u1")

    assert await _common_checks("gpt-a", owner, token, fallbacks=("shared", "gpt-a")) is True
    assert sorted(call.kwargs["team_id"] for call in get_team.call_args_list) == ["team-a", "team-b"]


@pytest.mark.asyncio
async def test_team_key_is_not_capped_by_owner_teams(monkeypatch: pytest.MonkeyPatch, teams: None) -> None:
    _enable(monkeypatch)
    user: Final = LiteLLM_UserTable(user_id="u1", teams=[])
    token: Final = UserAPIKeyAuth(token="k1", user_id="u1", team_id="team-open")
    assert await _common_checks("gpt-c", user, token, fallbacks=("gpt-c",)) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "teams_of_user, allowed",
    [
        (["team-missing", "team-a"], True),
        (["team-missing"], False),
        (["team-blocked"], False),
        (["team-blocked", "team-a"], True),
    ],
)
async def test_unloadable_or_blocked_team_grants_nothing(
    monkeypatch: pytest.MonkeyPatch, teams: None, teams_of_user: list[str], allowed: bool
) -> None:
    _enable(monkeypatch)
    user: Final = LiteLLM_UserTable(user_id="u1", teams=teams_of_user)
    token: Final = UserAPIKeyAuth(token="k1", user_id="u1")
    if allowed:
        assert await _common_checks("gpt-a", user, token) is True
    else:
        with pytest.raises(ModelAccessDeniedProxyException):
            await _common_checks("gpt-a", user, token)


@pytest.mark.asyncio
async def test_membership_change_applies_to_existing_key(monkeypatch: pytest.MonkeyPatch, teams: None) -> None:
    _enable(monkeypatch)
    token: Final = UserAPIKeyAuth(token="k1", user_id="u1")
    assert await _common_checks("gpt-a", LiteLLM_UserTable(user_id="u1", teams=["team-a"]), token) is True
    with pytest.raises(ModelAccessDeniedProxyException):
        await _common_checks("gpt-a", LiteLLM_UserTable(user_id="u1", teams=["team-b"]), token)


@pytest.mark.asyncio
async def test_resolved_model_check_caps_personal_key(monkeypatch: pytest.MonkeyPatch, teams: None) -> None:
    _enable(monkeypatch)
    owner: Final = LiteLLM_UserTable(user_id="u1", teams=["team-a"])

    async def _get_user_object(**_: object) -> LiteLLM_UserTable:
        return owner

    monkeypatch.setattr(auth_checks, "get_user_object", _get_user_object)
    token: Final = UserAPIKeyAuth(token="k1", user_id="u1")

    await can_key_call_resolved_model(model="gpt-a", llm_model_list=None, valid_token=token, llm_router=_ROUTER)
    with pytest.raises(ModelAccessDeniedProxyException):
        await can_key_call_resolved_model(model="gpt-b", llm_model_list=None, valid_token=token, llm_router=_ROUTER)


@pytest.mark.asyncio
async def test_resolved_model_check_denies_when_personal_key_owner_lookup_fails(
    monkeypatch: pytest.MonkeyPatch, teams: None
) -> None:
    _enable(monkeypatch)
    monkeypatch.setattr(proxy_server, "prisma_client", None)
    token: Final = UserAPIKeyAuth(token="k1", user_id="u-no-db")
    await proxy_server.user_api_key_cache.async_delete_cache("u-no-db")
    assert await proxy_server.user_api_key_cache.async_get_cache(key="u-no-db", model_type=LiteLLM_UserTable) is None

    with pytest.raises(ModelAccessDeniedProxyException) as exc_info:
        await can_key_call_resolved_model(model="gpt-a", llm_model_list=None, valid_token=token, llm_router=_ROUTER)
    assert str(exc_info.value.code) == "403"


async def _list_models(
    monkeypatch: pytest.MonkeyPatch,
    owner: LiteLLM_UserTable | None,
    token: UserAPIKeyAuth,
    *,
    include_model_access_groups: bool = False,
    only_model_access_groups: bool = False,
    team_id: str | None = None,
    llm_router: litellm.Router = _ROUTER,
    return_wildcard_routes: bool = False,
) -> list[str]:
    async def _get_user_object(**_: object) -> LiteLLM_UserTable | None:
        return owner

    monkeypatch.setattr(auth_checks, "get_user_object", _get_user_object)
    return await get_available_models_for_user(
        user_api_key_dict=token,
        llm_router=llm_router,
        general_settings={},
        user_model=None,
        prisma_client=MagicMock(),
        proxy_logging_obj=MagicMock(),
        user_api_key_cache=MagicMock(),
        include_model_access_groups=include_model_access_groups,
        only_model_access_groups=only_model_access_groups,
        team_id=team_id,
        return_wildcard_routes=return_wildcard_routes,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key_models, expected",
    [
        ([], {"gpt-a", "gpt-b", "shared"}),
        (["gpt-a", "gpt-c"], {"gpt-a"}),
    ],
)
async def test_model_listing_matches_team_derived_access(
    monkeypatch: pytest.MonkeyPatch, teams: None, key_models: list[str], expected: set[str]
) -> None:
    _enable(monkeypatch)
    owner: Final = LiteLLM_UserTable(user_id="u1", teams=["team-a", "team-b"])
    listed: Final = await _list_models(monkeypatch, owner, UserAPIKeyAuth(token="k1", user_id="u1", models=key_models))
    assert set(listed) == expected


@pytest.mark.asyncio
async def test_model_listing_empty_without_teams(monkeypatch: pytest.MonkeyPatch, teams: None) -> None:
    _enable(monkeypatch)
    owner: Final = LiteLLM_UserTable(user_id="u1", teams=[])
    assert await _list_models(monkeypatch, owner, UserAPIKeyAuth(token="k1", user_id="u1")) == []


@pytest.mark.asyncio
async def test_model_listing_unchanged_when_flag_off(monkeypatch: pytest.MonkeyPatch, teams: None) -> None:
    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", False)
    owner: Final = LiteLLM_UserTable(user_id="u1", teams=[])
    listed: Final = await _list_models(monkeypatch, owner, UserAPIKeyAuth(token="k1", user_id="u1"))
    assert set(listed) == {"gpt-a", "gpt-b", "shared", "gpt-c"}


@pytest.mark.asyncio
async def test_model_listing_loads_each_team_once(monkeypatch: pytest.MonkeyPatch, teams: None) -> None:
    _enable(monkeypatch)
    get_team: Final = AsyncMock(wraps=auth_checks.get_team_object)
    monkeypatch.setattr(auth_checks, "get_team_object", get_team)
    owner: Final = LiteLLM_UserTable(user_id="u1", teams=["team-a", "team-b", "team-a"])
    listed: Final = await _list_models(monkeypatch, owner, UserAPIKeyAuth(token="k1", user_id="u1"))
    assert set(listed) == {"gpt-a", "gpt-b", "shared"}
    assert sorted(call.kwargs["team_id"] for call in get_team.call_args_list) == ["team-a", "team-b"]


@pytest.mark.asyncio
async def test_team_check_error_grants_nothing_for_that_team(monkeypatch: pytest.MonkeyPatch, teams: None) -> None:
    _enable(monkeypatch)
    check_team: Final = auth_checks.can_team_access_model

    async def _failing_for_team_b(model: str, team_object: LiteLLM_TeamTableCachedObj, **_: object) -> bool:
        if team_object.team_id == "team-b":
            raise RuntimeError("access group lookup failed")
        return await check_team(model=model, team_object=team_object, llm_router=_ROUTER)

    monkeypatch.setattr(auth_checks, "can_team_access_model", _failing_for_team_b)
    owner: Final = LiteLLM_UserTable(user_id="u1", teams=["team-a", "team-b"])
    token: Final = UserAPIKeyAuth(token="k1", user_id="u1")
    assert await _common_checks("gpt-a", owner, token) is True
    with pytest.raises(ModelAccessDeniedProxyException):
        await _common_checks("gpt-b", owner, token)


async def _owner_lookup_fails(**_: object) -> LiteLLM_UserTable:
    raise RuntimeError("database unavailable")


async def _owner_missing(**_: object) -> None:
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize("get_owner", [_owner_lookup_fails, _owner_missing])
async def test_model_listing_empty_when_owner_not_loaded(
    monkeypatch: pytest.MonkeyPatch, teams: None, get_owner: object
) -> None:
    _enable(monkeypatch)
    monkeypatch.setattr(auth_checks, "get_user_object", get_owner)
    listed: Final = await get_available_models_for_user(
        user_api_key_dict=UserAPIKeyAuth(token="k1", user_id="u1"),
        llm_router=_ROUTER,
        general_settings={},
        user_model=None,
        prisma_client=MagicMock(),
        proxy_logging_obj=MagicMock(),
        user_api_key_cache=MagicMock(),
    )
    assert listed == []


@pytest.mark.asyncio
async def test_model_listing_empty_without_database(monkeypatch: pytest.MonkeyPatch, teams: None) -> None:
    _enable(monkeypatch)
    listed: Final = await get_available_models_for_user(
        user_api_key_dict=UserAPIKeyAuth(token="k1", user_id="u1"),
        llm_router=_ROUTER,
        general_settings={},
        user_model=None,
        prisma_client=None,
        proxy_logging_obj=MagicMock(),
        user_api_key_cache=MagicMock(),
    )
    assert listed == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("owner_models", "aliases", "include_groups", "expected"),
    [
        (["gpt-c"], {}, False, ["gpt-c"]),
        ([], {}, False, ["gpt-a", "gpt-b", "shared", "gpt-c"]),
        (["*"], {}, False, ["gpt-a", "gpt-b", "shared", "gpt-c"]),
        (["gpt-*"], {}, False, ["gpt-a", "gpt-b", "gpt-c"]),
        (["gpt-?"], {}, False, []),
        (["missing-*"], {}, False, []),
        (["no-default-models", "gpt-a"], {}, False, []),
        (["all-proxy-models"], {}, False, ["gpt-a", "gpt-b", "shared", "gpt-c"]),
        (["all-proxy-models", "gpt-a"], {}, False, ["gpt-a", "gpt-b", "shared", "gpt-c"]),
        (["all-team-models"], {}, False, []),
        (["team-access"], {}, False, ["gpt-a"]),
        (["team-access"], {}, True, ["gpt-a", "team-access"]),
        (["gpt-c"], {"gpt-a": "gpt-c"}, False, ["gpt-a", "gpt-c"]),
        (["gpt-a"], {"gpt-a": "gpt-c"}, False, []),
    ],
    ids=[
        "restricted-owner",
        "unrestricted-owner",
        "star-wildcard",
        "prefix-wildcard",
        "question-mark-not-wildcard",
        "unmatched-wildcard",
        "no-default-models-overrides-siblings",
        "all-proxy-models",
        "all-proxy-plus-exact",
        "all-team-models-without-team",
        "access-group-members",
        "access-group-with-group-name",
        "caller-alias-to-allowed-model",
        "caller-alias-to-denied-model",
    ],
)
async def test_empty_model_personal_key_listing_matches_inference_owner_ceiling(
    monkeypatch: pytest.MonkeyPatch,
    teams: None,
    owner_models: list[str],
    aliases: dict[str, str],
    include_groups: bool,
    expected: list[str],
) -> None:
    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", False)
    owner: Final = LiteLLM_UserTable(user_id="u1", models=owner_models, teams=[])
    token: Final = UserAPIKeyAuth(
        api_key="personal-empty-key",
        user_id="u1",
        team_id=None,
        models=[],
        aliases=aliases,
        user_role=LitellmUserRoles.INTERNAL_USER,
    )
    token.via_virtual_key = True
    listed: Final = await _list_models(
        monkeypatch,
        owner,
        token,
        include_model_access_groups=include_groups,
    )
    assert listed == expected
    assert "all-proxy-models" not in listed
    assert "all-team-models" not in listed

    catalog: Final = [*_ROUTER.get_model_names(), *(["team-access"] if include_groups else [])]
    for model in catalog:
        if model in listed:
            assert (
                await auth_checks.can_user_call_model(
                    model=model,
                    llm_router=_ROUTER,
                    user_object=owner,
                    key_model_aliases=auth_checks.key_model_aliases_for_auth_check(token),
                )
                is True
            )
        else:
            with pytest.raises(ModelAccessDeniedProxyException):
                await auth_checks.can_user_call_model(
                    model=model,
                    llm_router=_ROUTER,
                    user_object=owner,
                    key_model_aliases=auth_checks.key_model_aliases_for_auth_check(token),
                )


@pytest.mark.asyncio
@pytest.mark.parametrize("return_wildcard_routes", [False, True])
async def test_empty_model_personal_key_listing_preserves_valid_wildcard_routes(
    monkeypatch: pytest.MonkeyPatch,
    teams: None,
    return_wildcard_routes: bool,
) -> None:
    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", False)
    router: Final = litellm.Router(
        model_list=[
            {"model_name": name, "litellm_params": {"model": name, "api_key": "test-key"}}
            for name in ("openai/*", "anthropic/*")
        ]
    )
    owner: Final = LiteLLM_UserTable(user_id="u1", models=["openai/*"], teams=[])
    token: Final = UserAPIKeyAuth(
        api_key="personal-empty-key",
        user_id="u1",
        team_id=None,
        models=[],
        user_role=LitellmUserRoles.INTERNAL_USER,
    )
    token.via_virtual_key = True
    listed: Final = await _list_models(
        monkeypatch,
        owner,
        token,
        llm_router=router,
        return_wildcard_routes=return_wildcard_routes,
    )
    assert len(listed) > 0
    assert all(model.startswith("openai/") for model in listed)
    assert ("openai/*" in listed) is return_wildcard_routes
    for model in listed:
        assert await auth_checks.can_user_call_model(model=model, llm_router=router, user_object=owner) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("api_key", "user_role", "team_id"),
    [
        ("litellm-proxy-master-key", LitellmUserRoles.PROXY_ADMIN, None),
        ("admin-personal-key", LitellmUserRoles.PROXY_ADMIN, None),
        ("admin-view-key", LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, None),
        ("team-scoped-key", LitellmUserRoles.INTERNAL_USER, "team-open"),
    ],
    ids=["master-key", "proxy-admin", "proxy-admin-view-only", "team-key"],
)
async def test_admin_master_and_team_listings_bypass_personal_owner_fallback(
    monkeypatch: pytest.MonkeyPatch,
    teams: None,
    api_key: str,
    user_role: LitellmUserRoles,
    team_id: str | None,
) -> None:
    from litellm.constants import LITELLM_PROXY_MASTER_KEY_ALIAS

    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", False)

    async def _owner_missing(**_: object) -> None:
        return None

    monkeypatch.setattr(auth_checks, "get_user_object", _owner_missing)
    token: Final = UserAPIKeyAuth(
        api_key=LITELLM_PROXY_MASTER_KEY_ALIAS if api_key == "litellm-proxy-master-key" else api_key,
        user_id="admin",
        team_id=team_id,
        models=[],
        user_role=user_role,
    )
    token.via_virtual_key = True
    listed: Final = await get_available_models_for_user(
        user_api_key_dict=token,
        llm_router=_ROUTER,
        general_settings={},
        user_model=None,
        prisma_client=MagicMock(),
        proxy_logging_obj=MagicMock(),
        user_api_key_cache=MagicMock(),
    )
    assert listed == ["gpt-a", "gpt-b", "shared", "gpt-c"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "owner_outcome",
    [
        None,
        RuntimeError("db down"),
        LiteLLM_UserTable(user_id="u1", models=[{"not": "a model"}], teams=[]),
        LiteLLM_UserTable(user_id="u1", models=[123], teams=[]),
        LiteLLM_UserTable.model_construct(user_id="u1", models=None, teams=[]),
    ],
    ids=["missing-owner", "lookup-error", "dict-grant", "int-grant", "none-grant"],
)
async def test_empty_model_personal_key_listing_fails_closed_on_unreadable_owner_grants(
    monkeypatch: pytest.MonkeyPatch,
    teams: None,
    owner_outcome: LiteLLM_UserTable | Exception | None,
) -> None:
    monkeypatch.setattr(litellm, "personal_key_model_access_from_teams", False)

    async def _load_owner(**_: object) -> LiteLLM_UserTable | None:
        if isinstance(owner_outcome, Exception):
            raise owner_outcome
        return owner_outcome

    monkeypatch.setattr(auth_checks, "get_user_object", _load_owner)
    token: Final = UserAPIKeyAuth(
        api_key="personal-empty-key",
        user_id="u1",
        team_id=None,
        models=[],
        user_role=LitellmUserRoles.INTERNAL_USER,
    )
    token.via_virtual_key = True
    listed: Final = await get_available_models_for_user(
        user_api_key_dict=token,
        llm_router=_ROUTER,
        general_settings={},
        user_model=None,
        prisma_client=MagicMock(),
        proxy_logging_obj=MagicMock(),
        user_api_key_cache=MagicMock(),
    )
    assert listed == []
    if isinstance(owner_outcome, LiteLLM_UserTable):
        with pytest.raises(ModelAccessDeniedProxyException):
            await auth_checks.can_user_call_model(model="gpt-a", llm_router=_ROUTER, user_object=owner_outcome)
