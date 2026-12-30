from typing import Final

import pytest

import litellm
from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.public_endpoints.model_hub_rows import published_hub_rows

NAMED: Final = "hub-named"
HIDDEN: Final = "hub-hidden"
PAUSED: Final = "hub-paused"
PARTLY_PAUSED: Final = "hub-partly-paused"
ALIAS_TO_NAMED: Final = "hub-alias-to-named"
ALIAS_TO_HIDDEN: Final = "hub-alias-to-hidden"
ALIAS_TO_PAUSED: Final = "hub-alias-to-paused"
ALIAS_OVER_A_GROUP: Final = "hub-alias-over-a-group"
HIDDEN_UNDER_AN_ALIAS: Final = "hub-hidden-under-an-alias"
ALIAS_TO_HIDDEN_UNDER_AN_ALIAS: Final = "hub-alias-to-hidden-under-an-alias"
ALIAS_TO_AN_ALIAS: Final = "hub-alias-to-an-alias"
HIDDEN_ALIAS: Final = "hub-hidden-alias"
ALIAS_TO_A_WILDCARD_CHILD: Final = "hub-alias-to-a-wildcard-child"
ROUTING_GROUP: Final = "hub-routing-group"
ALIAS_TO_ROUTING_GROUP: Final = "hub-alias-to-routing-group"
UNKNOWN_WILDCARD_CHILD: Final = "hubwild/hub-unknown-model"
PAUSED_BESIDE_A_TEAM_COPY: Final = "hub-paused-beside-a-team-copy"
ALIAS_TO_PAUSED_BESIDE_A_TEAM_COPY: Final = "hub-alias-to-paused-beside-a-team-copy"
TEAM_INTERNAL: Final = "hub-team-internal"
TEAM_PUBLIC: Final = "hub-team-public"
TEAM_ID: Final = "hub-team"


def _router() -> litellm.Router:
    return litellm.Router(
        model_list=[
            {"model_name": NAMED, "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "k"}},
            {
                "model_name": HIDDEN,
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "k"},
                "model_info": {"discoverable": False},
            },
            {
                "model_name": HIDDEN_UNDER_AN_ALIAS,
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "k"},
                "model_info": {"discoverable": False},
            },
            {
                "model_name": TEAM_INTERNAL,
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "k"},
                "model_info": {"team_id": TEAM_ID, "team_public_model_name": TEAM_PUBLIC},
            },
            {
                "model_name": PAUSED,
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "k"},
                "model_info": {"blocked": True},
            },
            {
                "model_name": PARTLY_PAUSED,
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "k"},
                "model_info": {"blocked": True},
            },
            {"model_name": PARTLY_PAUSED, "litellm_params": {"model": "openai/gpt-4o", "api_key": "k"}},
            {"model_name": ALIAS_OVER_A_GROUP, "litellm_params": {"model": "openai/gpt-4o", "api_key": "k"}},
            {
                "model_name": f"{TEAM_INTERNAL}-copy",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "k"},
                "model_info": {"team_id": TEAM_ID, "team_public_model_name": NAMED},
            },
            {
                "model_name": PAUSED_BESIDE_A_TEAM_COPY,
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "k"},
                "model_info": {"blocked": True},
            },
            {
                "model_name": PAUSED_BESIDE_A_TEAM_COPY,
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "k"},
                "model_info": {"team_id": TEAM_ID},
            },
            {"model_name": "hubwild/*", "litellm_params": {"model": "openai/*", "api_key": "k"}},
            {
                "model_name": "hubhidden/*",
                "litellm_params": {"model": "openai/*", "api_key": "k"},
                "model_info": {"discoverable": False},
            },
            {
                "model_name": "hubpaused/*",
                "litellm_params": {"model": "openai/*", "api_key": "k"},
                "model_info": {"blocked": True},
            },
        ],
        model_group_alias={
            ALIAS_TO_NAMED: NAMED,
            ALIAS_TO_HIDDEN: HIDDEN,
            ALIAS_TO_PAUSED: PAUSED,
            ALIAS_OVER_A_GROUP: PAUSED,
            HIDDEN_UNDER_AN_ALIAS: NAMED,
            ALIAS_TO_HIDDEN_UNDER_AN_ALIAS: HIDDEN_UNDER_AN_ALIAS,
            ALIAS_TO_AN_ALIAS: ALIAS_TO_NAMED,
            HIDDEN_ALIAS: {"model": NAMED, "hidden": True},
            ALIAS_TO_A_WILDCARD_CHILD: "hubwild/gpt-4o",
            ALIAS_TO_ROUTING_GROUP: ROUTING_GROUP,
            ALIAS_TO_PAUSED_BESIDE_A_TEAM_COPY: PAUSED_BESIDE_A_TEAM_COPY,
        },
        routing_groups=[
            {"group_name": ROUTING_GROUP, "models": [NAMED, PARTLY_PAUSED], "routing_strategy": "simple-shuffle"}
        ],
    )


@pytest.fixture
def router(monkeypatch: pytest.MonkeyPatch) -> litellm.Router:
    serving: Final = _router()
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", serving)
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_model_list", serving.model_list)
    return serving


async def _hub_names(monkeypatch: pytest.MonkeyPatch, public_model_groups: list[str]) -> tuple[str, ...]:
    monkeypatch.setattr(litellm, "public_model_groups", public_model_groups)
    rows: Final = await published_hub_rows()
    assert isinstance(rows, tuple), rows
    assert all(row.info.is_public_model_group for row in rows), rows
    return tuple(row.info.model_group for row in rows)


@pytest.mark.asyncio
@pytest.mark.usefixtures("router")
async def test_star_publishes_every_discoverable_group_and_wildcard_child(monkeypatch: pytest.MonkeyPatch):
    names: Final = await _hub_names(monkeypatch, ["*"])

    assert NAMED in names
    assert any(name.startswith("hubwild/") for name in names), names
    assert not any("*" in name for name in names), names
    assert HIDDEN not in names
    assert PARTLY_PAUSED in names and PAUSED not in names, names
    assert ALIAS_TO_NAMED in names and not {ALIAS_TO_HIDDEN, ALIAS_TO_PAUSED, ALIAS_OVER_A_GROUP} & set(names), names
    assert not any(name.startswith(("hubhidden/", "hubpaused/")) for name in names), names
    assert not {TEAM_INTERNAL, TEAM_PUBLIC} & set(names), names


@pytest.mark.asyncio
@pytest.mark.usefixtures("router")
async def test_star_judges_an_alias_by_the_group_its_requests_reach(monkeypatch: pytest.MonkeyPatch):
    names: Final = await _hub_names(monkeypatch, ["*"])

    assert {HIDDEN_UNDER_AN_ALIAS, ALIAS_TO_ROUTING_GROUP} <= set(names), names
    assert ALIAS_TO_HIDDEN_UNDER_AN_ALIAS not in names


@pytest.mark.asyncio
@pytest.mark.usefixtures("router")
async def test_star_leaves_out_a_group_only_a_team_can_still_reach(monkeypatch: pytest.MonkeyPatch):
    names: Final = await _hub_names(monkeypatch, ["*"])

    assert NAMED in names
    assert not {PAUSED_BESIDE_A_TEAM_COPY, ALIAS_TO_PAUSED_BESIDE_A_TEAM_COPY} & set(names), names


@pytest.mark.asyncio
@pytest.mark.usefixtures("router")
async def test_a_list_item_that_is_not_a_name_is_skipped_beside_star(monkeypatch: pytest.MonkeyPatch):
    every_name: Final = await _hub_names(monkeypatch, ["*"])
    monkeypatch.setattr(litellm, "public_model_groups", ["*", None, 123])

    rows: Final = await published_hub_rows()
    assert isinstance(rows, tuple), rows
    assert tuple(row.info.model_group for row in rows) == every_name
    response: Final = await proxy_server.model_group_info(user_api_key_dict=UserAPIKeyAuth(models=[NAMED]))
    assert [(row.model_group, row.is_public_model_group) for row in response["data"]] == [(NAMED, True)]


@pytest.mark.asyncio
@pytest.mark.usefixtures("router")
async def test_a_name_listed_beside_star_is_published_even_when_star_leaves_it_out(monkeypatch: pytest.MonkeyPatch):
    assert {NAMED, HIDDEN, PAUSED} <= set(await _hub_names(monkeypatch, ["*", HIDDEN, PAUSED]))


@pytest.mark.asyncio
@pytest.mark.usefixtures("router")
async def test_a_pattern_listed_beside_star_gets_no_row(monkeypatch: pytest.MonkeyPatch):
    names: Final = await _hub_names(monkeypatch, ["*", "hubwild/*"])

    assert not any("*" in name for name in names), names


@pytest.mark.asyncio
@pytest.mark.usefixtures("router")
@pytest.mark.parametrize("public_model_groups", [["*"], ["*", HIDDEN], [NAMED, ALIAS_TO_HIDDEN]])
@pytest.mark.parametrize(
    ("caller", "marked_public", "marked_private"),
    [
        (UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN), NAMED, PAUSED),
        (UserAPIKeyAuth(models=[NAMED, PAUSED], team_id=TEAM_ID, team_models=[NAMED, PAUSED]), NAMED, PAUSED),
        (
            UserAPIKeyAuth(
                models=[
                    NAMED,
                    HIDDEN_ALIAS,
                    ALIAS_TO_AN_ALIAS,
                    ALIAS_TO_A_WILDCARD_CHILD,
                    ALIAS_TO_HIDDEN_UNDER_AN_ALIAS,
                    UNKNOWN_WILDCARD_CHILD,
                ]
            ),
            NAMED,
            HIDDEN_ALIAS,
        ),
        (
            UserAPIKeyAuth(models=[UNKNOWN_WILDCARD_CHILD, NAMED], aliases={UNKNOWN_WILDCARD_CHILD: NAMED}),
            NAMED,
            UNKNOWN_WILDCARD_CHILD,
        ),
    ],
    ids=["proxy-admin", "team-copy-of-a-group", "names-the-hub-leaves-out", "key-alias-to-a-public-group"],
)
async def test_model_group_info_marks_public_exactly_the_names_the_hub_lists(
    monkeypatch: pytest.MonkeyPatch,
    caller: UserAPIKeyAuth,
    marked_public: str,
    marked_private: str,
    public_model_groups: list[str],
):
    hub_names: Final = frozenset(await _hub_names(monkeypatch, public_model_groups))

    response: Final = await proxy_server.model_group_info(user_api_key_dict=caller)
    flags: Final = {row.model_group: row.is_public_model_group for row in response["data"]}
    assert flags == {name: name in hub_names for name in flags}
    assert flags[marked_public] is True and flags[marked_private] is False, flags


@pytest.mark.asyncio
@pytest.mark.usefixtures("router")
@pytest.mark.parametrize(("public_model_groups", "public"), [(["*"], True), ([NAMED], False)])
async def test_a_key_alias_is_marked_public_by_its_own_name(
    monkeypatch: pytest.MonkeyPatch, public_model_groups: list[str], public: bool
):
    monkeypatch.setattr(litellm, "public_model_groups", public_model_groups)

    response: Final = await proxy_server.model_group_info(
        user_api_key_dict=UserAPIKeyAuth(models=["hubwild/gpt-4o", NAMED], aliases={"hubwild/gpt-4o": NAMED})
    )
    flags: Final = {row.model_group: row.is_public_model_group for row in response["data"]}
    assert flags == {"hubwild/gpt-4o": public, NAMED: True}


@pytest.mark.asyncio
@pytest.mark.usefixtures("router")
async def test_a_list_without_star_publishes_exactly_the_listed_names(monkeypatch: pytest.MonkeyPatch):
    assert await _hub_names(monkeypatch, [NAMED]) == (NAMED,)


@pytest.mark.asyncio
@pytest.mark.usefixtures("router")
@pytest.mark.parametrize("public_model_groups", ["*", "hubwild/*"])
async def test_star_inside_a_plain_string_does_not_publish_the_served_groups(
    monkeypatch: pytest.MonkeyPatch, public_model_groups: str
):
    monkeypatch.setattr(litellm, "public_model_groups", public_model_groups)

    rows: Final = await published_hub_rows()
    assert isinstance(rows, tuple), rows
    assert NAMED not in {row.info.model_group for row in rows}, rows
