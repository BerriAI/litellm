from typing import Final

import pytest

import litellm
from litellm.proxy import proxy_server
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.public_endpoints.model_hub_rows import is_public_model_group, published_hub_rows

NAMED: Final = "hub-named"
HIDDEN: Final = "hub-hidden"
PAUSED: Final = "hub-paused"
PARTLY_PAUSED: Final = "hub-partly-paused"
ALIAS_TO_NAMED: Final = "hub-alias-to-named"
ALIAS_TO_HIDDEN: Final = "hub-alias-to-hidden"
ALIAS_TO_PAUSED: Final = "hub-alias-to-paused"
ALIAS_OVER_A_GROUP: Final = "hub-alias-over-a-group"
UNSERVED: Final = "hub-unserved"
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
        },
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
async def test_a_name_listed_beside_star_is_published_even_when_star_leaves_it_out(monkeypatch: pytest.MonkeyPatch):
    names: Final = await _hub_names(monkeypatch, ["*", HIDDEN, "hubwild/*"])

    assert {NAMED, HIDDEN} <= set(names), names
    assert not any("*" in name for name in names), names


@pytest.mark.asyncio
@pytest.mark.usefixtures("router")
@pytest.mark.parametrize(
    ("caller", "listed_name"),
    [
        (UserAPIKeyAuth(models=[NAMED], team_id=TEAM_ID, team_models=[NAMED]), NAMED),
        (UserAPIKeyAuth(models=["hubwild/gpt-4o", NAMED], aliases={"hubwild/gpt-4o": NAMED}), "hubwild/gpt-4o"),
    ],
    ids=["team-copy-of-a-group", "key-alias-over-a-wildcard-child"],
)
async def test_the_admin_list_marks_a_name_public_when_the_hub_lists_it(
    monkeypatch: pytest.MonkeyPatch, caller: UserAPIKeyAuth, listed_name: str
):
    assert listed_name in await _hub_names(monkeypatch, ["*"])

    response: Final = await proxy_server.model_group_info(user_api_key_dict=caller)
    flags: Final = {row.model_group: row.is_public_model_group for row in response["data"]}
    assert flags[listed_name] is True, flags


@pytest.mark.asyncio
@pytest.mark.usefixtures("router")
async def test_a_list_without_star_publishes_exactly_the_listed_names(monkeypatch: pytest.MonkeyPatch):
    assert await _hub_names(monkeypatch, [NAMED]) == (NAMED,)


@pytest.mark.parametrize(
    ("public_model_groups", "model_group", "public"),
    [
        (["*"], NAMED, True),
        (["*"], "hubwild/gpt-4o", True),
        (["*"], HIDDEN, False),
        (["*"], PAUSED, False),
        (["*"], PARTLY_PAUSED, True),
        (["*", PAUSED], PAUSED, True),
        (["*"], "hubhidden/gpt-4o", False),
        (["*"], "hubpaused/gpt-4o", False),
        (["*"], ALIAS_TO_NAMED, True),
        (["*"], ALIAS_TO_HIDDEN, False),
        (["*"], ALIAS_TO_PAUSED, False),
        (["*"], UNSERVED, False),
        (["*"], TEAM_INTERNAL, False),
        (["*"], TEAM_PUBLIC, False),
        (["*", HIDDEN], HIDDEN, True),
        ([NAMED], NAMED, True),
        ([NAMED], "hubwild/gpt-4o", False),
        (None, NAMED, False),
        (["*"], ALIAS_OVER_A_GROUP, False),
        ("hubwild/*", NAMED, False),
        ("*", NAMED, False),
    ],
)
def test_is_public_model_group(
    monkeypatch: pytest.MonkeyPatch,
    public_model_groups: list[str] | str | None,
    model_group: str,
    public: bool,
):
    monkeypatch.setattr(litellm, "public_model_groups", public_model_groups)

    assert is_public_model_group(model_group, _router()) is public
