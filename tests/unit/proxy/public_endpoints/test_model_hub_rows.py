import asyncio
import gc
import weakref
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, Mock

import pytest
import time_machine

import litellm
from litellm.constants import MODEL_HUB_CACHE_TTL_SECONDS
from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.public_endpoints import model_hub_rows
from litellm.proxy.public_endpoints.model_hub_rows import NoModelsConfigured, published_hub_rows
from litellm.proxy.public_endpoints.public_endpoints import public_model_hub
from litellm.router_api import ChangeSet
from litellm.types.router import Deployment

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
ADMIN: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)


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


@pytest.fixture(autouse=True)
def cold_hub() -> Iterator[None]:
    model_hub_rows._EVERY_NAME.clear()
    model_hub_rows._ROWS.clear()
    yield
    model_hub_rows._EVERY_NAME.clear()
    model_hub_rows._ROWS.clear()


@pytest.fixture
def clock() -> Iterator[time_machine.Coordinates]:
    with time_machine.travel(datetime(2026, 1, 1, tzinfo=timezone.utc), tick=False) as traveller:
        yield traveller


@pytest.fixture
def name_builds(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    counted: Final = AsyncMock(wraps=proxy_server.every_model_group_name)
    monkeypatch.setattr(proxy_server, "every_model_group_name", counted)
    return counted


@pytest.fixture
def row_builds(monkeypatch: pytest.MonkeyPatch) -> Mock:
    counted: Final = Mock(wraps=proxy_server.get_model_group_info)
    monkeypatch.setattr(proxy_server, "get_model_group_info", counted)
    return counted


def _served(name: str, **model_info: object) -> Deployment:
    return Deployment(
        model_name=name,
        litellm_params={"model": "openai/gpt-4o-mini", "api_key": "k"},
        model_info={"id": f"{name}-id", **model_info},
    )


async def _info_flags(caller: UserAPIKeyAuth) -> dict[str, bool]:
    response: Final = await proxy_server.model_group_info(user_api_key_dict=caller)
    return {row.model_group: row.is_public_model_group for row in response["data"]}


@pytest.mark.asyncio
@pytest.mark.usefixtures("router", "clock")
async def test_a_second_hub_read_answers_the_same_rows_without_rebuilding(
    monkeypatch: pytest.MonkeyPatch, name_builds: AsyncMock, row_builds: Mock
):
    first: Final = await _hub_names(monkeypatch, ["*"])

    assert await _hub_names(monkeypatch, ["*"]) == first
    assert (name_builds.call_count, row_builds.call_count) == (1, 1)


@pytest.mark.asyncio
@pytest.mark.usefixtures("router", "clock")
async def test_model_group_info_reuses_the_hub_names_but_builds_its_own_rows_every_time(
    monkeypatch: pytest.MonkeyPatch, name_builds: AsyncMock, row_builds: Mock
):
    hub_names: Final = await _hub_names(monkeypatch, ["*"])
    row_builds.reset_mock()

    assert {NAMED, PARTLY_PAUSED} <= set(hub_names)
    for _ in range(2):
        assert await _info_flags(UserAPIKeyAuth(models=[NAMED, PARTLY_PAUSED])) == {NAMED: True, PARTLY_PAUSED: True}
    assert (name_builds.call_count, row_builds.call_count) == (1, 2)


@pytest.mark.asyncio
@pytest.mark.usefixtures("clock")
@pytest.mark.parametrize("off_the_hub", [{"discoverable": False}, {"blocked": True}], ids=["hidden", "paused"])
async def test_taking_a_model_off_the_hub_shows_on_the_next_read(
    monkeypatch: pytest.MonkeyPatch, router: litellm.Router, off_the_hub: dict[str, bool]
):
    router.apply(ChangeSet(upsert=[_served("hub-toggled")]))
    assert "hub-toggled" in await _hub_names(monkeypatch, ["*"])

    router.apply(ChangeSet(upsert=[_served("hub-toggled", **off_the_hub)]))
    assert "hub-toggled" not in await _hub_names(monkeypatch, ["*"])
    assert (await _info_flags(ADMIN))["hub-toggled"] is False

    router.apply(ChangeSet(upsert=[_served("hub-toggled")]))
    assert "hub-toggled" in await _hub_names(monkeypatch, ["*"])
    assert (await _info_flags(ADMIN))["hub-toggled"] is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("clock")
@pytest.mark.parametrize("public_model_groups", [["*"], [NAMED, "hub-new-alias"]], ids=["star", "named"])
async def test_changing_an_alias_shows_on_the_next_read(
    monkeypatch: pytest.MonkeyPatch, router: litellm.Router, public_model_groups: list[str]
):
    async def alias_providers() -> list[list[str]]:
        monkeypatch.setattr(litellm, "public_model_groups", public_model_groups)
        rows: Final = await published_hub_rows()
        assert isinstance(rows, tuple), rows
        return [row.info.providers for row in rows if row.info.model_group == "hub-new-alias"]

    before: Final = await alias_providers()
    router.apply(ChangeSet(settings={"model_group_alias": {"hub-new-alias": NAMED}}))

    assert before in ([], [[]])
    assert await alias_providers() == [["openai"]]


@pytest.mark.asyncio
@pytest.mark.usefixtures("router", "clock")
async def test_changing_the_published_list_shows_on_the_next_read(monkeypatch: pytest.MonkeyPatch):
    every_name: Final = await _hub_names(monkeypatch, ["*"])

    assert await _hub_names(monkeypatch, [NAMED]) == (NAMED,)
    assert await _hub_names(monkeypatch, [NAMED, PARTLY_PAUSED]) == (NAMED, PARTLY_PAUSED)
    assert await _hub_names(monkeypatch, ["*", HIDDEN]) == (*every_name, HIDDEN)
    assert await _hub_names(monkeypatch, []) == ()


@pytest.mark.asyncio
@pytest.mark.usefixtures("router", "clock")
async def test_a_published_list_edited_in_place_shows_on_the_next_read(monkeypatch: pytest.MonkeyPatch):
    published: Final = ["*"]
    every_name: Final = await _hub_names(monkeypatch, published)

    published.append(HIDDEN)

    assert await _hub_names(monkeypatch, published) == (*every_name, HIDDEN)


@pytest.mark.asyncio
@pytest.mark.usefixtures("clock")
async def test_a_replaced_router_at_the_same_version_shows_on_the_next_read(monkeypatch: pytest.MonkeyPatch):
    first, second = (
        litellm.Router(model_list=[{"model_name": name, "litellm_params": {"model": "openai/gpt-4o", "api_key": "k"}}])
        for name in ("hub-first", "hub-second")
    )
    assert first.registry().version == second.registry().version

    monkeypatch.setattr(proxy_server, "llm_router", first)
    assert await _hub_names(monkeypatch, ["*"]) == ("hub-first",)
    monkeypatch.setattr(proxy_server, "llm_router", second)
    assert await _hub_names(monkeypatch, ["*"]) == ("hub-second",)


def _a_router_that_is_now_gone() -> weakref.ref[litellm.Router]:
    dead: Final = weakref.ref(litellm.Router(model_list=[]))
    gc.collect()
    return dead


def test_a_dead_router_never_matches_a_new_one_at_the_same_address():
    dead: Final = _a_router_that_is_now_gone()
    assert dead() is None

    second: Final = litellm.Router(model_list=[])
    live: Final = model_hub_rows._served_state(second, ()).router
    stale: Final = model_hub_rows._RouterIdentity(router=dead, address=live.address)

    assert hash(stale) == hash(live) and stale != live
    assert live == model_hub_rows._served_state(second, ()).router


def _publish_one_more(published: list[str], router: litellm.Router) -> Callable[[], None]:
    published.append(HIDDEN)
    return lambda: published.remove(HIDDEN)


def _alias_one_more(published: list[str], router: litellm.Router) -> Callable[[], None]:
    aliases: Final = router.registry().aliases()
    original: Final = aliases[ALIAS_TO_NAMED]
    aliases[ALIAS_TO_NAMED] = HIDDEN

    def undo() -> None:
        aliases[ALIAS_TO_NAMED] = original

    return undo


@pytest.mark.asyncio
@pytest.mark.usefixtures("clock")
@pytest.mark.parametrize("change", [_publish_one_more, _alias_one_more], ids=["published-list", "alias"])
async def test_a_change_made_during_a_build_and_undone_after_it_is_not_kept(
    monkeypatch: pytest.MonkeyPatch,
    router: litellm.Router,
    change: Callable[[list[str], litellm.Router], Callable[[], None]],
):
    published: Final = ["*"]
    every_name: Final = await _hub_names(monkeypatch, published)
    model_hub_rows._EVERY_NAME.clear()
    model_hub_rows._ROWS.clear()
    name_every_group: Final = proxy_server.every_model_group_name
    started: Final = asyncio.Event()
    changed: Final = asyncio.Event()

    async def held_open(serving: litellm.Router) -> tuple[str, ...]:
        started.set()
        await changed.wait()
        return await name_every_group(serving)

    monkeypatch.setattr(proxy_server, "every_model_group_name", held_open)
    reading: Final = asyncio.create_task(published_hub_rows())
    await started.wait()
    undo: Final = change(published, router)
    changed.set()
    mid_build: Final = await reading
    assert isinstance(mid_build, tuple), mid_build
    assert {row.info.model_group for row in mid_build} != set(every_name)
    undo()

    assert await _hub_names(monkeypatch, published) == every_name


@pytest.mark.asyncio
@pytest.mark.usefixtures("clock")
@pytest.mark.parametrize("change", [_publish_one_more, _alias_one_more], ids=["published-list", "alias"])
async def test_a_change_undone_after_a_build_reads_but_before_it_completes_is_not_kept(
    monkeypatch: pytest.MonkeyPatch,
    router: litellm.Router,
    change: Callable[[list[str], litellm.Router], Callable[[], None]],
):
    published: Final = ["*"]
    every_name: Final = await _hub_names(monkeypatch, published)
    model_hub_rows._EVERY_NAME.clear()
    model_hub_rows._ROWS.clear()
    name_every_group: Final = proxy_server.every_model_group_name
    started: Final = asyncio.Event()
    changed: Final = asyncio.Event()

    listings: Final = Mock()

    async def held_after_read(serving: litellm.Router) -> tuple[str, ...]:
        listings()
        names: Final = await name_every_group(serving)
        started.set()
        await changed.wait()
        return names

    monkeypatch.setattr(proxy_server, "every_model_group_name", held_after_read)
    reading: Final = asyncio.create_task(published_hub_rows())
    await started.wait()
    undo: Final = change(published, router)
    changed.set()
    await asyncio.sleep(0)
    undo()
    after_undo: Final = await reading
    assert isinstance(after_undo, tuple), after_undo

    assert listings.call_count == 2, "the build that read the changed state was not thrown away and redone"
    assert tuple(row.info.model_group for row in after_undo) == every_name
    assert await _hub_names(monkeypatch, published) == every_name
    assert listings.call_count == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("clock")
async def test_an_alias_shown_only_while_a_build_starts_is_not_kept(
    monkeypatch: pytest.MonkeyPatch, router: litellm.Router
):
    published: Final = ["*"]
    every_name: Final = await _hub_names(monkeypatch, published)
    assert HIDDEN_ALIAS not in every_name
    model_hub_rows._EVERY_NAME.clear()
    model_hub_rows._ROWS.clear()
    aliases: Final = router.registry().aliases()
    hidden: Final = aliases[HIDDEN_ALIAS]

    reading: Final = asyncio.create_task(published_hub_rows())
    await asyncio.sleep(0)
    assert len(model_hub_rows._EVERY_NAME) == 1, "the read has not started its names build yet"
    aliases[HIDDEN_ALIAS] = NAMED
    await asyncio.sleep(0)
    aliases[HIDDEN_ALIAS] = hidden
    after_undo: Final = await reading
    assert isinstance(after_undo, tuple), after_undo

    assert tuple(row.info.model_group for row in after_undo) == every_name
    assert await _hub_names(monkeypatch, published) == every_name


@pytest.mark.asyncio
@pytest.mark.usefixtures("router")
async def test_the_hub_rebuilds_once_its_rows_are_thirty_seconds_old(
    monkeypatch: pytest.MonkeyPatch, clock: time_machine.Coordinates, name_builds: AsyncMock, row_builds: Mock
):
    assert MODEL_HUB_CACHE_TTL_SECONDS == 30
    await _hub_names(monkeypatch, ["*"])
    clock.shift(MODEL_HUB_CACHE_TTL_SECONDS - 1)
    await _hub_names(monkeypatch, ["*"])
    assert (name_builds.call_count, row_builds.call_count) == (1, 1)

    clock.shift(2)
    await _hub_names(monkeypatch, ["*"])
    assert (name_builds.call_count, row_builds.call_count) == (2, 2)


@pytest.mark.asyncio
@pytest.mark.usefixtures("router")
async def test_the_hub_never_lists_other_names_than_the_ones_marked_public(
    monkeypatch: pytest.MonkeyPatch, clock: time_machine.Coordinates, name_builds: AsyncMock
):
    monkeypatch.setattr(litellm, "public_model_groups", ["*"])
    assert await _info_flags(UserAPIKeyAuth(models=[NAMED])) == {NAMED: True}
    clock.shift(MODEL_HUB_CACHE_TTL_SECONDS - 1)
    assert NAMED in await _hub_names(monkeypatch, ["*"])

    clock.shift(2)
    name_builds.side_effect = AsyncMock(return_value=(PARTLY_PAUSED,))

    assert await _info_flags(UserAPIKeyAuth(models=[NAMED])) == {NAMED: False}
    assert await _hub_names(monkeypatch, ["*"]) == (PARTLY_PAUSED,)


@pytest.mark.asyncio
@pytest.mark.usefixtures("router", "clock")
async def test_concurrent_reads_of_a_cold_hub_share_one_build(
    monkeypatch: pytest.MonkeyPatch, name_builds: AsyncMock, row_builds: Mock
):
    monkeypatch.setattr(litellm, "public_model_groups", ["*"])

    answers: Final = await asyncio.gather(*(published_hub_rows() for _ in range(10)))

    assert isinstance(answers[0], tuple) and answers[0]
    assert all(answer == answers[0] for answer in answers)
    assert (name_builds.call_count, row_builds.call_count) == (1, 1)


@pytest.mark.asyncio
@pytest.mark.usefixtures("router", "clock")
async def test_a_caller_that_hangs_up_does_not_cancel_the_build_others_wait_for(
    monkeypatch: pytest.MonkeyPatch, name_builds: AsyncMock
):
    monkeypatch.setattr(litellm, "public_model_groups", ["*"])
    first: Final = asyncio.create_task(published_hub_rows())
    second: Final = asyncio.create_task(published_hub_rows())
    while not name_builds.call_count:
        await asyncio.sleep(0)

    first.cancel()

    rows: Final = await second
    assert isinstance(rows, tuple) and rows
    assert first.cancelled() and name_builds.call_count == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("router", "clock")
@pytest.mark.parametrize("failing_build", ["every_model_group_name", "get_model_group_info"])
async def test_a_failed_build_is_not_kept(monkeypatch: pytest.MonkeyPatch, failing_build: str):
    monkeypatch.setattr(litellm, "public_model_groups", ["*"])
    with monkeypatch.context() as broken:
        broken.setattr(proxy_server, failing_build, Mock(side_effect=RuntimeError("build failed")))
        with pytest.raises(RuntimeError, match="build failed"):
            await published_hub_rows()

    assert NAMED in await _hub_names(monkeypatch, ["*"])


@pytest.mark.asyncio
@pytest.mark.usefixtures("clock")
async def test_a_missing_router_is_not_kept(monkeypatch: pytest.MonkeyPatch, router: litellm.Router):
    monkeypatch.setattr(litellm, "public_model_groups", ["*"])
    monkeypatch.setattr(proxy_server, "llm_router", None)
    assert isinstance(await published_hub_rows(), NoModelsConfigured)

    monkeypatch.setattr(proxy_server, "llm_router", router)
    assert NAMED in await _hub_names(monkeypatch, ["*"])


@pytest.mark.asyncio
@pytest.mark.usefixtures("router", "clock")
async def test_a_setting_that_is_not_a_list_fails_every_read_and_recovers_once_fixed(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "public_model_groups", True)
    for _ in range(2):
        with pytest.raises(TypeError, match="'bool' object is not iterable"):
            await published_hub_rows()

    assert await _hub_names(monkeypatch, [NAMED]) == (NAMED,)


@pytest.mark.asyncio
@pytest.mark.usefixtures("router", "clock")
async def test_an_opted_in_pass_through_shows_beside_cached_rows(monkeypatch: pytest.MonkeyPatch, row_builds: Mock):
    names: Final = await _hub_names(monkeypatch, [NAMED])
    monkeypatch.setitem(
        proxy_server.proxy_config.settings,
        "pass_through_endpoints",
        [{"path": "/hub-pass", "target": "https://example.com", "show_in_model_hub": True}],
    )

    assert await _hub_names(monkeypatch, [NAMED]) == (*names, "/hub-pass")
    assert row_builds.call_count == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("router", "clock")
async def test_health_on_cached_rows_follows_the_latest_check(monkeypatch: pytest.MonkeyPatch, row_builds: Mock):
    monkeypatch.setattr(litellm, "public_model_groups", [NAMED])

    async def health_after(checks: list[SimpleNamespace]) -> list[str | None]:
        latest: Final = SimpleNamespace(get_all_latest_health_checks=AsyncMock(return_value=checks))
        monkeypatch.setattr(proxy_server, "prisma_client", latest)
        return [row.health_status for row in await public_model_hub()]

    def check(status: str) -> SimpleNamespace:
        return SimpleNamespace(
            model_id=None, model_name=NAMED, status=status, response_time_ms=1.0, checked_at=datetime.now(timezone.utc)
        )

    assert await health_after([check("healthy")]) == ["healthy"]
    assert await health_after([check("unhealthy")]) == ["unhealthy"]
    assert await health_after([]) == [None]
    assert row_builds.call_count == 1
