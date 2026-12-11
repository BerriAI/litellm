import pytest

from litellm.proxy.artifacts import limits
from litellm.proxy.artifacts.limits import AUDIENCES, UNLIMITED, Limit, NoSuchTarget, Scope, StoredLimit
from tests.unit.proxy.artifacts.fakes import delete_user, fake_prisma

PAGE = Scope(user_id="owner", team_id="team-a", organization_id="org-1", artifact_id="page-1")


def _set(level: str, target_id: str | None, max_audience: str) -> StoredLimit:
    return StoredLimit(level=level, target_id=target_id, max_audience=max_audience, updated_by=None, updated_at=None)


GATEWAY = _set("gateway", None, "users")
ORGANIZATION = _set("organization", "org-1", "team")
TEAM = _set("team", "team-a", "org")
OWNER = _set("user", "owner", "none")
ARTIFACT = _set("artifact", "page-1", "public")


@pytest.mark.parametrize(
    ("stored", "applies"),
    [
        ((), UNLIMITED),
        ((GATEWAY,), Limit("users", "gateway", None)),
        ((GATEWAY, ORGANIZATION), Limit("team", "organization", "org-1")),
        ((GATEWAY, ORGANIZATION, TEAM), Limit("org", "team", "team-a")),
        ((GATEWAY, ORGANIZATION, TEAM, OWNER), Limit("none", "user", "owner")),
        ((GATEWAY, ORGANIZATION, TEAM, OWNER, ARTIFACT), Limit("public", "artifact", "page-1")),
        ((ARTIFACT, OWNER, TEAM, ORGANIZATION, GATEWAY), Limit("public", "artifact", "page-1")),
        ((_set("gateway", None, "none"), TEAM), Limit("org", "team", "team-a")),
        ((_set("gateway", None, "public"), OWNER), Limit("none", "user", "owner")),
    ],
)
def test_the_most_specific_limit_set_for_a_page_applies_whether_it_widens_or_narrows(stored, applies):
    assert limits.limit_of(PAGE, stored) == applies


@pytest.mark.parametrize(
    "elsewhere",
    [
        _set("organization", "org-2", "none"),
        _set("team", "team-b", "none"),
        _set("user", "mate", "none"),
        _set("artifact", "page-2", "none"),
    ],
)
def test_a_limit_set_for_another_organization_team_user_or_artifact_does_not_apply(elsewhere):
    assert limits.limit_of(PAGE, (GATEWAY, elsewhere)) == Limit("users", "gateway", None)


def test_a_page_with_no_team_or_organization_takes_no_limit_meant_for_one():
    personal = Scope(user_id="owner")
    nowhere = (_set("team", None, "none"), _set("organization", None, "none"), _set("artifact", None, "none"))

    assert limits.limit_of(personal, (*nowhere, GATEWAY)) == Limit("users", "gateway", None)


def test_an_audience_this_version_does_not_know_allows_nothing():
    assert limits.limit_of(PAGE, (_set("team", "team-a", "galaxy"), GATEWAY)) == Limit("none", "team", "team-a")


def test_the_limits_applying_to_a_page_are_listed_most_specific_first():
    stored = (GATEWAY, TEAM, _set("team", "team-b", "none"), ARTIFACT, ORGANIZATION, OWNER)

    assert tuple(limits.limits_applying(PAGE, stored)) == (ARTIFACT, OWNER, TEAM, ORGANIZATION, GATEWAY)


@pytest.mark.parametrize("limit", AUDIENCES)
def test_a_limit_allows_its_own_audience_and_every_narrower_one(limit):
    allowed = [audience for audience in AUDIENCES if Limit(limit).allows(audience)]

    assert allowed == list(AUDIENCES[: AUDIENCES.index(limit) + 1])
    assert AUDIENCES == ("none", "users", "team", "org", "everyone", "public")


@pytest.mark.asyncio
async def test_a_page_belongs_to_its_teams_organization_or_else_to_the_only_one_its_owner_is_in():
    users = {
        "in one": {"orgs": ["org-1"]},
        "in two": {"orgs": ["org-1", "org-2"]},
        "in none": {},
    }
    prisma = fake_prisma(users, team_organizations={"team-a": "org-9"})
    pages = [(user, team) for user in users for team in ("team-a", "team-b", None)]

    organizations = await limits.organizations_of(prisma, pages)

    assert organizations == {
        ("in one", "team-a"): "org-9",
        ("in one", "team-b"): "org-1",
        ("in one", None): "org-1",
        ("in two", "team-a"): "org-9",
        ("in two", "team-b"): None,
        ("in two", None): None,
        ("in none", "team-a"): "org-9",
        ("in none", "team-b"): None,
        ("in none", None): None,
    }
    assert await limits.organizations_of(prisma, []) == {}


@pytest.mark.asyncio
async def test_setting_a_limit_twice_changes_it_and_clearing_it_brings_the_inherited_one_back():
    prisma = fake_prisma(team_organizations={"team-a": "org-1"})
    page = Scope(user_id="owner", team_id="team-a", organization_id="org-1")

    async def applies() -> Limit:
        return limits.limit_of(page, await limits.stored_limits(prisma))

    unset = await applies()
    await limits.set_limit(prisma, "gateway", None, "users", "root")
    inherited = await applies()
    first = await limits.set_limit(prisma, "team", "team-a", "org", "root")
    await limits.set_limit(prisma, "team", "team-b", "none", "root")
    second = await limits.set_limit(prisma, "team", "team-a", "everyone", "admin-2")
    excepted = await applies()
    cleared = await limits.clear_limit(prisma, "team", "team-a")
    again = await limits.clear_limit(prisma, "team", "team-a")

    assert (unset, inherited, excepted, await applies()) == (
        UNLIMITED,
        Limit("users", "gateway", None),
        Limit("everyone", "team", "team-a"),
        Limit("users", "gateway", None),
    )
    assert (first.max_audience, first.updated_by, second.max_audience, second.updated_by) == (
        "org",
        "root",
        "everyone",
        "admin-2",
    )
    assert (cleared, again) == (None, limits.NOT_SET)
    listed, has_more = await limits.list_limits(prisma)
    assert (sorted((limit.level, limit.target_id, limit.max_audience) for limit in listed), has_more) == (
        [("gateway", None, "users"), ("team", "team-b", "none")],
        False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("level", "target_id"),
    [("organization", "no-such-org"), ("team", "no-such-team"), ("user", "nobody"), ("artifact", "no-such-page")],
)
async def test_a_limit_for_something_that_does_not_exist_is_refused_and_stores_nothing(level, target_id):
    prisma = fake_prisma()

    refused = await limits.set_limit(prisma, level, target_id, "public", "root")

    assert refused == NoSuchTarget(level, target_id)
    assert await limits.list_limits(prisma) == ((), False)


@pytest.mark.asyncio
async def test_the_gateway_has_one_limit_and_clearing_it_leaves_every_exception_alone():
    prisma = fake_prisma()
    await limits.set_limit(prisma, "gateway", None, "none", "root")
    await limits.set_limit(prisma, "gateway", None, "users", "root")
    await limits.set_limit(prisma, "user", "owner", "public", "root")

    cleared = await limits.clear_limit(prisma, "gateway", None)

    listed, _ = await limits.list_limits(prisma)
    assert (cleared, [(limit.level, limit.target_id, limit.max_audience) for limit in listed]) == (
        None,
        [("user", "owner", "public")],
    )


@pytest.mark.asyncio
async def test_listing_limits_pages_through_them_the_most_recently_changed_first(monkeypatch):
    monkeypatch.setattr(limits, "MAX_LISTED_LIMITS", 2)
    prisma = fake_prisma()
    for level, target_id in (("gateway", None), ("team", "team-a"), ("team", "team-b"), ("gateway", None)):
        await limits.set_limit(prisma, level, target_id, "users", "root")

    first, more = await limits.list_limits(prisma)
    second, last = await limits.list_limits(prisma, offset=2)
    await limits.clear_limit(prisma, "team", "team-a")
    exactly_one_page, another = await limits.list_limits(prisma)

    assert ([limit.target_id for limit in first], more) == ([None, "team-b"], True)
    assert ([limit.target_id for limit in second], last) == (["team-a"], False)
    assert ([limit.target_id for limit in exactly_one_page], another) == ([None, "team-b"], False)


@pytest.mark.asyncio
async def test_no_more_limits_than_the_cap_are_kept_and_one_already_set_can_still_be_changed(monkeypatch):
    monkeypatch.setattr(limits, "MAX_SHARING_LIMITS", 2)
    prisma = fake_prisma()
    await limits.set_limit(prisma, "gateway", None, "users", "root")
    await limits.set_limit(prisma, "team", "team-a", "org", "root")

    one_too_many = await limits.set_limit(prisma, "team", "team-b", "org", "root")
    changed = await limits.set_limit(prisma, "team", "team-a", "none", "root")

    listed, _ = await limits.list_limits(prisma)
    assert (one_too_many, changed.max_audience) == (limits.TOO_MANY_LIMITS, "none")
    assert [(limit.level, limit.target_id, limit.max_audience) for limit in listed] == [
        ("team", "team-a", "none"),
        ("gateway", None, "users"),
    ]


@pytest.mark.asyncio
async def test_two_admins_saving_at_the_same_moment_both_keep_their_limit():
    prisma = fake_prisma()
    await limits.set_limit(prisma, "gateway", None, "users", "root")

    async def the_other_admin_saves() -> None:
        await limits.set_limit(prisma, "team", "team-b", "none", "admin-2")

    prisma.db.litellm_config.before_save = the_other_admin_saves
    saved = await limits.set_limit(prisma, "team", "team-a", "org", "root")

    listed, _ = await limits.list_limits(prisma)
    assert (saved.target_id, sorted((limit.level, limit.target_id, limit.max_audience) for limit in listed)) == (
        "team-a",
        [("gateway", None, "users"), ("team", "team-a", "org"), ("team", "team-b", "none")],
    )


@pytest.mark.asyncio
async def test_a_save_that_keeps_losing_to_other_saves_gives_up_and_says_so():
    prisma = fake_prisma()
    config = prisma.db.litellm_config

    async def another_save_lands_first() -> None:
        config.before_save = another_save_lands_first
        revision = config.rows.get("artifact_sharing_limits", {"revision": 0})["revision"]
        config.rows["artifact_sharing_limits"] = {"revision": revision + 1, "limits": []}

    config.before_save = another_save_lands_first
    unsaved = await limits.set_limit(prisma, "gateway", None, "users", "root")

    assert (unsaved, await limits.list_limits(prisma)) == (limits.SAVED_MEANWHILE, ((), False))


@pytest.mark.asyncio
async def test_a_limit_outlives_the_user_it_was_set_for_and_can_still_be_removed():
    prisma = fake_prisma()
    await limits.set_limit(prisma, "user", "mate", "none", "root")
    delete_user(prisma, "mate")

    still_listed, _ = await limits.list_limits(prisma)
    removed = await limits.clear_limit(prisma, "user", "mate")

    assert ([(limit.level, limit.target_id) for limit in still_listed], removed) == ([("user", "mate")], None)
    assert await limits.list_limits(prisma) == ((), False)


@pytest.mark.asyncio
async def test_a_user_is_in_the_organizations_they_are_a_member_of():
    prisma = fake_prisma({"in two": {"orgs": ["org-1", "org-2"]}, "in none": {}})

    assert [await limits.organization_ids_of(prisma, user) for user in ("in two", "in none", "nobody")] == [
        frozenset({"org-1", "org-2"}),
        frozenset(),
        frozenset(),
    ]
