import asyncio
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import product
from types import SimpleNamespace
from typing import Final

import pytest
from pydantic import ValidationError

from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.artifacts import service
from litellm.proxy.artifacts.service import (
    Artifact,
    ArtifactSettings,
    ArtifactSharingUpdate,
    PublishRequest,
    Refused,
    Sharing,
    Viewer,
    load_artifact_settings,
)
from tests.unit.llms.base_llm.files.fake_s3 import fake_s3
from tests.unit.proxy.artifacts.fakes import (
    UPDATED_AT,
    USERS,
    db_settings,
    delete_user,
    fake_prisma,
    matches,
    published_minutes_apart,
    s3_settings,
    stored_pages,
)

OWNER = Viewer(user_id="owner", team_ids=frozenset({"team-a", "team-b"}), key_team_id="team-a")
TEAMMATE = Viewer(user_id="mate", team_ids=frozenset({"team-a"}))
OUTSIDER = Viewer(user_id="out")
OWNER_WITHOUT_A_TEAM = Viewer(user_id="owner")
GUEST = Viewer(user_id="guest")
ADMIN = Viewer(user_id="root", is_admin=True)
EVERY_VIEWER = (OWNER, TEAMMATE, OUTSIDER, GUEST, ADMIN, None)

OPEN = Sharing(public_links=False, everyone=True)
PUBLIC_LINKS = Sharing(public_links=True, everyone=True)
ORGANIZATIONS_KEPT_APART = Sharing(public_links=False, everyone=False)


async def _try_publish(
    prisma: SimpleNamespace, viewer: Viewer = OWNER, config: ArtifactSettings | None = None, **fields: object
) -> Artifact | Refused:
    request = PublishRequest.model_validate({"html": "<p>v1</p>", "title": "Report", **fields})
    return await service.publish(prisma, config or db_settings(), viewer, request)


async def _publish(
    prisma: SimpleNamespace, viewer: Viewer = OWNER, config: ArtifactSettings | None = None, **fields: object
) -> Artifact:
    published = await _try_publish(prisma, viewer, config, **fields)
    assert not isinstance(published, Refused), published.reason
    return published


def _refusal(result: object) -> str:
    assert isinstance(result, Refused), f"was not refused: {result}"
    return result.reason


async def _page(
    prisma: SimpleNamespace, viewer: Viewer | None, artifact_id: str, config: ArtifactSettings | None = None
) -> str | None:
    opened = await service.opened(prisma, config or db_settings(), viewer, artifact_id)
    return None if opened is None else opened.html


async def _visible(prisma: SimpleNamespace, viewer: Viewer, offset: int = 0) -> service.ArtifactPage:
    sharing = await service.sharing_for(prisma, db_settings())
    return await service.list_visible(prisma, viewer, sharing, offset=offset)


async def _titles(prisma: SimpleNamespace, viewer: Viewer) -> list[str]:
    return sorted(a.title for a in (await _visible(prisma, viewer)).artifacts)


def _keep_organizations_apart(prisma: SimpleNamespace) -> None:
    prisma.db.litellm_uisettings.ui_settings = {"scope_user_search_to_org": True}


def _row(visibility: str, invited: tuple[str, ...] = (), team_id: str | None = "team-a") -> SimpleNamespace:
    return SimpleNamespace(
        artifact_id="a",
        user_id="owner",
        team_id=team_id,
        visibility=visibility,
        shares=[SimpleNamespace(user_id=user_id) for user_id in invited],
    )


EVERY_ROW = tuple(
    _row(visibility, invited, team_id)
    for visibility, invited, team_id in product(
        ("private", "team", "everyone", "public", "unknown"), ((), ("guest",)), ("team-a", "team-c", None)
    )
)


@pytest.mark.asyncio
async def test_publish_stores_the_page_and_takes_owner_and_team_from_the_caller():
    prisma = fake_prisma()

    published = await _publish(prisma, title="  Q4 report  ")

    assert published.updated_at is not None
    revision = datetime.fromisoformat(published.updated_at)
    assert vars(prisma.db.litellm_artifacttable.rows[published.artifact_id]) == {
        "artifact_id": published.artifact_id,
        "user_id": "owner",
        "team_id": "team-a",
        "title": "Q4 report",
        "visibility": "private",
        "storage_url": None,
        "updated_at": revision,
        "shares": [],
        "pages": [SimpleNamespace(html="<p>v1</p>")],
    }
    assert published == Artifact(
        artifact_id=published.artifact_id,
        title="Q4 report",
        visibility="private",
        owner_user_id="owner",
        owner_user_email="owner@example.com",
        team_id="team-a",
        shared_with=(),
        updated_at=revision.isoformat(),
        can_edit=True,
    )


@pytest.mark.asyncio
async def test_republishing_replaces_the_page_under_the_same_id_and_leaves_the_sharing_alone():
    prisma = fake_prisma()
    first = await _publish(prisma, visibility="team", share_with=["guest"])

    second = await _publish(prisma, artifact_id=first.artifact_id, html="<p>v2</p>", title="Report v2")

    assert (second.artifact_id, second.title, second.visibility) == (first.artifact_id, "Report v2", "team")
    assert [invited.user_id for invited in second.shared_with] == ["guest"]
    assert await _page(prisma, OWNER, first.artifact_id) == "<p>v2</p>"
    assert (len(prisma.db.litellm_artifacttable.rows), stored_pages(prisma)) == (1, ["<p>v2</p>"])


@pytest.mark.asyncio
async def test_only_an_allowed_open_reads_the_page():
    """A page can be 3 MB and a listing holds 100 artifacts, so nothing but opening one may load the page, and a
    request that is refused, signed in or not, must not load it either."""
    prisma = fake_prisma()
    table = prisma.db.litellm_artifacttable
    published = await _publish(prisma, visibility="team")

    await _visible(prisma, TEAMMATE)
    await service.list_own(prisma, OWNER)
    await service.update_sharing(prisma, db_settings(), OWNER, published.artifact_id, ArtifactSharingUpdate())
    await _publish(prisma, artifact_id=published.artifact_id, html="<p>v2</p>")
    refused = (await _page(prisma, OUTSIDER, published.artifact_id), await _page(prisma, None, published.artifact_id))
    before_opening = table.page_reads
    opened = await _page(prisma, TEAMMATE, published.artifact_id)
    await service.delete(prisma, db_settings(), OWNER, published.artifact_id)

    assert (refused, before_opening, opened, table.page_reads) == ((None, None), 0, "<p>v2</p>", 1)


@pytest.mark.asyncio
async def test_a_page_made_private_between_the_access_check_and_its_read_is_not_returned():
    """The page is read after the check so a refused request never loads it. The row that comes back with the
    page is checked again, or a visitor let in a moment earlier would be handed the newer, private page."""
    prisma = fake_prisma()
    table = prisma.db.litellm_artifacttable
    published = await _publish(prisma, visibility="everyone")

    def the_owner_takes_it_back() -> None:
        table.rows[published.artifact_id].visibility = "private"

    table.before_page_read = the_owner_takes_it_back

    assert await _page(prisma, OUTSIDER, published.artifact_id) is None
    assert await _page(prisma, OWNER, published.artifact_id) == "<p>v1</p>"


@pytest.mark.asyncio
async def test_a_page_moved_to_the_bucket_between_the_access_check_and_its_read_still_opens(monkeypatch):
    prisma = fake_prisma()
    table = prisma.db.litellm_artifacttable
    published = await _publish(prisma)
    with fake_s3(monkeypatch) as objects:
        objects["pages/artifacts/moved.html"] = b"<p>moved</p>"

        def a_republish_moves_it() -> None:
            row = table.rows[published.artifact_id]
            row.pages, row.storage_url = [], "s3://pages/artifacts/moved.html"

        table.before_page_read = a_republish_moves_it

        assert await _page(prisma, OWNER, published.artifact_id, s3_settings()) == "<p>moved</p>"


@pytest.mark.asyncio
@pytest.mark.parametrize("artifact_id", ["a\x00b", "x\nforged log line", "", "A" * 5000, "../../etc/passwd"])
async def test_an_id_the_gateway_could_not_have_issued_is_not_found_and_never_reaches_the_database(artifact_id):
    prisma = fake_prisma()
    await _publish(prisma)
    untouched = ArtifactSharingUpdate()

    assert await service.opened(prisma, db_settings(), OWNER, artifact_id) is None
    assert await service.delete(prisma, db_settings(), ADMIN, artifact_id) == service.NOT_FOUND
    assert await service.update_sharing(prisma, db_settings(), ADMIN, artifact_id, untouched) == service.NOT_FOUND
    assert await _try_publish(prisma, ADMIN, artifact_id=artifact_id) == service.NOT_FOUND
    assert prisma.db.litellm_artifacttable.lookups == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("viewer", [TEAMMATE, OUTSIDER, GUEST])
async def test_nobody_but_the_owner_or_an_admin_can_replace_share_or_delete_and_all_are_told_it_does_not_exist(viewer):
    prisma = fake_prisma()
    published = await _publish(prisma, visibility="team", share_with=["guest"])

    replaced = await _try_publish(prisma, viewer, artifact_id=published.artifact_id, html="<p>theirs</p>")
    shared = await service.update_sharing(
        prisma, db_settings(), viewer, published.artifact_id, ArtifactSharingUpdate(visibility="everyone")
    )
    deleted = await service.delete(prisma, db_settings(), viewer, published.artifact_id)
    missing = await service.delete(prisma, db_settings(), viewer, "no-such-artifact")

    assert (_refusal(replaced), _refusal(shared), _refusal(deleted), _refusal(missing)) == ("Artifact not found",) * 4
    assert await _page(prisma, OWNER, published.artifact_id) == "<p>v1</p>"


@pytest.mark.asyncio
async def test_a_proxy_admin_can_share_and_delete_someone_elses_artifact():
    prisma = fake_prisma()
    published = await _publish(prisma)

    shared = await service.update_sharing(
        prisma, db_settings(), ADMIN, published.artifact_id, ArtifactSharingUpdate(visibility="everyone")
    )
    opened_by_outsider = await _page(prisma, OUTSIDER, published.artifact_id)
    deleted = await service.delete(prisma, db_settings(), ADMIN, published.artifact_id)

    assert (shared.visibility, opened_by_outsider, deleted) == ("everyone", "<p>v1</p>", None)
    assert prisma.db.litellm_artifacttable.rows == {}


@pytest.mark.parametrize(
    ("visibility", "sharing", "who_can_open"),
    [
        ("private", OPEN, {"owner", "root"}),
        ("team", OPEN, {"owner", "root", "mate"}),
        ("everyone", OPEN, {"owner", "root", "mate", "out", "guest"}),
        ("everyone", ORGANIZATIONS_KEPT_APART, {"owner", "root"}),
        ("public", OPEN, {"owner", "root"}),
        ("public", PUBLIC_LINKS, {"owner", "root", "mate", "out", "guest", None}),
        ("unknown", PUBLIC_LINKS, {"owner", "root"}),
    ],
)
def test_who_can_open_an_artifact_at_each_visibility(visibility, sharing, who_can_open):
    opened_by = {
        viewer.user_id if viewer else None
        for viewer in EVERY_VIEWER
        if service.can_view(_row(visibility), viewer, sharing)
    }

    assert opened_by == who_can_open


def test_an_invite_opens_a_private_artifact_for_the_invited_user_only():
    invited_guest = _row("private", invited=("guest",))

    assert [service.can_view(invited_guest, viewer, OPEN) for viewer in (GUEST, OUTSIDER, TEAMMATE, None)] == [
        True,
        False,
        False,
        False,
    ]


def test_a_team_artifact_that_lost_its_team_opens_for_nobody_but_its_owner_and_admins():
    orphaned = _row("team", team_id=None)

    assert [service.can_view(orphaned, viewer, OPEN) for viewer in (OWNER, ADMIN, TEAMMATE, Viewer(user_id="x"))] == [
        True,
        True,
        False,
        False,
    ]


@pytest.mark.parametrize("sharing", [OPEN, PUBLIC_LINKS, ORGANIZATIONS_KEPT_APART])
@pytest.mark.parametrize("viewer", [OWNER, TEAMMATE, OUTSIDER, GUEST])
def test_the_listing_holds_exactly_what_the_viewer_can_open_apart_from_link_only_public_pages(viewer, sharing):
    listed = [matches(row, service._listed_for(viewer, sharing)) for row in EVERY_ROW]
    opens_without_a_public_link = [
        service.can_view(row, viewer, Sharing(public_links=False, everyone=sharing.everyone)) for row in EVERY_ROW
    ]

    assert listed == opens_without_a_public_link


@pytest.mark.asyncio
async def test_listing_shows_own_and_shared_artifacts_and_the_tools_can_ask_for_own_only():
    prisma = fake_prisma()
    await _publish(prisma, title="mine")
    await _publish(prisma, TEAMMATE, title="from a teammate", visibility="everyone")
    await _publish(prisma, TEAMMATE, title="not shared")

    assert await _titles(prisma, OWNER) == ["from a teammate", "mine"]
    assert [a.title for a in (await service.list_own(prisma, OWNER)).artifacts] == ["mine"]
    assert await _titles(prisma, ADMIN) == ["from a teammate", "mine", "not shared"]


@pytest.mark.asyncio
async def test_listing_pages_through_more_artifacts_than_one_page_holds(monkeypatch):
    monkeypatch.setattr(service, "MAX_LISTED_ARTIFACTS", 2)
    prisma = fake_prisma()
    published_minutes_apart(prisma, *[(await _publish(prisma, title=title)).artifact_id for title in ("a", "b", "c")])

    first = await _visible(prisma, OWNER)
    second = await _visible(prisma, OWNER, offset=2)

    assert ([a.title for a in first.artifacts], first.has_more) == (["c", "b"], True)
    assert ([a.title for a in second.artifacts], second.has_more) == (["a"], False)


async def _shared_titles(prisma: SimpleNamespace, viewer: Viewer, sharing: Sharing = OPEN, **filters: str) -> list[str]:
    return sorted(a.title for a in (await service.list_shared(prisma, viewer, sharing, **filters)).artifacts)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("viewer", "sharing", "found"),
    [
        (OWNER, OPEN, ["mate to team"]),
        (TEAMMATE, OPEN, ["owner to everyone", "owner to team"]),
        (GUEST, OPEN, ["owner invites guest", "owner to everyone"]),
        (OUTSIDER, OPEN, ["owner to everyone"]),
        (OUTSIDER, PUBLIC_LINKS, ["owner to everyone"]),
        (TEAMMATE, ORGANIZATIONS_KEPT_APART, ["owner to team"]),
        (GUEST, ORGANIZATIONS_KEPT_APART, ["owner invites guest"]),
        (OUTSIDER, ORGANIZATIONS_KEPT_APART, []),
    ],
)
async def test_the_shared_search_finds_what_others_let_the_viewer_open_and_never_a_link_only_or_own_page(
    viewer, sharing, found
):
    prisma = fake_prisma()
    with_public_links = db_settings(allow_public_links=True)
    await _publish(prisma, title="owner private")
    await _publish(prisma, title="owner invites guest", share_with=["guest"])
    await _publish(prisma, title="owner to team", visibility="team")
    await _publish(prisma, title="owner to everyone", visibility="everyone")
    await _publish(prisma, config=with_public_links, title="owner public by link", visibility="public")
    await _publish(prisma, replace(TEAMMATE, key_team_id="team-a"), title="mate to team", visibility="team")
    await _publish(prisma, OUTSIDER, title="outsider private")
    await _publish(prisma, GUEST, title="guest private")

    assert await _shared_titles(prisma, viewer, sharing) == found


@pytest.mark.asyncio
async def test_the_shared_search_narrows_by_title_and_by_part_of_the_owners_email_or_id():
    prisma = fake_prisma({**USERS, "u_1": {"user_email": "Mike.Chen@Example.com"}, "ux1": {"user_email": None}})
    mike, no_email = Viewer(user_id="u_1"), Viewer(user_id="ux1")
    await _publish(prisma, mike, title="Q4 Revenue Dashboard", visibility="everyone")
    await _publish(prisma, mike, title="Hiring plan", visibility="everyone")
    await _publish(prisma, no_email, title="Q4 notes", visibility="everyone")
    await _publish(prisma, TEAMMATE, title="Q4 revenue draft, not shared")

    assert {
        "title": await _shared_titles(prisma, OUTSIDER, title="q4 rev"),
        "email": await _shared_titles(prisma, OUTSIDER, owner="mike.chen"),
        "id": await _shared_titles(prisma, OUTSIDER, owner="UX1"),
        "an underscore in an id is not a wildcard": await _shared_titles(prisma, OUTSIDER, owner="u_1"),
        "a percent sign is not a wildcard": await _shared_titles(prisma, OUTSIDER, title="%"),
        "both": await _shared_titles(prisma, OUTSIDER, title="q4", owner="chen"),
        "an owner whose pages the viewer cannot open": await _shared_titles(prisma, OUTSIDER, owner="mate"),
    } == {
        "title": ["Q4 Revenue Dashboard"],
        "email": ["Hiring plan", "Q4 Revenue Dashboard"],
        "id": ["Q4 notes"],
        "an underscore in an id is not a wildcard": ["Hiring plan", "Q4 Revenue Dashboard"],
        "a percent sign is not a wildcard": [],
        "both": ["Q4 Revenue Dashboard"],
        "an owner whose pages the viewer cannot open": [],
    }


@pytest.mark.asyncio
async def test_a_shared_page_names_its_owner_and_never_its_team_or_who_else_it_was_shared_with():
    prisma = fake_prisma({**USERS, "no-email": {}})
    published = await _publish(prisma, visibility="team", share_with=["guest", "mate"])
    unnamed = await _publish(prisma, Viewer(user_id="no-email"), title="Unsigned", share_with=["guest"])
    published_minutes_apart(prisma, published.artifact_id, unnamed.artifact_id)

    assert (await service.list_shared(prisma, GUEST, OPEN)).artifacts == (
        Artifact(
            artifact_id=unnamed.artifact_id,
            title="Unsigned",
            visibility="private",
            owner_user_id="no-email",
            owner_user_email=None,
            team_id=None,
            shared_with=(),
            updated_at=(UPDATED_AT + timedelta(minutes=1)).isoformat(),
            can_edit=False,
        ),
        Artifact(
            artifact_id=published.artifact_id,
            title="Report",
            visibility="team",
            owner_user_id="owner",
            owner_user_email="owner@example.com",
            team_id=None,
            shared_with=(),
            updated_at=UPDATED_AT.isoformat(),
            can_edit=False,
        ),
    )


@pytest.mark.asyncio
async def test_a_page_leaves_the_shared_search_only_when_the_viewers_last_grant_is_removed():
    prisma = fake_prisma()
    published = await _publish(prisma, visibility="team", share_with=["mate"])

    async def after(**change: object) -> list[str]:
        await service.update_sharing(
            prisma, db_settings(), OWNER, published.artifact_id, ArtifactSharingUpdate.model_validate(change)
        )
        return await _shared_titles(prisma, TEAMMATE)

    assert [await after(share_with=()), await after(visibility="private"), await after(share_with=("mate",))] == [
        ["Report"],
        [],
        ["Report"],
    ]


@pytest.mark.asyncio
async def test_a_deleted_owners_pages_leave_the_shared_search():
    prisma = fake_prisma()
    await _publish(prisma, visibility="everyone")

    delete_user(prisma, "owner")

    assert await _shared_titles(prisma, OUTSIDER) == []


@pytest.mark.asyncio
async def test_the_shared_search_pages_through_results_and_own_pages_do_not_shift_the_offset(monkeypatch):
    monkeypatch.setattr(service, "MAX_LISTED_ARTIFACTS", 2)
    prisma = fake_prisma()
    in_order = (("a", TEAMMATE), ("mine", OWNER), ("b", TEAMMATE), ("c", TEAMMATE))
    published = [await _publish(prisma, viewer, title=title, visibility="everyone") for title, viewer in in_order]
    published_minutes_apart(prisma, *[artifact.artifact_id for artifact in published])

    first = await service.list_shared(prisma, OWNER, OPEN)
    second = await service.list_shared(prisma, OWNER, OPEN, offset=2)
    past_the_end = await service.list_shared(prisma, OWNER, OPEN, offset=10)

    assert [([a.title for a in page.artifacts], page.has_more) for page in (first, second, past_the_end)] == [
        (["c", "b"], True),
        (["a"], False),
        ([], False),
    ]


@pytest.mark.asyncio
async def test_invites_are_replaced_as_a_whole_and_never_include_the_owner_or_a_repeat():
    prisma = fake_prisma()
    published = await _publish(prisma, share_with=["guest", "owner", "guest"])

    replaced = await service.update_sharing(
        prisma, db_settings(), OWNER, published.artifact_id, ArtifactSharingUpdate(share_with=("mate",))
    )
    cleared = await service.update_sharing(
        prisma, db_settings(), OWNER, published.artifact_id, ArtifactSharingUpdate(share_with=())
    )

    assert [invited.user_id for invited in published.shared_with] == ["guest"]
    assert [(invited.user_id, invited.user_email) for invited in replaced.shared_with] == [("mate", "mate@example.com")]
    assert (cleared.shared_with, await _page(prisma, TEAMMATE, published.artifact_id)) == ((), None)


@pytest.mark.asyncio
async def test_only_someone_who_can_change_the_sharing_sees_the_team_and_who_was_invited():
    prisma = fake_prisma()
    published = await _publish(prisma, share_with=["guest", "mate"])

    as_guest = await service.opened(prisma, db_settings(), GUEST, published.artifact_id)
    as_admin = await service.opened(prisma, db_settings(), ADMIN, published.artifact_id)

    assert (as_guest.shared_with, as_guest.team_id, as_guest.can_edit) == ((), None, False)
    assert ([invited.user_id for invited in as_admin.shared_with], as_admin.team_id, as_admin.can_edit) == (
        ["guest", "mate"],
        "team-a",
        True,
    )


@pytest.mark.asyncio
async def test_an_invite_for_a_user_who_does_not_exist_is_refused_and_nothing_is_stored():
    prisma = fake_prisma()

    refused = await _try_publish(prisma, share_with=["guest", "nobody"])

    assert "gateway users you can invite" in _refusal(refused)
    assert "nobody" not in _refusal(refused)
    assert prisma.db.litellm_artifacttable.rows == {}


@pytest.mark.asyncio
async def test_where_organizations_are_kept_apart_an_invite_outside_the_inviters_own_reads_like_an_unknown_user():
    users = {"owner": {"orgs": ["org-1"]}, "peer": {"orgs": ["org-1"]}, "stranger": {"orgs": ["org-2"]}, "root": {}}
    prisma = fake_prisma(users)
    _keep_organizations_apart(prisma)

    outside = _refusal(await _try_publish(prisma, share_with=["stranger"]))
    unknown = _refusal(await _try_publish(prisma, share_with=["nobody"]))
    inside = await _publish(prisma, share_with=["peer"])
    by_admin = await _publish(prisma, ADMIN, share_with=["stranger"])

    assert outside == unknown
    assert [invited.user_id for invited in inside.shared_with] == ["peer"]
    assert [invited.user_id for invited in by_admin.shared_with] == ["stranger"]


@pytest.mark.asyncio
async def test_where_organizations_are_kept_apart_nobody_can_share_with_everyone_and_such_pages_close():
    prisma = fake_prisma()
    shared_before = await _publish(prisma, visibility="everyone")
    opened_before = await _page(prisma, OUTSIDER, shared_before.artifact_id)
    _keep_organizations_apart(prisma)

    new = await _try_publish(prisma, visibility="everyone")
    by_admin = await _try_publish(prisma, ADMIN, visibility="everyone")
    saved_unchanged = await service.update_sharing(
        prisma,
        db_settings(),
        OWNER,
        shared_before.artifact_id,
        ArtifactSharingUpdate(visibility="everyone", share_with=()),
    )

    assert "cannot be shared with every signed-in user" in _refusal(new)
    assert _refusal(by_admin) == _refusal(new)
    assert not isinstance(saved_unchanged, Refused), "saving the dialog with the visibility unchanged must work"
    assert (opened_before, await _page(prisma, OUTSIDER, shared_before.artifact_id)) == ("<p>v1</p>", None)
    assert await _titles(prisma, OUTSIDER) == []


@pytest.mark.asyncio
async def test_public_and_team_sharing_are_refused_when_the_gateway_or_the_key_cannot_back_them():
    prisma = fake_prisma()
    with_no_team = Viewer(user_id="owner")

    public = await _try_publish(prisma, visibility="public")
    team = await _try_publish(prisma, with_no_team, visibility="team")
    allowed = await _publish(prisma, config=db_settings(allow_public_links=True), visibility="public")

    assert _refusal(public) == "Public links are disabled on this gateway"
    assert _refusal(team) == "Team sharing needs an artifact published with a key that belongs to a team"
    assert await _page(prisma, None, allowed.artifact_id, db_settings(allow_public_links=True)) == "<p>v1</p>"
    assert await _page(prisma, None, allowed.artifact_id) is None


@pytest.mark.asyncio
async def test_team_sharing_follows_the_team_an_artifact_was_published_in_not_the_key_that_updates_it():
    prisma = fake_prisma()
    personal_key = replace(OWNER, key_team_id=None)
    in_team = await _publish(prisma)
    personal = await _publish(prisma, personal_key)

    by_personal_key = await _try_publish(prisma, personal_key, artifact_id=in_team.artifact_id, visibility="team")
    by_team_key = await _try_publish(prisma, OWNER, artifact_id=personal.artifact_id, visibility="team")

    assert (by_personal_key.visibility, by_personal_key.team_id) == ("team", "team-a")
    assert "Team sharing needs" in _refusal(by_team_key)


@pytest.mark.asyncio
async def test_the_limit_counts_a_users_artifacts_and_an_update_never_counts_against_it():
    prisma = fake_prisma()
    limited = db_settings(max_artifacts_per_user=2)
    first = await _publish(prisma, config=limited)
    await _publish(prisma, config=limited)

    third = await _try_publish(prisma, config=limited)
    update = await _try_publish(prisma, config=limited, artifact_id=first.artifact_id, html="<p>v2</p>")
    by_someone_else = await _try_publish(prisma, TEAMMATE, config=limited)

    assert "You already have 2 artifacts" in _refusal(third)
    assert not isinstance(update, Refused) and not isinstance(by_someone_else, Refused)


@pytest.mark.parametrize(
    "fields",
    [
        {"html": "x" * (service.MAX_ARTIFACT_BYTES + 1)},
        {"html": "é" * (service.MAX_ARTIFACT_BYTES // 2 + 1)},
        {"html": "<p>a\x00b</p>"},
        {"html": ""},
        {"title": ""},
        {"title": "t" * 201},
        {"share_with": ["u"] * 101},
        {"visibility": "org"},
        {"owner_user_id": "root"},
    ],
)
def test_a_publish_request_that_cannot_be_stored_as_asked_does_not_validate(fields):
    with pytest.raises(ValidationError):
        PublishRequest.model_validate({"html": "<p>v1</p>", "title": "Report", **fields})


@pytest.mark.asyncio
async def test_a_key_whose_user_has_no_row_cannot_publish():
    prisma = fake_prisma()
    viewer = await service.viewer_for(prisma, UserAPIKeyAuth(user_id="never-created"))

    refused = await _try_publish(prisma, viewer)

    assert (viewer.has_user_row, _refusal(refused)) == (False, "Artifacts need a key that belongs to a gateway user")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "viewer"),
    [
        (
            UserAPIKeyAuth(user_id="owner", team_id="team-b"),
            Viewer("owner", False, frozenset({"team-a", "team-b"}), "team-b", user_email="owner@example.com"),
        ),
        (
            UserAPIKeyAuth(user_id="owner", team_id="litellm-dashboard"),
            Viewer("owner", False, frozenset({"team-a", "team-b"}), user_email="owner@example.com"),
        ),
        (
            UserAPIKeyAuth(user_id="out", user_role=LitellmUserRoles.PROXY_ADMIN),
            Viewer("out", True, user_email="out@example.com"),
        ),
        (UserAPIKeyAuth(team_id="team-a"), None),
    ],
)
async def test_the_viewer_is_the_keys_user_with_that_users_teams_and_the_keys_own_team(key, viewer):
    assert await service.viewer_for(fake_prisma(), key) == viewer


@pytest.mark.asyncio
async def test_a_user_deleted_between_the_checks_and_the_write_is_refused_by_the_foreign_keys():
    """A row cannot name a user who is gone, so a deleted user's id keeps no access."""
    prisma = fake_prisma()
    table = prisma.db.litellm_artifacttable
    published = await _publish(prisma)

    async def the_guest_is_deleted() -> None:
        delete_user(prisma, "guest")

    table.before_write = the_guest_is_deleted
    new_with_invite = await _try_publish(prisma, share_with=["guest"])
    prisma.users["guest"] = {}
    table.before_write = the_guest_is_deleted
    invite_added = await service.update_sharing(
        prisma, db_settings(), OWNER, published.artifact_id, ArtifactSharingUpdate(share_with=("guest",))
    )

    assert ("no longer exists" in _refusal(new_with_invite), "no longer exists" in _refusal(invite_added)) == (
        True,
        True,
    )
    assert [(row.artifact_id, row.shares) for row in table.rows.values()] == [(published.artifact_id, [])]


@pytest.mark.asyncio
async def test_a_publish_that_lands_between_the_limit_check_and_the_write_still_counts_against_the_limit():
    """Publishes sent at the same moment all pass the first check. The count taken once the owner's row is locked
    is the one that holds, so a burst cannot pass the limit together."""
    prisma = fake_prisma()
    limited = db_settings(max_artifacts_per_user=1)

    async def another_publish_lands() -> None:
        await _publish(prisma, config=limited, title="landed first")

    prisma.db.litellm_artifacttable.before_write = another_publish_lands
    refused = await _try_publish(prisma, config=limited, title="landed second")

    assert "You already have 1 artifacts" in _refusal(refused)
    assert [row.title for row in prisma.db.litellm_artifacttable.rows.values()] == ["landed first"]


@pytest.mark.asyncio
async def test_with_s3_the_page_goes_to_the_bucket_and_the_row_only_names_it(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        published = await _publish(prisma, config=s3_settings())
        row = prisma.db.litellm_artifacttable.rows[published.artifact_id]
        ((key, stored),) = objects.items()

        assert (row.pages, row.storage_url, stored) == ([], f"s3://{key}", b"<p>v1</p>")
        assert key.startswith(f"pages/artifacts/{published.artifact_id}/")
        assert await _page(prisma, OWNER, published.artifact_id, s3_settings()) == "<p>v1</p>"


@pytest.mark.asyncio
@pytest.mark.parametrize(("visibility", "expected"), [("team", "<p>replacement</p>"), ("private", None)])
async def test_opening_an_object_replaced_during_download_checks_access_to_the_new_revision(
    monkeypatch, visibility, expected
):
    prisma = fake_prisma()
    settings = s3_settings()
    with fake_s3(monkeypatch) as objects:
        published = await _publish(prisma, config=settings, visibility="team")
        row = prisma.db.litellm_artifacttable.rows[published.artifact_id]

        def replace_object() -> None:
            del objects[row.storage_url.removeprefix("s3://")]
            objects["pages/replacement.html"] = b"<p>replacement</p>"
            row.storage_url = "s3://pages/replacement.html"
            row.visibility = visibility

        objects.before_download = replace_object

        assert await _page(prisma, TEAMMATE, published.artifact_id, settings) == expected


@pytest.mark.asyncio
async def test_with_s3_a_replaced_or_deleted_page_is_removed_from_the_bucket(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        published = await _publish(prisma, config=s3_settings())
        await _publish(prisma, config=s3_settings(), artifact_id=published.artifact_id, html="<p>v2</p>")
        after_replacing = list(objects.values())
        await service.delete(prisma, s3_settings(), OWNER, published.artifact_id)

        assert (after_replacing, objects) == ([b"<p>v2</p>"], {})


@pytest.mark.asyncio
async def test_two_updates_of_one_artifact_at_the_same_moment_leave_one_page_in_the_bucket(monkeypatch):
    """Each update deletes the object it replaced, as read once the row is locked. Deleting the one it saw
    before its upload instead left the other update's page behind."""
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        published = await _publish(prisma, config=s3_settings())

        async def the_other_update_lands() -> None:
            await _publish(prisma, config=s3_settings(), artifact_id=published.artifact_id, html="<p>theirs</p>")

        prisma.db.litellm_artifacttable.before_write = the_other_update_lands
        refused = await _try_publish(
            prisma, config=s3_settings(), artifact_id=published.artifact_id, html="<p>ours</p>"
        )

        assert refused == service.STALE_ARTIFACT
        assert list(objects.values()) == [b"<p>theirs</p>"]
        assert await _page(prisma, OWNER, published.artifact_id, s3_settings()) == "<p>theirs</p>"


@pytest.mark.asyncio
async def test_a_write_the_database_refuses_takes_its_uploaded_page_back_out_of_the_bucket(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        prisma.db.litellm_artifacttable.fail_next_write = True

        with pytest.raises(RuntimeError, match="database unavailable"):
            await _publish(prisma, config=s3_settings())

        assert (objects, prisma.db.litellm_artifacttable.rows) == ({}, {})


@pytest.mark.asyncio
async def test_a_write_that_committed_before_its_answer_was_lost_keeps_the_page_its_row_names(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        prisma.db.litellm_artifacttable.lose_next_answer = True

        with pytest.raises(RuntimeError, match="connection lost"):
            await _publish(prisma, config=s3_settings())
        (row,) = prisma.db.litellm_artifacttable.rows.values()

        assert list(objects.values()) == [b"<p>v1</p>"]
        assert await _page(prisma, OWNER, row.artifact_id, s3_settings()) == "<p>v1</p>"


@pytest.mark.asyncio
async def test_a_publish_refused_at_the_limit_uploads_nothing(monkeypatch):
    prisma = fake_prisma()
    limited = s3_settings(max_artifacts_per_user=1)
    with fake_s3(monkeypatch) as objects:
        await _publish(prisma, config=limited)

        refused = await _try_publish(prisma, config=limited, html="<p>" + "x" * 1000 + "</p>")

        assert ("You already have 1 artifacts" in _refusal(refused), objects.uploads) == (True, 1)


@pytest.mark.asyncio
async def test_a_page_stored_as_opaque_bytes_so_a_bucket_opened_to_the_web_would_not_render_it(monkeypatch):
    with fake_s3(monkeypatch) as objects:
        await _publish(fake_prisma(), config=s3_settings())

    assert list(objects.content_types.values()) == ["application/octet-stream"]


@pytest.mark.asyncio
async def test_a_storage_failure_refuses_the_publish_without_naming_the_bucket_and_stores_no_row(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        objects.failing = True
        refused = _refusal(await _try_publish(prisma, config=s3_settings()))

    assert refused == "The page could not be stored. Ask the gateway admin to check artifact storage."
    assert prisma.db.litellm_artifacttable.rows == {}


@pytest.mark.asyncio
async def test_a_row_that_cannot_be_saved_takes_its_uploaded_page_back_out_of_the_bucket(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        delete_user(prisma, "owner")
        refused = await _try_publish(prisma, config=s3_settings())

        assert ("no longer exists" in _refusal(refused), objects) == (True, {})


@pytest.mark.asyncio
async def test_a_page_stays_where_it_was_stored_until_it_is_republished_into_the_configured_store(monkeypatch):
    prisma = fake_prisma()
    in_postgres = await _publish(prisma)
    with fake_s3(monkeypatch):
        in_bucket = await _publish(prisma, config=s3_settings())

        assert await _page(prisma, OWNER, in_postgres.artifact_id, s3_settings()) == "<p>v1</p>"
        with pytest.raises(ValueError, match="no longer configured for"):
            await _page(prisma, OWNER, in_bucket.artifact_id, db_settings())

        await _publish(prisma, config=s3_settings(), artifact_id=in_postgres.artifact_id, html="<p>v2</p>")
        await _publish(prisma, config=db_settings(), artifact_id=in_bucket.artifact_id, html="<p>v3</p>")

        assert stored_pages(prisma) == ["<p>v3</p>"]
        assert await _page(prisma, OWNER, in_postgres.artifact_id, s3_settings()) == "<p>v2</p>"
        assert await _page(prisma, OWNER, in_bucket.artifact_id, db_settings()) == "<p>v3</p>"
        assert await service.delete(prisma, db_settings(), OWNER, in_postgres.artifact_id) is None


@pytest.mark.parametrize(
    ("general_settings", "loaded"),
    [
        ({}, ArtifactSettings()),
        ({"artifact_settings": {}}, ArtifactSettings()),
        ({"artifact_settings": {"allow_public_links": True}}, ArtifactSettings(allow_public_links=True)),
        ({"artifacts_enabled": False, "artifact_settings": {"allow_public_links": True}}, None),
        ({"artifacts_enabled": "false", "artifact_settings": {}}, None),
        ({"artifacts_enabled": None}, None),
        ({"artifacts_enabled": True}, ArtifactSettings()),
        ({"artifacts_enabled": True, "artifact_settings": {}}, ArtifactSettings()),
        ({"artifacts_enabled": True, "artifact_settings": None}, None),
        ({"artifacts_enabled": True, "artifact_settings": {"storage_backend": "s3"}}, None),
        ({"artifacts_enabled": True, "artifact_settings": {"storage_backnd": "s3"}}, None),
        ({"artifacts_enabled": True, "artifact_settings": {"max_artifacts_per_user": 0}}, None),
        (
            {"artifacts_enabled": True, "artifact_settings": {"allow_public_links": True}},
            ArtifactSettings(allow_public_links=True),
        ),
    ],
)
def test_artifacts_are_enabled_by_default_and_require_valid_overrides(
    general_settings: Mapping[str, object], loaded: ArtifactSettings | None
) -> None:
    assert load_artifact_settings(general_settings) == loaded
    assert ArtifactSettings().max_artifacts_per_user == 200


def test_settings_that_do_not_validate_are_logged_without_the_values_an_operator_typed(caplog):
    pasted = "a-credential-pasted-into-" + "the-wrong-setting"

    with caplog.at_level("ERROR", logger="LiteLLM Proxy"):
        loaded = load_artifact_settings(
            {"artifacts_enabled": True, "artifact_settings": {"s3_secret": pasted, "max_artifacts_per_user": pasted}}
        )

    assert loaded is None
    assert "s3_secret" in caplog.text and "max_artifacts_per_user" in caplog.text
    assert pasted not in caplog.text


@pytest.mark.asyncio
async def test_sharing_conflict_preserves_the_latest_recipients():
    prisma = fake_prisma()
    artifact = await _publish(prisma, share_with=["guest"])
    revision = datetime.fromisoformat(artifact.updated_at)
    revoke = ArtifactSharingUpdate(share_with=(), expected_updated_at=revision)
    stale = ArtifactSharingUpdate(share_with=("guest", "mate"), expected_updated_at=revision)
    assert isinstance(
        await service.update_sharing(prisma, db_settings(), OWNER, artifact.artifact_id, revoke), Artifact
    )

    result = await service.update_sharing(prisma, db_settings(), OWNER, artifact.artifact_id, stale)

    assert result == service.STALE_ARTIFACT
    assert await _page(prisma, GUEST, artifact.artifact_id) is None


@pytest.mark.asyncio
async def test_delete_returns_not_found_if_a_concurrent_delete_committed():
    from unittest.mock import AsyncMock
    from prisma.errors import RecordNotFoundError

    prisma = fake_prisma()
    artifact = await _publish(prisma)
    prisma.db.litellm_artifacttable.delete = AsyncMock(
        side_effect=RecordNotFoundError({"user_facing_error": {"message": "record gone", "meta": {}}})
    )

    assert await service.delete(prisma, db_settings(), OWNER, artifact.artifact_id) == service.NOT_FOUND


@pytest.mark.asyncio
async def test_revision_checks_accept_the_same_database_millisecond_with_different_timezone_representations():
    prisma = fake_prisma()
    published = await _publish(prisma)
    row = prisma.db.litellm_artifacttable.rows[published.artifact_id]
    revision = datetime.fromisoformat(published.updated_at)
    row.updated_at = revision.replace(tzinfo=None)
    offset = timezone(timedelta(hours=-8))
    stamp = (revision + timedelta(microseconds=321)).astimezone(offset)

    shared = await service.update_sharing(
        prisma, db_settings(), OWNER, published.artifact_id, ArtifactSharingUpdate(expected_updated_at=stamp)
    )
    assert isinstance(shared, Artifact)
    assert datetime.fromisoformat(shared.updated_at) > revision


PEOPLE: Final = {
    **USERS,
    "alex": {"user_email": "alex@example.com"},
    "alexa": {"user_email": "alexa@example.com"},
    "u-7": {"user_email": "Sam.Lee@Example.com"},
    "no-email": {},
}
ASK: Final = "Ask the user which person they mean, then call again with that person's exact email address or user ID."


async def _share(
    prisma: SimpleNamespace,
    artifact_id: str,
    viewer: Viewer = OWNER,
    config: ArtifactSettings | None = None,
    **change: object,
) -> Artifact | Refused:
    visibility = change.pop("visibility", None)
    prepared = await service.prepare_sharing(
        prisma,
        config or db_settings(),
        viewer,
        artifact_id,
        visibility=None if visibility is None else service.ArtifactVisibility(visibility),
        **change,
    )
    return prepared if isinstance(prepared, Refused) else await prepared.save()


def _invited_ids(prisma: SimpleNamespace, artifact_id: str) -> list[str]:
    return sorted(share.user_id for share in prisma.db.litellm_artifacttable.rows[artifact_id].shares)


@pytest.mark.asyncio
async def test_adding_a_person_keeps_the_people_already_invited_and_leaves_the_page_and_its_id_alone():
    prisma = fake_prisma()
    published = await _publish(prisma, share_with=["guest"])

    shared = await _share(prisma, published.artifact_id, add=["mate@example.com"])

    assert [(person.user_id, person.user_email) for person in shared.shared_with] == [
        ("guest", "Guest@Example.com"),
        ("mate", "mate@example.com"),
    ]
    assert (shared.artifact_id, shared.visibility, stored_pages(prisma)) == (
        published.artifact_id,
        "private",
        ["<p>v1</p>"],
    )
    assert [await _page(prisma, viewer, published.artifact_id) for viewer in (GUEST, TEAMMATE, OUTSIDER)] == [
        "<p>v1</p>",
        "<p>v1</p>",
        None,
    ]


@pytest.mark.asyncio
async def test_removing_a_person_closes_the_page_for_them_and_nobody_else():
    prisma = fake_prisma()
    published = await _publish(prisma, share_with=["guest", "mate"])

    shared = await _share(prisma, published.artifact_id, remove=["GUEST@example.com"])

    assert [person.user_id for person in shared.shared_with] == ["mate"]
    assert [await _page(prisma, viewer, published.artifact_id) for viewer in (GUEST, TEAMMATE)] == [None, "<p>v1</p>"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "meant"),
    [
        ("alex", "alex"),
        ("ALEXA@example.com", "alexa"),
        ("u-7", "u-7"),
        ("sam.lee@EXAMPLE.com", "u-7"),
        ("no-email", "no-email"),
        ("  alexa  ", "alexa"),
    ],
)
async def test_a_user_id_as_stored_or_an_email_address_in_any_case_names_its_person(name, meant):
    prisma = fake_prisma(PEOPLE)
    published = await _publish(prisma)

    shared = await _share(prisma, published.artifact_id, add=[name.strip()])

    assert [person.user_id for person in shared.shared_with] == [meant]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("names", "why"),
    [
        (
            ["ale"],
            "'ale' is not an exact email address or user ID. It could be alex@example.com (user ID alex), "
            f"alexa@example.com (user ID alexa). {ASK}",
        ),
        (
            ["sam"],
            f"'sam' is not an exact email address or user ID. It could be Sam.Lee@Example.com (user ID u-7). {ASK}",
        ),
        (
            ["U-7"],
            f"'U-7' is not an exact email address or user ID. It could be Sam.Lee@Example.com (user ID u-7). {ASK}",
        ),
        (
            ["lee@example.com"],
            "'lee@example.com' is not an exact email address or user ID. It could be Sam.Lee@Example.com "
            f"(user ID u-7). {ASK}",
        ),
        (["zed"], "'zed' matches nobody you can share with."),
        (["owner"], "'owner' matches nobody you can share with."),
        (["%"], "'%' matches nobody you can share with."),
        (["a_ex"], "'a_ex' matches nobody you can share with."),
        (["mate", "zed"], "'zed' matches nobody you can share with."),
        (
            ["zed", "@example.com"],
            "'zed' matches nobody you can share with. '@example.com' is not an exact email address or user ID. "
            "It could be alex@example.com (user ID alex), alexa@example.com (user ID alexa), "
            "Guest@Example.com (user ID guest), mate@example.com (user ID mate), out@example.com (user ID out), "
            f"and others. {ASK}",
        ),
    ],
)
async def test_a_name_that_is_not_one_persons_exact_email_or_id_shares_with_nobody_and_says_who_it_could_be(names, why):
    prisma = fake_prisma(PEOPLE)
    published = await _publish(prisma, share_with=["guest"])

    refused = await _share(prisma, published.artifact_id, add=names, visibility="team")

    assert _refusal(refused) == f"Nothing was changed. {why}"
    row = prisma.db.litellm_artifacttable.rows[published.artifact_id]
    assert (_invited_ids(prisma, published.artifact_id), row.visibility, row.updated_at) == (
        ["guest"],
        "private",
        datetime.fromisoformat(published.updated_at),
    )


@pytest.mark.asyncio
async def test_where_organizations_are_kept_apart_a_name_only_ever_means_someone_in_the_inviters_own():
    users = {
        "owner": {"orgs": ["org-1"], "user_email": "owner@example.com"},
        "ann": {"orgs": ["org-1"], "user_email": "ann@example.com"},
        "andy": {"orgs": ["org-2"], "user_email": "andy@example.com"},
        "bob": {"orgs": ["org-2"], "user_email": "bob@example.com"},
    }
    prisma = fake_prisma(users)
    published = await _publish(prisma, OWNER_WITHOUT_A_TEAM)
    _keep_organizations_apart(prisma)

    in_another_organization = await _share(prisma, published.artifact_id, OWNER_WITHOUT_A_TEAM, add=["bob"])
    by_exact_email = await _share(prisma, published.artifact_id, OWNER_WITHOUT_A_TEAM, add=["bob@example.com"])
    nobody_at_all = await _share(prisma, published.artifact_id, OWNER_WITHOUT_A_TEAM, add=["nobody"])
    part_of_two_names = await _share(prisma, published.artifact_id, OWNER_WITHOUT_A_TEAM, add=["an"])
    own_colleague = await _share(prisma, published.artifact_id, OWNER_WITHOUT_A_TEAM, add=["ann"])

    assert [_refusal(in_another_organization), _refusal(by_exact_email), _refusal(nobody_at_all)] == [
        "Nothing was changed. 'bob' matches nobody you can share with.",
        "Nothing was changed. 'bob@example.com' matches nobody you can share with.",
        "Nothing was changed. 'nobody' matches nobody you can share with.",
    ]
    assert _refusal(part_of_two_names) == (
        "Nothing was changed. 'an' is not an exact email address or user ID. "
        f"It could be ann@example.com (user ID ann). {ASK}"
    )
    assert [person.user_id for person in own_colleague.shared_with] == ["ann"]


@pytest.mark.asyncio
async def test_where_organizations_mix_a_name_can_mean_anyone_on_the_gateway():
    users = {"owner": {"orgs": ["org-1"]}, "bob": {"orgs": ["org-2"], "user_email": "bob@example.com"}}
    prisma = fake_prisma(users)
    published = await _publish(prisma, OWNER_WITHOUT_A_TEAM)

    shared = await _share(prisma, published.artifact_id, OWNER_WITHOUT_A_TEAM, add=["bob"])

    assert [person.user_id for person in shared.shared_with] == ["bob"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("names", "why"),
    [
        (["out"], "'out' is not someone this page is shared with."),
        (
            ["GUEST"],
            f"'GUEST' is not an exact email address or user ID. It could be Guest@Example.com (user ID guest). {ASK}",
        ),
        (
            ["@example.com"],
            "'@example.com' is not an exact email address or user ID. It could be Guest@Example.com (user ID guest), "
            f"mate@example.com (user ID mate). {ASK}",
        ),
    ],
)
async def test_removing_a_name_that_is_not_exactly_one_invited_person_changes_nothing(names, why):
    prisma = fake_prisma()
    published = await _publish(prisma, share_with=["guest", "mate"])

    refused = await _share(prisma, published.artifact_id, remove=names, add=["out"])

    assert _refusal(refused) == f"Nothing was changed. {why}"
    assert _invited_ids(prisma, published.artifact_id) == ["guest", "mate"]


@pytest.mark.asyncio
async def test_removing_someone_who_was_not_invited_changes_nothing_and_a_person_named_twice_is_invited_once():
    prisma = fake_prisma()
    published = await _publish(prisma, share_with=["guest"])

    both_ways = await _share(prisma, published.artifact_id, add=["mate"], remove=["guest", "mate@example.com"])
    still_there = _invited_ids(prisma, published.artifact_id)
    twice = await _share(prisma, published.artifact_id, add=["mate", "mate@example.com", "guest"])

    assert (_refusal(both_ways), still_there) == (
        "Nothing was changed. 'mate@example.com' is not someone this page is shared with.",
        ["guest"],
    )
    assert [person.user_id for person in twice.shared_with] == ["guest", "mate"]


@pytest.mark.asyncio
async def test_swapping_one_invited_person_for_another_in_one_change():
    prisma = fake_prisma()
    published = await _publish(prisma, share_with=["guest"])

    both_ways = await _share(prisma, published.artifact_id, add=["guest", "mate"], remove=["Guest@Example.com"])
    untouched = _invited_ids(prisma, published.artifact_id)
    swapped = await _share(prisma, published.artifact_id, add=["mate"], remove=["guest"])

    assert (_refusal(both_ways), untouched) == (
        "Nothing was changed. The same person is being added and removed.",
        ["guest"],
    )
    assert [person.user_id for person in swapped.shared_with] == ["mate"]


@pytest.mark.asyncio
async def test_removing_a_name_that_equals_one_invited_person_and_is_part_of_another_removes_the_one_it_equals():
    prisma = fake_prisma(PEOPLE)
    published = await _publish(prisma, share_with=["alex", "alexa"])

    shared = await _share(prisma, published.artifact_id, remove=["alex"])

    assert [person.user_id for person in shared.shared_with] == ["alexa"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("people", "tail"), [(5, "(user ID u5)."), (6, "(user ID u5), and others.")])
async def test_at_most_five_of_the_people_a_name_could_be_are_listed(people, tail):
    users = {**USERS, **{f"u{n}": {"user_email": f"u{n}@five.example"} for n in range(1, people + 1)}}
    prisma = fake_prisma(users)
    published = await _publish(prisma)

    refused = _refusal(await _share(prisma, published.artifact_id, add=["@five.example"]))

    assert refused.startswith(
        "Nothing was changed. '@five.example' is not an exact email address or user ID. "
        "It could be u1@five.example (user ID u1), "
    )
    assert refused.endswith(f"u5@five.example {tail} {ASK}")


@pytest.mark.asyncio
@pytest.mark.parametrize("viewer", [GUEST, TEAMMATE, OUTSIDER], ids=["invited", "on the team", "a stranger"])
async def test_someone_who_can_only_open_a_page_cannot_share_it_onward(viewer):
    prisma = fake_prisma()
    published = await _publish(prisma, visibility="team", share_with=["guest"])

    refused = await _share(prisma, published.artifact_id, viewer, add=["out"], visibility="everyone")

    assert _refusal(refused) == "Artifact not found"
    assert (_invited_ids(prisma, published.artifact_id), await _page(prisma, OUTSIDER, published.artifact_id)) == (
        ["guest"],
        None,
    )


@pytest.mark.asyncio
async def test_two_people_added_at_the_same_moment_are_both_invited():
    prisma = fake_prisma()
    published = await _publish(prisma)
    first = await service.prepare_sharing(prisma, db_settings(), OWNER, published.artifact_id, add=["mate"])

    async def the_other_change_lands() -> None:
        await _share(prisma, published.artifact_id, add=["guest"])

    prisma.db.litellm_artifacttable.before_write = the_other_change_lands
    saved = await first.save()

    assert sorted(person.user_id for person in saved.shared_with) == ["guest", "mate"]
    assert _invited_ids(prisma, published.artifact_id) == ["guest", "mate"]


@pytest.mark.asyncio
async def test_a_person_removed_by_another_change_at_the_same_moment_stays_removed():
    prisma = fake_prisma()
    published = await _publish(prisma, share_with=["guest"])
    adding = await service.prepare_sharing(prisma, db_settings(), OWNER, published.artifact_id, add=["mate"])

    async def guest_is_removed() -> None:
        await _share(prisma, published.artifact_id, remove=["guest"])

    prisma.db.litellm_artifacttable.before_write = guest_is_removed
    await adding.save()

    assert _invited_ids(prisma, published.artifact_id) == ["mate"]


@pytest.mark.asyncio
async def test_an_artifact_holds_no_more_invites_than_the_limit_even_when_two_changes_race(monkeypatch):
    monkeypatch.setattr(service, "MAX_SHARE_RECIPIENTS", 2)
    prisma = fake_prisma()
    published = await _publish(prisma, share_with=["guest"])
    racing = await service.prepare_sharing(prisma, db_settings(), OWNER, published.artifact_id, add=["mate"])

    async def the_last_place_is_taken() -> None:
        await _share(prisma, published.artifact_id, add=["out"])

    prisma.db.litellm_artifacttable.before_write = the_last_place_is_taken
    lost_the_race = await racing.save()
    over_the_limit = await _share(prisma, published.artifact_id, add=["mate"])
    making_room = await _share(prisma, published.artifact_id, add=["mate"], remove=["out"])

    assert [_refusal(lost_the_race), _refusal(over_the_limit)] == [service._TOO_MANY_RECIPIENTS.reason] * 2
    assert [person.user_id for person in making_room.shared_with] == ["guest", "mate"]


@pytest.mark.asyncio
async def test_a_sharing_change_can_set_the_audience_under_the_rules_a_dashboard_save_follows():
    prisma = fake_prisma()
    published = await _publish(prisma)
    personal = await _publish(prisma, OUTSIDER, title="personal")

    to_team = await _share(prisma, published.artifact_id, visibility="team", add=["guest"])
    no_team = await _share(prisma, personal.artifact_id, OUTSIDER, visibility="team")
    no_public_links = await _share(prisma, published.artifact_id, visibility="public")
    to_everyone = await _share(prisma, published.artifact_id, visibility="everyone")
    _keep_organizations_apart(prisma)
    closed = await _share(prisma, personal.artifact_id, OUTSIDER, visibility="everyone")
    resent_unchanged = await _share(prisma, published.artifact_id, visibility="everyone", remove=["guest"])

    assert (to_team.visibility, [person.user_id for person in to_team.shared_with]) == ("team", ["guest"])
    assert [_refusal(no_team), _refusal(no_public_links)] == [
        "Team sharing needs an artifact published with a key that belongs to a team",
        "Public links are disabled on this gateway",
    ]
    assert (to_everyone.visibility, _refusal(closed).startswith("This gateway keeps its organizations separate")) == (
        "everyone",
        True,
    )
    assert (resent_unchanged.visibility, resent_unchanged.shared_with) == ("everyone", ())


@pytest.mark.asyncio
async def test_a_change_prepared_before_the_artifact_or_an_invited_user_was_deleted_is_refused_and_writes_nothing():
    prisma = fake_prisma()
    kept = await _publish(prisma, share_with=["guest"])
    gone = await _publish(prisma, title="gone")
    for_a_deleted_user = await service.prepare_sharing(prisma, db_settings(), OWNER, kept.artifact_id, add=["mate"])
    for_a_deleted_page = await service.prepare_sharing(prisma, db_settings(), OWNER, gone.artifact_id, add=["out"])

    delete_user(prisma, "mate")
    await service.delete(prisma, db_settings(), OWNER, gone.artifact_id)

    assert [_refusal(await for_a_deleted_user.save()), _refusal(await for_a_deleted_page.save())] == [
        "The owner, the team or an invited user no longer exists. Check them and try again.",
        "Artifact not found",
    ]
    assert _invited_ids(prisma, kept.artifact_id) == ["guest"]


@pytest.mark.asyncio
async def test_a_sharing_change_is_a_new_revision_so_a_dashboard_save_made_from_the_old_one_is_refused():
    prisma = fake_prisma()
    published = await _publish(prisma, share_with=["guest"])
    prepared = await service.prepare_sharing(prisma, db_settings(), OWNER, published.artifact_id, add=["mate"])

    changed = await prepared.save()
    stale = await service.update_sharing(
        prisma,
        db_settings(),
        OWNER,
        published.artifact_id,
        ArtifactSharingUpdate(share_with=("out",), expected_updated_at=datetime.fromisoformat(published.updated_at)),
    )

    assert prepared.artifact == changed
    assert datetime.fromisoformat(changed.updated_at) > datetime.fromisoformat(published.updated_at)
    assert (stale, _invited_ids(prisma, published.artifact_id)) == (service.STALE_ARTIFACT, ["guest", "mate"])


@pytest.mark.asyncio
async def test_a_proxy_admin_can_change_the_sharing_of_someone_elses_artifact_by_name():
    prisma = fake_prisma()
    published = await _publish(prisma)

    shared = await _share(prisma, published.artifact_id, ADMIN, add=["guest@example.com"])

    assert ([person.user_id for person in shared.shared_with], shared.owner_user_id) == (["guest"], "owner")


@pytest.mark.asyncio
async def test_a_name_that_could_only_be_one_person_still_shares_with_nobody_until_it_is_exact():
    """Asked to share with Alex, an agent must not share with the one Alex the gateway happens to have, who may
    not be the Alex that was meant. It gets that person back and has to ask."""
    prisma = fake_prisma({**USERS, "u-1": {"user_email": "alex.jones@example.com"}})
    published = await _publish(prisma, share_with=["guest"])

    guessed = await _share(prisma, published.artifact_id, add=["alex"])
    still = _invited_ids(prisma, published.artifact_id)
    confirmed = await _share(prisma, published.artifact_id, add=["alex.jones@example.com"])

    assert (_refusal(guessed), still) == (
        "Nothing was changed. 'alex' is not an exact email address or user ID. "
        f"It could be alex.jones@example.com (user ID u-1). {ASK}",
        ["guest"],
    )
    assert [person.user_id for person in confirmed.shared_with] == ["guest", "u-1"]


@pytest.mark.asyncio
async def test_removing_by_part_of_a_name_removes_nobody_and_names_the_invited_people_it_could_be():
    prisma = fake_prisma()
    published = await _publish(prisma, share_with=["guest", "mate"])

    refused = await _share(prisma, published.artifact_id, remove=["gue"])

    assert _refusal(refused) == (
        "Nothing was changed. 'gue' is not an exact email address or user ID. "
        f"It could be Guest@Example.com (user ID guest). {ASK}"
    )
    assert _invited_ids(prisma, published.artifact_id) == ["guest", "mate"]


@pytest.mark.asyncio
async def test_an_email_address_two_people_have_picks_neither_until_one_is_named_by_user_id():
    users = {**USERS, "u-8": {"user_email": "Pat@Example.com"}, "u-9": {"user_email": "pat@example.com"}}
    prisma = fake_prisma(users)
    published = await _publish(prisma)

    by_email = await _share(prisma, published.artifact_id, add=["pat@example.com"])
    still = _invited_ids(prisma, published.artifact_id)
    by_user_id = await _share(prisma, published.artifact_id, add=["u-9"])

    assert (_refusal(by_email), still) == (
        "Nothing was changed. 'pat@example.com' is the email address or user ID of several people: "
        "Pat@Example.com (user ID u-8), pat@example.com (user ID u-9). "
        "Ask the user which person they mean, then call again with that person's user ID.",
        [],
    )
    assert [person.user_id for person in by_user_id.shared_with] == ["u-9"]


@pytest.mark.asyncio
async def test_an_email_address_that_is_also_another_users_id_picks_neither():
    users = {**USERS, "pat@example.com": {"user_email": "p@example.com"}, "u-9": {"user_email": "pat@example.com"}}
    prisma = fake_prisma(users)
    published = await _publish(prisma)

    refused = await _share(prisma, published.artifact_id, add=["pat@example.com"])

    assert _refusal(refused).startswith(
        "Nothing was changed. 'pat@example.com' is the email address or user ID of several people: "
        "p@example.com (user ID pat@example.com), pat@example.com (user ID u-9). "
    )
    assert _invited_ids(prisma, published.artifact_id) == []


@pytest.mark.asyncio
async def test_removing_by_an_address_that_only_folds_to_an_invited_persons_removes_nobody():
    prisma = fake_prisma({**USERS, "u-ss": {"user_email": "straße@example.com"}})
    published = await _publish(prisma, share_with=["u-ss", "guest"])

    another_address = await _share(prisma, published.artifact_id, remove=["strasse@example.com"])
    still = _invited_ids(prisma, published.artifact_id)
    in_another_case = await _share(prisma, published.artifact_id, remove=["Straße@Example.com"])

    assert (_refusal(another_address), still) == (
        "Nothing was changed. 'strasse@example.com' is not someone this page is shared with.",
        ["guest", "u-ss"],
    )
    assert [person.user_id for person in in_another_case.shared_with] == ["guest"]


@pytest.mark.asyncio
async def test_a_sharing_change_answers_with_the_revision_it_saves_so_the_next_save_from_it_is_not_stale():
    prisma = fake_prisma()
    published = await _publish(prisma)
    prepared = await service.prepare_sharing(prisma, db_settings(), OWNER, published.artifact_id, add=["mate"])
    answered = datetime.fromisoformat(prepared.artifact.updated_at)

    async def the_clock_passes_the_answered_revision() -> None:
        while datetime.now(timezone.utc) <= answered + timedelta(milliseconds=1):
            await asyncio.sleep(0)

    prisma.db.litellm_artifacttable.before_write = the_clock_passes_the_answered_revision
    saved = await prepared.save()
    next_save = await service.update_sharing(
        prisma,
        db_settings(),
        OWNER,
        published.artifact_id,
        ArtifactSharingUpdate(share_with=("guest",), expected_updated_at=answered),
    )

    assert saved.updated_at == prepared.artifact.updated_at
    assert [person.user_id for person in next_save.shared_with] == ["guest"]


@pytest.mark.asyncio
async def test_a_sharing_change_that_lands_after_another_gets_a_later_revision_than_it():
    prisma = fake_prisma()
    published = await _publish(prisma)
    first = await service.prepare_sharing(prisma, db_settings(), OWNER, published.artifact_id, add=["mate"])
    landed_first: list[Artifact] = []

    async def the_other_change_lands() -> None:
        landed_first.append(await _share(prisma, published.artifact_id, add=["guest"]))

    prisma.db.litellm_artifacttable.before_write = the_other_change_lands
    saved = await first.save()

    assert datetime.fromisoformat(saved.updated_at) > datetime.fromisoformat(landed_first[0].updated_at)


@pytest.mark.asyncio
async def test_an_audience_sent_back_unchanged_does_not_undo_a_narrowing_that_lands_first():
    prisma = fake_prisma()
    published = await _publish(prisma, visibility="team")
    resending = await service.prepare_sharing(
        prisma,
        db_settings(),
        OWNER,
        published.artifact_id,
        visibility=service.ArtifactVisibility("team"),
        add=["mate"],
    )

    async def the_owner_makes_the_page_private() -> None:
        await _share(prisma, published.artifact_id, visibility="private")

    prisma.db.litellm_artifacttable.before_write = the_owner_makes_the_page_private
    await resending.save()

    row = prisma.db.litellm_artifacttable.rows[published.artifact_id]
    assert (row.visibility, _invited_ids(prisma, published.artifact_id)) == ("private", ["mate"])
