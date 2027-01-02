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
from litellm.proxy.artifacts import limits, service
from litellm.proxy.artifacts.limits import Limit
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
    request = PublishRequest.model_validate({"format": "html", "content": "<p>v1</p>", "title": "Report", **fields})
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
    return None if opened is None else opened.source.content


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
        team=None,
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
        "created_at": UPDATED_AT,
        "shares": [],
        "format": "html",
        "pages": [SimpleNamespace(content="<p>v1</p>")],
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

    second = await _publish(prisma, artifact_id=first.artifact_id, content="<p>v2</p>", title="Report v2")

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
    await _publish(prisma, artifact_id=published.artifact_id, content="<p>v2</p>")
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

    replaced = await _try_publish(prisma, viewer, artifact_id=published.artifact_id, content="<p>theirs</p>")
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
    policy = service._listed_for(viewer, sharing, "accessible")
    assert not isinstance(policy, Refused)
    listed = [matches(row, policy.where) for row in EVERY_ROW]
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
    return sorted(
        a.title
        for a in (
            await service.list_visible(
                prisma, viewer, sharing, scope="shared", search=filters.get("title", ""), owner=filters.get("owner", "")
            )
        ).artifacts
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("viewer", "sharing", "found"),
    [
        (OWNER, OPEN, ["mate to team"]),
        (TEAMMATE, OPEN, ["owner to team"]),
        (GUEST, OPEN, ["owner invites guest"]),
        (OUTSIDER, OPEN, []),
        (OUTSIDER, PUBLIC_LINKS, []),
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
    await _publish(prisma, mike, title="Q4 Revenue Dashboard", share_with=["out"])
    await _publish(prisma, mike, title="Hiring plan", share_with=["out"])
    await _publish(prisma, no_email, title="Q4 notes", share_with=["out"])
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

    assert (await service.list_visible(prisma, GUEST, OPEN, scope="shared")).artifacts == (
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
            shared_via=service.DirectShare(kind="direct"),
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
            shared_via=service.DirectShare(kind="direct"),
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
    published = [
        await _publish(prisma, viewer, title=title, share_with=["owner"] if viewer != OWNER else [])
        for title, viewer in in_order
    ]
    published_minutes_apart(prisma, *[artifact.artifact_id for artifact in published])

    first = await service.list_visible(prisma, OWNER, OPEN, scope="shared")
    second = await service.list_visible(prisma, OWNER, OPEN, scope="shared", offset=2)
    past_the_end = await service.list_visible(prisma, OWNER, OPEN, scope="shared", offset=10)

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
    update = await _try_publish(prisma, config=limited, artifact_id=first.artifact_id, content="<p>v2</p>")
    by_someone_else = await _try_publish(prisma, TEAMMATE, config=limited)

    assert "You already have 2 artifacts" in _refusal(third)
    assert not isinstance(update, Refused) and not isinstance(by_someone_else, Refused)


@pytest.mark.parametrize(("configured_capacity", "expected"), [(None, 1), (2, 2)])
@pytest.mark.asyncio
async def test_publish_enforces_saved_capacity_unless_config_sets_it(
    configured_capacity: int | None, expected: int
) -> None:
    prisma: Final = fake_prisma(ui_settings={"artifact_max_per_user": 1})
    settings: Final = (
        db_settings() if configured_capacity is None else db_settings(max_artifacts_per_user=configured_capacity)
    )
    for _ in range(expected):
        await _publish(prisma, config=settings)
    refused: Final = await _try_publish(prisma, config=settings)
    assert f"You already have {expected} artifacts" in _refusal(refused)


@pytest.mark.asyncio
async def test_publish_uses_the_capacity_at_commit_time() -> None:
    prisma: Final = fake_prisma(ui_settings={"artifact_max_per_user": 2})
    existing: Final = await _publish(prisma)

    async def save_lower_capacity() -> None:
        prisma.db.litellm_uisettings.ui_settings = {"artifact_max_per_user": 1}

    prisma.db.litellm_artifacttable.before_write = save_lower_capacity
    refused: Final = await _try_publish(prisma)

    assert "You already have 1 artifacts" in _refusal(refused)
    assert tuple(prisma.db.litellm_artifacttable.rows) == (existing.artifact_id,)


@pytest.mark.parametrize(
    "fields",
    [
        {"format": "html", "content": "x" * (service.MAX_ARTIFACT_BYTES + 1)},
        {"format": "html", "content": "é" * (service.MAX_ARTIFACT_BYTES // 2 + 1)},
        {"format": "html", "content": "<p>a\x00b</p>"},
        {"format": "html", "content": ""},
        {"title": ""},
        {"title": "t" * 201},
        {"share_with": ["u"] * 101},
        {"visibility": "organization"},
        {"owner_user_id": "root"},
    ],
)
def test_a_publish_request_that_cannot_be_stored_as_asked_does_not_validate(fields):
    with pytest.raises(ValidationError):
        PublishRequest.model_validate({"format": "html", "content": "<p>v1</p>", "title": "Report", **fields})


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
async def test_bucket_markdown_keeps_its_source_and_replaced_objects_are_removed(monkeypatch):
    prisma = fake_prisma()
    settings = s3_settings()
    source = "    indented & <b>literal</b>\n"
    with fake_s3(monkeypatch) as objects:
        published = await _publish(prisma, config=settings, format="markdown", content=source)
        original = await service.opened(prisma, settings, OWNER, published.artifact_id)
        assert original is not None and original.source == service.ArtifactSource(format="markdown", content=source)
        assert list(objects.values()) == [source.encode()]
        await _publish(prisma, config=settings, artifact_id=published.artifact_id, content="<p>Replacement</p>")
        replacement = await service.opened(prisma, settings, OWNER, published.artifact_id)
        assert replacement is not None
        assert replacement.source == service.ArtifactSource(format="html", content="<p>Replacement</p>")
        assert list(objects.values()) == [b"<p>Replacement</p>"]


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
        await _publish(prisma, config=s3_settings(), artifact_id=published.artifact_id, content="<p>v2</p>")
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
            await _publish(prisma, config=s3_settings(), artifact_id=published.artifact_id, content="<p>theirs</p>")

        prisma.db.litellm_artifacttable.before_write = the_other_update_lands
        refused = await _try_publish(
            prisma, config=s3_settings(), artifact_id=published.artifact_id, content="<p>ours</p>"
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

        refused = await _try_publish(prisma, config=limited, content="<p>" + "x" * 1000 + "</p>")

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

        await _publish(prisma, config=s3_settings(), artifact_id=in_postgres.artifact_id, content="<p>v2</p>")
        await _publish(prisma, config=db_settings(), artifact_id=in_bucket.artifact_id, content="<p>v3</p>")

        assert stored_pages(prisma) == ["<p>v3</p>"]
        assert await _page(prisma, OWNER, in_postgres.artifact_id, s3_settings()) == "<p>v2</p>"
        assert await _page(prisma, OWNER, in_bucket.artifact_id, db_settings()) == "<p>v3</p>"
        assert await service.delete(prisma, db_settings(), OWNER, in_postgres.artifact_id) is None


@pytest.mark.parametrize(
    ("general_settings", "loaded"),
    [
        ({}, None),
        ({"artifact_settings": {}}, None),
        ({"artifact_settings": {"allow_public_links": True}}, None),
        ({"artifacts_enabled": False, "artifact_settings": {"allow_public_links": True}}, None),
        ({"artifacts_enabled": "false", "artifact_settings": {}}, None),
        ({"artifacts_enabled": None}, None),
        ({"artifacts_enabled": True}, ArtifactSettings()),
        ({"artifacts_enabled": True, "artifact_settings": {}}, ArtifactSettings()),
        ({"artifacts_enabled": True, "artifact_settings": None}, None),
        ({"artifacts_enabled": True, "artifact_settings": {"storage_backend": "s3"}}, None),
        ({"artifacts_enabled": True, "artifact_settings": {"storage_backnd": "s3"}}, None),
        ({"artifacts_enabled": True, "artifact_settings": {"max_artifacts_per_user": 0}}, None),
        ({"artifacts_enabled": True, "artifact_settings": {"max_artifacts_per_user": True}}, None),
        ({"artifacts_enabled": True, "artifact_settings": {"max_artifacts_per_user": 2.5}}, None),
        (
            {"artifacts_enabled": True, "artifact_settings": {"max_artifacts_per_user": 2.0}},
            ArtifactSettings(max_artifacts_per_user=2),
        ),
        (
            {"artifacts_enabled": True, "artifact_settings": {"max_artifacts_per_user": " +12 "}},
            ArtifactSettings(max_artifacts_per_user=12),
        ),
        (
            {"artifacts_enabled": True, "artifact_settings": {"allow_public_links": True}},
            ArtifactSettings(allow_public_links=True),
        ),
    ],
)
def test_artifacts_require_explicit_enablement_and_valid_overrides(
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


ONE_ORGANIZATION: Final = {"team-a": "org-1", "team-b": "org-1"}
COLLEAGUE: Final = Viewer(user_id="out", organization_ids=frozenset({"org-1"}))
ONLY_INVITED: Final = "An admin allows this page to be shared with invited people only."
SHARING_OFF: Final = "An admin has turned sharing off for this page."


async def _reshare(
    prisma: SimpleNamespace, artifact_id: str, viewer: Viewer = OWNER, **change: object
) -> Artifact | Refused:
    return await service.update_sharing(
        prisma, db_settings(), viewer, artifact_id, ArtifactSharingUpdate.model_validate(change)
    )


@pytest.mark.asyncio
async def test_a_team_excepted_from_the_gateways_limit_shares_with_its_organization_until_the_exception_is_removed():
    prisma = fake_prisma(team_organizations=ONE_ORGANIZATION)
    await limits.set_limit(prisma, "gateway", None, "users", "root")
    await limits.set_limit(prisma, "team", "team-a", "org", "root")
    page = await _publish(prisma)
    sibling = await _publish(
        prisma, replace(OWNER, key_team_id="team-b"), title="published with the sibling team's key"
    )

    shared = await _reshare(prisma, page.artifact_id, visibility="org")
    refused = await _reshare(prisma, sibling.artifact_id, visibility="org")
    while_excepted = [await _page(prisma, viewer, page.artifact_id) for viewer in (COLLEAGUE, GUEST, None, OWNER)]
    await limits.clear_limit(prisma, "team", "team-a")
    after_removal = [await _page(prisma, viewer, page.artifact_id) for viewer in (COLLEAGUE, OWNER)]
    still_stored_as = prisma.db.litellm_artifacttable.rows[page.artifact_id].visibility
    await limits.set_limit(prisma, "team", "team-a", "org", "root")
    excepted_again = await _page(prisma, COLLEAGUE, page.artifact_id)

    assert (shared.visibility, shared.max_audience, shared.organization_id) == ("org", "org", "org-1")
    assert _refusal(refused) == f"{ONLY_INVITED} The limit is set for the whole gateway."
    assert while_excepted == ["<p>v1</p>", None, None, "<p>v1</p>"]
    assert (after_removal, still_stored_as, excepted_again) == ([None, "<p>v1</p>"], "org", "<p>v1</p>")


BEYOND_OWNER_AND_ADMIN: Final = {
    "none": {v: set() for v in ("private", "team", "org", "everyone", "public")},
    "users": {v: {"guest"} for v in ("private", "team", "org", "everyone", "public")},
    "team": {
        "private": {"guest"},
        "team": {"guest", "mate"},
        "org": {"guest"},
        "everyone": {"guest"},
        "public": {"guest"},
    },
    "org": {
        "private": {"guest"},
        "team": {"guest", "mate"},
        "org": {"guest", "out"},
        "everyone": {"guest"},
        "public": {"guest"},
    },
    "everyone": {
        "private": {"guest"},
        "team": {"guest", "mate"},
        "org": {"guest", "out"},
        "everyone": {"guest", "mate", "out", "stranger"},
        "public": {"guest"},
    },
    "public": {
        "private": {"guest"},
        "team": {"guest", "mate"},
        "org": {"guest", "out"},
        "everyone": {"guest", "mate", "out", "stranger"},
        "public": {"guest", "mate", "out", "stranger", None},
    },
}


@pytest.mark.parametrize("limit", limits.AUDIENCES)
@pytest.mark.parametrize("visibility", ["private", "team", "org", "everyone", "public"])
def test_a_limit_opens_a_page_for_no_audience_wider_than_it_whatever_the_page_was_shared_with(limit, visibility):
    """The page is shared with ``visibility`` and invites ``guest``. ``mate`` is on its team, ``out`` is in its
    organization, and ``stranger`` is neither."""
    sharing = Sharing(public_links=True, everyone=True, limit=Limit(limit), organization_id="org-1")
    viewers = (OWNER, ADMIN, TEAMMATE, COLLEAGUE, GUEST, Viewer(user_id="stranger"), None)

    opened_by = {
        viewer.user_id if viewer else None
        for viewer in viewers
        if service.can_view(_row(visibility, invited=("guest",)), viewer, sharing)
    }

    assert opened_by == {"owner", "root"} | BEYOND_OWNER_AND_ADMIN[limit][visibility]


@pytest.mark.parametrize(
    ("sharing", "viewer", "opens"),
    [
        (Sharing(public_links=False, everyone=True, limit=Limit("public")), None, False),
        (Sharing(public_links=True, everyone=False, limit=Limit("public")), Viewer(user_id="stranger"), False),
        (Sharing(public_links=True, everyone=True, organization_id=None), COLLEAGUE, False),
        (Sharing(public_links=True, everyone=True, organization_id="org-2"), COLLEAGUE, False),
        (Sharing(public_links=True, everyone=True, organization_id="org-1"), Viewer(user_id="left the org"), False),
        (Sharing(public_links=True, everyone=True, organization_id="org-1"), COLLEAGUE, True),
    ],
)
def test_a_limit_never_opens_what_the_gateways_own_settings_or_the_pages_organization_do_not(sharing, viewer, opens):
    visibility = "public" if viewer is None else "everyone" if viewer.user_id == "stranger" else "org"

    assert service.can_view(_row(visibility), viewer, sharing) is opens


@pytest.mark.asyncio
async def test_a_share_wider_than_the_limit_is_refused_when_asked_for_and_names_where_the_limit_is_set():
    prisma = fake_prisma()
    await limits.set_limit(prisma, "user", "owner", "users", "root")

    never_published = await _try_publish(prisma, visibility="team")
    invited = await _publish(prisma, share_with=["guest"])
    to_everyone = await _reshare(prisma, invited.artifact_id, visibility="everyone")
    republished_wider = await _try_publish(
        prisma, artifact_id=invited.artifact_id, visibility="public", content="<p>v2</p>"
    )

    assert [_refusal(never_published), _refusal(to_everyone), _refusal(republished_wider)] == [
        f"{ONLY_INVITED} The limit is set for its owner."
    ] * 3
    assert (invited.max_audience, [person.user_id for person in invited.shared_with]) == ("users", ["guest"])
    assert stored_pages(prisma) == ["<p>v1</p>"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("level", "target_id", "set_for"),
    [
        ("gateway", None, "the whole gateway"),
        ("organization", "org-1", "its organization"),
        ("team", "team-a", "its team"),
        ("user", "owner", "its owner"),
    ],
)
async def test_a_limit_at_any_level_applies_to_a_page_before_it_is_first_published(level, target_id, set_for):
    prisma = fake_prisma(team_organizations=ONE_ORGANIZATION)
    await limits.set_limit(prisma, level, target_id, "none", "root")

    shared = await _try_publish(prisma, share_with=["guest"])
    with_a_team = await _try_publish(prisma, visibility="team")
    private = await _publish(prisma)

    assert [_refusal(shared), _refusal(with_a_team)] == [f"{SHARING_OFF} The limit is set for {set_for}."] * 2
    assert (private.visibility, private.max_audience) == ("private", "none")


@pytest.mark.asyncio
async def test_an_exception_for_one_artifact_widens_that_page_and_leaves_its_owners_other_pages_limited():
    prisma = fake_prisma()
    public_links = db_settings(allow_public_links=True)
    await limits.set_limit(prisma, "gateway", None, "none", "root")
    excepted = await _publish(prisma, title="launch page")
    other = await _publish(prisma, title="other page")
    await limits.set_limit(prisma, "artifact", excepted.artifact_id, "public", "root")

    made_public = await service.update_sharing(
        prisma, public_links, OWNER, excepted.artifact_id, ArtifactSharingUpdate(visibility="public")
    )
    refused = await service.update_sharing(
        prisma, public_links, OWNER, other.artifact_id, ArtifactSharingUpdate(visibility="public")
    )

    assert (made_public.visibility, made_public.max_audience) == ("public", "public")
    assert _refusal(refused) == f"{SHARING_OFF} The limit is set for the whole gateway."
    assert [await _page(prisma, None, artifact.artifact_id, public_links) for artifact in (excepted, other)] == [
        "<p>v1</p>",
        None,
    ]


@pytest.mark.asyncio
async def test_a_page_shared_wider_than_a_later_limit_can_still_be_saved_as_it_is_but_not_shared_further():
    """The Share dialog and many agents send the current audience and invites back with every save. Refusing
    those would stop an owner from updating the page or narrowing its audience."""
    prisma = fake_prisma()
    page = await _publish(prisma, visibility="everyone", share_with=["guest"])
    await limits.set_limit(prisma, "gateway", None, "none", "root")

    republished = await _publish(
        prisma, artifact_id=page.artifact_id, visibility="everyone", share_with=["guest"], content="<p>v2</p>"
    )
    paused = [await _page(prisma, viewer, page.artifact_id) for viewer in (GUEST, OUTSIDER, OWNER)]
    one_more = await _reshare(prisma, page.artifact_id, visibility="everyone", share_with=["guest", "mate"])
    narrowed = await _reshare(prisma, page.artifact_id, visibility="private", share_with=["guest"])
    uninvited = await _reshare(prisma, page.artifact_id, share_with=[])

    assert (republished.visibility, [person.user_id for person in republished.shared_with]) == ("everyone", ["guest"])
    assert paused == [None, None, "<p>v2</p>"]
    assert _refusal(one_more) == f"{SHARING_OFF} The limit is set for the whole gateway."
    assert (narrowed.visibility, [person.user_id for person in narrowed.shared_with], uninvited.shared_with) == (
        "private",
        ["guest"],
        (),
    )


@pytest.mark.asyncio
async def test_listing_fills_the_page_with_visible_artifacts_and_shows_the_limit_to_the_owner(monkeypatch):
    monkeypatch.setattr(service, "MAX_LISTED_ARTIFACTS", 2)
    prisma = fake_prisma()
    first, limited, third = [await _publish(prisma, title=title, visibility="everyone") for title in ("a", "b", "c")]
    published_minutes_apart(prisma, first.artifact_id, limited.artifact_id, third.artifact_id)
    await limits.set_limit(prisma, "artifact", limited.artifact_id, "users", "root")

    page = await service.list_visible(prisma, OUTSIDER, OPEN)
    for_its_owner = await service.list_visible(prisma, OWNER, OPEN)

    assert ([a.title for a in page.artifacts], page.has_more, page.next_offset) == (["c", "a"], False, None)
    assert [(a.title, a.max_audience) for a in for_its_owner.artifacts] == [("c", None), ("b", "users")]
    assert await _page(prisma, OUTSIDER, limited.artifact_id) is None


@pytest.mark.asyncio
async def test_a_page_shared_with_its_organization_opens_by_link_for_members_and_is_listed_for_none_of_them():
    prisma = fake_prisma(team_organizations=ONE_ORGANIZATION)
    page = await _publish(prisma, visibility="org")
    left_the_organization = replace(COLLEAGUE, organization_ids=frozenset())

    assert [await _page(prisma, viewer, page.artifact_id) for viewer in (COLLEAGUE, left_the_organization, None)] == [
        "<p>v1</p>",
        None,
        None,
    ]
    assert (await _titles(prisma, COLLEAGUE), await _titles(prisma, OWNER)) == ([], ["Report"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("owner_organizations", "team_organization", "reaches"),
    [
        (["org-1"], None, "org-1"),
        (["org-1"], "org-9", "org-9"),
        ([], "org-9", "org-9"),
        ([], None, None),
        (["org-1", "org-2"], None, None),
    ],
)
async def test_sharing_with_an_organization_reaches_the_teams_or_else_the_only_one_the_owner_is_in(
    owner_organizations, team_organization, reaches
):
    users = {**USERS, "owner": {**USERS["owner"], "orgs": owner_organizations}}
    prisma = fake_prisma(users, team_organizations={"team-a": team_organization} if team_organization else None)

    shared = await _try_publish(prisma, visibility="org")

    if reaches is None:
        assert _refusal(shared).startswith("Sharing with an organization needs an artifact published with a key of")
    else:
        member, other = (Viewer(user_id="out", organization_ids=frozenset({org})) for org in (reaches, "org-0"))
        assert shared.organization_id == reaches
        assert [await _page(prisma, viewer, shared.artifact_id) for viewer in (member, other)] == ["<p>v1</p>", None]


@pytest.mark.asyncio
async def test_only_someone_who_can_change_the_sharing_is_shown_the_limit_and_the_organization():
    prisma = fake_prisma(team_organizations=ONE_ORGANIZATION)
    await limits.set_limit(prisma, "team", "team-a", "everyone", "root")
    page = await _publish(prisma, visibility="everyone")

    seen = [
        await service.opened(prisma, db_settings(), viewer, page.artifact_id) for viewer in (OWNER, ADMIN, OUTSIDER)
    ]

    assert [(artifact.max_audience, artifact.organization_id) for artifact in seen] == [
        ("everyone", "org-1"),
        ("everyone", "org-1"),
        (None, None),
    ]


@pytest.mark.asyncio
async def test_the_share_dialogs_options_follow_the_limit_as_well_as_the_gateways_settings():
    prisma = fake_prisma()
    public_links = db_settings(allow_public_links=True)
    page = await _publish(prisma)

    async def offered() -> tuple[bool, bool]:
        opened = await service.opened(prisma, public_links, OWNER, page.artifact_id)
        return opened.allow_public_links, opened.allow_sharing_with_everyone

    unlimited = await offered()
    await limits.set_limit(prisma, "gateway", None, "everyone", "root")
    signed_in_only = await offered()
    await limits.set_limit(prisma, "gateway", None, "org", "root")

    assert (unlimited, signed_in_only, await offered()) == ((True, True), (False, True), (False, False))


@pytest.mark.asyncio
async def test_the_limit_on_a_page_and_on_what_a_user_would_publish_can_be_read_with_where_it_comes_from():
    prisma = fake_prisma(team_organizations=ONE_ORGANIZATION)
    await limits.set_limit(prisma, "gateway", None, "users", "root")
    await limits.set_limit(prisma, "team", "team-a", "org", "root")
    page = await _publish(prisma)

    of_the_page = await service.effective_limit(prisma, artifact_id=page.artifact_id, user_id=None, team_id=None)
    for_the_sibling_team = await service.effective_limit(prisma, artifact_id=None, user_id="owner", team_id="team-b")
    personal = await service.effective_limit(prisma, artifact_id=None, user_id="mate", team_id=None)

    assert (of_the_page.max_audience, of_the_page.level, of_the_page.target_id, of_the_page.organization_id) == (
        "org",
        "team",
        "team-a",
        "org-1",
    )
    assert [(limit.level, limit.max_audience) for limit in of_the_page.limits] == [
        ("team", "org"),
        ("gateway", "users"),
    ]
    assert (for_the_sibling_team.max_audience, for_the_sibling_team.level, for_the_sibling_team.organization_id) == (
        "users",
        "gateway",
        "org-1",
    )
    assert (personal.max_audience, personal.level, personal.organization_id) == ("users", "gateway", None)
    assert (
        await service.effective_limit(
            prisma, artifact_id="00000000-0000-0000-0000-000000000000", user_id=None, team_id=None
        )
        == service.NOT_FOUND
    )
    assert _refusal(await service.effective_limit(prisma, artifact_id=None, user_id=None, team_id=None)).startswith(
        "Pass artifact_id"
    )


@pytest.mark.asyncio
async def test_a_key_is_in_the_organizations_its_user_is_a_member_of():
    prisma = fake_prisma({**USERS, "owner": {**USERS["owner"], "orgs": ["org-1", "org-2"]}})

    viewer = await service.viewer_for(prisma, UserAPIKeyAuth(user_id="owner"))
    nobody = await service.viewer_for(prisma, UserAPIKeyAuth(user_id="no-such-user"))

    assert (viewer.organization_ids, nobody.organization_ids) == (frozenset({"org-1", "org-2"}), frozenset())


@pytest.mark.asyncio
async def test_the_owners_limit_decides_when_a_proxy_admin_changes_someone_elses_page():
    prisma = fake_prisma()
    await limits.set_limit(prisma, "user", "owner", "none", "root")
    page = await _publish(prisma)

    reshared = await _reshare(prisma, page.artifact_id, ADMIN, visibility="everyone")
    republished = await _try_publish(prisma, ADMIN, artifact_id=page.artifact_id, visibility="everyone")
    await limits.clear_limit(prisma, "user", "owner")
    await limits.set_limit(prisma, "user", "root", "none", "root")
    under_the_admins_own_limit = await _reshare(prisma, page.artifact_id, ADMIN, visibility="everyone")

    assert [_refusal(reshared), _refusal(republished)] == [f"{SHARING_OFF} The limit is set for its owner."] * 2
    assert (under_the_admins_own_limit.visibility, under_the_admins_own_limit.max_audience) == ("everyone", None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("limit", "accepted"),
    [
        ("none", []),
        ("users", []),
        ("team", ["team"]),
        ("org", ["team", "org"]),
        ("everyone", ["team", "org", "everyone"]),
        ("public", ["team", "org", "everyone", "public"]),
    ],
)
async def test_a_page_can_be_shared_with_each_audience_up_to_its_limit_and_no_wider(limit, accepted):
    prisma = fake_prisma(team_organizations=ONE_ORGANIZATION)
    public_links = db_settings(allow_public_links=True)
    await limits.set_limit(prisma, "gateway", None, limit, "root")
    page = await _publish(prisma)

    outcomes = {
        visibility: await service.update_sharing(
            prisma, public_links, OWNER, page.artifact_id, ArtifactSharingUpdate(visibility=visibility)
        )
        for visibility in ("team", "org", "everyone", "public")
    }

    assert [visibility for visibility, outcome in outcomes.items() if not isinstance(outcome, Refused)] == accepted
    assert {_refusal(outcome) for outcome in outcomes.values() if isinstance(outcome, Refused)} <= {
        service._over_limit(Limit(limit, "gateway")).reason
    }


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
        suggest_recipients=True,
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


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["owner moves", "admin tightens sharing"])
async def test_explore_rechecks_an_owned_artifact_after_selecting_the_page(monkeypatch, change):
    prisma = fake_prisma(team_organizations={"team-b": "restricted-org"})
    page = await _publish(prisma, OWNER_WITHOUT_A_TEAM, visibility="everyone")
    await limits.set_limit(prisma, "organization", "restricted-org", "users", "root")
    table = prisma.db.litellm_artifacttable
    select = table.find_many

    async def select_then_change_scope(**kwargs):
        selected = await select(**kwargs)
        if change == "owner moves":
            prisma.users[OWNER.user_id]["orgs"] = ["restricted-org"]
        else:
            await limits.set_limit(prisma, "artifact", page.artifact_id, "users", "root")
        return selected

    monkeypatch.setattr(table, "find_many", select_then_change_scope)
    listed = await service.list_visible(prisma, OWNER_WITHOUT_A_TEAM, OPEN, scope="explore")

    assert listed.artifacts == ()
    assert await _page(prisma, OWNER_WITHOUT_A_TEAM, page.artifact_id) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(("total", "removed"), [(13, 0), (13, 12), (14, 0)])
async def test_explore_continuation_accounts_for_an_artifact_that_leaves_during_selection(monkeypatch, total, removed):
    prisma = fake_prisma()
    for i in range(total):
        await _publish(prisma, title=f"Owned page {i}", visibility="everyone")
    original = await service.list_visible(prisma, OWNER, OPEN, scope="explore")
    original_tail = await service.list_visible(prisma, OWNER, OPEN, scope="explore", offset=original.next_offset)
    all_ids = [page.artifact_id for page in (*original.artifacts, *original_tail.artifacts)]
    table = prisma.db.litellm_artifacttable
    select = table.find_many

    async def select_then_narrow(**kwargs):
        rows = await select(**kwargs)
        monkeypatch.setattr(table, "find_many", select)
        await limits.set_limit(prisma, "artifact", all_ids[removed], "users", "root")
        return rows

    monkeypatch.setattr(table, "find_many", select_then_narrow)
    first = await service.list_visible(prisma, OWNER, OPEN, scope="explore")
    expected = [artifact_id for artifact_id in all_ids if artifact_id != all_ids[removed]]
    assert [page.artifact_id for page in first.artifacts] == expected[:12]
    assert (first.has_more, first.next_offset) == ((True, 12) if len(expected) > 12 else (False, None))
    if first.has_more:
        tail = await service.list_visible(prisma, OWNER, OPEN, scope="explore", offset=first.next_offset)
        assert [page.artifact_id for page in tail.artifacts] == expected[12:]
        assert (tail.has_more, tail.next_offset) == (False, None)


@pytest.mark.asyncio
async def test_hidden_title_matches_leave_every_visible_search_page_unchanged(monkeypatch):
    monkeypatch.setattr(service, "MAX_LISTED_ARTIFACTS", 2)
    prisma = fake_prisma()
    visible = [await _publish(prisma, title=f"Report {i}", visibility="everyone") for i in range(3)]
    hidden = [await _publish(prisma, title="Report", visibility="everyone") for _ in range(2)]
    for page in hidden:
        await limits.set_limit(prisma, "artifact", page.artifact_id, "none", "root")
    rows = (hidden[0], visible[0], visible[1], hidden[1], visible[2])
    published_minutes_apart(prisma, *(page.artifact_id for page in rows))

    async def results():
        return [
            await service.list_visible(prisma, OUTSIDER, OPEN, search="report", offset=offset) for offset in (0, 2, 3)
        ]

    with_hidden = await results()
    for page in hidden:
        await service.delete(prisma, db_settings(), OWNER, page.artifact_id)

    assert await results() == with_hidden
    assert [([a.artifact_id for a in page.artifacts], page.has_more, page.next_offset) for page in with_hidden] == [
        ([visible[2].artifact_id, visible[1].artifact_id], True, 2),
        ([visible[0].artifact_id], False, None),
        ([], False, None),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team", "memberships", "in_org"),
    [
        ("team-a", ["org-2"], True),
        ("team-b", ["org-1"], True),
        (None, ["org-1"], True),
        ("team-b", ["org-1", "org-2"], False),
        (None, [], False),
    ],
)
async def test_listing_and_opening_follow_the_same_sharing_limit_exceptions(team, memberships, in_org):
    users = {**USERS, "owner": {**USERS["owner"], "orgs": memberships}}
    prisma = fake_prisma(users, team_organizations={"team-a": "org-1"})
    page = await _publish(prisma, replace(OWNER, key_team_id=team), visibility="everyone")
    rules = [
        ("gateway", None, "users", False),
        ("organization", "org-1", "everyone", in_org),
        ("team", "team-a", "none", in_org and team != "team-a"),
        ("user", "owner", "everyone", True),
        ("artifact", page.artifact_id, "users", False),
    ]

    for level, target, audience, visible in rules:
        await limits.set_limit(prisma, level, target, audience, "root")
        listed = await service.list_visible(prisma, OUTSIDER, OPEN, scope="explore")
        opened = await _page(prisma, OUTSIDER, page.artifact_id)
        assert ([a.artifact_id for a in listed.artifacts], opened is not None) == (
            [page.artifact_id] if visible else [],
            visible,
        )


@pytest.mark.asyncio
async def test_a_sharing_change_is_held_to_the_limit_on_its_page_and_can_always_narrow():
    prisma = fake_prisma()
    page = await _publish(prisma, share_with=["guest"])
    await limits.set_limit(prisma, "gateway", None, "users", "root")

    wider = await _share(prisma, page.artifact_id, visibility="team", add=["mate"])
    invited = await _share(prisma, page.artifact_id, add=["mate"])
    await limits.set_limit(prisma, "artifact", page.artifact_id, "none", "root")
    no_new_invites = await _share(prisma, page.artifact_id, add=["out"])
    with_someone_new = await _share(prisma, page.artifact_id, add=["mate", "out"])
    by_part_of_a_name = await _share(prisma, page.artifact_id, add=["mat"])
    already_invited = await _share(prisma, page.artifact_id, add=["MATE@example.com"])
    removing_a_stranger = await _share(prisma, page.artifact_id, remove=["out"])
    removed = await _share(prisma, page.artifact_id, remove=["guest"])

    assert [_refusal(wider), _refusal(no_new_invites), _refusal(with_someone_new), _refusal(by_part_of_a_name)] == [
        f"{ONLY_INVITED} The limit is set for the whole gateway.",
        f"{SHARING_OFF} The limit is set for this page.",
        f"{SHARING_OFF} The limit is set for this page.",
        f"{SHARING_OFF} The limit is set for this page.",
    ]
    assert ([person.user_id for person in invited.shared_with], invited.max_audience) == (["guest", "mate"], "users")
    assert [person.user_id for person in already_invited.shared_with] == ["guest", "mate"]
    assert _refusal(removing_a_stranger) == "Nothing was changed. 'out' is not someone this page is shared with."
    assert ([person.user_id for person in removed.shared_with], removed.max_audience) == (["mate"], "none")
    assert _invited_ids(prisma, page.artifact_id) == ["mate"]


@pytest.mark.asyncio
async def test_with_sharing_off_a_name_only_ever_means_someone_already_invited():
    """``guest`` was invited before leaving the owner's organization. ``twin`` is in it and has ``guest`` as an
    email address, so the directory would give ``twin`` for that name."""
    users = {
        "owner": {"orgs": ["org-1"], "user_email": "owner@example.com"},
        "guest": {"orgs": ["org-1"], "user_email": "guest@example.com"},
        "twin": {"orgs": ["org-1"], "user_email": "guest"},
    }
    prisma = fake_prisma(users)
    page = await _publish(prisma, OWNER_WITHOUT_A_TEAM, share_with=["guest"])
    _keep_organizations_apart(prisma)
    users["guest"]["orgs"] = prisma.users["guest"]["orgs"] = ["org-2"]
    await limits.set_limit(prisma, "gateway", None, "none", "root")

    named_again = await _share(prisma, page.artifact_id, OWNER_WITHOUT_A_TEAM, add=["guest"])

    assert [person.user_id for person in named_again.shared_with] == ["guest"]
    assert _invited_ids(prisma, page.artifact_id) == ["guest"]


@pytest.mark.asyncio
async def test_gateway_discovery_obeys_sharing_limits_even_for_the_owner_an_invitee_and_an_admin():
    prisma = fake_prisma()
    page = await _publish(prisma, title="Field guide", visibility="everyone", share_with=["guest"])
    await limits.set_limit(prisma, "artifact", page.artifact_id, "users", "root")

    for viewer in (OWNER, ADMIN, GUEST, OUTSIDER):
        assert not (await service.list_visible(prisma, viewer, OPEN, scope="explore")).artifacts
    invited = (await service.list_visible(prisma, GUEST, OPEN, scope="shared")).artifacts
    assert [(a.title, a.shared_via, a.in_explore) for a in invited] == [
        ("Field guide", service.DirectShare(kind="direct"), False)
    ]
    assert not (await service.list_visible(prisma, ADMIN, OPEN, scope="library")).artifacts


@pytest.mark.asyncio
async def test_manage_refuses_a_non_admin_even_when_they_own_matching_artifacts():
    prisma = fake_prisma()
    await _publish(prisma)
    result = await service.list_visible(prisma, OWNER, OPEN, scope="manage")
    assert _refusal(result) == "Only a proxy admin can manage all artifacts"


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["library", "shared", "accessible", "others", "manage"])
async def test_every_scope_that_lists_a_team_share_returns_the_team_id_and_alias(scope):
    prisma = fake_prisma()
    await _publish(prisma, visibility="team")
    viewer = replace(TEAMMATE, is_admin=scope == "manage")
    page = await service.list_visible(prisma, viewer, OPEN, scope=scope)
    assert not isinstance(page, Refused)
    (artifact,) = page.artifacts
    assert artifact.shared_via == service.TeamShare(kind="team", team_id="team-a", team_alias="team-a")
