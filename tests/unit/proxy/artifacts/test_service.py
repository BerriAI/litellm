import pytest
from pydantic import ValidationError

from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.artifacts import service
from litellm.proxy.artifacts.access import ANONYMOUS, ArtifactVisibility, Viewer
from litellm.proxy.artifacts.service import ArtifactError, PublishRequest, ArtifactSharingUpdate, load_artifact_settings
from tests.unit.llms.base_llm.files.fake_s3 import fake_s3
from tests.unit.proxy.artifacts.fakes import db_settings, fake_prisma, settings

OWNER = Viewer(user_id="owner", team_ids=frozenset({"team-a"}), publish_team_id="team-a")
TEAMMATE = Viewer(user_id="mate", team_ids=frozenset({"team-a"}))
OUTSIDER = Viewer(user_id="out")
ADMIN = Viewer(user_id="root", is_admin=True)


async def _publish(prisma, viewer=OWNER, config=None, **fields):
    request = PublishRequest.model_validate({"html": "<p>v1</p>", "title": "Report", **fields})
    return await service.publish_artifact(prisma, config or settings(), viewer, request)


@pytest.mark.asyncio
async def test_publish_stores_html_in_the_bucket_and_only_metadata_in_the_row(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        published = await _publish(prisma, description="Q4 numbers", tags=["Finance", " q4 ", "finance"])

    row = prisma.db.litellm_artifacttable.rows[published.artifact_id]
    ((key, page),) = objects.items()
    assert key.startswith(f"pages/artifacts/{published.artifact_id}/") and page == b"<p>v1</p>"
    assert vars(row) == {
        "artifact_id": published.artifact_id,
        "title": "Report",
        "description": "Q4 numbers",
        "tags": ["finance", "q4"],
        "visibility": "private",
        "shared_with": [],
        "shared_with_user_ids": [],
        "user_id": "owner",
        "team_id": "team-a",
        "storage_url": f"s3://{key}",
        "updated_at": row.updated_at,
    }


@pytest.mark.asyncio
async def test_update_keeps_the_id_and_replaces_the_page(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        first = await _publish(prisma, visibility="team", share_with=["Guest@Example.com"])
        second = await _publish(prisma, artifact_id=first.artifact_id, html="<p>v2</p>", title="Report v2")

        assert second.artifact_id == first.artifact_id
        assert list(objects.values()) == [b"<p>v2</p>"]
        assert (second.title, second.visibility, second.shared_with) == ("Report v2", "team", ("guest@example.com",))


@pytest.mark.asyncio
async def test_each_revision_is_a_new_object_so_the_old_page_is_served_until_the_row_points_at_the_new_one(
    monkeypatch,
):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        first = await _publish(prisma, config=settings(allow_public_links=True), visibility="public")
        (first_key,) = objects
        seen_before_the_row_changes = []
        table = prisma.db.litellm_artifacttable
        update = table.update_many

        async def update_after_reading_as_the_public(where, data):
            seen_before_the_row_changes.append(
                await service.read_artifact_html(
                    prisma, settings(allow_public_links=True), ANONYMOUS, first.artifact_id
                )
            )
            return await update(where, data)

        monkeypatch.setattr(table, "update_many", update_after_reading_as_the_public)
        await _publish(
            prisma,
            config=settings(allow_public_links=True),
            artifact_id=first.artifact_id,
            html="<p>secret</p>",
            visibility="private",
        )

        assert seen_before_the_row_changes == [b"<p>v1</p>"]
        assert first_key not in objects and list(objects.values()) == [b"<p>secret</p>"]
        assert await service.read_artifact_html(prisma, settings(), ANONYMOUS, first.artifact_id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("viewer", [TEAMMATE, OUTSIDER])
async def test_non_owner_cannot_update_or_delete_and_sees_not_found(monkeypatch, viewer):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        published = await _publish(prisma, visibility="team")

        with pytest.raises(ArtifactError, match=r"^Artifact not found$"):
            await _publish(prisma, viewer=viewer, artifact_id=published.artifact_id, html="<p>hijack</p>")
        with pytest.raises(ArtifactError, match=r"^Artifact not found$"):
            await service.delete_artifact(prisma, settings(), viewer, published.artifact_id)
        assert list(objects.values()) == [b"<p>v1</p>"]
        assert published.artifact_id in prisma.db.litellm_artifacttable.rows


@pytest.mark.asyncio
async def test_updating_a_missing_id_reads_the_same_as_updating_someone_elses(monkeypatch):
    with fake_s3(monkeypatch):
        with pytest.raises(ArtifactError, match=r"^Artifact not found$"):
            await _publish(fake_prisma(), artifact_id="does-not-exist")


@pytest.mark.asyncio
async def test_admin_can_delete_another_users_artifact_and_the_object_goes_too(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        published = await _publish(prisma)
        await service.delete_artifact(prisma, settings(), ADMIN, published.artifact_id)

        assert objects == {}
        assert prisma.db.litellm_artifacttable.rows == {}


@pytest.mark.asyncio
async def test_public_visibility_is_refused_while_public_links_are_off(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        with pytest.raises(ArtifactError, match="Public links are disabled"):
            await _publish(prisma, visibility="public")
        assert objects == {}

        published = await _publish(prisma, config=settings(allow_public_links=True), visibility="public")
        assert published.visibility == "public"


@pytest.mark.asyncio
async def test_public_artifact_stops_opening_when_the_admin_turns_public_links_off(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch):
        published = await _publish(prisma, config=settings(allow_public_links=True), visibility="public")

        opened = await service.read_artifact_html(
            prisma, settings(allow_public_links=True), ANONYMOUS, published.artifact_id
        )
        closed = await service.read_artifact_html(prisma, settings(), ANONYMOUS, published.artifact_id)
    assert (opened, closed) == (b"<p>v1</p>", None)


@pytest.mark.asyncio
async def test_team_visibility_needs_a_team_and_publishing_needs_a_user(monkeypatch):
    with fake_s3(monkeypatch):
        with pytest.raises(ArtifactError, match="published with a key that belongs to a team"):
            await _publish(fake_prisma(), viewer=OUTSIDER, visibility="team")
        with pytest.raises(ArtifactError, match="needs a key that belongs to a user"):
            await _publish(fake_prisma(), viewer=ANONYMOUS)


@pytest.mark.asyncio
async def test_an_underscore_in_an_invited_address_does_not_invite_a_lookalike_account(monkeypatch):
    users = {"owner": {}, "real": {"user_email": "a_b@example.com"}, "lookalike": {"user_email": "axb@example.com"}}
    prisma = fake_prisma(users)
    with fake_s3(monkeypatch):
        published = await _publish(prisma, share_with=["a_b@example.com"])

    assert prisma.db.litellm_artifacttable.rows[published.artifact_id].shared_with_user_ids == ["real"]


@pytest.mark.asyncio
async def test_org_scoped_user_search_refuses_an_invite_outside_the_inviters_orgs_like_an_unknown_address(monkeypatch):
    users = {
        "owner": {"orgs": ["org-1"]},
        "peer": {"user_email": "peer@example.com", "orgs": ["org-1"]},
        "stranger": {"user_email": "stranger@example.com", "orgs": ["org-2"]},
    }
    prisma = fake_prisma(users)
    prisma.db.litellm_uisettings.ui_settings = {"scope_user_search_to_org": True}
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    with fake_s3(monkeypatch):
        with pytest.raises(ArtifactError) as outside:
            await _publish(prisma, share_with=["stranger@example.com"])
        with pytest.raises(ArtifactError) as unknown:
            await _publish(prisma, share_with=["nobody@example.com"])
        inside = await _publish(prisma, share_with=["peer@example.com"])
        by_admin = await _publish(prisma, ADMIN, share_with=["stranger@example.com"])

    rows = prisma.db.litellm_artifacttable.rows
    assert str(outside.value).replace("stranger", "nobody") == str(unknown.value)
    assert rows[inside.artifact_id].shared_with_user_ids == ["peer"]
    assert rows[by_admin.artifact_id].shared_with_user_ids == ["stranger"]


@pytest.mark.asyncio
async def test_org_scoped_invite_is_refused_when_an_insider_copies_the_address_of_an_account_outside(monkeypatch):
    users = {
        "owner": {"orgs": ["org-1"]},
        "impostor": {"user_email": "stranger@example.com", "orgs": ["org-1"]},
        "stranger": {"user_email": "stranger@example.com", "orgs": ["org-2"]},
    }
    prisma = fake_prisma(users)
    prisma.db.litellm_uisettings.ui_settings = {"scope_user_search_to_org": True}
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    with fake_s3(monkeypatch):
        with pytest.raises(ArtifactError, match="exactly one gateway user"):
            await _publish(prisma, share_with=["stranger@example.com"])

    assert prisma.db.litellm_artifacttable.rows == {}


@pytest.mark.asyncio
async def test_share_with_rejects_values_that_are_not_emails(monkeypatch):
    with fake_s3(monkeypatch) as objects:
        with pytest.raises(ArtifactError, match="must be email addresses: not-an-email"):
            await _publish(fake_prisma(), share_with=["not-an-email"])
        assert objects == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("users", "address"),
    [
        ({"owner": {}}, "nobody@example.com"),
        ({"a": {"user_email": "dup@example.com"}, "b": {"user_email": "DUP@example.com"}}, "dup@example.com"),
    ],
)
async def test_share_with_refuses_an_address_that_is_not_exactly_one_gateway_user(monkeypatch, users, address):
    with fake_s3(monkeypatch) as objects:
        with pytest.raises(ArtifactError, match=f"exactly one gateway user who has signed in: {address}"):
            await _publish(fake_prisma(users), share_with=[address])
        assert objects == {}


@pytest.mark.asyncio
async def test_invite_follows_the_invited_account_not_whoever_holds_the_address_later(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch):
        published = await _publish(prisma, share_with=["guest@example.com"])
        prisma.db.litellm_usertable.users["out"]["user_email"] = "guest@example.com"
        prisma.db.litellm_usertable.users["guest"]["user_email"] = "renamed@example.com"

        opened = {
            user_id: await service.read_artifact_html(
                prisma, settings(), await service.viewer_for_user(prisma, user_id), published.artifact_id
            )
            for user_id in ("guest", "out")
        }
    assert prisma.db.litellm_artifacttable.rows[published.artifact_id].shared_with_user_ids == ["guest"]
    assert opened == {"guest": b"<p>v1</p>", "out": None}


@pytest.mark.asyncio
@pytest.mark.parametrize("fields", [{"tags": ["t" * 65]}, {"tags": ["t"] * 21}, {"share_with": ["a" * 250 + "@x.io"]}])
async def test_publish_refuses_oversized_tags_and_invites(fields):
    with pytest.raises(ValidationError):
        PublishRequest.model_validate({"html": "<p>v1</p>", "title": "Report", **fields})


@pytest.mark.asyncio
async def test_owner_changes_sharing_without_republishing_and_others_cannot(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        published = await _publish(prisma)
        before = dict(objects)

        updated = await service.update_artifact(
            prisma,
            settings(),
            OWNER,
            published.artifact_id,
            ArtifactSharingUpdate(visibility="team", share_with=("guest@example.com",)),
        )
        with pytest.raises(ArtifactError, match=r"^Artifact not found$"):
            await service.update_artifact(
                prisma, settings(), TEAMMATE, published.artifact_id, ArtifactSharingUpdate(visibility="org")
            )
        with pytest.raises(ArtifactError, match="Public links are disabled"):
            await service.update_artifact(
                prisma, settings(), OWNER, published.artifact_id, ArtifactSharingUpdate(visibility="public")
            )

    row = prisma.db.litellm_artifacttable.rows[published.artifact_id]
    assert (updated.visibility, updated.shared_with) == ("team", ("guest@example.com",))
    assert (row.visibility, row.shared_with_user_ids, row.title) == ("team", ["guest"], "Report")
    assert objects == before


@pytest.mark.asyncio
async def test_read_returns_none_without_touching_storage_when_the_viewer_may_not_open_it(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        published = await _publish(prisma)
        objects.clear()

        assert await service.read_artifact_html(prisma, settings(), OUTSIDER, published.artifact_id) is None
        assert await service.read_artifact_html(prisma, settings(), OUTSIDER, "does-not-exist") is None


@pytest.mark.asyncio
async def test_list_returns_exactly_the_artifacts_the_viewer_can_open(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch):
        private = await _publish(prisma, title="private")
        team = await _publish(prisma, title="team", visibility="team")
        org = await _publish(prisma, title="org", visibility="org")
        invited = await _publish(prisma, title="invited", share_with=["out@example.com"])

        listed = {
            viewer.user_id: {
                item.artifact_id for item in (await service.list_artifacts(prisma, settings(), viewer)).artifacts
            }
            for viewer in (OWNER, TEAMMATE, OUTSIDER, ADMIN, ANONYMOUS)
        }
        opened = {
            viewer.user_id: {
                published.artifact_id
                for published in (private, team, org, invited)
                if await service.read_artifact_html(prisma, settings(), viewer, published.artifact_id) is not None
            }
            for viewer in (OWNER, TEAMMATE, OUTSIDER, ADMIN, ANONYMOUS)
        }

    everything = {private.artifact_id, team.artifact_id, org.artifact_id, invited.artifact_id}
    assert listed == opened
    assert listed == {
        "owner": everything,
        "mate": {team.artifact_id, org.artifact_id},
        "out": {org.artifact_id, invited.artifact_id},
        "root": everything,
        None: set(),
    }


@pytest.mark.asyncio
async def test_list_hides_the_invite_list_from_viewers_who_cannot_edit(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch):
        await _publish(prisma, visibility="org", share_with=["guest@example.com"])

        (for_owner,) = (await service.list_artifacts(prisma, settings(), OWNER)).artifacts
        (for_other,) = (await service.list_artifacts(prisma, settings(), OUTSIDER)).artifacts
    assert (for_owner.shared_with, for_other.shared_with) == (("guest@example.com",), ())


async def _listed_titles(prisma, viewer, **filters):
    return sorted(
        item.title for item in (await service.list_artifacts(prisma, settings(), viewer, **filters)).artifacts
    )


@pytest.mark.asyncio
async def test_search_and_tag_narrow_the_access_filter_instead_of_replacing_it(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch):
        await _publish(prisma, title="Churn by region", visibility="org", tags=["Finance"])
        await _publish(prisma, title="Q4", description="quarterly CHURN", visibility="org", tags=["finance"])
        await _publish(prisma, title="Churn untagged", visibility="org")
        await _publish(prisma, title="Revenue", visibility="org", tags=["finance"])
        await _publish(prisma, title="Churn private", tags=["finance"])

        assert await _listed_titles(prisma, OUTSIDER, search=" churn ", tag="Finance") == ["Churn by region", "Q4"]
        assert await _listed_titles(prisma, OWNER, search="churn", tag="finance") == [
            "Churn by region",
            "Churn private",
            "Q4",
        ]


@pytest.mark.asyncio
async def test_visibility_filter_narrows_the_listing(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch):
        await _publish(prisma, title="Mine")
        await _publish(prisma, title="Ours", visibility="team")
        await _publish(prisma, title="Everyone", visibility="org")

        assert await _listed_titles(prisma, ADMIN, visibility=ArtifactVisibility.TEAM) == ["Ours"]
        assert await _listed_titles(prisma, ADMIN) == ["Everyone", "Mine", "Ours"]
        assert await _listed_titles(prisma, OUTSIDER, visibility=ArtifactVisibility.TEAM) == []


@pytest.mark.asyncio
async def test_listing_pages_through_everything_past_the_page_size(monkeypatch):
    prisma = fake_prisma()
    monkeypatch.setattr(service, "MAX_LISTED_ARTIFACTS", 2)
    with fake_s3(monkeypatch):
        for title in ("one", "two", "three"):
            await _publish(prisma, title=title)

        first = await service.list_artifacts(prisma, settings(), OWNER)
        second = await service.list_artifacts(prisma, settings(), OWNER, offset=2)

    assert ([item.title for item in first.artifacts], first.has_more) == (["one", "two"], True)
    assert ([item.title for item in second.artifacts], second.has_more) == (["three"], False)


@pytest.mark.asyncio
async def test_a_user_at_the_artifact_limit_can_update_but_not_add(monkeypatch):
    prisma = fake_prisma()
    capped = settings().model_copy(update={"max_artifacts_per_user": 2})
    with fake_s3(monkeypatch) as objects:
        first = await _publish(prisma, config=capped)
        await _publish(prisma, config=capped)
        stored = len(objects)

        with pytest.raises(ArtifactError, match="already have 2 artifacts"):
            await _publish(prisma, config=capped)
        updated = await _publish(prisma, config=capped, artifact_id=first.artifact_id, title="Still allowed")
        other = await _publish(prisma, Viewer(user_id="mate"), config=capped)

        assert (updated.title, other.owner_user_id, len(objects)) == ("Still allowed", "mate", stored + 1)


def test_artifact_limit_defaults_to_200_and_is_configurable():
    assert load_artifact_settings({"artifact_settings": {}}).max_artifacts_per_user == 200
    assert load_artifact_settings({"artifact_settings": {"max_artifacts_per_user": 5}}).max_artifacts_per_user == 5


@pytest.mark.asyncio
async def test_a_republish_that_lost_a_race_discards_its_own_page_and_leaves_the_winner(monkeypatch):
    prisma = fake_prisma()
    table = prisma.db.litellm_artifacttable
    with fake_s3(monkeypatch) as objects:
        first = await _publish(prisma)
        update = table.update_many

        async def update_after_a_rival_republished(where, data):
            monkeypatch.setattr(table, "update_many", update)
            _ = await _publish(prisma, artifact_id=first.artifact_id, html="<p>rival</p>")
            return await update(where, data)

        monkeypatch.setattr(table, "update_many", update_after_a_rival_republished)
        with pytest.raises(ArtifactError, match="republished at the same time"):
            await _publish(prisma, artifact_id=first.artifact_id, html="<p>loser</p>")

        assert list(objects.values()) == [b"<p>rival</p>"]


@pytest.mark.asyncio
async def test_a_failed_update_removes_the_page_it_just_uploaded(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        first = await _publish(prisma)
        prisma.db.litellm_artifacttable.fail_next_update = True

        with pytest.raises(RuntimeError, match="database unavailable"):
            await _publish(prisma, artifact_id=first.artifact_id, html="<p>v2</p>")

        assert list(objects.values()) == [b"<p>v1</p>"]


@pytest.mark.asyncio
async def test_team_artifact_is_inserted_under_the_team_lock_and_refused_once_the_team_is_gone(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        await _publish(prisma)
        assert prisma.db.locked_teams == ["team-a"]

        prisma.db.litellm_teamtable.team_ids.remove("team-a")
        with pytest.raises(ArtifactError, match="no longer exists"):
            await _publish(prisma, visibility="team")

        assert len(objects) == 1 and len(prisma.db.litellm_artifacttable.rows) == 1


@pytest.mark.asyncio
async def test_scim_deactivated_user_is_treated_as_signed_out():
    prisma = fake_prisma({"gone": {"teams": ["team-a"], "metadata": {"scim_active": False}}})

    assert await service.viewer_for_user(prisma, "gone") == Viewer()
    assert await service.viewer_for_key(prisma, UserAPIKeyAuth(user_id="gone", team_id="team-a")) == Viewer()


@pytest.mark.asyncio
async def test_key_reaches_only_its_own_team_while_a_browser_session_reaches_every_team_of_the_user():
    prisma = fake_prisma({"u1": {"teams": ["team-a", "team-b"], "user_role": "proxy_admin"}})
    key = UserAPIKeyAuth(user_id="u1", team_id="team-b", user_role=LitellmUserRoles.INTERNAL_USER)

    assert await service.viewer_for_key(prisma, key) == Viewer(
        user_id="u1", team_ids=frozenset({"team-b"}), is_admin=True, publish_team_id="team-b"
    )
    assert await service.viewer_for_user(prisma, "u1") == Viewer(
        user_id="u1", team_ids=frozenset({"team-a", "team-b"}), is_admin=True
    )


@pytest.mark.asyncio
async def test_team_a_key_publishes_into_team_a_and_does_not_list_team_b_artifacts(monkeypatch):
    prisma = fake_prisma({"u1": {"teams": ["team-a", "team-b"]}, "u2": {"teams": ["team-b"]}})
    key_a = await service.viewer_for_key(prisma, UserAPIKeyAuth(user_id="u1", team_id="team-b"))
    other_b = await service.viewer_for_key(prisma, UserAPIKeyAuth(user_id="u2", team_id="team-b"))
    key_for_a = await service.viewer_for_key(prisma, UserAPIKeyAuth(user_id="u2", team_id="team-a"))
    with fake_s3(monkeypatch):
        published = await _publish(prisma, viewer=key_a, visibility="team")

        assert published.team_id == "team-b"
        assert [item.artifact_id for item in (await service.list_artifacts(prisma, settings(), other_b)).artifacts] == [
            published.artifact_id
        ]
        assert (await service.list_artifacts(prisma, settings(), key_for_a)).artifacts == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("created_by", "speaks_for_user"),
    [(None, True), ("u1", True), ("root", True), ("team-admin", False), ("deleted-user", False)],
)
async def test_key_minted_for_a_user_by_someone_who_is_not_an_admin_does_not_own_that_users_artifacts(
    created_by, speaks_for_user
):
    prisma = fake_prisma({"u1": {}, "root": {"user_role": "proxy_admin"}, "team-admin": {}})
    key = UserAPIKeyAuth(user_id="u1", team_id="team-a", created_by=created_by)

    viewer = await service.viewer_for_key(prisma, key)

    assert viewer == (
        Viewer(user_id="u1", team_ids=frozenset({"team-a"}), publish_team_id="team-a") if speaks_for_user else ANONYMOUS
    )


@pytest.mark.asyncio
async def test_viewer_for_key_without_a_user_has_no_identity():
    assert await service.viewer_for_key(fake_prisma(), UserAPIKeyAuth(team_id="team-a")) == ANONYMOUS


@pytest.mark.parametrize(
    "general_settings",
    [
        {},
        {"artifact_settings": None},
        {"artifact_settings": {"storage_backend": "s3"}},
        {"artifact_settings": {"storage_backend": "gcs"}},
        {"artifact_settings": {"storage_backend": "s3", "s3_bucket_name": "b", "s3_region_name": "r", "typo": 1}},
    ],
)
def test_missing_or_invalid_settings_leave_artifacts_off(general_settings):
    assert load_artifact_settings(general_settings) is None


def test_settings_without_a_storage_backend_store_pages_in_the_database():
    loaded = load_artifact_settings({"artifact_settings": {}})

    assert loaded is not None
    assert (loaded.storage_backend, loaded.allow_public_links) == ("litellm_db", False)


@pytest.mark.asyncio
async def test_database_storage_keeps_one_content_row_per_artifact_across_updates_and_delete():
    prisma = fake_prisma()
    contents = prisma.db.litellm_managedfilecontenttable.rows

    first = await _publish(prisma, config=db_settings())
    await _publish(prisma, config=db_settings(), artifact_id=first.artifact_id, html="<p>v2</p>")

    assert list(contents.values()) == [b"<p>v2</p>"]
    assert await service.read_artifact_html(prisma, db_settings(), OWNER, first.artifact_id) == b"<p>v2</p>"

    await service.delete_artifact(prisma, db_settings(), OWNER, first.artifact_id)
    assert contents == {}


@pytest.mark.asyncio
async def test_pages_stored_in_the_database_still_open_and_move_on_update_after_switching_to_a_bucket(monkeypatch):
    prisma = fake_prisma()
    contents = prisma.db.litellm_managedfilecontenttable.rows
    published = await _publish(prisma, config=db_settings())

    with fake_s3(monkeypatch) as objects:
        assert await service.read_artifact_html(prisma, settings(), OWNER, published.artifact_id) == b"<p>v1</p>"

        await _publish(prisma, artifact_id=published.artifact_id, html="<p>v2</p>")

        assert contents == {}
        assert list(objects.values()) == [b"<p>v2</p>"]
        assert await service.read_artifact_html(prisma, settings(), OWNER, published.artifact_id) == b"<p>v2</p>"


def test_valid_settings_default_public_links_to_off():
    loaded = load_artifact_settings(
        {"artifact_settings": {"storage_backend": "s3", "s3_bucket_name": "b", "s3_region_name": "us-east-1"}}
    )

    assert loaded is not None
    assert (loaded.allow_public_links, loaded.s3_path) == (False, "artifacts")


@pytest.mark.asyncio
async def test_republish_without_visibility_does_not_write_visibility_back(monkeypatch):
    prisma = fake_prisma()
    table = prisma.db.litellm_artifacttable
    written = []
    update = table.update_many

    async def recording_update(where, data):
        written.append(data)
        return await update(where, data)

    with fake_s3(monkeypatch):
        first = await _publish(prisma, visibility="org")
        monkeypatch.setattr(table, "update_many", recording_update)
        _ = await _publish(prisma, artifact_id=first.artifact_id, html="<p>v2</p>")
        _ = await _publish(prisma, artifact_id=first.artifact_id, visibility="private")

    assert ["visibility" in data for data in written] == [False, True]
    assert table.rows[first.artifact_id].visibility == "private"


@pytest.mark.asyncio
async def test_deleting_a_user_deletes_their_artifacts_and_withdraws_their_invites(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        owned = await _publish(prisma, viewer=Viewer(user_id="out"))
        shared = await _publish(prisma, share_with=["out@example.com", "mate@example.com"])

        await service.forget_users(prisma, settings(), ["out"])

        rows = prisma.db.litellm_artifacttable.rows
        assert list(rows) == [shared.artifact_id]
        assert rows[shared.artifact_id].shared_with_user_ids == ["mate"]
        assert rows[shared.artifact_id].shared_with == ["mate@example.com"]
        assert len(objects) == 1
        assert await service.read_artifact_html(prisma, settings(), Viewer(user_id="out"), owned.artifact_id) is None
        assert await service.read_artifact_html(prisma, settings(), Viewer(user_id="out"), shared.artifact_id) is None


@pytest.mark.asyncio
async def test_deleting_one_recipient_keeps_the_listed_address_of_another_who_changed_their_email(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch):
        shared = await _publish(prisma, share_with=["out@example.com", "mate@example.com"])
        prisma.db.litellm_usertable.users["mate"]["user_email"] = "renamed@example.com"

        await service.forget_users(prisma, settings(), ["out"])

        row = prisma.db.litellm_artifacttable.rows[shared.artifact_id]
        assert (row.shared_with, row.shared_with_user_ids) == (["mate@example.com"], ["mate"])


@pytest.mark.asyncio
async def test_deleting_an_artifact_republished_meanwhile_discards_the_page_it_actually_removed(monkeypatch):
    prisma = fake_prisma()
    table = prisma.db.litellm_artifacttable
    with fake_s3(monkeypatch) as objects:
        first = await _publish(prisma)
        delete = table.delete

        async def delete_after_a_republish(where):
            _ = await _publish(prisma, artifact_id=first.artifact_id, html="<p>v2</p>")
            return await delete(where)

        monkeypatch.setattr(table, "delete", delete_after_a_republish)
        await service.delete_artifact(prisma, settings(), OWNER, first.artifact_id)

        assert objects == {}
