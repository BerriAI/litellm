import asyncio
import re
from types import SimpleNamespace

import anyio
import httpx
import pytest
from pydantic import ValidationError

from litellm.llms.base_llm.files import s3_storage_backend
from litellm.proxy import proxy_server
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.artifacts import service
from litellm.proxy.artifacts.access import ANONYMOUS, ArtifactVisibility, Viewer
from litellm.proxy.artifacts.service import (
    ArtifactRecipient,
    ArtifactSettings,
    ArtifactSharingUpdate,
    ArtifactSummary,
    PublishRequest,
    Refused,
    load_artifact_settings,
)
from litellm.proxy.common_utils.state_cache import StateCache
from litellm.proxy.ui_crud_endpoints.proxy_setting_endpoints import UI_SETTINGS_CACHE_KEY, UI_SETTINGS_CACHE_TTL
from tests.unit.llms.base_llm.files.fake_s3 import fake_s3
from tests.unit.proxy.artifacts.fakes import FakeTransaction, db_settings, fake_prisma, settings

OWNER = Viewer(user_id="owner", team_ids=frozenset({"team-a"}), publish_team_id="team-a")
TEAMMATE = Viewer(user_id="mate", team_ids=frozenset({"team-a"}))
OUTSIDER = Viewer(user_id="out")
ADMIN = Viewer(user_id="root", is_admin=True)


async def _read(prisma: SimpleNamespace, config: ArtifactSettings, viewer: Viewer, artifact_id: str) -> bytes | None:
    artifact = await service.viewable_artifact(prisma, config, viewer, artifact_id)
    return None if artifact is None else await service.stored_page(prisma, config, artifact)


async def _try_publish(
    prisma: SimpleNamespace, viewer: Viewer = OWNER, config: ArtifactSettings | None = None, **fields: object
) -> ArtifactSummary | Refused:
    request = PublishRequest.model_validate({"html": "<p>v1</p>", "title": "Report", **fields})
    return await service.publish_artifact(prisma, config or settings(), viewer, request)


async def _publish(
    prisma: SimpleNamespace, viewer: Viewer = OWNER, config: ArtifactSettings | None = None, **fields: object
) -> ArtifactSummary:
    published = await _try_publish(prisma, viewer, config, **fields)
    assert not isinstance(published, Refused), published.reason
    return published


def _refusal(result: object) -> str:
    assert isinstance(result, Refused), f"was not refused: {result}"
    return result.reason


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
        "shared_with_user_ids": [],
        "shared_by_admin": False,
        "user_id": "owner",
        "team_id": "team-a",
        "storage_url": f"s3://{key}",
        "updated_at": row.updated_at,
    }


@pytest.mark.asyncio
async def test_update_keeps_the_id_and_replaces_the_page(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        first = await _publish(prisma, visibility="team", share_with=["guest"])
        second = await _publish(prisma, artifact_id=first.artifact_id, html="<p>v2</p>", title="Report v2")

        assert second.artifact_id == first.artifact_id
        assert list(objects.values()) == [b"<p>v2</p>"]
        assert (second.title, second.visibility, second.shared_with) == (
            "Report v2",
            "team",
            (ArtifactRecipient(user_id="guest", user_email="Guest@Example.com"),),
        )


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
                await _read(prisma, settings(allow_public_links=True), ANONYMOUS, first.artifact_id)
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
        assert await _read(prisma, settings(), ANONYMOUS, first.artifact_id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("viewer", [TEAMMATE, OUTSIDER])
async def test_non_owner_cannot_update_or_delete_and_sees_not_found(monkeypatch, viewer):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        published = await _publish(prisma, visibility="team")

        assert re.search(
            r"^Artifact not found$",
            _refusal(
                await _try_publish(prisma, viewer=viewer, artifact_id=published.artifact_id, html="<p>hijack</p>")
            ),
        )
        assert re.search(
            r"^Artifact not found$",
            _refusal(await service.delete_artifact(prisma, settings(), viewer, published.artifact_id)),
        )
        assert list(objects.values()) == [b"<p>v1</p>"]
        assert published.artifact_id in prisma.db.litellm_artifacttable.rows


@pytest.mark.asyncio
async def test_updating_a_missing_id_reads_the_same_as_updating_someone_elses(monkeypatch):
    with fake_s3(monkeypatch):
        assert re.search(
            r"^Artifact not found$", _refusal(await _try_publish(fake_prisma(), artifact_id="does-not-exist"))
        )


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
        assert re.search("Public links are disabled", _refusal(await _try_publish(prisma, visibility="public")))
        assert objects == {}

        published = await _publish(prisma, config=settings(allow_public_links=True), visibility="public")
        assert published.visibility == "public"


@pytest.mark.asyncio
async def test_public_artifact_stops_opening_when_the_admin_turns_public_links_off(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch):
        published = await _publish(prisma, config=settings(allow_public_links=True), visibility="public")

        opened = await _read(prisma, settings(allow_public_links=True), ANONYMOUS, published.artifact_id)
        closed = await _read(prisma, settings(), ANONYMOUS, published.artifact_id)
    assert (opened, closed) == (b"<p>v1</p>", None)


@pytest.mark.asyncio
async def test_owner_can_still_replace_the_page_of_a_public_artifact_after_public_links_are_turned_off(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch):
        published = await _publish(prisma, config=settings(allow_public_links=True), visibility="public")

        updated = await _publish(prisma, artifact_id=published.artifact_id, html="<p>v2</p>")

        assert updated.visibility == "public"
        assert await _read(prisma, settings(), OWNER, published.artifact_id) == b"<p>v2</p>"
        assert await _read(prisma, settings(), ANONYMOUS, published.artifact_id) is None


@pytest.mark.asyncio
async def test_team_visibility_needs_a_team_and_publishing_needs_a_user(monkeypatch):
    with fake_s3(monkeypatch):
        assert re.search(
            "published with a key that belongs to a team",
            _refusal(await _try_publish(fake_prisma(), viewer=OUTSIDER, visibility="team")),
        )
        assert re.search(
            "need a key that belongs to a gateway user", _refusal(await _try_publish(fake_prisma(), viewer=ANONYMOUS))
        )


@pytest.mark.asyncio
async def test_org_scoped_user_search_refuses_an_invite_outside_the_inviters_orgs_like_an_unknown_user(monkeypatch):
    users = {"owner": {"orgs": ["org-1"]}, "peer": {"orgs": ["org-1"]}, "stranger": {"orgs": ["org-2"]}, "root": {}}
    prisma = fake_prisma(users)
    prisma.db.litellm_uisettings.ui_settings = {"scope_user_search_to_org": True}
    with fake_s3(monkeypatch):
        outside = _refusal(await _try_publish(prisma, share_with=["stranger"]))
        unknown = _refusal(await _try_publish(prisma, share_with=["nobody"]))
        inside = await _publish(prisma, share_with=["peer"])
        by_admin = await _publish(prisma, ADMIN, share_with=["stranger"])

    rows = prisma.db.litellm_artifacttable.rows
    assert outside.replace("stranger", "nobody") == unknown
    assert rows[inside.artifact_id].shared_with_user_ids == ["peer"]
    assert rows[by_admin.artifact_id].shared_with_user_ids == ["stranger"]


@pytest.mark.asyncio
async def test_without_org_scoped_search_any_gateway_user_can_be_invited(monkeypatch):
    prisma = fake_prisma({"owner": {"orgs": ["org-1"]}, "stranger": {"orgs": ["org-2"]}})
    with fake_s3(monkeypatch):
        published = await _publish(prisma, share_with=["stranger"])

    assert prisma.db.litellm_artifacttable.rows[published.artifact_id].shared_with_user_ids == ["stranger"]


@pytest.mark.asyncio
@pytest.mark.parametrize("share_with", [["nobody"], ["guest", "nobody"], ["guest@example.com"]])
async def test_share_with_refuses_anything_that_is_not_the_id_of_a_gateway_user(monkeypatch, share_with):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        assert re.search(
            f"these are not: {share_with[-1]}\\.", _refusal(await _try_publish(prisma, share_with=share_with))
        )
        assert objects == {}
    assert prisma.db.litellm_artifacttable.rows == {}


@pytest.mark.asyncio
async def test_share_with_keeps_each_invited_user_once_in_the_order_given(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch):
        published = await _publish(prisma, share_with=["out", "guest", "out"])

    assert prisma.db.litellm_artifacttable.rows[published.artifact_id].shared_with_user_ids == ["out", "guest"]


@pytest.mark.asyncio
async def test_invite_follows_the_invited_account_not_whoever_holds_its_address_later(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch):
        published = await _publish(prisma, share_with=["guest"])
        prisma.db.litellm_usertable.users["out"]["user_email"] = "guest@example.com"
        prisma.db.litellm_usertable.users["guest"]["user_email"] = "renamed@example.com"

        opened = {
            user_id: await _read(
                prisma, settings(), await service.viewer_for_user(prisma, user_id), published.artifact_id
            )
            for user_id in ("guest", "out")
        }
        (listed,) = (await service.list_artifacts(prisma, settings(), OWNER)).artifacts
    assert opened == {"guest": b"<p>v1</p>", "out": None}
    assert listed.shared_with == (ArtifactRecipient(user_id="guest", user_email="renamed@example.com"),)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields",
    [
        {"tags": ["t" * 65]},
        {"tags": ["t"] * 21},
        {"share_with": ["u" * 257]},
        {"share_with": [" "]},
        {"share_with": ["u"] * 101},
    ],
)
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
            ArtifactSharingUpdate(visibility="team", share_with=("guest",)),
        )
        by_teammate = await service.update_artifact(
            prisma, settings(), TEAMMATE, published.artifact_id, ArtifactSharingUpdate(visibility="org")
        )
        made_public = await service.update_artifact(
            prisma, settings(), OWNER, published.artifact_id, ArtifactSharingUpdate(visibility="public")
        )

    row = prisma.db.litellm_artifacttable.rows[published.artifact_id]
    assert (_refusal(by_teammate), _refusal(made_public)) == (
        "Artifact not found",
        "Public links are disabled on this gateway",
    )
    assert (updated.visibility, updated.shared_with) == (
        "team",
        (ArtifactRecipient(user_id="guest", user_email="Guest@Example.com"),),
    )
    assert (row.visibility, row.shared_with_user_ids, row.title) == ("team", ["guest"], "Report")
    assert objects == before


@pytest.mark.asyncio
async def test_read_returns_none_without_touching_storage_when_the_viewer_may_not_open_it(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        published = await _publish(prisma)
        objects.clear()

        assert await _read(prisma, settings(), OUTSIDER, published.artifact_id) is None
        assert await _read(prisma, settings(), OUTSIDER, "does-not-exist") is None


@pytest.mark.asyncio
async def test_list_returns_exactly_the_artifacts_the_viewer_can_open(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch):
        private = await _publish(prisma, title="private")
        team = await _publish(prisma, title="team", visibility="team")
        org = await _publish(prisma, title="org", visibility="org")
        invited = await _publish(prisma, title="invited", share_with=["out"])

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
                if await _read(prisma, settings(), viewer, published.artifact_id) is not None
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
        await _publish(prisma, visibility="org", share_with=["guest", "root"])

        (for_owner,) = (await service.list_artifacts(prisma, settings(), OWNER)).artifacts
        (for_other,) = (await service.list_artifacts(prisma, settings(), OUTSIDER)).artifacts
    assert (for_owner.shared_with, for_other.shared_with) == (
        (
            ArtifactRecipient(user_id="guest", user_email="Guest@Example.com"),
            ArtifactRecipient(user_id="root", user_email=None),
        ),
        (),
    )


async def _listed_titles(prisma: SimpleNamespace, viewer: Viewer, **filters: object) -> list[str]:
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

        assert re.search("already have 2 artifacts", _refusal(await _try_publish(prisma, config=capped)))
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
        assert re.search(
            "republished at the same time",
            _refusal(await _try_publish(prisma, artifact_id=first.artifact_id, html="<p>loser</p>")),
        )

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
        assert prisma.db.locked == ["team-a", "owner"]

        prisma.db.litellm_teamtable.team_ids.remove("team-a")
        assert re.search("no longer exists", _refusal(await _try_publish(prisma, visibility="team")))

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
        user_id="u1", team_ids=frozenset({"team-b"}), is_admin=True, publish_team_id="team-b", key_bound=True
    )
    assert await service.viewer_for_user(prisma, "u1") == Viewer(
        user_id="u1", team_ids=frozenset({"team-a", "team-b"}), is_admin=True
    )


@pytest.mark.asyncio
async def test_team_a_key_publishes_into_team_a_and_does_not_list_team_b_artifacts(monkeypatch):
    prisma = fake_prisma({"u1": {"teams": ["team-a", "team-b"]}, "u2": {"teams": ["team-a", "team-b"]}})
    key_b = await service.viewer_for_key(prisma, UserAPIKeyAuth(user_id="u1", team_id="team-b"))
    other_b = await service.viewer_for_key(prisma, UserAPIKeyAuth(user_id="u2", team_id="team-b"))
    other_a = await service.viewer_for_key(prisma, UserAPIKeyAuth(user_id="u2", team_id="team-a"))
    with fake_s3(monkeypatch):
        published = await _publish(prisma, viewer=key_b, visibility="team")

        assert published.team_id == "team-b"
        assert [item.artifact_id for item in (await service.list_artifacts(prisma, settings(), other_b)).artifacts] == [
            published.artifact_id
        ]
        assert (await service.list_artifacts(prisma, settings(), other_a)).artifacts == ()


@pytest.mark.asyncio
async def test_a_team_key_reaches_only_what_its_user_published_with_that_teams_keys(monkeypatch):
    """A team's admins can issue or rotate a member's key for that team, so holding one must not open what the
    member published anywhere else or what was shared with the member by name."""
    prisma = fake_prisma({"u1": {"teams": ["team-a", "team-b"]}, "u2": {}})
    in_team_a = await service.viewer_for_key(prisma, UserAPIKeyAuth(user_id="u1", team_id="team-a"))
    in_team_b = await service.viewer_for_key(prisma, UserAPIKeyAuth(user_id="u1", team_id="team-b"))
    personal = await service.viewer_for_key(prisma, UserAPIKeyAuth(user_id="u1"))
    with fake_s3(monkeypatch):
        made = {
            "team-a": await _publish(prisma, viewer=in_team_a, title="a"),
            "team-b": await _publish(prisma, viewer=in_team_b, title="b"),
            "personal": await _publish(prisma, viewer=personal, title="p"),
            "invited": await _publish(prisma, viewer=Viewer(user_id="u2"), title="i", share_with=["u1"]),
        }

        reach = {
            name: sorted(item.title for item in (await service.list_artifacts(prisma, settings(), viewer)).artifacts)
            for name, viewer in (("team-a", in_team_a), ("team-b", in_team_b), ("personal", personal))
        }
        assert re.search(
            r"^Artifact not found$",
            _refusal(
                await _try_publish(
                    prisma, viewer=in_team_a, artifact_id=made["team-b"].artifact_id, html="<p>hijack</p>"
                )
            ),
        )
        assert re.search(
            r"^Artifact not found$",
            _refusal(await service.delete_artifact(prisma, settings(), in_team_a, made["personal"].artifact_id)),
        )
        session = sorted(
            item.title
            for item in (
                await service.list_artifacts(prisma, settings(), await service.viewer_for_user(prisma, "u1"))
            ).artifacts
        )

    assert reach == {"team-a": ["a"], "team-b": ["b"], "personal": ["i", "p"]}
    assert session == ["a", "b", "i", "p"]


@pytest.mark.asyncio
@pytest.mark.parametrize("created_by", [None, "u1", "root", "team-admin", "deleted-user"])
async def test_a_team_key_works_for_a_member_of_that_team_whoever_issued_it(created_by):
    prisma = fake_prisma({"u1": {"teams": ["team-a"]}, "root": {"user_role": "proxy_admin"}, "team-admin": {}})
    key = UserAPIKeyAuth(user_id="u1", team_id="team-a", created_by=created_by)

    assert await service.viewer_for_key(prisma, key) == Viewer(
        user_id="u1", team_ids=frozenset({"team-a"}), publish_team_id="team-a", key_bound=True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "why"),
    [
        (UserAPIKeyAuth(user_id="u1", team_id="team-b"), "its user is not in the team it is bound to"),
        (UserAPIKeyAuth(user_id="nobody", team_id="team-a"), "its user is not a gateway user"),
        (UserAPIKeyAuth(user_id="nobody"), "its user is not a gateway user"),
    ],
)
async def test_a_key_whose_user_is_not_a_gateway_user_in_its_team_has_no_identity(key, why):
    prisma = fake_prisma({"u1": {"teams": ["team-a"]}})

    assert await service.viewer_for_key(prisma, key) == ANONYMOUS, why


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("created_by", "speaks_for_user"),
    [
        (None, True),
        ("u1", True),
        ("root", True),
        ("default_user_id", True),
        ("org-admin", False),
        ("deleted-user", False),
    ],
)
async def test_a_personal_key_stands_for_its_user_only_when_the_user_or_a_proxy_admin_issued_it(
    created_by, speaks_for_user
):
    prisma = fake_prisma({"u1": {}, "root": {"user_role": "proxy_admin"}, "org-admin": {}})
    key = UserAPIKeyAuth(user_id="u1", created_by=created_by)

    viewer = await service.viewer_for_key(prisma, key)

    assert viewer == (Viewer(user_id="u1", key_bound=True) if speaks_for_user else ANONYMOUS)


@pytest.mark.asyncio
async def test_the_master_key_publishes_without_a_user_row_and_a_dashboard_session_key_is_bound_to_no_team(
    monkeypatch,
):
    prisma = fake_prisma({"u1": {"teams": ["team-a"]}})
    master = await service.viewer_for_key(
        prisma, UserAPIKeyAuth(user_id="default_user_id", user_role=LitellmUserRoles.PROXY_ADMIN)
    )
    session_key = await service.viewer_for_key(prisma, UserAPIKeyAuth(user_id="u1", team_id="litellm-dashboard"))
    with fake_s3(monkeypatch):
        by_master = await _publish(prisma, viewer=master)
        by_session_key = await _publish(prisma, viewer=session_key)

    assert master == Viewer(user_id="default_user_id", is_admin=True, key_bound=True)
    assert session_key == Viewer(user_id="u1", key_bound=True)
    assert (by_master.owner_user_id, by_master.team_id, by_session_key.team_id) == ("default_user_id", None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key_role", "user_role"),
    [
        (LitellmUserRoles.INTERNAL_USER_VIEW_ONLY, "internal_user_viewer"),
        (LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY, "proxy_admin_viewer"),
        (LitellmUserRoles.INTERNAL_USER, "internal_user_viewer"),
    ],
)
async def test_view_only_key_lists_its_users_artifact_but_cannot_publish_replace_or_delete(
    monkeypatch, key_role, user_role
):
    prisma = fake_prisma({"u1": {"user_role": user_role}})
    key = UserAPIKeyAuth(user_id="u1", user_role=key_role)
    with fake_s3(monkeypatch) as objects:
        published = await _publish(prisma, viewer=Viewer(user_id="u1"))
        viewer = await service.viewer_for_key(prisma, key)

        (listed,) = (await service.list_artifacts(prisma, settings(), viewer)).artifacts
        assert re.search("view-only user cannot publish", _refusal(await _try_publish(prisma, viewer=viewer)))
        assert re.search(
            "view-only user cannot publish",
            _refusal(await _try_publish(prisma, viewer=viewer, artifact_id=published.artifact_id, html="<p>v2</p>")),
        )
        assert re.search(
            r"^Artifact not found$",
            _refusal(await service.delete_artifact(prisma, settings(), viewer, published.artifact_id)),
        )

        assert (listed.artifact_id, listed.can_edit) == (published.artifact_id, False)
        assert list(objects.values()) == [b"<p>v1</p>"]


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
    assert await _read(prisma, db_settings(), OWNER, first.artifact_id) == b"<p>v2</p>"

    await service.delete_artifact(prisma, db_settings(), OWNER, first.artifact_id)
    assert contents == {}


@pytest.mark.asyncio
async def test_pages_stored_in_the_database_still_open_and_move_on_update_after_switching_to_a_bucket(monkeypatch):
    prisma = fake_prisma()
    contents = prisma.db.litellm_managedfilecontenttable.rows
    published = await _publish(prisma, config=db_settings())

    with fake_s3(monkeypatch) as objects:
        assert await _read(prisma, settings(), OWNER, published.artifact_id) == b"<p>v1</p>"

        await _publish(prisma, artifact_id=published.artifact_id, html="<p>v2</p>")

        assert contents == {}
        assert list(objects.values()) == [b"<p>v2</p>"]
        assert await _read(prisma, settings(), OWNER, published.artifact_id) == b"<p>v2</p>"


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
        shared = await _publish(prisma, share_with=["out", "mate"])

        async with prisma.tx() as tx:
            pages = await service.forget_users(tx, ["out"])
        await service.discard_pages(prisma, settings(), pages)

        rows = prisma.db.litellm_artifacttable.rows
        (listed,) = (await service.list_artifacts(prisma, settings(), OWNER)).artifacts
        assert list(rows) == [shared.artifact_id]
        assert listed.shared_with == (ArtifactRecipient(user_id="mate", user_email="mate@example.com"),)
        assert len(objects) == 1
        assert await _read(prisma, settings(), Viewer(user_id="out"), owned.artifact_id) is None
        assert await _read(prisma, settings(), Viewer(user_id="out"), shared.artifact_id) is None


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


async def _delete_the_user(prisma: SimpleNamespace, user_id: str) -> None:
    del prisma.db.litellm_usertable.users[user_id]
    async with FakeTransaction(prisma.db) as deletion:
        _ = await service.forget_users(deletion, [user_id])


@pytest.mark.asyncio
@pytest.mark.parametrize("republish", [False, True], ids=["a new page", "a republish"])
async def test_an_invite_for_a_user_deleted_while_the_page_was_being_stored_is_refused_and_leaves_nothing_behind(
    monkeypatch, republish
):
    """Deleting a user withdraws the invites that exist at that moment. One saved just after it would open the
    page for whoever is next given that user id."""
    prisma = fake_prisma()
    pages = prisma.db.litellm_managedfilecontenttable
    replaced = {"artifact_id": (await _publish(prisma, config=db_settings())).artifact_id} if republish else {}
    stored_before = dict(pages.rows)
    store = pages.create

    async def store_while_the_recipient_is_deleted(data):
        await _delete_the_user(prisma, "guest")
        return await store(data)

    monkeypatch.setattr(pages, "create", store_while_the_recipient_is_deleted)
    refused = await _try_publish(
        prisma, config=db_settings(), share_with=["guest", "mate"], html="<p>v2</p>", **replaced
    )

    assert "you can invite, and these are not: guest." in _refusal(refused)
    assert [row.shared_with_user_ids for row in prisma.db.litellm_artifacttable.rows.values()] == [[]] * republish
    assert pages.rows == stored_before


@pytest.mark.asyncio
async def test_an_invite_for_a_user_deleted_while_the_sharing_was_being_saved_is_refused(monkeypatch):
    prisma = fake_prisma()
    table = prisma.db.litellm_artifacttable
    page = (await _publish(prisma, config=db_settings())).artifact_id

    class _RecipientDeletedRightAfterTheLookup(FakeTransaction):
        async def query_raw(self, query, *args):
            found = await super().query_raw(query, *args)
            if "LiteLLM_OrganizationMembership" in query:
                await _delete_the_user(prisma, "guest")
            return found

    monkeypatch.setattr(prisma, "tx", lambda: _RecipientDeletedRightAfterTheLookup(prisma.db))
    refused = await service.update_artifact(
        prisma, db_settings(), OWNER, page, ArtifactSharingUpdate.model_validate({"share_with": ["guest", "mate"]})
    )

    assert "you can invite, and these are not: guest." in _refusal(refused)
    assert table.rows[page].shared_with_user_ids == []


@pytest.mark.asyncio
async def test_a_publish_its_caller_cancels_once_the_page_is_stored_still_saves_the_row_that_tracks_the_page(
    monkeypatch,
):
    """An MCP client can cancel a call at any moment. A page stored with no row would count against no limit and
    could be deleted by no one."""
    prisma = fake_prisma()
    pages = prisma.db.litellm_managedfilecontenttable
    store = pages.create

    with anyio.CancelScope() as caller:

        async def store_then_have_the_caller_cancel(data):
            stored = await store(data)
            caller.cancel()
            await anyio.sleep(0)
            return stored

        monkeypatch.setattr(pages, "create", store_then_have_the_caller_cancel)
        await _publish(prisma, config=db_settings())

    tracked = [row.storage_url for row in prisma.db.litellm_artifacttable.rows.values()]
    assert tracked == [f"litellm_db://{page_id}" for page_id in pages.rows]
    assert len(tracked) == 1


@pytest.mark.asyncio
async def test_a_delete_its_caller_cancels_once_the_row_is_gone_still_discards_the_page(monkeypatch):
    prisma = fake_prisma()
    table = prisma.db.litellm_artifacttable
    published = await _publish(prisma, config=db_settings())
    delete = table.delete

    with anyio.CancelScope() as caller:

        async def delete_then_have_the_caller_cancel(where):
            deleted = await delete(where)
            caller.cancel()
            await anyio.sleep(0)
            return deleted

        monkeypatch.setattr(table, "delete", delete_then_have_the_caller_cancel)
        await service.delete_artifact(prisma, db_settings(), OWNER, published.artifact_id)

    assert (table.rows, prisma.db.litellm_managedfilecontenttable.rows) == ({}, {})


@pytest.mark.asyncio
async def test_a_publish_whose_task_is_cancelled_while_its_row_is_saved_discards_the_stored_page():
    prisma = fake_prisma()

    class _CancelledOnEntry:
        async def __aenter__(self):
            asyncio.current_task().cancel()
            await asyncio.sleep(0)

        async def __aexit__(self, *_):
            return False

    prisma.tx = _CancelledOnEntry
    publishing = asyncio.ensure_future(_try_publish(prisma, config=db_settings()))
    with pytest.raises(asyncio.CancelledError):
        await publishing

    assert (prisma.db.litellm_artifacttable.rows, prisma.db.litellm_managedfilecontenttable.rows) == ({}, {})


@pytest.mark.asyncio
async def test_the_artifact_limit_counts_each_teams_keys_apart_so_one_team_cannot_use_up_a_members_allowance(
    monkeypatch,
):
    """A team's admins can issue keys for a member, so what is published with them must not count against what
    the member publishes elsewhere."""
    prisma = fake_prisma({"u1": {"teams": ["team-a", "team-b"]}})
    capped = settings().model_copy(update={"max_artifacts_per_user": 1})
    in_team_a = await service.viewer_for_key(prisma, UserAPIKeyAuth(user_id="u1", team_id="team-a"))
    in_team_b = await service.viewer_for_key(prisma, UserAPIKeyAuth(user_id="u1", team_id="team-b"))
    with fake_s3(monkeypatch) as objects:
        await _publish(prisma, viewer=in_team_a, config=capped)

        assert re.search(
            "already have 1 artifacts", _refusal(await _try_publish(prisma, viewer=in_team_a, config=capped))
        )
        elsewhere = await _publish(prisma, viewer=in_team_b, config=capped)

        assert (elsewhere.team_id, len(objects)) == ("team-b", 2)


@pytest.mark.asyncio
async def test_the_limit_is_checked_again_under_the_owners_lock_so_publishes_at_the_same_time_cannot_pass_it(
    monkeypatch,
):
    prisma = fake_prisma()
    capped = settings().model_copy(update={"max_artifacts_per_user": 1})
    table = prisma.db.litellm_artifacttable
    with fake_s3(monkeypatch) as objects:
        first_count = table.count

        async def count_before_the_rival(where=None):
            monkeypatch.setattr(table, "count", first_count)
            counted = await first_count(where)
            _ = await _publish(prisma, config=capped, title="rival")
            return counted

        monkeypatch.setattr(table, "count", count_before_the_rival)
        assert re.search("already have 1 artifacts", _refusal(await _try_publish(prisma, config=capped, title="loser")))

        assert [row.title for row in table.rows.values()] == ["rival"]
        assert len(objects) == 1


@pytest.mark.asyncio
async def test_a_publish_that_finds_its_user_deleted_stores_nothing(monkeypatch):
    """A user id can be given to someone else once the user is gone, so a publish that was in flight when its
    user was deleted must not leave a row behind for them."""
    prisma = fake_prisma()
    with fake_s3(monkeypatch) as objects:
        del prisma.db.litellm_usertable.users["owner"]

        assert re.search("user this key belongs to no longer exists", _refusal(await _try_publish(prisma)))

        assert (objects, prisma.db.litellm_artifacttable.rows) == ({}, {})


@pytest.mark.asyncio
async def test_a_republish_that_lands_just_before_a_delete_leaves_no_page_behind(monkeypatch):
    prisma = fake_prisma()
    table = prisma.db.litellm_artifacttable
    with fake_s3(monkeypatch) as objects:
        first = await _publish(prisma)
        update_many = table.update_many

        async def swap_then_lose_the_row_to_a_delete(where, data):
            swapped = await update_many(where, data)
            await service.delete_artifact(prisma, settings(), OWNER, first.artifact_id)
            return swapped

        monkeypatch.setattr(table, "update_many", swap_then_lose_the_row_to_a_delete)
        assert re.search(
            r"^Artifact not found$",
            _refusal(await _try_publish(prisma, artifact_id=first.artifact_id, html="<p>v2</p>")),
        )

        assert (objects, table.rows) == ({}, {})


@pytest.mark.asyncio
async def test_a_storage_failure_on_publish_is_reported_without_what_the_storage_said(monkeypatch):
    prisma = fake_prisma()
    failing = SimpleNamespace(
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(500, text="secret-bucket"))
        )
    )
    with fake_s3(monkeypatch):
        monkeypatch.setattr(s3_storage_backend, "get_async_httpx_client", lambda **_: failing)
        refused = _refusal(await _try_publish(prisma))

    assert refused == "The page could not be stored. Ask the gateway admin to check artifact storage."
    assert prisma.db.litellm_artifacttable.rows == {}


@pytest.mark.asyncio
async def test_a_page_in_a_bucket_the_gateway_no_longer_uses_cannot_be_read_and_its_artifact_can_still_be_deleted(
    monkeypatch,
):
    prisma = fake_prisma()
    with fake_s3(monkeypatch):
        published = await _publish(prisma)

        artifact = await service.viewable_artifact(prisma, db_settings(), OWNER, published.artifact_id)
        with pytest.raises(ValueError, match="no longer configured for"):
            await service.stored_page(prisma, db_settings(), artifact)
        await service.delete_artifact(prisma, db_settings(), OWNER, published.artifact_id)

    assert prisma.db.litellm_artifacttable.rows == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("moved_to", [db_settings(), settings()], ids=["the database", "an S3 bucket"])
async def test_a_page_left_in_azure_is_refused_as_unreachable_once_the_gateway_stores_pages_elsewhere(
    monkeypatch, moved_to
):
    prisma = fake_prisma()
    left_behind = await prisma.db.litellm_artifacttable.create(
        {
            "artifact_id": "in-azure",
            "title": "Report",
            "user_id": "owner",
            "team_id": "team-a",
            "visibility": "private",
            "storage_url": "https://account.blob.core.windows.net/pages/artifacts/in-azure/page.html",
        }
    )
    with fake_s3(monkeypatch) as objects:
        with pytest.raises(ValueError, match="no longer configured for"):
            await service.stored_page(prisma, moved_to, left_behind)
        await service.delete_artifact(prisma, moved_to, OWNER, "in-azure")

    assert (prisma.db.litellm_artifacttable.rows, objects) == ({}, {})


@pytest.mark.asyncio
async def test_with_artifacts_turned_off_a_deleted_users_pages_are_discarded_only_from_the_database(monkeypatch):
    prisma = fake_prisma()
    contents = prisma.db.litellm_managedfilecontenttable.rows
    in_database = await _publish(prisma, config=db_settings())
    with fake_s3(monkeypatch) as objects:
        in_bucket = await _publish(prisma)
        pages = [
            prisma.db.litellm_artifacttable.rows[made.artifact_id].storage_url for made in (in_database, in_bucket)
        ]

        await service.discard_pages(prisma, None, pages)

        assert (contents, len(objects)) == ({}, 1)


@pytest.mark.asyncio
async def test_listing_can_be_narrowed_to_what_the_viewer_owns_or_to_what_others_shared(monkeypatch):
    prisma = fake_prisma()
    with fake_s3(monkeypatch):
        await _publish(prisma, title="mine")
        await _publish(prisma, viewer=Viewer(user_id="mate"), title="from a teammate", visibility="org")
        await _publish(prisma, viewer=Viewer(user_id="mate"), title="not shared")

        listed = {scope: await _listed_titles(prisma, OWNER, scope=scope) for scope in ("mine", "shared", "all")}
        for_admin = {scope: await _listed_titles(prisma, ADMIN, scope=scope) for scope in ("mine", "shared", "all")}

    assert listed == {"mine": ["mine"], "shared": ["from a teammate"], "all": ["from a teammate", "mine"]}
    assert for_admin == {
        "mine": [],
        "shared": ["from a teammate", "mine", "not shared"],
        "all": ["from a teammate", "mine", "not shared"],
    }


@pytest.mark.asyncio
async def test_sharing_with_everyone_is_refused_for_anyone_but_a_proxy_admin_when_organizations_are_kept_apart(
    monkeypatch,
):
    prisma = fake_prisma()
    prisma.db.litellm_uisettings.ui_settings = {"scope_user_search_to_org": True}
    with fake_s3(monkeypatch) as objects:
        refused = _refusal(await _try_publish(prisma, visibility="org"))
        by_admin = await _publish(prisma, ADMIN, visibility="org")

        assert "only a proxy admin can share a page with every signed-in user" in refused
        assert (by_admin.visibility, len(objects)) == ("org", 1)
        assert await _read(prisma, settings(), OUTSIDER, by_admin.artifact_id) == b"<p>v1</p>"
        assert await _listed_titles(prisma, OUTSIDER) == ["Report"]


def _keep_organizations_apart(prisma: SimpleNamespace) -> None:
    prisma.db.litellm_uisettings.ui_settings = {"scope_user_search_to_org": True}


@pytest.mark.asyncio
async def test_keeping_organizations_apart_takes_effect_on_a_worker_that_still_caches_the_old_setting(monkeypatch):
    """Another worker saved the setting, so this one keeps the old value in its cache for up to ten minutes."""
    prisma = fake_prisma()
    cached_before_the_change = StateCache()
    await cached_before_the_change.async_set_cache(
        key=UI_SETTINGS_CACHE_KEY, value={"scope_user_search_to_org": False}, ttl=UI_SETTINGS_CACHE_TTL
    )
    monkeypatch.setattr(proxy_server, "ui_settings_cache", cached_before_the_change)
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)
    page = (await _publish(prisma, config=db_settings(), visibility="org")).artifact_id
    opened_before = await _read(prisma, db_settings(), OUTSIDER, page)

    _keep_organizations_apart(prisma)

    assert (opened_before, await _read(prisma, db_settings(), OUTSIDER, page)) == (b"<p>v1</p>", None)
    assert await _listed_titles(prisma, OUTSIDER) == []


@pytest.mark.asyncio
async def test_a_page_an_admin_shared_with_everyone_stays_open_when_its_owner_saves_it_with_the_visibility_unchanged():
    """The Share dialog sends the current visibility back with every save, so a save that only edits the invite
    list must neither be refused nor withdraw what the admin shared. Taking the page back is the owner's to do,
    sharing it again is not."""
    prisma = fake_prisma()
    _keep_organizations_apart(prisma)
    page = (await _publish(prisma, config=db_settings())).artifact_id

    async def set_sharing(viewer: Viewer, **sharing: object) -> ArtifactSummary | Refused:
        update = ArtifactSharingUpdate.model_validate(sharing)
        return await service.update_artifact(prisma, db_settings(), viewer, page, update)

    async def opens_for_an_outsider() -> bool:
        return await _read(prisma, db_settings(), OUTSIDER, page) is not None

    by_admin = await set_sharing(ADMIN, visibility="org")
    after_the_admin = await opens_for_an_outsider()
    saved_unchanged = await set_sharing(OWNER, visibility="org", share_with=[])
    after_the_owner_saved = await opens_for_an_outsider()
    taken_back = await set_sharing(OWNER, visibility="private")
    after_taking_back = await opens_for_an_outsider()
    shared_again = await set_sharing(OWNER, visibility="org")

    assert not isinstance(by_admin, Refused) and not isinstance(saved_unchanged, Refused)
    assert not isinstance(taken_back, Refused)
    assert (after_the_admin, after_the_owner_saved, after_taking_back) == (True, True, False)
    assert "only a proxy admin can share a page with every signed-in user" in _refusal(shared_again)


@pytest.mark.asyncio
async def test_a_page_its_owner_shared_with_everyone_closes_when_organizations_are_kept_apart_until_an_admin_saves_it():
    prisma = fake_prisma()
    page = (await _publish(prisma, config=db_settings(), visibility="org")).artifact_id
    opened_before = await _read(prisma, db_settings(), OUTSIDER, page)
    _keep_organizations_apart(prisma)

    closed = await _read(prisma, db_settings(), OUTSIDER, page)
    republished = await _try_publish(prisma, config=db_settings(), artifact_id=page, visibility="org", html="<p>v2</p>")
    still_closed = await _read(prisma, db_settings(), OUTSIDER, page)
    approved = await service.update_artifact(
        prisma, db_settings(), ADMIN, page, ArtifactSharingUpdate(visibility=ArtifactVisibility.ORG)
    )

    assert (opened_before, closed, still_closed) == (b"<p>v1</p>", None, None)
    assert not isinstance(republished, Refused) and not isinstance(approved, Refused)
    assert await _read(prisma, db_settings(), OUTSIDER, page) == b"<p>v2</p>"


@pytest.mark.asyncio
async def test_a_page_is_stored_in_the_bucket_as_opaque_bytes_that_no_browser_would_render(monkeypatch):
    """Served straight from a bucket that was opened to the web, a page stored as HTML would run with none of the
    sandboxing the gateway serves it under."""
    stored_as = []

    def record(request: httpx.Request) -> httpx.Response:
        stored_as.append(request.headers["content-type"])
        return httpx.Response(200)

    recording = SimpleNamespace(client=httpx.AsyncClient(transport=httpx.MockTransport(record)))
    with fake_s3(monkeypatch):
        monkeypatch.setattr(s3_storage_backend, "get_async_httpx_client", lambda **_: recording)
        await _publish(fake_prisma())

    assert stored_as == ["application/octet-stream"]
