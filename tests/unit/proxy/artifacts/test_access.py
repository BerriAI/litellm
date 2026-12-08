from types import SimpleNamespace

import pytest

from litellm.proxy.artifacts.access import ANONYMOUS, Viewer, can_edit, can_view, listing_filter

OWNER = Viewer(user_id="owner", email="owner@example.com", team_ids=frozenset({"team-a"}))
TEAMMATE = Viewer(user_id="mate", email="mate@example.com", team_ids=frozenset({"team-a"}))
OUTSIDER = Viewer(user_id="out", email="out@example.com", team_ids=frozenset({"team-b"}))
INVITED = Viewer(user_id="guest", email="guest@example.com")
NO_EMAIL = Viewer(user_id="svc")
ADMIN = Viewer(user_id="root", is_admin=True)


def _artifact(visibility: str, shared_with: tuple[str, ...] = (), team_id: str | None = "team-a") -> SimpleNamespace:
    return SimpleNamespace(user_id="owner", team_id=team_id, visibility=visibility, shared_with=list(shared_with))


@pytest.mark.parametrize(
    ("visibility", "viewer", "allowed"),
    [
        ("private", OWNER, True),
        ("private", ADMIN, True),
        ("private", TEAMMATE, False),
        ("private", ANONYMOUS, False),
        ("team", TEAMMATE, True),
        ("team", OUTSIDER, False),
        ("team", ANONYMOUS, False),
        ("org", OUTSIDER, True),
        ("org", NO_EMAIL, True),
        ("org", ANONYMOUS, False),
        ("public", OUTSIDER, False),
        ("public", ANONYMOUS, False),
        ("unknown", OUTSIDER, False),
    ],
)
def test_who_can_view_with_public_links_off(visibility, viewer, allowed):
    assert can_view(_artifact(visibility), viewer, allow_public_links=False) is allowed


@pytest.mark.parametrize("viewer", [ANONYMOUS, OUTSIDER])
def test_public_artifact_opens_for_anyone_only_when_public_links_are_on(viewer):
    assert can_view(_artifact("public"), viewer, allow_public_links=True) is True
    assert can_view(_artifact("private"), viewer, allow_public_links=True) is False


def test_invited_email_can_view_a_private_artifact_and_others_cannot():
    artifact = _artifact("private", shared_with=("guest@example.com",))

    assert can_view(artifact, INVITED, allow_public_links=False) is True
    assert can_view(artifact, OUTSIDER, allow_public_links=False) is False
    assert can_view(artifact, NO_EMAIL, allow_public_links=False) is False


def test_team_artifact_without_a_team_is_not_open_to_viewers_without_a_team():
    assert can_view(_artifact("team", team_id=None), NO_EMAIL, allow_public_links=False) is False


@pytest.mark.parametrize(
    ("viewer", "allowed"), [(OWNER, True), (ADMIN, True), (TEAMMATE, False), (INVITED, False), (ANONYMOUS, False)]
)
def test_only_the_owner_or_an_admin_can_edit(viewer, allowed):
    assert can_edit(_artifact("team", shared_with=("guest@example.com",)), viewer) is allowed


def test_listing_filter_matches_nothing_for_a_viewer_without_identity():
    assert listing_filter(ANONYMOUS) == {"artifact_id": "__no_match__"}


def test_listing_filter_is_unrestricted_only_for_admins():
    assert listing_filter(ADMIN) is None


def test_listing_filter_for_a_user_covers_owned_org_invited_and_team_rows():
    assert listing_filter(TEAMMATE) == {
        "OR": [
            {"user_id": "mate"},
            {"visibility": "org"},
            {"shared_with": {"has": "mate@example.com"}},
            {"visibility": "team", "team_id": {"in": ["team-a"]}},
        ]
    }


def test_listing_filter_without_email_or_teams_has_no_invite_or_team_clause():
    assert listing_filter(NO_EMAIL) == {"OR": [{"user_id": "svc"}, {"visibility": "org"}]}
