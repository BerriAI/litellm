from itertools import product
from types import SimpleNamespace

import pytest

from litellm.proxy.artifacts.access import ANONYMOUS, Audience, Viewer, can_edit, can_view, listing_filter, owned_filter
from tests.unit.proxy.artifacts.fakes import matches

OWNER = Viewer(user_id="owner", team_ids=frozenset({"team-a", "team-b"}))
OWNER_TEAM_A_KEY = Viewer(user_id="owner", team_ids=frozenset({"team-a"}), publish_team_id="team-a", key_bound=True)
OWNER_TEAM_B_KEY = Viewer(user_id="owner", team_ids=frozenset({"team-b"}), publish_team_id="team-b", key_bound=True)
OWNER_PERSONAL_KEY = Viewer(user_id="owner", key_bound=True)
VIEW_ONLY_OWNER = Viewer(user_id="owner", team_ids=frozenset({"team-a"}), read_only=True)
TEAMMATE = Viewer(user_id="mate", team_ids=frozenset({"team-a"}))
TEAMMATE_KEY = Viewer(user_id="mate", team_ids=frozenset({"team-a"}), publish_team_id="team-a", key_bound=True)
OUTSIDER = Viewer(user_id="out", team_ids=frozenset({"team-c"}))
GUEST = Viewer(user_id="guest")
GUEST_PERSONAL_KEY = Viewer(user_id="guest", key_bound=True)
GUEST_TEAM_KEY = Viewer(user_id="guest", team_ids=frozenset({"team-c"}), publish_team_id="team-c", key_bound=True)
ADMIN = Viewer(user_id="root", is_admin=True)
EVERY_VIEWER = (
    OWNER,
    OWNER_TEAM_A_KEY,
    OWNER_TEAM_B_KEY,
    OWNER_PERSONAL_KEY,
    VIEW_ONLY_OWNER,
    TEAMMATE,
    TEAMMATE_KEY,
    OUTSIDER,
    GUEST,
    GUEST_PERSONAL_KEY,
    GUEST_TEAM_KEY,
    ADMIN,
    ANONYMOUS,
)

OPEN = Audience()
PUBLIC_LINKS = Audience(public_links=True)
ORGANIZATIONS_KEPT_APART = Audience(everyone=False)


def _artifact(
    visibility: str, invited: tuple[str, ...] = (), team_id: str | None = "team-a", shared_by_admin: bool = False
) -> SimpleNamespace:
    return SimpleNamespace(
        artifact_id="a",
        user_id="owner",
        team_id=team_id,
        visibility=visibility,
        shared_with_user_ids=list(invited),
        shared_by_admin=shared_by_admin,
    )


EVERY_ARTIFACT = tuple(
    _artifact(visibility, invited, team_id, shared_by_admin)
    for visibility, invited, team_id, shared_by_admin in product(
        ("private", "team", "org", "public", "unknown"), ((), ("guest",)), ("team-a", "team-b", None), (False, True)
    )
)


@pytest.mark.parametrize(
    ("visibility", "viewer", "allowed"),
    [
        ("private", OWNER, True),
        ("private", ADMIN, True),
        ("private", TEAMMATE, False),
        ("private", ANONYMOUS, False),
        ("team", TEAMMATE, True),
        ("team", TEAMMATE_KEY, True),
        ("team", OUTSIDER, False),
        ("team", ANONYMOUS, False),
        ("org", OUTSIDER, True),
        ("org", GUEST_TEAM_KEY, True),
        ("org", ANONYMOUS, False),
        ("public", OUTSIDER, False),
        ("public", ANONYMOUS, False),
        ("unknown", OUTSIDER, False),
    ],
)
def test_who_can_view_with_public_links_off(visibility, viewer, allowed):
    assert can_view(_artifact(visibility), viewer, OPEN) is allowed


@pytest.mark.parametrize("viewer", [ANONYMOUS, OUTSIDER])
def test_public_artifact_opens_for_anyone_only_when_public_links_are_on(viewer):
    assert can_view(_artifact("public"), viewer, PUBLIC_LINKS) is True
    assert can_view(_artifact("private"), viewer, PUBLIC_LINKS) is False


@pytest.mark.parametrize(
    ("viewer", "allowed"), [(OUTSIDER, False), (TEAMMATE, False), (OWNER, True), (ADMIN, True), (ANONYMOUS, False)]
)
def test_a_page_shared_with_everyone_opens_only_for_its_owner_and_admins_when_organizations_are_kept_apart(
    viewer, allowed
):
    assert can_view(_artifact("org"), viewer, ORGANIZATIONS_KEPT_APART) is allowed


@pytest.mark.parametrize(
    ("viewer", "allowed"), [(OUTSIDER, True), (TEAMMATE, True), (GUEST_TEAM_KEY, True), (ANONYMOUS, False)]
)
def test_a_page_a_proxy_admin_shared_with_everyone_opens_for_every_signed_in_user_when_organizations_are_kept_apart(
    viewer, allowed
):
    assert can_view(_artifact("org", shared_by_admin=True), viewer, ORGANIZATIONS_KEPT_APART) is allowed


@pytest.mark.parametrize("visibility", ["private", "team", "public", "unknown"])
def test_an_admins_earlier_sharing_opens_nothing_once_the_page_is_no_longer_shared_with_everyone(visibility):
    taken_back = _artifact(visibility, shared_by_admin=True)

    assert can_view(taken_back, OUTSIDER, ORGANIZATIONS_KEPT_APART) is False


@pytest.mark.parametrize(
    ("viewer", "team_of_artifact", "owns"),
    [
        (OWNER, "team-a", True),
        (OWNER, "team-b", True),
        (OWNER, None, True),
        (OWNER_TEAM_A_KEY, "team-a", True),
        (OWNER_TEAM_A_KEY, "team-b", False),
        (OWNER_TEAM_A_KEY, None, False),
        (OWNER_PERSONAL_KEY, None, True),
        (OWNER_PERSONAL_KEY, "team-a", False),
        (TEAMMATE_KEY, "team-a", False),
    ],
)
def test_a_key_owns_only_what_its_user_published_in_the_keys_own_team(viewer, team_of_artifact, owns):
    artifact = _artifact("private", team_id=team_of_artifact)

    assert (can_view(artifact, viewer, OPEN), can_edit(artifact, viewer)) == (owns, owns)


@pytest.mark.parametrize(
    ("viewer", "allowed"),
    [(GUEST, True), (GUEST_PERSONAL_KEY, True), (GUEST_TEAM_KEY, False), (OUTSIDER, False), (TEAMMATE, False)],
)
def test_an_invite_is_followed_by_the_invited_user_and_their_personal_key_but_not_by_a_team_key(viewer, allowed):
    assert can_view(_artifact("private", invited=("guest",)), viewer, OPEN) is allowed


def test_team_artifact_without_a_team_is_not_open_to_viewers_without_a_team():
    assert can_view(_artifact("team", team_id=None), GUEST, OPEN) is False


@pytest.mark.parametrize(
    ("viewer", "allowed"),
    [
        (OWNER, True),
        (ADMIN, True),
        (VIEW_ONLY_OWNER, False),
        (TEAMMATE, False),
        (GUEST, False),
        (ANONYMOUS, False),
    ],
)
def test_only_the_owner_or_an_admin_can_edit_and_a_view_only_role_cannot(viewer, allowed):
    assert can_edit(_artifact("team", invited=("guest",)), viewer) is allowed


@pytest.mark.parametrize("audience", [OPEN, PUBLIC_LINKS, ORGANIZATIONS_KEPT_APART])
@pytest.mark.parametrize("viewer", EVERY_VIEWER)
def test_the_listing_holds_exactly_the_artifacts_the_viewer_can_open_apart_from_link_only_public_ones(viewer, audience):
    listed = [matches(artifact, listing_filter(viewer, audience)) for artifact in EVERY_ARTIFACT]
    opens_without_a_public_link = [
        can_view(artifact, viewer, Audience(everyone=audience.everyone)) for artifact in EVERY_ARTIFACT
    ]

    assert listed == opens_without_a_public_link


@pytest.mark.parametrize("viewer", [viewer for viewer in EVERY_VIEWER if viewer.user_id and not viewer.is_admin])
def test_the_owned_filter_holds_exactly_the_artifacts_the_viewer_owns(viewer):
    assert [matches(artifact, owned_filter(viewer)) for artifact in EVERY_ARTIFACT] == [
        can_edit(artifact, Viewer(**{**_fields(viewer), "read_only": False})) for artifact in EVERY_ARTIFACT
    ]


def _fields(viewer: Viewer) -> dict[str, object]:
    return {name: getattr(viewer, name) for name in Viewer.__slots__}
