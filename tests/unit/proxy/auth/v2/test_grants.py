from typing import Final

import pytest

from litellm.proxy.auth.v2.grants import Grant, GrantAction, UserTarget, parse_grants, store_grants

OWN: Final = {"action": "models.read", "target": {"user_id": "owner"}}


def test_stored_grants_read_back_as_the_grants_that_were_stored() -> None:
    grants: Final = tuple(Grant(action=action, target=UserTarget(user_id="owner")) for action in GrantAction)
    assert parse_grants(store_grants(grants)) == grants


def test_a_grant_is_stored_as_its_action_on_its_user_target() -> None:
    assert store_grants((Grant(action=GrantAction.MODELS_READ, target=UserTarget(user_id="owner")),)) == [OWN]


@pytest.mark.parametrize(
    "stored",
    [
        None,
        "models.read",
        OWN,
        [{"action": "keys.write", "target": {"user_id": "owner"}}],
        [{"action": "models.read"}],
        [{"action": "models.read", "target": {"team_id": "team"}}],
        [{"action": "models.read", "target": {"user_id": "owner", "team_id": "team"}}],
        [{**OWN, "resource": "*"}],
        [OWN, {"action": "keys.write", "target": {"user_id": "owner"}}],
    ],
    ids=[
        "null",
        "bare_scope",
        "one_grant_outside_a_list",
        "unknown_action",
        "no_target",
        "unknown_target_kind",
        "extra_target_field",
        "extra_grant_field",
        "one_unknown_grant_beside_a_known_one",
    ],
)
def test_stored_grants_that_do_not_parse_grant_nothing(stored: object) -> None:
    assert parse_grants(stored) == ()
