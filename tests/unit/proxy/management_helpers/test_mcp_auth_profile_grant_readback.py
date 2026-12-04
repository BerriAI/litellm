from typing import Final

import pytest

from litellm.models.object_permission import StoredProfileGrantError
from litellm.proxy.management_helpers.mcp_auth_profile_grant_readback import row_with_stored_grants

_STORED: Final = {"p1": {"tickets": "Reader"}}


def test_a_row_names_the_grants_stored_for_its_permission() -> None:
    row: Final = {"object_permission_id": "p1", "object_permission": {"mcp_servers": ["tickets"]}, "key_alias": "k"}

    assert row_with_stored_grants(row, _STORED) == {
        "object_permission_id": "p1",
        "object_permission": {"mcp_servers": ["tickets"], "mcp_auth_profiles": {"tickets": "Reader"}},
        "key_alias": "k",
    }
    assert "mcp_auth_profiles" not in row["object_permission"]


@pytest.mark.parametrize(
    "row",
    [
        {"object_permission_id": "p2", "object_permission": {"mcp_servers": []}},
        {"object_permission_id": None, "object_permission": None},
        {"object_permission_id": "p1"},
    ],
)
def test_a_row_without_stored_grants_comes_back_unchanged(row: dict[str, object]) -> None:
    assert row_with_stored_grants(row, _STORED) == row


def test_a_row_with_unreadable_stored_grants_keeps_the_unreadable_marker() -> None:
    row: Final = {"object_permission_id": "p-bad", "object_permission": {"mcp_servers": ["tickets"]}}
    assert row_with_stored_grants(row, {"p-bad": StoredProfileGrantError.UNREADABLE}) == {
        "object_permission_id": "p-bad",
        "object_permission": {"mcp_servers": ["tickets"], "mcp_auth_profiles": "unreadable"},
    }
