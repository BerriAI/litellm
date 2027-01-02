from typing import Final

import pytest
from fastapi import HTTPException

from litellm.models.object_permission import StoredProfileGrantError
from litellm.proxy.management_helpers.mcp_auth_assignment_types import (
    NothingToWrite,
    NotProxyAdmin,
    WriteAssignment,
    map_to_write,
    with_permission_fields,
)
from litellm.proxy.mcp_server.stored_auth_profiles import LoadedAuthProfiles, load_auth_profiles


def test_a_check_says_what_to_save_and_raises_its_refusal() -> None:
    assert map_to_write(NothingToWrite()) is None
    assert map_to_write(WriteAssignment({"tickets": "Reader"})) == {"tickets": "Reader"}
    with pytest.raises(HTTPException) as refused:
        map_to_write(NotProxyAdmin())
    assert refused.value.status_code == 403


@pytest.mark.parametrize("grants", ({"tickets": "Reader"}, StoredProfileGrantError.UNREADABLE))
def test_a_key_answer_takes_the_map_on_its_permission(grants: dict[str, str] | StoredProfileGrantError) -> None:
    info: Final = {"key_alias": "k", "object_permission": {"mcp_servers": ["tickets"]}}
    assert with_permission_fields(info, {"mcp_auth_profiles": grants}) == {
        "key_alias": "k",
        "object_permission": {"mcp_servers": ["tickets"], "mcp_auth_profiles": grants},
    }


@pytest.mark.parametrize(("stored", "unreadable"), ((None, False), ("not a list", True)))
def test_a_column_without_readable_accounts_loads_none(stored: str | None, unreadable: bool) -> None:
    assert load_auth_profiles("tickets", stored, signing_key="") == LoadedAuthProfiles(None, unreadable=unreadable)
