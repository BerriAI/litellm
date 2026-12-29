"""While the switch is off, a permission row prints its account map as it did before."""

from typing import Final

import pytest

from litellm.models.object_permission import LiteLLM_ObjectPermissionTable


@pytest.mark.parametrize("grants", (None, {"srv": "Reader"}))
def test_a_permission_row_prints_its_account_map(grants: dict[str, str] | None) -> None:
    row: Final = LiteLLM_ObjectPermissionTable(object_permission_id="p", mcp_auth_profiles=grants)
    assert repr(row).endswith(f"mcp_auth_profiles={grants!r})")
