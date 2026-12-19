"""When roles are read, when they are not, and what happens when they cannot be."""

from typing import Final

import pytest
from integration._support.client import Scenario
from integration._support.roles import Person, person

pytestmark: Final = pytest.mark.xdist_group("role_tables")


def test_an_impersonated_request_has_the_targets_roles(scenario: Scenario) -> None:
    actor: Final = person(scenario, "mcp-auditor", permissions={"impersonate": True})
    plain: Final = person(scenario)
    auditor: Final = person(scenario, "mcp-auditor")

    def audit_as(who: Person) -> int:
        headers: Final = {"X-LiteLLM-Impersonate-User": who.user_id}
        return scenario.gateway.request("GET", "/audit", key=actor.key, headers=headers).status_code

    assert audit_as(auditor) == 200
    assert audit_as(plain) in (401, 403)
