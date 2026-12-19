import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Final
from urllib.parse import quote

import httpx
from integration._support.client import Gateway, Scenario, string_value
from integration._support.database import read_rows

ROLES: Final = "/management/v1/roles"
WAITING: Final = """
SELECT count(*)::int AS count FROM pg_stat_activity
WHERE datname = current_database() AND wait_event_type = 'Lock' AND query LIKE %s
"""


@dataclass(frozen=True, slots=True)
class Person:
    user_id: str
    key: str


def roles_of_user(user_id: str) -> str:
    return f"/management/v1/users/{quote(user_id, safe='')}/roles"


def role_of_user(user_id: str, role_id: str) -> str:
    return f"{roles_of_user(user_id)}/{role_id}"


def waiting_on(table: str) -> int:
    return int(str(read_rows(WAITING, (f"%{table}%",))[0]["count"]))


def unique(prefix: str = "roles") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def custom_role(scenario: Scenario, *permissions: str) -> str:
    response: Final = scenario.gateway.request("POST", ROLES, {"name": unique(), "permissions": list(permissions)})
    assert response.status_code == 201, response.text
    role_id: Final = string_value(response.json()["role_id"])
    scenario.cleanups.callback(scenario.gateway.request, "DELETE", f"{ROLES}/{role_id}")
    return role_id


def assign(gateway: Gateway, user_id: str, role_id: str) -> None:
    response: Final = gateway.request("PUT", role_of_user(user_id, role_id))
    assert response.status_code == 204, response.text


def person(scenario: Scenario, *role_ids: str, user_role: str = "internal_user", **key_fields: object) -> Person:
    user_id: Final = scenario.user(user_role=user_role)
    for role_id in role_ids:
        assign(scenario.gateway, user_id, role_id)
    return Person(user_id, scenario.key(user_id=user_id, **key_fields))


def holder(scenario: Scenario, *permissions: str, user_role: str = "internal_user") -> Person:
    return person(scenario, custom_role(scenario, *permissions), user_role=user_role)


@contextmanager
def second_proxy(gateway: Gateway) -> Iterator[Gateway]:
    """Another proxy on the same database and Redis."""
    with httpx.Client(base_url=os.environ["INTEGRATION_PEER_URL"], timeout=15, trust_env=False) as client:
        yield replace(gateway, client=client)
