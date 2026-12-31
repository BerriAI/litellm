import uuid
from hashlib import sha256
from typing import Final

import psycopg
import pytest
from integration._support.client import Scenario, object_value
from integration._support.database import read_rows, write_rows

ASSIGN: Final = 'INSERT INTO "LiteLLM_RoleAssignment" (user_id, role_id, assigned_by) VALUES (%s, %s, %s)'
HELD: Final = 'SELECT role_id FROM "LiteLLM_RoleAssignment" WHERE user_id = %s'
DELETE_USER: Final = 'DELETE FROM "LiteLLM_UserTable" WHERE user_id = %s'


def test_a_person_holds_a_role_once_and_loses_it_when_deleted(scenario: Scenario) -> None:
    user_id: Final = f"role-holder-{uuid.uuid4().hex}"
    write_rows('INSERT INTO "LiteLLM_UserTable" (user_id) VALUES (%s)', (user_id,))
    scenario.cleanups.callback(write_rows, DELETE_USER, (user_id,))
    write_rows(ASSIGN, (user_id, "some-role", "admin"))
    with pytest.raises(psycopg.errors.UniqueViolation):
        write_rows(ASSIGN, (user_id, "some-role", "admin"))
    assert read_rows(HELD, (user_id,)) == [{"role_id": "some-role"}]

    write_rows(DELETE_USER, (user_id,))
    assert read_rows(HELD, (user_id,)) == []


def test_a_role_is_held_only_by_someone_who_exists() -> None:
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        write_rows(ASSIGN, ("nobody", "some-role", "admin"))


STORED: Final = 'SELECT role_ids FROM "LiteLLM_VerificationToken" WHERE token = %s'


def test_a_keys_stored_roles_outlast_an_edit_and_a_new_secret_and_are_not_shown(scenario: Scenario) -> None:
    key: Final = str(scenario.gateway.post("/key/generate", {})["key"])
    token: Final = sha256(key.encode()).hexdigest()
    assert read_rows(STORED, (token,)) == [{"role_ids": None}]
    write_rows('UPDATE "LiteLLM_VerificationToken" SET role_ids = ARRAY[%s] WHERE token = %s', ("some-role", token))

    scenario.gateway.post("/key/update", {"key": key, "max_budget": 5})
    assert "role_ids" not in object_value(scenario.gateway.get("/key/info", {"key": token})["info"])
    regenerated: Final = str(scenario.gateway.post(f"/key/{token}/regenerate", {})["key"])
    scenario.cleanups.callback(scenario.delete_key, regenerated)
    assert read_rows(STORED, (sha256(regenerated.encode()).hexdigest(),)) == [{"role_ids": ["some-role"]}]
