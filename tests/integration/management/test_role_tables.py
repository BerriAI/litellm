import uuid
from typing import Final

import psycopg
import pytest
from integration._support.client import Scenario
from integration._support.database import read_rows, write_rows

ASSIGN: Final = 'INSERT INTO "LiteLLM_RoleAssignment" (user_id, role_id, assigned_by) VALUES (%s, %s, %s)'
HELD: Final = 'SELECT role_id FROM "LiteLLM_RoleAssignment" WHERE user_id = %s'
DELETE_USER: Final = 'DELETE FROM "LiteLLM_UserTable" WHERE user_id = %s'


def test_a_person_holds_a_role_once_and_loses_it_when_deleted(scenario: Scenario) -> None:
    user_id: Final = f"role-holder-{uuid.uuid4().hex}"
    write_rows('INSERT INTO "LiteLLM_UserTable" (user_id) VALUES (%s)', (user_id,))
    scenario.cleanups.callback(write_rows, DELETE_USER, (user_id,))
    write_rows(ASSIGN, (user_id, "mcp-viewer", "admin"))
    with pytest.raises(psycopg.errors.UniqueViolation):
        write_rows(ASSIGN, (user_id, "mcp-viewer", "admin"))
    assert read_rows(HELD, (user_id,)) == [{"role_id": "mcp-viewer"}]

    write_rows(DELETE_USER, (user_id,))
    assert read_rows(HELD, (user_id,)) == []


def test_a_role_is_held_only_by_someone_who_exists() -> None:
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        write_rows(ASSIGN, ("nobody", "mcp-viewer", "admin"))
