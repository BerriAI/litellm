import base64
import copy
import json
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import timedelta
from functools import partial, reduce
from typing import Final
from unittest.mock import MagicMock

import pytest
from pydantic import JsonValue, TypeAdapter

from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.proxy import proxy_server
from litellm.proxy.agent_endpoints.agent_snapshot import AgentSnapshot, seal, unseal
from litellm.proxy.auth.master_key_boot_check import (
    MIGRATE_FROM_MASTER_KEY_ENV_VAR,
    MIGRATE_FROM_SALT_KEY_ENV_VAR,
    SALT_KEY_ENV_VAR,
)
from litellm.proxy.common_utils.encrypt_decrypt_utils import (
    ALGO_AES_GCM,
    ENCRYPTION_ALGORITHM_SETTING,
    V2_GCM_PREFIX,
    decrypt_if_encrypted_with,
    encrypt_secret_map,
    encrypt_value_helper,
)
from litellm.proxy.db.master_key_migration import (
    _SECRET_COLUMNS,
    Migrated,
    MigrationFailed,
    NothingToMigrate,
    ProfileRotation,
    SaltKeyStoredInDatabaseError,
    count_values_encrypted_with,
    describe_outcome,
    migrate_from_previous_master_key,
    migrate_from_salt_key_if_requested,
    migrate_if_requested,
    reencrypt_auth_profile_secrets,
    reencrypt_stored_values,
    replace_ciphertexts,
    stored_auth_profile_sets,
)
from litellm.proxy.management_endpoints.key_management_endpoints import reencrypt_credentials_for_aes_migration
from tests._master_key import MASTER_KEY

PREVIOUS_KEY = MASTER_KEY
NEW_KEY = "sk-qa-9f2c1e7a44b0d3"
UNRELATED_KEY = "sk-some-other-deployment"

Tables = dict[str, list[dict[str, object]]]


@pytest.fixture(autouse=True)
def _legacy_algorithm_and_no_salt_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(SALT_KEY_ENV_VAR, raising=False)
    monkeypatch.setattr(proxy_server, "general_settings", {})


def _encrypted(plaintext: str, key: str = PREVIOUS_KEY) -> str:
    return str(encrypt_value_helper(plaintext, new_encryption_key=key))


class _FakeDatabase:
    readable_history_columns: tuple[str, ...] = ("id", "config")

    def __init__(self, tables: Tables, tables_missing_from_the_schema: frozenset[str] = frozenset()) -> None:
        self.tables = tables
        self.tables_missing_from_the_schema = tables_missing_from_the_schema
        self.writes: list[tuple[str, str, str]] = []

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        if "information_schema.columns" in query:
            assert "table_schema = ANY (current_schemas(false))" in query
            return [
                {"table_name": secret_column.table, "column_name": secret_column.column}
                for secret_column in _SECRET_COLUMNS
                if secret_column.table not in self.tables_missing_from_the_schema
            ]
        if "pg_attribute" in query:
            columns = self.readable_history_columns if "LiteLLM_AgentRevision" in self.tables else ()
            return [{"column_name": name} for name in columns]
        if 'FROM "LiteLLM_AgentRevision"' in query:
            assert query == (
                'SELECT "id", "config" FROM "LiteLLM_AgentRevision" '
                'WHERE "config" IS NOT NULL AND "id" > $1 ORDER BY "id" LIMIT 100'
            )
            later = (
                dict(row)
                for row in self.tables["LiteLLM_AgentRevision"]
                if row["config"] is not None and str(row["id"]) > str(args[0])
            )
            return sorted(later, key=lambda row: str(row["id"]))[:100]
        select = re.fullmatch(
            r'SELECT "(\w+)", "(\w+)" FROM "(\w+)" WHERE "\2" IS NOT NULL(.*?)( ORDER BY "\1" COLLATE "C")?', query
        )
        assert select is not None, query
        primary_key, column, table, row_filter, ordered = select.groups()
        assert row_filter in ("", f" AND \"{column}\"::text LIKE '%litellm_enc::%'")
        assert table not in self.tables_missing_from_the_schema, f'relation "{table}" does not exist'
        rows = [
            {primary_key: row[primary_key], column: json.loads(json.dumps(row[column]))}
            for row in self.tables.get(table, [])
            if row.get(column) is not None and (not row_filter or "litellm_enc::" in json.dumps(row[column]))
        ]
        return sorted(rows, key=lambda row: str(row[primary_key])) if ordered else rows

    async def execute_raw(self, query: str, *args: object) -> int:
        update = re.fullmatch(r'UPDATE "(\w+)" SET "(\w+)" = \$1(::jsonb|) WHERE "(\w+)" = \$2 AND "\2" = \$3\3', query)
        assert update is not None, query
        table, column, json_cast, primary_key = update.groups()
        new_value, row_id, expected = (
            json.loads(str(arg)) if json_cast and index != 1 else arg for index, arg in enumerate(args)
        )
        matching = [row for row in self.tables[table] if row[primary_key] == row_id and row[column] == expected]
        for row in matching:
            row[column] = new_value
            self.writes.append((table, column, str(row_id)))
        return len(matching)


class _DatabaseThatMustNotBeTouched:
    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        raise AssertionError(f"unexpected read: {query}")

    async def execute_raw(self, query: str, *args: object) -> int:
        raise AssertionError(f"unexpected write: {query}")


def _seeded_tables() -> Tables:
    return {
        "LiteLLM_ProxyModelTable": [
            {
                "model_id": "model-1",
                "litellm_params": {
                    "api_key": _encrypted("provider-key"),
                    "model": _encrypted("openai/gpt-5.4-mini"),
                    "rpm": 10,
                    "use_in_pass_through": False,
                    "api_base": None,
                },
            },
            {"model_id": "model-2", "litellm_params": {"api_key": _encrypted("other-deployment", UNRELATED_KEY)}},
        ],
        "LiteLLM_Config": [
            {"param_name": "environment_variables", "param_value": {"LANGFUSE_SECRET_KEY": _encrypted("env-secret")}},
            {"param_name": "general_settings", "param_value": {"proxy_batch_write_at": 10, "ui_name": "plain text"}},
            {"param_name": "cleared", "param_value": None},
        ],
        "LiteLLM_MCPServerTable": [
            {
                "server_id": "mcp-1",
                "credentials": {"auth_value": _encrypted("mcp-token"), "aws_region_name": "us-east-1"},
                "additional_auth": [
                    {
                        "id": "Build",
                        "auth_type": "oauth2",
                        "oauth2_flow": "client_credentials",
                        "token_url": "https://issuer.invalid/token",
                        "client_id": _encrypted("build-client"),
                        "client_secret": _encrypted("build-secret"),
                    },
                    {
                        "id": "Foreign",
                        "auth_type": "bearer_token",
                        "authentication_token": _encrypted("foreign", UNRELATED_KEY),
                    },
                ],
                "static_headers": _encrypted('{"X-Api-Key": "header-secret"}'),
                "env_vars": [
                    {"name": "GLOBAL", "scope": "global", "value": _encrypted("global-env")},
                    {"name": "PER_USER", "scope": "user", "value": ""},
                ],
                "env": {},
            },
            {"server_id": "malformed", "additional_auth": "{invalid"},
        ],
        "LiteLLM_MCPUserCredentials": [{"id": "cred-row-1", "credential_b64": _encrypted("byok-secret")}],
        "LiteLLM_TeamTable": [
            {
                "team_id": "team-1",
                "metadata": {
                    "logging": [
                        {
                            "callback_name": "langfuse",
                            "callback_vars": {
                                "langfuse_host": "https://example.invalid",
                                "langfuse_secret_key": "litellm_enc::" + _encrypted("team-callback-secret"),
                            },
                        }
                    ]
                },
            },
            {"team_id": "team-without-callbacks", "metadata": {"note": _encrypted("unmarked, so never selected")}},
        ],
    }


_VALUES_UNDER_THE_PREVIOUS_KEY = 10


@pytest.mark.asyncio
async def test_reencryption_moves_every_stored_shape_to_the_new_key_and_nothing_else():
    tables = _seeded_tables()
    untouched_before = json.dumps(
        [tables["LiteLLM_ProxyModelTable"][1], tables["LiteLLM_Config"][1:], tables["LiteLLM_TeamTable"][1]]
    )
    foreign_profile_before = json.loads(json.dumps(tables["LiteLLM_MCPServerTable"][0]["additional_auth"]))[1]

    migrated = await reencrypt_stored_values(_FakeDatabase(tables), from_key=PREVIOUS_KEY, to_key=NEW_KEY)

    assert migrated == _VALUES_UNDER_THE_PREVIOUS_KEY
    model_params = tables["LiteLLM_ProxyModelTable"][0]["litellm_params"]
    assert isinstance(model_params, dict)
    assert decrypt_if_encrypted_with(model_params["api_key"], NEW_KEY) == "provider-key"
    assert decrypt_if_encrypted_with(model_params["model"], NEW_KEY) == "openai/gpt-5.4-mini"
    assert decrypt_if_encrypted_with(model_params["api_key"], PREVIOUS_KEY) is None
    assert (model_params["rpm"], model_params["use_in_pass_through"], model_params["api_base"]) == (10, False, None)
    mcp_server = tables["LiteLLM_MCPServerTable"][0]
    build, foreign = TypeAdapter(tuple[dict[str, str], ...]).validate_python(mcp_server["additional_auth"])
    assert tables["LiteLLM_MCPServerTable"][1]["additional_auth"] == "{invalid"
    assert {
        **build,
        "client_id": decrypt_if_encrypted_with(build["client_id"], NEW_KEY),
        "client_secret": decrypt_if_encrypted_with(build["client_secret"], NEW_KEY),
    } == {
        "id": "Build",
        "auth_type": "oauth2",
        "oauth2_flow": "client_credentials",
        "token_url": "https://issuer.invalid/token",
        "client_id": "build-client",
        "client_secret": "build-secret",
    }
    assert foreign == foreign_profile_before
    assert decrypt_if_encrypted_with(mcp_server["static_headers"], NEW_KEY) == '{"X-Api-Key": "header-secret"}'
    assert mcp_server["credentials"]["aws_region_name"] == "us-east-1"
    assert decrypt_if_encrypted_with(mcp_server["env_vars"][0]["value"], NEW_KEY) == "global-env"
    assert mcp_server["env_vars"][1] == {"name": "PER_USER", "scope": "user", "value": ""}
    assert (
        decrypt_if_encrypted_with(tables["LiteLLM_MCPUserCredentials"][0]["credential_b64"], NEW_KEY) == "byok-secret"
    )
    callback_secret = tables["LiteLLM_TeamTable"][0]["metadata"]["logging"][0]["callback_vars"]["langfuse_secret_key"]
    assert callback_secret.startswith("litellm_enc::")
    assert decrypt_if_encrypted_with(callback_secret.removeprefix("litellm_enc::"), NEW_KEY) == "team-callback-secret"
    assert untouched_before == json.dumps(
        [tables["LiteLLM_ProxyModelTable"][1], tables["LiteLLM_Config"][1:], tables["LiteLLM_TeamTable"][1]]
    )


@pytest.mark.asyncio
async def test_search_tool_litellm_params_are_moved_to_the_new_key():
    tables: Tables = {
        "LiteLLM_SearchToolsTable": [
            {
                "search_tool_id": "search-tool-1",
                "litellm_params": {"search_provider": _encrypted("tavily"), "api_key": _encrypted("tvly-secret")},
            },
            {"search_tool_id": "legacy-search-tool", "litellm_params": {"api_key": "tvly-plaintext"}},
        ]
    }

    migrated = await reencrypt_stored_values(_FakeDatabase(tables), from_key=PREVIOUS_KEY, to_key=NEW_KEY)

    assert migrated == 2
    search_tool_params = tables["LiteLLM_SearchToolsTable"][0]["litellm_params"]
    assert decrypt_if_encrypted_with(search_tool_params["api_key"], NEW_KEY) == "tvly-secret"
    assert decrypt_if_encrypted_with(search_tool_params["search_provider"], NEW_KEY) == "tavily"
    assert tables["LiteLLM_SearchToolsTable"][1]["litellm_params"] == {"api_key": "tvly-plaintext"}


@pytest.mark.asyncio
async def test_count_follows_the_values_from_the_previous_key_to_the_new_one():
    database = _FakeDatabase(_seeded_tables())

    assert await count_values_encrypted_with(database, PREVIOUS_KEY) == _VALUES_UNDER_THE_PREVIOUS_KEY
    assert await count_values_encrypted_with(database, NEW_KEY) == 0

    await reencrypt_stored_values(database, from_key=PREVIOUS_KEY, to_key=NEW_KEY)

    assert await count_values_encrypted_with(database, PREVIOUS_KEY) == 0
    assert await count_values_encrypted_with(database, NEW_KEY) == _VALUES_UNDER_THE_PREVIOUS_KEY
    assert await count_values_encrypted_with(database, UNRELATED_KEY) == 2


@pytest.mark.asyncio
async def test_only_rows_holding_values_under_the_previous_key_are_written():
    database = _FakeDatabase(_seeded_tables())

    await reencrypt_stored_values(database, from_key=PREVIOUS_KEY, to_key=NEW_KEY)

    assert sorted(database.writes) == [
        ("LiteLLM_Config", "param_value", "environment_variables"),
        ("LiteLLM_MCPServerTable", "additional_auth", "mcp-1"),
        ("LiteLLM_MCPServerTable", "credentials", "mcp-1"),
        ("LiteLLM_MCPServerTable", "env_vars", "mcp-1"),
        ("LiteLLM_MCPServerTable", "static_headers", "mcp-1"),
        ("LiteLLM_MCPUserCredentials", "credential_b64", "cred-row-1"),
        ("LiteLLM_ProxyModelTable", "litellm_params", "model-1"),
        ("LiteLLM_TeamTable", "metadata", "team-1"),
    ]


@pytest.mark.asyncio
async def test_plaintext_that_base64_decodes_to_nothing_is_neither_counted_nor_rewritten():
    settings = {"allowed_routes": ["*"], "ui_name": "-", "separator": "...", "blank": " ", "shape": "{}"}
    tables: Tables = {
        "LiteLLM_Config": [{"param_name": "general_settings", "param_value": dict(settings)}],
        "LiteLLM_VerificationToken": [
            {"token": "hashed", "metadata": {"notes": "...", "secret": "litellm_enc::" + _encrypted("callback-secret")}}
        ],
    }
    database = _FakeDatabase(tables)

    found = await count_values_encrypted_with(database, PREVIOUS_KEY)
    migrated = await reencrypt_stored_values(database, from_key=PREVIOUS_KEY, to_key=NEW_KEY)

    assert found == migrated == 1
    assert tables["LiteLLM_Config"][0]["param_value"] == settings
    assert tables["LiteLLM_VerificationToken"][0]["metadata"]["notes"] == "..."
    assert database.writes == [("LiteLLM_VerificationToken", "metadata", "hashed")]


@pytest.mark.asyncio
async def test_schema_without_some_of_the_tables_is_migrated_for_the_tables_it_has():
    missing = frozenset({"LiteLLM_MCPUserCredentials", "LiteLLM_SSOIdentityAssertion"})
    tables = _seeded_tables()
    database = _FakeDatabase(tables, tables_missing_from_the_schema=missing)

    found = await count_values_encrypted_with(database, PREVIOUS_KEY)
    migrated = await reencrypt_stored_values(database, from_key=PREVIOUS_KEY, to_key=NEW_KEY)

    assert found == migrated == _VALUES_UNDER_THE_PREVIOUS_KEY - 1
    assert decrypt_if_encrypted_with(str(tables["LiteLLM_MCPUserCredentials"][0]["credential_b64"]), PREVIOUS_KEY)


class _SomeoneEditsEachRowAfterItIsRead(_FakeDatabase):
    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        rows = await super().query_raw(query, *args)
        if 'FROM "LiteLLM_MCPUserCredentials"' in query:
            for row in self.tables.get("LiteLLM_MCPUserCredentials", []):
                row["credential_b64"] = "edited-by-an-admin"
        if 'SELECT "server_id", "additional_auth" FROM "LiteLLM_MCPServerTable"' in query:
            for row in self.tables.get("LiteLLM_MCPServerTable", []):
                row["additional_auth"] = []
        return rows


@pytest.mark.asyncio
async def test_value_edited_while_the_migration_runs_is_not_overwritten():
    tables: Tables = {"LiteLLM_MCPUserCredentials": [{"id": "cred-row-1", "credential_b64": _encrypted("byok-secret")}]}

    migrated = await reencrypt_stored_values(
        _SomeoneEditsEachRowAfterItIsRead(tables), from_key=PREVIOUS_KEY, to_key=NEW_KEY
    )

    assert migrated == 0
    assert tables["LiteLLM_MCPUserCredentials"][0]["credential_b64"] == "edited-by-an-admin"


@pytest.mark.asyncio
async def test_rotation_reports_a_concurrent_edit_without_overwriting_it() -> None:
    tables: Final[Tables] = {
        "LiteLLM_MCPUserCredentials": [{"id": "cred-row-1", "credential_b64": _encrypted("byok-secret")}]
    }

    result: Final = await reencrypt_stored_values(
        _SomeoneEditsEachRowAfterItIsRead(tables), from_key=PREVIOUS_KEY, to_key=NEW_KEY, require_unchanged=True
    )

    assert result is None
    assert tables["LiteLLM_MCPUserCredentials"][0]["credential_b64"] == "edited-by-an-admin"


@pytest.mark.asyncio
async def test_rotation_refuses_to_restore_a_profile_removed_after_its_secrets_were_read() -> None:
    tables: Final[Tables] = {
        "LiteLLM_MCPServerTable": [
            {"server_id": "server", "additional_auth": [{"id": "Build", "authentication_token": _encrypted("token")}]}
        ]
    }

    result: Final = await reencrypt_stored_values(
        _SomeoneEditsEachRowAfterItIsRead(tables), from_key=PREVIOUS_KEY, to_key=NEW_KEY, require_unchanged=True
    )

    assert result is None
    assert tables["LiteLLM_MCPServerTable"][0]["additional_auth"] == []


@pytest.mark.asyncio
async def test_rotation_preserves_json_string_wrappers_and_malformed_json() -> None:
    malformed: Final = '{"secret":'
    foreign: Final = _encrypted("foreign", UNRELATED_KEY)
    tables: Final[Tables] = {
        "LiteLLM_Config": [
            {"param_name": "wrapped", "param_value": json.dumps([_encrypted("stored"), malformed, foreign])},
            {"param_name": "malformed", "param_value": malformed},
        ]
    }
    database: Final = _FakeDatabase(tables)

    migrated: Final = await reencrypt_stored_values(
        database, from_key=PREVIOUS_KEY, to_key=NEW_KEY, require_unchanged=True
    )

    assert migrated == 1
    stored, unchanged_malformed, unchanged_foreign = json.loads(str(tables["LiteLLM_Config"][0]["param_value"]))
    assert decrypt_if_encrypted_with(stored, NEW_KEY) == "stored"
    assert decrypt_if_encrypted_with(stored, PREVIOUS_KEY) is None
    assert (unchanged_malformed, unchanged_foreign) == (malformed, foreign)
    assert tables["LiteLLM_Config"][1]["param_value"] == malformed


@pytest.mark.asyncio
@pytest.mark.parametrize("algorithm", ["legacy", ALGO_AES_GCM])
async def test_rotation_reencrypts_quoted_mcp_secret_maps(monkeypatch: pytest.MonkeyPatch, algorithm: str) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {ENCRYPTION_ALGORITHM_SETTING: algorithm})
    plaintext: Final = {"X-Api-Key": "header-secret"}
    stored: Final = encrypt_secret_map(plaintext, new_encryption_key=PREVIOUS_KEY)
    tables: Final[Tables] = {"LiteLLM_MCPServerTable": [{"server_id": "mcp", "static_headers": stored}]}
    database: Final = _FakeDatabase(tables)

    assert await count_values_encrypted_with(database, PREVIOUS_KEY) == 1
    assert await reencrypt_stored_values(database, from_key=PREVIOUS_KEY, to_key=NEW_KEY, require_unchanged=True) == 1
    replacement: Final = json.loads(str(tables["LiteLLM_MCPServerTable"][0]["static_headers"]))
    assert decrypt_if_encrypted_with(replacement, NEW_KEY) == '{"X-Api-Key":"header-secret"}'
    assert await count_values_encrypted_with(database, PREVIOUS_KEY) == 0


@pytest.mark.asyncio
async def test_rotation_encrypts_legacy_mcp_secrets() -> None:
    headers: Final = {"X-Api-Key": "header-secret"}
    env: Final = {"MCP_TOKEN": "env-secret"}
    legacy_credential: Final = base64.urlsafe_b64encode(b"byok-secret").decode()
    foreign: Final = _encrypted("foreign", UNRELATED_KEY)
    tables: Final[Tables] = {
        "LiteLLM_MCPServerTable": [
            {"server_id": "mcp", "static_headers": headers, "env": json.dumps(env)},
            {"server_id": "empty", "static_headers": {}, "env": "{}"},
        ],
        "LiteLLM_MCPUserCredentials": [
            {"id": "legacy", "credential_b64": legacy_credential},
            {"id": "foreign", "credential_b64": foreign},
        ],
    }
    database: Final = _FakeDatabase(tables)

    assert (
        await reencrypt_stored_values(
            database, from_key=PREVIOUS_KEY, to_key=NEW_KEY, require_unchanged=True, upgrade_legacy_mcp=True
        )
        == 3
    )
    server, empty = tables["LiteLLM_MCPServerTable"]
    for field, expected in (("static_headers", headers), ("env", env)):
        ciphertext = json.loads(str(server[field]))
        assert decrypt_if_encrypted_with(ciphertext, NEW_KEY) == json.dumps(expected, separators=(",", ":"))
    assert (empty["static_headers"], empty["env"]) == ({}, "{}")
    assert (
        decrypt_if_encrypted_with(str(tables["LiteLLM_MCPUserCredentials"][0]["credential_b64"]), NEW_KEY)
        == "byok-secret"
    )
    assert tables["LiteLLM_MCPUserCredentials"][1]["credential_b64"] == foreign


def test_replacing_ciphertexts_keeps_structure_markers_and_non_strings():
    value = {"keep": [1, True, None, "plain"], "swap": ["old", {"nested": "litellm_enc::old"}]}

    replaced, count = replace_ciphertexts(value, lambda text: "new" if text == "old" else None)

    assert replaced == {"keep": [1, True, None, "plain"], "swap": ["new", {"nested": "litellm_enc::new"}]}
    assert count == 2
    assert value["swap"] == ["old", {"nested": "litellm_enc::old"}]


def _nested(levels: int, leaf: str) -> JsonValue:
    return reduce(lambda inner, _: [inner], range(levels), leaf)


@pytest.mark.parametrize("levels_past_the_cap, replaced_count", [(0, 1), (1, 0), (50, 0)])
def test_walk_stops_at_the_recursion_cap_and_leaves_deeper_values_as_they_were(
    levels_past_the_cap: int, replaced_count: int
):
    value = _nested(DEFAULT_MAX_RECURSE_DEPTH + levels_past_the_cap, "old")

    replaced, count = replace_ciphertexts(value, lambda text: "new")

    assert count == replaced_count
    assert replaced == _nested(DEFAULT_MAX_RECURSE_DEPTH + levels_past_the_cap, "new" if replaced_count else "old")


async def _run(
    database: _FakeDatabase | _DatabaseThatMustNotBeTouched | None,
    *,
    previous_master_key: str = PREVIOUS_KEY,
    master_key: str = NEW_KEY,
    salt_key_is_set: bool = False,
) -> tuple[object, list[str]]:
    logged: list[str] = []
    outcome = await migrate_from_previous_master_key(
        previous_master_key=previous_master_key,
        master_key=master_key,
        salt_key_is_set=salt_key_is_set,
        database=database,
        log=logged.append,
    )
    return outcome, logged


@pytest.mark.asyncio
async def test_migration_announces_itself_then_says_the_variable_can_go():
    database = _FakeDatabase(_seeded_tables())

    outcome, logged = await _run(database)

    assert outcome == Migrated(migrated=_VALUES_UNDER_THE_PREVIOUS_KEY, remaining=0)
    assert len(logged) == 2
    assert logged[0].startswith(f"Re-encrypting {_VALUES_UNDER_THE_PREVIOUS_KEY} stored value(s)")
    assert logged[1].startswith(f"Done re-encrypting {_VALUES_UNDER_THE_PREVIOUS_KEY} stored value(s)")
    assert f"You may now delete the {MIGRATE_FROM_MASTER_KEY_ENV_VAR} environment variable" in logged[1]


@pytest.mark.asyncio
async def test_variable_left_set_after_the_migration_is_a_no_op_with_one_notice():
    database = _FakeDatabase(_seeded_tables())
    await _run(database)
    writes_after_the_migration = list(database.writes)
    stored_after_the_migration = json.dumps(database.tables)

    outcome, logged = await _run(database)

    assert outcome is NothingToMigrate.NOTHING_ENCRYPTED_WITH_PREVIOUS_KEY
    assert logged == [describe_outcome(NothingToMigrate.NOTHING_ENCRYPTED_WITH_PREVIOUS_KEY)]
    assert database.writes == writes_after_the_migration
    assert json.dumps(database.tables) == stored_after_the_migration


@pytest.mark.asyncio
async def test_empty_previous_master_key_migrates_like_any_other():
    tables: Tables = {"LiteLLM_CredentialsTable": [{"credential_id": "c1", "credential_values": {"api_key": "x"}}]}
    tables["LiteLLM_CredentialsTable"][0]["credential_values"] = {"api_key": _encrypted_with_empty_key("cred-secret")}

    outcome, _ = await _run(_FakeDatabase(tables), previous_master_key="")

    assert outcome == Migrated(migrated=1, remaining=0)
    stored = tables["LiteLLM_CredentialsTable"][0]["credential_values"]
    assert isinstance(stored, dict)
    assert decrypt_if_encrypted_with(stored["api_key"], NEW_KEY) == "cred-secret"


def _encrypted_with_empty_key(plaintext: str) -> str:
    import base64

    from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value

    return base64.urlsafe_b64encode(encrypt_value(value=plaintext, signing_key="")).decode()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("salt_key_is_set", "has_database", "master_key", "expected"),
    [
        (True, True, NEW_KEY, NothingToMigrate.SALT_KEY_ENCRYPTS_STORED_VALUES),
        (False, False, NEW_KEY, NothingToMigrate.NO_DATABASE),
        (False, True, PREVIOUS_KEY, NothingToMigrate.NOTHING_ENCRYPTED_WITH_PREVIOUS_KEY),
    ],
)
async def test_database_is_left_alone_when_the_master_key_cannot_have_encrypted_it(
    salt_key_is_set: bool, has_database: bool, master_key: str, expected: NothingToMigrate
):
    outcome, logged = await _run(
        _DatabaseThatMustNotBeTouched() if has_database else None,
        master_key=master_key,
        salt_key_is_set=salt_key_is_set,
    )

    assert outcome is expected
    assert logged == [describe_outcome(expected)]


class _AnotherWorkerMigratesRightAfterTheFirstCount(_FakeDatabase):
    def __init__(self, tables: Tables) -> None:
        super().__init__(tables)
        self.reads = 0

    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        rows = await super().query_raw(query, *args)
        self.reads += 1
        if self.reads == len(_SECRET_COLUMNS):
            await reencrypt_stored_values(_FakeDatabase(self.tables), from_key=PREVIOUS_KEY, to_key=NEW_KEY)
        return rows


@pytest.mark.asyncio
async def test_worker_that_loses_the_race_reports_nothing_left_instead_of_zero_values_done():
    database = _AnotherWorkerMigratesRightAfterTheFirstCount(_seeded_tables())

    outcome, logged = await _run(database)

    assert outcome is NothingToMigrate.NOTHING_ENCRYPTED_WITH_PREVIOUS_KEY
    assert database.writes == []
    assert logged[-1] == describe_outcome(NothingToMigrate.NOTHING_ENCRYPTED_WITH_PREVIOUS_KEY)


@pytest.mark.asyncio
async def test_values_that_could_not_be_written_keep_the_variable_in_place():
    tables: Tables = {"LiteLLM_MCPUserCredentials": [{"id": "cred-row-1", "credential_b64": _encrypted("byok-secret")}]}

    class _EveryWriteLosesToACurrentEdit(_FakeDatabase):
        async def execute_raw(self, query: str, *args: object) -> int:
            return 0

    outcome, logged = await _run(_EveryWriteLosesToACurrentEdit(tables))

    assert outcome == Migrated(migrated=0, remaining=1)
    assert "1 are still encrypted with the previous key" in logged[-1]
    assert f"Keep {MIGRATE_FROM_MASTER_KEY_ENV_VAR} set" in logged[-1]
    assert "You may now delete" not in logged[-1]


@pytest.mark.parametrize(
    "outcome", [*NothingToMigrate, Migrated(migrated=5, remaining=0)], ids=lambda outcome: str(outcome)
)
def test_every_finished_outcome_tells_the_user_the_variable_can_be_deleted(outcome: NothingToMigrate | Migrated):
    message = describe_outcome(outcome)

    assert "ou may now delete" in message
    assert MIGRATE_FROM_MASTER_KEY_ENV_VAR in message


def test_salt_key_outcome_names_the_salt_key_as_the_reason():
    assert SALT_KEY_ENV_VAR in describe_outcome(NothingToMigrate.SALT_KEY_ENCRYPTS_STORED_VALUES)
    assert SALT_KEY_ENV_VAR not in describe_outcome(NothingToMigrate.NO_DATABASE)


@pytest.mark.asyncio
async def test_encrypted_empty_string_is_migrated_like_any_other_value():
    tables: Tables = {"LiteLLM_MCPUserCredentials": [{"id": "cred-row-1", "credential_b64": _encrypted("")}]}

    migrated = await reencrypt_stored_values(_FakeDatabase(tables), from_key=PREVIOUS_KEY, to_key=NEW_KEY)

    assert migrated == 1
    assert decrypt_if_encrypted_with(str(tables["LiteLLM_MCPUserCredentials"][0]["credential_b64"]), NEW_KEY) == ""


class _DatabaseIsDown(_FakeDatabase):
    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        raise ConnectionError("Can't reach database server")


@pytest.mark.asyncio
async def test_database_error_during_the_migration_comes_back_as_a_value_and_is_logged():
    outcome, logged = await _run(_DatabaseIsDown(_seeded_tables()))

    assert isinstance(outcome, MigrationFailed)
    assert isinstance(outcome.error, ConnectionError)
    assert len(logged) == 1
    assert "ConnectionError: Can't reach database server" in logged[0]
    assert f"Keep {MIGRATE_FROM_MASTER_KEY_ENV_VAR} set" in logged[0]
    assert "ou may now delete" not in logged[0]


def _raise(error: Exception) -> None:
    raise error


def _tolerate(error: Exception) -> None:
    return None


@pytest.mark.asyncio
async def test_boot_stops_on_a_failed_migration_when_the_outage_is_not_tolerated():
    logged: list[str] = []

    with pytest.raises(ConnectionError, match="Can't reach database server"):
        await migrate_if_requested(
            environ={MIGRATE_FROM_MASTER_KEY_ENV_VAR: PREVIOUS_KEY},
            master_key=NEW_KEY,
            connected_database=lambda: _DatabaseIsDown(_seeded_tables()),
            log=logged.append,
            raise_unless_tolerated=_raise,
        )

    assert len(logged) == 1
    assert f"Keep {MIGRATE_FROM_MASTER_KEY_ENV_VAR} set" in logged[0]


@pytest.mark.asyncio
async def test_boot_continues_past_a_failed_migration_when_the_outage_is_tolerated():
    outcome = await migrate_if_requested(
        environ={MIGRATE_FROM_MASTER_KEY_ENV_VAR: PREVIOUS_KEY},
        master_key=NEW_KEY,
        connected_database=lambda: _DatabaseIsDown(_seeded_tables()),
        log=lambda line: None,
        raise_unless_tolerated=_tolerate,
    )

    assert isinstance(outcome, MigrationFailed)


@pytest.mark.asyncio
@pytest.mark.parametrize("previous_master_key", [PREVIOUS_KEY, ""])
async def test_boot_migrates_from_the_environment_variable_to_the_running_master_key(previous_master_key: str):
    tables: Tables = {
        "LiteLLM_CredentialsTable": [
            {
                "credential_id": "cred-1",
                "credential_values": {
                    "api_key": _encrypted("sk-provider", previous_master_key)
                    if previous_master_key
                    else _encrypted_with_empty_key("sk-provider")
                },
            }
        ]
    }
    logged: list[str] = []

    outcome = await migrate_if_requested(
        environ={MIGRATE_FROM_MASTER_KEY_ENV_VAR: previous_master_key},
        master_key=NEW_KEY,
        connected_database=lambda: _FakeDatabase(tables),
        log=logged.append,
        raise_unless_tolerated=_raise,
    )

    assert outcome == Migrated(migrated=1, remaining=0)
    stored = tables["LiteLLM_CredentialsTable"][0]["credential_values"]
    assert isinstance(stored, dict)
    assert decrypt_if_encrypted_with(stored["api_key"], NEW_KEY) == "sk-provider"
    assert "Done re-encrypting 1 stored value(s)" in logged[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "environ, master_key, outcome",
    [
        ({}, NEW_KEY, None),
        ({MIGRATE_FROM_MASTER_KEY_ENV_VAR: PREVIOUS_KEY}, None, None),
        (
            {MIGRATE_FROM_MASTER_KEY_ENV_VAR: PREVIOUS_KEY, SALT_KEY_ENV_VAR: "a-salt-key"},
            NEW_KEY,
            NothingToMigrate.SALT_KEY_ENCRYPTS_STORED_VALUES,
        ),
    ],
    ids=["variable-not-set", "no-master-key", "salt-key-set"],
)
async def test_boot_leaves_the_database_alone_unless_a_migration_was_requested_and_can_apply(
    environ: dict[str, str], master_key: str | None, outcome: NothingToMigrate | None
):
    logged: list[str] = []
    database_handles_taken: list[str] = []

    def connected_database() -> _DatabaseThatMustNotBeTouched:
        database_handles_taken.append("taken")
        return _DatabaseThatMustNotBeTouched()

    result = await migrate_if_requested(
        environ=environ,
        master_key=master_key,
        connected_database=connected_database,
        log=logged.append,
        raise_unless_tolerated=_raise,
    )

    assert result is outcome
    assert len(database_handles_taken) == (0 if outcome is None else 1)
    assert len(logged) == (0 if outcome is None else 1)


NEW_SALT_KEY: Final = "rotated-salt-key-for-tests"
_IN_A_COLUMN_THAT_HOLDS_NO_SECRETS: Final = "unmarked, so never selected"


def _plaintexts_readable_with(tables: Tables, key: str) -> list[str]:
    found: Final[list[str]] = []

    def keep(value: str) -> None:
        plaintext: Final = decrypt_if_encrypted_with(value.removeprefix("litellm_enc::"), key)
        if plaintext is not None and plaintext != _IN_A_COLUMN_THAT_HOLDS_NO_SECRETS:
            found.append(plaintext)

    for rows in tables.values():
        for row in rows:
            for stored in row.values():
                replace_ciphertexts(TypeAdapter(JsonValue).validate_python(stored), keep)
    return sorted(found)


@pytest.mark.asyncio
@pytest.mark.parametrize("algorithm", [None, ALGO_AES_GCM], ids=["xsalsa20", "aes-256-gcm"])
async def test_boot_moves_every_value_from_the_previous_salt_key_to_the_new_salt_key(
    monkeypatch: pytest.MonkeyPatch, algorithm: str | None
) -> None:
    monkeypatch.setattr(
        proxy_server, "general_settings", {} if algorithm is None else {ENCRYPTION_ALGORITHM_SETTING: algorithm}
    )
    tables: Final = _seeded_tables()
    readable_before: Final = _plaintexts_readable_with(tables, PREVIOUS_KEY)
    under_another_key_before: Final = _plaintexts_readable_with(tables, UNRELATED_KEY)
    logged: Final[list[str]] = []

    outcome: Final = await migrate_from_salt_key_if_requested(
        environ={MIGRATE_FROM_SALT_KEY_ENV_VAR: PREVIOUS_KEY, SALT_KEY_ENV_VAR: NEW_SALT_KEY},
        master_key=NEW_KEY,
        connected_database=lambda: _FakeDatabase(tables),
        log=logged.append,
        raise_unless_tolerated=_raise,
    )

    assert outcome == Migrated(migrated=_VALUES_UNDER_THE_PREVIOUS_KEY, remaining=0)
    assert len(readable_before) == _VALUES_UNDER_THE_PREVIOUS_KEY
    assert _plaintexts_readable_with(tables, NEW_SALT_KEY) == readable_before
    assert _plaintexts_readable_with(tables, PREVIOUS_KEY) == []
    assert _plaintexts_readable_with(tables, NEW_KEY) == []
    assert _plaintexts_readable_with(tables, UNRELATED_KEY) == under_another_key_before
    assert logged == [
        f"Re-encrypting {_VALUES_UNDER_THE_PREVIOUS_KEY} stored value(s) from the {MIGRATE_FROM_SALT_KEY_ENV_VAR} "
        "key to the new salt key.",
        f"Done re-encrypting {_VALUES_UNDER_THE_PREVIOUS_KEY} stored value(s) with the new salt key. You may now "
        f"delete the {MIGRATE_FROM_SALT_KEY_ENV_VAR} environment variable.",
    ]


@pytest.mark.asyncio
async def test_boot_moves_values_to_the_master_key_when_the_salt_key_was_removed() -> None:
    tables: Final = _seeded_tables()
    readable_before: Final = _plaintexts_readable_with(tables, PREVIOUS_KEY)
    logged: Final[list[str]] = []

    outcome: Final = await migrate_from_salt_key_if_requested(
        environ={MIGRATE_FROM_SALT_KEY_ENV_VAR: PREVIOUS_KEY},
        master_key=NEW_KEY,
        connected_database=lambda: _FakeDatabase(tables),
        log=logged.append,
        raise_unless_tolerated=_raise,
    )

    assert outcome == Migrated(migrated=_VALUES_UNDER_THE_PREVIOUS_KEY, remaining=0)
    assert _plaintexts_readable_with(tables, NEW_KEY) == readable_before
    assert _plaintexts_readable_with(tables, PREVIOUS_KEY) == []
    assert logged[-1].startswith(
        f"Done re-encrypting {_VALUES_UNDER_THE_PREVIOUS_KEY} stored value(s) with the master key."
    )


@pytest.mark.asyncio
async def test_previous_salt_key_left_set_after_the_migration_writes_nothing_and_says_it_can_go() -> None:
    database: Final = _FakeDatabase(_seeded_tables())
    environ: Final = {MIGRATE_FROM_SALT_KEY_ENV_VAR: PREVIOUS_KEY, SALT_KEY_ENV_VAR: NEW_SALT_KEY}
    await migrate_from_salt_key_if_requested(
        environ=environ,
        master_key=NEW_KEY,
        connected_database=lambda: database,
        log=lambda line: None,
        raise_unless_tolerated=_raise,
    )
    writes_after_the_migration: Final = list(database.writes)
    stored_after_the_migration: Final = json.dumps(database.tables)
    logged: Final[list[str]] = []

    outcome: Final = await migrate_from_salt_key_if_requested(
        environ=environ,
        master_key=NEW_KEY,
        connected_database=lambda: database,
        log=logged.append,
        raise_unless_tolerated=_raise,
    )

    assert outcome is NothingToMigrate.NOTHING_ENCRYPTED_WITH_PREVIOUS_KEY
    assert logged == [
        f"{MIGRATE_FROM_SALT_KEY_ENV_VAR} is still set, but nothing in the database is left to migrate from that "
        f"key. You may now delete {MIGRATE_FROM_SALT_KEY_ENV_VAR}."
    ]
    assert database.writes == writes_after_the_migration
    assert json.dumps(database.tables) == stored_after_the_migration


@pytest.mark.asyncio
async def test_values_edited_during_the_salt_key_migration_are_reported_as_still_on_the_previous_key() -> None:
    tables: Final[Tables] = {
        "LiteLLM_MCPUserCredentials": [{"id": "cred-row-1", "credential_b64": _encrypted("byok-secret")}]
    }
    stored_before: Final = json.dumps(tables)

    class _EveryWriteLosesToAConcurrentEdit(_FakeDatabase):
        async def execute_raw(self, query: str, *args: object) -> int:
            return 0

    logged: Final[list[str]] = []

    outcome: Final = await migrate_from_salt_key_if_requested(
        environ={MIGRATE_FROM_SALT_KEY_ENV_VAR: PREVIOUS_KEY, SALT_KEY_ENV_VAR: NEW_SALT_KEY},
        master_key=NEW_KEY,
        connected_database=lambda: _EveryWriteLosesToAConcurrentEdit(tables),
        log=logged.append,
        raise_unless_tolerated=_raise,
    )

    assert outcome == Migrated(migrated=0, remaining=1)
    assert json.dumps(tables) == stored_before
    assert logged[-1] == (
        "Re-encrypted 0 stored value(s), but 1 are still encrypted with the previous key because they changed "
        f"during the migration. Keep {MIGRATE_FROM_SALT_KEY_ENV_VAR} set and restart the proxy to migrate them."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "environ, master_key, outcome",
    [
        ({SALT_KEY_ENV_VAR: NEW_SALT_KEY}, NEW_KEY, None),
        ({MIGRATE_FROM_MASTER_KEY_ENV_VAR: PREVIOUS_KEY, SALT_KEY_ENV_VAR: NEW_SALT_KEY}, NEW_KEY, None),
        ({MIGRATE_FROM_SALT_KEY_ENV_VAR: PREVIOUS_KEY}, None, None),
        (
            {MIGRATE_FROM_SALT_KEY_ENV_VAR: PREVIOUS_KEY, SALT_KEY_ENV_VAR: PREVIOUS_KEY},
            NEW_KEY,
            NothingToMigrate.NOTHING_ENCRYPTED_WITH_PREVIOUS_KEY,
        ),
    ],
    ids=["variable-not-set", "only-the-master-key-variable-set", "no-key-to-migrate-to", "salt-key-unchanged"],
)
async def test_boot_leaves_the_database_alone_unless_a_salt_key_migration_was_requested_and_can_apply(
    environ: dict[str, str], master_key: str | None, outcome: NothingToMigrate | None
) -> None:
    logged: Final[list[str]] = []

    result: Final = await migrate_from_salt_key_if_requested(
        environ=environ,
        master_key=master_key,
        connected_database=_DatabaseThatMustNotBeTouched,
        log=logged.append,
        raise_unless_tolerated=_raise,
    )

    assert result is outcome
    assert len(logged) == (0 if outcome is None else 1)


@pytest.mark.asyncio
async def test_boot_stops_on_a_failed_salt_key_migration_and_says_to_keep_the_variable() -> None:
    logged: Final[list[str]] = []

    with pytest.raises(ConnectionError, match="Can't reach database server"):
        await migrate_from_salt_key_if_requested(
            environ={MIGRATE_FROM_SALT_KEY_ENV_VAR: PREVIOUS_KEY, SALT_KEY_ENV_VAR: NEW_SALT_KEY},
            master_key=NEW_KEY,
            connected_database=lambda: _DatabaseIsDown(_seeded_tables()),
            log=logged.append,
            raise_unless_tolerated=_raise,
        )

    assert logged == [
        f"Could not migrate stored values from the {MIGRATE_FROM_SALT_KEY_ENV_VAR} key (ConnectionError: Can't reach "
        "database server). Values still encrypted with the previous key cannot be read until the migration "
        f"succeeds. Keep {MIGRATE_FROM_SALT_KEY_ENV_VAR} set and restart the proxy once the database is reachable."
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("stored_name", [SALT_KEY_ENV_VAR, SALT_KEY_ENV_VAR.lower()])
async def test_boot_refuses_the_salt_key_migration_when_the_database_stores_a_salt_key(stored_name: str) -> None:
    tables: Final = _seeded_tables()
    tables["LiteLLM_Config"][0]["param_value"] = {stored_name: _encrypted(PREVIOUS_KEY)}
    before: Final = copy.deepcopy(tables)
    database: Final = _FakeDatabase(tables)
    logged: Final[list[str]] = []
    refusal: Final = (
        f"{MIGRATE_FROM_SALT_KEY_ENV_VAR} is set, but the database's stored environment variables hold "
        f"{SALT_KEY_ENV_VAR}, which would replace the new salt key and leave every migrated value unreadable. "
        f'Nothing was migrated. Delete {SALT_KEY_ENV_VAR} from the "environment_variables" row of '
        '"LiteLLM_Config", then start the proxy again.'
    )

    with pytest.raises(SaltKeyStoredInDatabaseError) as raised:
        await migrate_from_salt_key_if_requested(
            environ={MIGRATE_FROM_SALT_KEY_ENV_VAR: PREVIOUS_KEY, SALT_KEY_ENV_VAR: NEW_SALT_KEY},
            master_key=NEW_KEY,
            connected_database=lambda: database,
            log=logged.append,
            raise_unless_tolerated=_tolerate,
        )

    assert str(raised.value) == refusal
    assert logged == [refusal]
    assert tables == before
    assert database.writes == []


@pytest.mark.asyncio
async def test_a_restart_refuses_a_stored_salt_key_when_everything_is_already_on_the_new_salt_key() -> None:
    tables: Final = _seeded_tables()
    database: Final = _FakeDatabase(tables)
    environ: Final = {MIGRATE_FROM_SALT_KEY_ENV_VAR: PREVIOUS_KEY, SALT_KEY_ENV_VAR: NEW_SALT_KEY}
    first_boot: Final = await migrate_from_salt_key_if_requested(
        environ=environ,
        master_key=NEW_KEY,
        connected_database=lambda: database,
        log=lambda _: None,
        raise_unless_tolerated=_raise,
    )
    assert first_boot == Migrated(migrated=_VALUES_UNDER_THE_PREVIOUS_KEY, remaining=0)
    tables["LiteLLM_Config"][0]["param_value"] = {SALT_KEY_ENV_VAR: _encrypted("a-stored-salt-key", NEW_SALT_KEY)}
    before_restart: Final = copy.deepcopy(tables)
    writes_before_restart: Final = list(database.writes)

    with pytest.raises(SaltKeyStoredInDatabaseError):
        await migrate_from_salt_key_if_requested(
            environ=environ,
            master_key=NEW_KEY,
            connected_database=lambda: database,
            log=lambda _: None,
            raise_unless_tolerated=_tolerate,
        )

    assert tables == before_restart
    assert database.writes == writes_before_restart


@pytest.mark.asyncio
async def test_a_null_stored_salt_key_is_never_applied_so_the_salt_key_migration_runs() -> None:
    tables: Final = _seeded_tables()
    tables["LiteLLM_Config"][0]["param_value"] = {SALT_KEY_ENV_VAR: None}

    outcome: Final = await migrate_from_salt_key_if_requested(
        environ={MIGRATE_FROM_SALT_KEY_ENV_VAR: PREVIOUS_KEY, SALT_KEY_ENV_VAR: NEW_SALT_KEY},
        master_key=NEW_KEY,
        connected_database=lambda: _FakeDatabase(tables),
        log=lambda _: None,
        raise_unless_tolerated=_raise,
    )

    assert isinstance(outcome, Migrated), outcome
    assert outcome.remaining == 0


@pytest.mark.asyncio
async def test_master_key_migration_still_runs_when_the_database_stores_a_salt_key() -> None:
    tables: Final = _seeded_tables()
    tables["LiteLLM_Config"][0]["param_value"] = {SALT_KEY_ENV_VAR: _encrypted("a-stored-salt-key")}

    outcome: Final = await migrate_if_requested(
        environ={MIGRATE_FROM_MASTER_KEY_ENV_VAR: PREVIOUS_KEY},
        master_key=NEW_KEY,
        connected_database=lambda: _FakeDatabase(tables),
        log=lambda _: None,
        raise_unless_tolerated=_raise,
    )

    assert outcome == Migrated(migrated=_VALUES_UNDER_THE_PREVIOUS_KEY, remaining=0)


@pytest.mark.asyncio
async def test_guardrail_params_move_to_the_new_key_and_legacy_plaintext_rows_are_left_alone() -> None:
    legacy_params = {"guardrail": "generic_guardrail_api", "api_key": "legacy-plaintext-key"}
    tables: Final[Tables] = {
        "LiteLLM_GuardrailsTable": [
            {
                "guardrail_id": "guardrail-1",
                "litellm_params": {
                    "guardrail": "generic_guardrail_api",
                    "api_key": "litellm_enc::" + _encrypted("guardrail-vendor-key"),
                },
            },
            {"guardrail_id": "guardrail-legacy", "litellm_params": dict(legacy_params)},
        ]
    }
    database: Final = _FakeDatabase(tables)

    assert await reencrypt_stored_values(database, from_key=PREVIOUS_KEY, to_key=NEW_KEY) == 1

    migrated_key = tables["LiteLLM_GuardrailsTable"][0]["litellm_params"]["api_key"]
    assert migrated_key.startswith("litellm_enc::")
    assert decrypt_if_encrypted_with(migrated_key.removeprefix("litellm_enc::"), NEW_KEY) == "guardrail-vendor-key"
    assert tables["LiteLLM_GuardrailsTable"][1]["litellm_params"] == legacy_params
    assert database.writes == [("LiteLLM_GuardrailsTable", "litellm_params", "guardrail-1")]


def _profiles_of(tables: Tables, server: int = 0) -> tuple[dict[str, str], ...]:
    return TypeAdapter(tuple[dict[str, str], ...]).validate_python(
        tables["LiteLLM_MCPServerTable"][server]["additional_auth"]
    )


@pytest.mark.asyncio
async def test_aes_migration_moves_profile_secrets_to_the_new_algorithm_and_nothing_else(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tables: Final = _seeded_tables()
    before: Final = _profiles_of(json.loads(json.dumps(tables)))
    monkeypatch.setattr(proxy_server, "general_settings", {ENCRYPTION_ALGORITHM_SETTING: ALGO_AES_GCM})
    database: Final = _FakeDatabase(tables)

    assert await reencrypt_auth_profile_secrets(
        database, from_key=PREVIOUS_KEY, to_key=PREVIOUS_KEY
    ) == ProfileRotation(rotated=2, conflicts=0)

    build, foreign = _profiles_of(tables)
    assert build["client_id"].startswith(V2_GCM_PREFIX) and build["client_secret"].startswith(V2_GCM_PREFIX)
    assert {
        **build,
        "client_id": decrypt_if_encrypted_with(build["client_id"], PREVIOUS_KEY),
        "client_secret": decrypt_if_encrypted_with(build["client_secret"], PREVIOUS_KEY),
    } == {**before[0], "client_id": "build-client", "client_secret": "build-secret"}
    assert foreign == before[1]
    assert database.writes == [("LiteLLM_MCPServerTable", "additional_auth", "mcp-1")]


@pytest.mark.asyncio
async def test_aes_migration_writes_nothing_when_run_a_second_time(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(proxy_server, "general_settings", {ENCRYPTION_ALGORITHM_SETTING: ALGO_AES_GCM})
    database: Final = _FakeDatabase(_seeded_tables())
    await reencrypt_auth_profile_secrets(database, from_key=PREVIOUS_KEY, to_key=PREVIOUS_KEY)
    writes_after_the_first_run: Final = list(database.writes)

    assert await reencrypt_auth_profile_secrets(
        database, from_key=PREVIOUS_KEY, to_key=PREVIOUS_KEY
    ) == ProfileRotation(rotated=0, conflicts=0)
    assert database.writes == writes_after_the_first_run


@pytest.mark.asyncio
async def test_aes_migration_counts_a_profile_edited_after_it_was_read_as_a_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tables: Final = _seeded_tables()
    monkeypatch.setattr(proxy_server, "general_settings", {ENCRYPTION_ALGORITHM_SETTING: ALGO_AES_GCM})

    result: Final = await reencrypt_auth_profile_secrets(
        _SomeoneEditsEachRowAfterItIsRead(tables), from_key=PREVIOUS_KEY, to_key=PREVIOUS_KEY
    )

    assert result == ProfileRotation(rotated=0, conflicts=1)
    assert tables["LiteLLM_MCPServerTable"][0]["additional_auth"] == []


@pytest.mark.asyncio
async def test_profile_sets_are_read_as_stored_and_malformed_values_are_kept() -> None:
    tables: Final = _seeded_tables()

    assert await stored_auth_profile_sets(_FakeDatabase(tables)) == (
        "{invalid",
        tables["LiteLLM_MCPServerTable"][0]["additional_auth"],
    )


@pytest.mark.asyncio
async def test_profiles_are_skipped_when_the_column_does_not_exist() -> None:
    tables: Final = _seeded_tables()
    database: Final = _FakeDatabase(tables, tables_missing_from_the_schema=frozenset({"LiteLLM_MCPServerTable"}))

    assert await stored_auth_profile_sets(database) == ()
    assert await reencrypt_auth_profile_secrets(database, from_key=PREVIOUS_KEY, to_key=NEW_KEY) == ProfileRotation(
        rotated=0, conflicts=0
    )


@pytest.mark.asyncio
async def test_aes_migration_locks_the_profile_rows_in_server_id_order(monkeypatch: pytest.MonkeyPatch) -> None:
    profile = {"id": "Build", "auth_type": "bearer_token", "authentication_token": _encrypted("secret")}
    monkeypatch.setattr(proxy_server, "general_settings", {ENCRYPTION_ALGORITHM_SETTING: ALGO_AES_GCM})
    tables: Final[Tables] = {
        "LiteLLM_MCPServerTable": [
            {"server_id": server_id, "additional_auth": [dict(profile)]} for server_id in ("tickets", "Alpha", "build")
        ]
    }
    database: Final = _FakeDatabase(tables)

    await reencrypt_auth_profile_secrets(database, from_key=PREVIOUS_KEY, to_key=PREVIOUS_KEY)

    assert [server_id for _, _, server_id in database.writes] == ["Alpha", "build", "tickets"]


def _history(count: int) -> Tables:
    return {
        "LiteLLM_AgentRevision": [
            *(
                {"id": f"rev-{number:03}", "config": seal(AgentSnapshot(f"agent-{number}"), signing_key=PREVIOUS_KEY)}
                for number in range(count)
            ),
            {"id": "zz-deletion", "config": None},
            {"id": "zz-damaged", "config": "v1:acr-gcm:damaged"},
            {"id": "zz-new-key", "config": seal(AgentSnapshot("newer"), signing_key=NEW_KEY)},
            {"id": "zz-unrelated", "config": seal(AgentSnapshot("unrelated"), signing_key=UNRELATED_KEY)},
        ]
    }


def _agent_names(rows: Sequence[Mapping[str, object]], key: str) -> list[str]:
    return [unseal(str(row["config"]), signing_key=key).agent_name for row in rows]


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [0, 1, 100, 101, 250])
async def test_agent_history_of_any_length_moves_to_the_new_key(count: int) -> None:
    tables: Final = _history(count)
    history: Final = tables["LiteLLM_AgentRevision"]
    others: Final = [dict(row) for row in history[count:]]
    database: Final = _FakeDatabase(tables)
    assert await count_values_encrypted_with(database, PREVIOUS_KEY) == count
    assert await reencrypt_stored_values(database, from_key=PREVIOUS_KEY, to_key=NEW_KEY) == count
    assert await count_values_encrypted_with(database, PREVIOUS_KEY) == 0
    assert _agent_names(history[:count], NEW_KEY) == [f"agent-{number}" for number in range(count)]
    assert history[count:] == others
    assert await reencrypt_stored_values(database, from_key=PREVIOUS_KEY, to_key=NEW_KEY) == 0


class _HistoryCannotBeRead(_FakeDatabase):
    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]:
        if 'FROM "LiteLLM_AgentRevision"' in query:
            raise PermissionError("permission denied for table LiteLLM_AgentRevision")
        rows: Final = await super().query_raw(query, *args)
        if "information_schema.columns" in query:  # lists a column the login may write but not read
            return [*rows, {"table_name": "LiteLLM_AgentRevision", "column_name": "config"}]
        return rows


@pytest.mark.asyncio
@pytest.mark.parametrize("readable", [(), ("id",), ("config",)])
async def test_other_secrets_move_when_the_login_cannot_read_history(readable: tuple[str, ...]) -> None:
    tables: Final = _history(2) | {
        "LiteLLM_MCPUserCredentials": [{"id": "cred-row-1", "credential_b64": _encrypted("byok-secret")}]
    }
    history_before: Final = json.dumps(tables["LiteLLM_AgentRevision"])
    database: Final = _HistoryCannotBeRead(tables)
    database.readable_history_columns = readable
    assert await count_values_encrypted_with(database, PREVIOUS_KEY) == 1
    assert await reencrypt_stored_values(database, from_key=PREVIOUS_KEY, to_key=NEW_KEY) == 1
    assert json.dumps(tables["LiteLLM_AgentRevision"]) == history_before


@pytest.mark.asyncio
async def test_history_is_not_rewritten_when_the_key_stays_the_same() -> None:
    database: Final = _FakeDatabase(_history(3))
    assert await reencrypt_stored_values(database, from_key=PREVIOUS_KEY, to_key=PREVIOUS_KEY) == 0
    assert database.writes == []


@pytest.mark.asyncio
async def test_the_salt_key_migration_moves_agent_history() -> None:
    tables: Final = _history(2)
    outcome: Final = await migrate_from_salt_key_if_requested(
        environ={MIGRATE_FROM_SALT_KEY_ENV_VAR: PREVIOUS_KEY, SALT_KEY_ENV_VAR: NEW_KEY},
        master_key=UNRELATED_KEY,
        connected_database=lambda: _FakeDatabase(tables),
        log=lambda _: None,
        raise_unless_tolerated=_raise,
    )
    assert outcome == Migrated(migrated=2, remaining=0)
    assert _agent_names(tables["LiteLLM_AgentRevision"][:2], NEW_KEY) == ["agent-0", "agent-1"]


class _HistoryChangesBeforeEveryWrite(_FakeDatabase):
    async def execute_raw(self, query: str, *args: object) -> int:
        for row in self.tables["LiteLLM_AgentRevision"]:
            if row["id"] == args[1]:
                row["config"] = seal(AgentSnapshot("edited"), signing_key=PREVIOUS_KEY)
        return await super().execute_raw(query, *args)


@pytest.mark.asyncio
@pytest.mark.parametrize(("require_unchanged", "migrated"), [(True, None), (False, 0)])
async def test_a_history_row_changed_during_the_rotation_is_not_overwritten(
    require_unchanged: bool, migrated: int | None
) -> None:
    tables: Final = _history(2)
    assert (
        await reencrypt_stored_values(
            _HistoryChangesBeforeEveryWrite(tables),
            from_key=PREVIOUS_KEY,
            to_key=NEW_KEY,
            require_unchanged=require_unchanged,
        )
        == migrated
    )
    assert tables["LiteLLM_AgentRevision"][0]["config"] != tables["LiteLLM_AgentRevision"][1]["config"]
    assert _agent_names(tables["LiteLLM_AgentRevision"][:1], PREVIOUS_KEY) == ["edited"]


@asynccontextmanager
async def _transaction_on(database: _FakeDatabase, timeout: timedelta) -> AsyncIterator[_FakeDatabase]:
    yield database


async def _run_the_aes_migration(database: _FakeDatabase) -> None:
    client: Final = MagicMock()
    client.writer_db.tx = partial(_transaction_on, database)
    await reencrypt_credentials_for_aes_migration(client, MagicMock(user_id="admin"), UNRELATED_KEY, UNRELATED_KEY)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("table", "primary_key", "column"),
    [
        ("LiteLLM_ProxyModelTable", "model_id", "litellm_params"),
        ("LiteLLM_CredentialsTable", "credential_id", "credential_values"),
    ],
)
async def test_the_aes_migration_changes_only_the_algorithm_of_stored_model_secrets(
    monkeypatch: pytest.MonkeyPatch, table: str, primary_key: str, column: str
) -> None:
    monkeypatch.setenv(SALT_KEY_ENV_VAR, PREVIOUS_KEY)
    monkeypatch.setenv("MIGRATION_TEST_PROVIDER_KEY", "the-value-in-the-environment")
    monkeypatch.delenv("MIGRATION_TEST_UNSET", raising=False)
    plaintexts: Final = {
        "api_key": "os.environ/MIGRATION_TEST_PROVIDER_KEY",
        "aws_secret_access_key": "os.environ/MIGRATION_TEST_UNSET",
        "api_base": "https://provider.invalid/v1",
    }
    under_another_key: Final = _encrypted("recoverable-with-the-old-salt-key", UNRELATED_KEY)
    tables: Final[Tables] = {
        table: [
            {
                primary_key: "row-1",
                column: {
                    **{name: _encrypted(value) for name, value in plaintexts.items()},
                    "vertex_credentials": under_another_key,
                    "rpm": 10,
                },
            }
        ]
    }
    monkeypatch.setattr(proxy_server, "general_settings", {ENCRYPTION_ALGORITHM_SETTING: ALGO_AES_GCM})

    database: Final = _FakeDatabase(tables)

    await _run_the_aes_migration(database)

    assert database.writes == [(table, column, "row-1")]
    stored: Final = TypeAdapter(dict[str, JsonValue]).validate_python(tables[table][0][column])
    migrated: Final = {name: str(stored[name]) for name in plaintexts}
    assert all(value.startswith(V2_GCM_PREFIX) for value in migrated.values())
    assert {name: decrypt_if_encrypted_with(value, PREVIOUS_KEY) for name, value in migrated.items()} == plaintexts
    assert (stored["vertex_credentials"], stored["rpm"]) == (under_another_key, 10)
