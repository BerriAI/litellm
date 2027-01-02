from typing import Final

import pytest

from litellm.scripts.check_schema_compatibility import check_breaking_changes, parse_model_fields

ORIGINAL: Final = "model Item {\n id String @id\n label String?\n}\n"


def test_aaaaaschema_compatibility() -> None:
    added: Final = "model Item {\n id String @id\n label String?\n count Int?\n}\nmodel Extra {\n id String @id\n}\n"
    assert check_breaking_changes(parse_model_fields(ORIGINAL), parse_model_fields(added)) == ()


def test_changing_only_a_field_attribute_is_not_breaking() -> None:
    previous: Final = parse_model_fields('model Item {\n id String @id @default(dbgenerated("a()::text"))\n}\n')
    current: Final = parse_model_fields('model Item {\n id String @id @default(dbgenerated("(a())::text"))\n}\n')
    assert check_breaking_changes(previous, current) == ()


def test_parse_model_fields_retains_types_and_attributes() -> None:
    assert parse_model_fields(ORIGINAL) == {"Item": {"id": "String @id", "label": "String?"}}


def test_parse_model_fields_keeps_json_defaults_and_empty_models() -> None:
    schema: Final = 'model Item {\n data Json @default("{}")\n}\nmodel Empty {\n}\n'
    assert parse_model_fields(schema) == {"Item": {"data": 'Json @default("{}")'}, "Empty": {}}


@pytest.mark.parametrize(
    ("schema", "expected"),
    (
        ("", ("Breaking: Model Item was removed",)),
        ("model Item {\n id String @id\n}\n", ("Breaking: Field Item.label was removed",)),
        (
            "model Item {\n id String @id\n label String\n}\n",
            ("Breaking: Field Item.label changed from optional to required",),
        ),
        (
            "model Item {\n id String @id\n label Int?\n}\n",
            ("Breaking: Field Item.label changed type from String? to Int?",),
        ),
    ),
)
def test_schema_compatibility_rejects_removed_models_fields_and_narrowed_types(
    schema: str, expected: tuple[str, ...]
) -> None:
    assert check_breaking_changes(parse_model_fields(ORIGINAL), parse_model_fields(schema)) == expected


def test_only_the_dropped_accounting_models_may_be_removed() -> None:
    accounting: Final = (
        "model LiteLLM_AccountingEvent {\n event_id String @id\n}\n"
        "model LiteLLM_AccountingDelivery {\n event_id String\n note String?\n}\n"
    )
    previous: Final = parse_model_fields(ORIGINAL + accounting)

    assert check_breaking_changes(previous, parse_model_fields(ORIGINAL)) == ()
    assert check_breaking_changes(previous, parse_model_fields("")) == ("Breaking: Model Item was removed",)
    assert check_breaking_changes(
        previous, parse_model_fields(ORIGINAL + "model LiteLLM_AccountingDelivery {\n event_id String\n}\n")
    ) == ("Breaking: Field LiteLLM_AccountingDelivery.note was removed",)


def test_only_the_renamed_customer_member_fields_may_be_removed() -> None:
    member: Final = (
        "model LiteLLM_CustomerMemberTable {\n alias String?\n budget_template_id String?\n budget_template Item?\n}\n"
    )
    previous: Final = parse_model_fields(ORIGINAL + member)
    renamed: Final = "model LiteLLM_CustomerMemberTable {\n alias String?\n budget_id String?\n}\n"
    without_alias: Final = "model LiteLLM_CustomerMemberTable {\n budget_id String?\n}\n"

    assert check_breaking_changes(previous, parse_model_fields(ORIGINAL + renamed)) == ()
    assert check_breaking_changes(previous, parse_model_fields(ORIGINAL + without_alias)) == (
        "Breaking: Field LiteLLM_CustomerMemberTable.alias was removed",
    )


RETIRED_COLUMNS: Final = "date, api_key, model, custom_llm_provider, mcp_namespaced_tool_name, endpoint"
RETIRED_KEYS: Final = (
    ("LiteLLM_DailyAgentSpend", "agent_id"),
    ("LiteLLM_DailyEndUserSpend", "end_user_id"),
    ("LiteLLM_DailyOrganizationSpend", "organization_id"),
    ("LiteLLM_DailyTagSpend", "tag"),
    ("LiteLLM_DailyTeamSpend", "team_id"),
    ("LiteLLM_DailyUserSpend", "user_id"),
)


def _daily_table_changes(table: str, old: tuple[str, ...], new: tuple[str, ...]) -> tuple[str, ...]:
    def schema(keys: tuple[str, ...]) -> str:
        return f"model {table} {{\n id String @id\n" + "".join(f" {key}\n" for key in keys) + "}\n"

    return check_breaking_changes(parse_model_fields(schema(old)), parse_model_fields(schema(new)))


@pytest.mark.parametrize(("table", "column"), RETIRED_KEYS)
def test_the_retired_daily_spend_key_may_be_removed(table: str, column: str) -> None:
    retired: Final = f"@@unique([{column}, {RETIRED_COLUMNS}])"
    unrelated: Final = f"@@unique([{column}, endpoint])"

    assert _daily_table_changes(table, (retired,), ()) == ()
    assert _daily_table_changes(table, (retired, unrelated), (unrelated,)) == ()
    assert _daily_table_changes(table, (unrelated, retired), (unrelated,)) == ()


@pytest.mark.parametrize(("table", "column"), RETIRED_KEYS)
@pytest.mark.parametrize(
    "columns",
    (
        "endpoint])",
        f"{RETIRED_COLUMNS.removesuffix(', endpoint')}])",
        f"{RETIRED_COLUMNS}, model_group])",
        "api_key, date, model, custom_llm_provider, mcp_namespaced_tool_name, endpoint])",
        f'{RETIRED_COLUMNS}], map: "other_key")',
    ),
)
def test_another_unique_key_that_starts_like_the_retired_one_may_not_be_removed(
    table: str, column: str, columns: str
) -> None:
    removed: Final = (f"Breaking: Field {table}.@@unique([{column}, was removed",)
    retired: Final = f"@@unique([{column}, {RETIRED_COLUMNS}])"
    unrelated: Final = f"@@unique([{column}, {columns}"

    assert _daily_table_changes(table, (unrelated,), ()) == removed
    assert _daily_table_changes(table, (retired, unrelated), ()) == removed
    assert _daily_table_changes(table, (unrelated, retired), ()) == removed


def test_a_retired_key_is_only_exempt_on_its_own_table() -> None:
    team_key: Final = f"@@unique([team_id, {RETIRED_COLUMNS}])"

    assert _daily_table_changes("LiteLLM_DailyUserSpend", (team_key,), ()) == (
        "Breaking: Field LiteLLM_DailyUserSpend.@@unique([team_id, was removed",
    )


@pytest.mark.parametrize("order", ((0, 1), (1, 0)))
def test_a_retired_key_does_not_hide_the_removal_of_another_key(order: tuple[int, int]) -> None:
    keys: Final = (f"@@unique([user_id, {RETIRED_COLUMNS}])", "@@unique([user_id, endpoint])")

    assert _daily_table_changes("LiteLLM_DailyUserSpend", tuple(keys[i] for i in order), keys[:1]) != ()


def test_the_retired_key_may_not_be_narrowed() -> None:
    retired: Final = f"@@unique([user_id, {RETIRED_COLUMNS}])"

    assert _daily_table_changes("LiteLLM_DailyUserSpend", (retired,), ("@@unique([user_id, date])",)) != ()
