"""Unit tests for single-statement ordered-lock entity spend SQL and payload serializers."""

import json
from typing import Final

import pytest

from litellm.proxy.db.entity_spend_bulk_update import (
    AGENT_SPEND_UPDATE_SQL,
    APP_CUSTOMER_MEMBER_SPEND_UPDATE_SQL,
    APP_CUSTOMER_ORG_SPEND_UPDATE_SQL,
    APP_GROUP_CUSTOMER_ORG_SPEND_UPDATE_SQL,
    APP_GROUP_SPEND_UPDATE_SQL,
    APP_SPEND_UPDATE_SQL,
    CUSTOMER_MEMBER_SPEND_UPDATE_SQL,
    CUSTOMER_ORG_SPEND_UPDATE_SQL,
    CUSTOMER_TEAM_SPEND_UPDATE_SQL,
    END_USER_SPEND_UPSERT_SQL,
    KEY_SPEND_UPDATE_SQL,
    MODEL_ACCESS_GROUP_SPEND_UPDATE_SQL,
    ORG_MEMBER_SPEND_UPDATE_SQL,
    ORG_SPEND_UPDATE_SQL,
    PROJECT_SPEND_UPDATE_SQL,
    TAG_SPEND_UPDATE_SQL,
    TEAM_SPEND_UPDATE_SQL,
    USER_SPEND_UPDATE_SQL,
    serialize_app_customer_member_spend_rows,
    serialize_app_customer_org_spend_rows,
    serialize_app_group_customer_org_spend_rows,
    serialize_end_user_spend_rows,
    serialize_org_member_spend_rows,
    serialize_single_key_spend_rows,
)

_ALL_UPDATE_STATEMENTS: Final = (
    ("LiteLLM_OrganizationTable", ORG_SPEND_UPDATE_SQL, True),
    ("LiteLLM_OrganizationMembership", ORG_MEMBER_SPEND_UPDATE_SQL, True),
    ("LiteLLM_TeamTable", TEAM_SPEND_UPDATE_SQL, True),
    ("LiteLLM_UserTable", USER_SPEND_UPDATE_SQL, True),
    ("LiteLLM_VerificationToken", KEY_SPEND_UPDATE_SQL, True),
    ("LiteLLM_ProjectTable", PROJECT_SPEND_UPDATE_SQL, True),
    ("LiteLLM_TagTable", TAG_SPEND_UPDATE_SQL, True),
    ("LiteLLM_ModelAccessGroupBudgetTable", MODEL_ACCESS_GROUP_SPEND_UPDATE_SQL, True),
    ("LiteLLM_AgentsTable", AGENT_SPEND_UPDATE_SQL, True),
    ("LiteLLM_AppGroupTable", APP_GROUP_SPEND_UPDATE_SQL, True),
    ("LiteLLM_AppGroupCustomerOrgTable", APP_GROUP_CUSTOMER_ORG_SPEND_UPDATE_SQL, False),
    ("LiteLLM_AppTable", APP_SPEND_UPDATE_SQL, True),
    ("LiteLLM_AppCustomerOrgTable", APP_CUSTOMER_ORG_SPEND_UPDATE_SQL, False),
    ("LiteLLM_AppCustomerMemberTable", APP_CUSTOMER_MEMBER_SPEND_UPDATE_SQL, False),
    ("LiteLLM_CustomerOrganizationTable", CUSTOMER_ORG_SPEND_UPDATE_SQL, True),
    ("LiteLLM_CustomerTeamTable", CUSTOMER_TEAM_SPEND_UPDATE_SQL, True),
    ("LiteLLM_CustomerMemberTable", CUSTOMER_MEMBER_SPEND_UPDATE_SQL, True),
)


@pytest.mark.parametrize(("table", "sql", "has_updated_at"), _ALL_UPDATE_STATEMENTS)
def test_update_sql_locks_rows_in_c_collation_order_before_updating(table: str, sql: str, has_updated_at: bool) -> None:
    assert f'FROM "{table}" AS t' in sql
    assert f'UPDATE "{table}" AS t' in sql
    assert "WITH locked AS MATERIALIZED (" in sql
    assert "jsonb_to_recordset($1::jsonb)" in sql
    assert 'COLLATE "C"' in sql
    assert "FOR NO KEY UPDATE OF t" in sql
    assert ("\"updated_at\" = (NOW() AT TIME ZONE 'UTC')" in sql) is has_updated_at


def test_org_member_sql_coalesces_nullable_spend_and_orders_by_org_then_user() -> None:
    assert 'COALESCE(t."spend", 0.0) + locked.cost' in ORG_MEMBER_SPEND_UPDATE_SQL
    assert 'ORDER BY t."organization_id" COLLATE "C", t."user_id" COLLATE "C"' in ORG_MEMBER_SPEND_UPDATE_SQL


def test_key_sql_updates_total_spend_and_last_active_without_touching_settings_updated_at() -> None:
    assert '"spend" = t."spend" + locked.cost' in KEY_SPEND_UPDATE_SQL
    assert '"total_spend" = t."total_spend" + locked.cost' in KEY_SPEND_UPDATE_SQL
    assert "\"last_active\" = ($2::text::timestamptz AT TIME ZONE 'UTC')" in KEY_SPEND_UPDATE_SQL
    assert "settings_updated_at" not in KEY_SPEND_UPDATE_SQL


def test_end_user_upsert_sql_orders_by_user_id_and_preserves_existing_blocked_flag() -> None:
    assert 'INSERT INTO "LiteLLM_EndUserTable" ("user_id", "spend", "blocked")' in END_USER_SPEND_UPSERT_SQL
    assert 'ORDER BY v.user_id COLLATE "C"' in END_USER_SPEND_UPSERT_SQL
    assert 'ON CONFLICT ("user_id") DO UPDATE' in END_USER_SPEND_UPSERT_SQL
    assert 'SET "spend" = "LiteLLM_EndUserTable"."spend" + EXCLUDED."spend"' in END_USER_SPEND_UPSERT_SQL
    assert "updated_at" not in END_USER_SPEND_UPSERT_SQL


def test_single_key_and_end_user_serializers_sort_lexicographically() -> None:
    assert json.loads(serialize_single_key_spend_rows({"k_c": 0.3, "k_a": 0.1, "k_b": 0.2})) == [
        {"id": "k_a", "cost": 0.1},
        {"id": "k_b", "cost": 0.2},
        {"id": "k_c", "cost": 0.3},
    ]
    assert json.loads(serialize_end_user_spend_rows({"u_b": 1.0, "u_a": 0.5})) == [
        {"user_id": "u_a", "cost": 0.5},
        {"user_id": "u_b", "cost": 1.0},
    ]


def test_composite_serializers_sort_by_decoded_columns_preserve_colons_and_merge_duplicates() -> None:
    org_payload: Final = json.loads(
        serialize_org_member_spend_rows(
            [
                (("org2", "u1"), 0.1),
                (("org", "u2"), 0.2),
                (("org", "u1"), 0.3),
                (("org", "u1"), 0.4),
            ]
        )
    )
    assert org_payload == [
        {"organization_id": "org", "user_id": "u1", "cost": pytest.approx(0.7)},
        {"organization_id": "org", "user_id": "u2", "cost": 0.2},
        {"organization_id": "org2", "user_id": "u1", "cost": 0.1},
    ]

    # Pin decoded tuple ordering: "app" < "app2" even though ":" (ASCII 58) > "2" (ASCII 50).
    assert json.loads(serialize_app_group_customer_org_spend_rows({"app2:org-a": 0.1, "app:org-z": 0.2})) == [
        {"app_group_id": "app", "customer_org_id": "org-z", "cost": 0.2},
        {"app_group_id": "app2", "customer_org_id": "org-a", "cost": 0.1},
    ]
    assert json.loads(serialize_app_customer_org_spend_rows({"app2:org-a": 0.1, "app:org-z": 0.2})) == [
        {"app_id": "app", "customer_org_id": "org-z", "cost": 0.2},
        {"app_id": "app2", "customer_org_id": "org-a", "cost": 0.1},
    ]
    assert json.loads(serialize_app_customer_member_spend_rows({"app2:m": 0.1, "app:member:local": 0.25})) == [
        {"app_id": "app", "customer_member_id": "member:local", "cost": 0.25},
        {"app_id": "app2", "customer_member_id": "m", "cost": 0.1},
    ]
