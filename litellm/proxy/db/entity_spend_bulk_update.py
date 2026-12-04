"""Single-statement ordered-lock bulk SQL for entity spend commits.

Replacing per-entity ``batch_()`` ``update_many`` / ``upsert`` loops collapses
N sequential round-trips inside one interactive transaction into a single
PostgreSQL statement per entity table while keeping row locks acquired in
strict ``COLLATE "C"`` key order.

Row payloads are serialized as JSONB rather than typed PostgreSQL arrays:
Prisma infers raw array parameter types from the first batch a connection sees,
so an all-$0 integer batch causes later fractional batches on that connection
to fail with ``improper binary format``.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from itertools import groupby
from typing import Final, TypedDict

from typing_extensions import LiteralString, ReadOnly


class _SingleKeySpendRow(TypedDict):
    id: ReadOnly[str]
    cost: ReadOnly[float]


class _EndUserSpendRow(TypedDict):
    user_id: ReadOnly[str]
    cost: ReadOnly[float]


class _OrgMemberSpendRow(TypedDict):
    organization_id: ReadOnly[str]
    user_id: ReadOnly[str]
    cost: ReadOnly[float]


class _AppGroupCustomerOrgSpendRow(TypedDict):
    app_group_id: ReadOnly[str]
    customer_org_id: ReadOnly[str]
    cost: ReadOnly[float]


class _AppCustomerOrgSpendRow(TypedDict):
    app_id: ReadOnly[str]
    customer_org_id: ReadOnly[str]
    cost: ReadOnly[float]


class _AppCustomerMemberSpendRow(TypedDict):
    app_id: ReadOnly[str]
    customer_member_id: ReadOnly[str]
    cost: ReadOnly[float]


ORG_SPEND_UPDATE_SQL: Final[LiteralString] = """
WITH locked AS MATERIALIZED (
    SELECT t."organization_id", v.cost
    FROM "LiteLLM_OrganizationTable" AS t
    JOIN jsonb_to_recordset($1::jsonb) AS v(id text, cost float8)
      ON t."organization_id" = v.id
    ORDER BY t."organization_id" COLLATE "C"
    FOR NO KEY UPDATE OF t
)
UPDATE "LiteLLM_OrganizationTable" AS t
SET "spend" = t."spend" + locked.cost,
    "updated_at" = (NOW() AT TIME ZONE 'UTC')
FROM locked
WHERE t."organization_id" = locked."organization_id"
"""

ORG_MEMBER_SPEND_UPDATE_SQL: Final[LiteralString] = """
WITH locked AS MATERIALIZED (
    SELECT t."organization_id", t."user_id", v.cost
    FROM "LiteLLM_OrganizationMembership" AS t
    JOIN jsonb_to_recordset($1::jsonb) AS v(organization_id text, user_id text, cost float8)
      ON t."organization_id" = v.organization_id AND t."user_id" = v.user_id
    ORDER BY t."organization_id" COLLATE "C", t."user_id" COLLATE "C"
    FOR NO KEY UPDATE OF t
)
UPDATE "LiteLLM_OrganizationMembership" AS t
SET "spend" = COALESCE(t."spend", 0.0) + locked.cost,
    "updated_at" = (NOW() AT TIME ZONE 'UTC')
FROM locked
WHERE t."organization_id" = locked."organization_id"
  AND t."user_id" = locked."user_id"
"""

TEAM_SPEND_UPDATE_SQL: Final[LiteralString] = """
WITH locked AS MATERIALIZED (
    SELECT t."team_id", v.cost
    FROM "LiteLLM_TeamTable" AS t
    JOIN jsonb_to_recordset($1::jsonb) AS v(id text, cost float8)
      ON t."team_id" = v.id
    ORDER BY t."team_id" COLLATE "C"
    FOR NO KEY UPDATE OF t
)
UPDATE "LiteLLM_TeamTable" AS t
SET "spend" = t."spend" + locked.cost,
    "updated_at" = (NOW() AT TIME ZONE 'UTC')
FROM locked
WHERE t."team_id" = locked."team_id"
"""

USER_SPEND_UPDATE_SQL: Final[LiteralString] = """
WITH locked AS MATERIALIZED (
    SELECT t."user_id", v.cost
    FROM "LiteLLM_UserTable" AS t
    JOIN jsonb_to_recordset($1::jsonb) AS v(id text, cost float8)
      ON t."user_id" = v.id
    ORDER BY t."user_id" COLLATE "C"
    FOR NO KEY UPDATE OF t
)
UPDATE "LiteLLM_UserTable" AS t
SET "spend" = t."spend" + locked.cost,
    "updated_at" = (NOW() AT TIME ZONE 'UTC')
FROM locked
WHERE t."user_id" = locked."user_id"
"""

END_USER_SPEND_UPSERT_SQL: Final[LiteralString] = """
INSERT INTO "LiteLLM_EndUserTable" ("user_id", "spend", "blocked")
SELECT v.user_id, v.cost, FALSE
FROM jsonb_to_recordset($1::jsonb) AS v(user_id text, cost float8)
ORDER BY v.user_id COLLATE "C"
ON CONFLICT ("user_id") DO UPDATE
SET "spend" = "LiteLLM_EndUserTable"."spend" + EXCLUDED."spend"
"""

KEY_SPEND_UPDATE_SQL: Final[LiteralString] = """
WITH locked AS MATERIALIZED (
    SELECT t."token", v.cost
    FROM "LiteLLM_VerificationToken" AS t
    JOIN jsonb_to_recordset($1::jsonb) AS v(id text, cost float8)
      ON t."token" = v.id
    ORDER BY t."token" COLLATE "C"
    FOR NO KEY UPDATE OF t
)
UPDATE "LiteLLM_VerificationToken" AS t
SET "spend" = t."spend" + locked.cost,
    "total_spend" = t."total_spend" + locked.cost,
    "last_active" = ($2::text::timestamptz AT TIME ZONE 'UTC'),
    "updated_at" = (NOW() AT TIME ZONE 'UTC')
FROM locked
WHERE t."token" = locked."token"
"""

PROJECT_SPEND_UPDATE_SQL: Final[LiteralString] = """
WITH locked AS MATERIALIZED (
    SELECT t."project_id", v.cost
    FROM "LiteLLM_ProjectTable" AS t
    JOIN jsonb_to_recordset($1::jsonb) AS v(id text, cost float8)
      ON t."project_id" = v.id
    ORDER BY t."project_id" COLLATE "C"
    FOR NO KEY UPDATE OF t
)
UPDATE "LiteLLM_ProjectTable" AS t
SET "spend" = t."spend" + locked.cost,
    "updated_at" = (NOW() AT TIME ZONE 'UTC')
FROM locked
WHERE t."project_id" = locked."project_id"
"""

TAG_SPEND_UPDATE_SQL: Final[LiteralString] = """
WITH locked AS MATERIALIZED (
    SELECT t."tag_name", v.cost
    FROM "LiteLLM_TagTable" AS t
    JOIN jsonb_to_recordset($1::jsonb) AS v(id text, cost float8)
      ON t."tag_name" = v.id
    ORDER BY t."tag_name" COLLATE "C"
    FOR NO KEY UPDATE OF t
)
UPDATE "LiteLLM_TagTable" AS t
SET "spend" = t."spend" + locked.cost,
    "updated_at" = (NOW() AT TIME ZONE 'UTC')
FROM locked
WHERE t."tag_name" = locked."tag_name"
"""

MODEL_ACCESS_GROUP_SPEND_UPDATE_SQL: Final[LiteralString] = """
WITH locked AS MATERIALIZED (
    SELECT t."access_group_name", v.cost
    FROM "LiteLLM_ModelAccessGroupBudgetTable" AS t
    JOIN jsonb_to_recordset($1::jsonb) AS v(id text, cost float8)
      ON t."access_group_name" = v.id
    ORDER BY t."access_group_name" COLLATE "C"
    FOR NO KEY UPDATE OF t
)
UPDATE "LiteLLM_ModelAccessGroupBudgetTable" AS t
SET "spend" = t."spend" + locked.cost,
    "updated_at" = (NOW() AT TIME ZONE 'UTC')
FROM locked
WHERE t."access_group_name" = locked."access_group_name"
"""

AGENT_SPEND_UPDATE_SQL: Final[LiteralString] = """
WITH locked AS MATERIALIZED (
    SELECT t."agent_id", v.cost
    FROM "LiteLLM_AgentsTable" AS t
    JOIN jsonb_to_recordset($1::jsonb) AS v(id text, cost float8)
      ON t."agent_id" = v.id
    ORDER BY t."agent_id" COLLATE "C"
    FOR NO KEY UPDATE OF t
)
UPDATE "LiteLLM_AgentsTable" AS t
SET "spend" = t."spend" + locked.cost,
    "updated_at" = (NOW() AT TIME ZONE 'UTC')
FROM locked
WHERE t."agent_id" = locked."agent_id"
"""

APP_GROUP_SPEND_UPDATE_SQL: Final[LiteralString] = """
WITH locked AS MATERIALIZED (
    SELECT t."app_group_id", v.cost
    FROM "LiteLLM_AppGroupTable" AS t
    JOIN jsonb_to_recordset($1::jsonb) AS v(id text, cost float8)
      ON t."app_group_id" = v.id
    ORDER BY t."app_group_id" COLLATE "C"
    FOR NO KEY UPDATE OF t
)
UPDATE "LiteLLM_AppGroupTable" AS t
SET "spend" = t."spend" + locked.cost,
    "updated_at" = (NOW() AT TIME ZONE 'UTC')
FROM locked
WHERE t."app_group_id" = locked."app_group_id"
"""

APP_GROUP_CUSTOMER_ORG_SPEND_UPDATE_SQL: Final[LiteralString] = """
WITH locked AS MATERIALIZED (
    SELECT t."app_group_id", t."customer_org_id", v.cost
    FROM "LiteLLM_AppGroupCustomerOrgTable" AS t
    JOIN jsonb_to_recordset($1::jsonb) AS v(app_group_id text, customer_org_id text, cost float8)
      ON t."app_group_id" = v.app_group_id AND t."customer_org_id" = v.customer_org_id
    ORDER BY t."app_group_id" COLLATE "C", t."customer_org_id" COLLATE "C"
    FOR NO KEY UPDATE OF t
)
UPDATE "LiteLLM_AppGroupCustomerOrgTable" AS t
SET "spend" = t."spend" + locked.cost
FROM locked
WHERE t."app_group_id" = locked."app_group_id"
  AND t."customer_org_id" = locked."customer_org_id"
"""

APP_SPEND_UPDATE_SQL: Final[LiteralString] = """
WITH locked AS MATERIALIZED (
    SELECT t."app_id", v.cost
    FROM "LiteLLM_AppTable" AS t
    JOIN jsonb_to_recordset($1::jsonb) AS v(id text, cost float8)
      ON t."app_id" = v.id
    ORDER BY t."app_id" COLLATE "C"
    FOR NO KEY UPDATE OF t
)
UPDATE "LiteLLM_AppTable" AS t
SET "spend" = t."spend" + locked.cost,
    "updated_at" = (NOW() AT TIME ZONE 'UTC')
FROM locked
WHERE t."app_id" = locked."app_id"
"""

APP_CUSTOMER_ORG_SPEND_UPDATE_SQL: Final[LiteralString] = """
WITH locked AS MATERIALIZED (
    SELECT t."app_id", t."customer_org_id", v.cost
    FROM "LiteLLM_AppCustomerOrgTable" AS t
    JOIN jsonb_to_recordset($1::jsonb) AS v(app_id text, customer_org_id text, cost float8)
      ON t."app_id" = v.app_id AND t."customer_org_id" = v.customer_org_id
    ORDER BY t."app_id" COLLATE "C", t."customer_org_id" COLLATE "C"
    FOR NO KEY UPDATE OF t
)
UPDATE "LiteLLM_AppCustomerOrgTable" AS t
SET "spend" = t."spend" + locked.cost
FROM locked
WHERE t."app_id" = locked."app_id"
  AND t."customer_org_id" = locked."customer_org_id"
"""

APP_CUSTOMER_MEMBER_SPEND_UPDATE_SQL: Final[LiteralString] = """
WITH locked AS MATERIALIZED (
    SELECT t."app_id", t."customer_member_id", v.cost
    FROM "LiteLLM_AppCustomerMemberTable" AS t
    JOIN jsonb_to_recordset($1::jsonb) AS v(app_id text, customer_member_id text, cost float8)
      ON t."app_id" = v.app_id AND t."customer_member_id" = v.customer_member_id
    ORDER BY t."app_id" COLLATE "C", t."customer_member_id" COLLATE "C"
    FOR NO KEY UPDATE OF t
)
UPDATE "LiteLLM_AppCustomerMemberTable" AS t
SET "spend" = t."spend" + locked.cost
FROM locked
WHERE t."app_id" = locked."app_id"
  AND t."customer_member_id" = locked."customer_member_id"
"""

CUSTOMER_ORG_SPEND_UPDATE_SQL: Final[LiteralString] = """
WITH locked AS MATERIALIZED (
    SELECT t."customer_org_id", v.cost
    FROM "LiteLLM_CustomerOrganizationTable" AS t
    JOIN jsonb_to_recordset($1::jsonb) AS v(id text, cost float8)
      ON t."customer_org_id" = v.id
    ORDER BY t."customer_org_id" COLLATE "C"
    FOR NO KEY UPDATE OF t
)
UPDATE "LiteLLM_CustomerOrganizationTable" AS t
SET "spend" = t."spend" + locked.cost,
    "updated_at" = (NOW() AT TIME ZONE 'UTC')
FROM locked
WHERE t."customer_org_id" = locked."customer_org_id"
"""

CUSTOMER_TEAM_SPEND_UPDATE_SQL: Final[LiteralString] = """
WITH locked AS MATERIALIZED (
    SELECT t."customer_team_id", v.cost
    FROM "LiteLLM_CustomerTeamTable" AS t
    JOIN jsonb_to_recordset($1::jsonb) AS v(id text, cost float8)
      ON t."customer_team_id" = v.id
    ORDER BY t."customer_team_id" COLLATE "C"
    FOR NO KEY UPDATE OF t
)
UPDATE "LiteLLM_CustomerTeamTable" AS t
SET "spend" = t."spend" + locked.cost,
    "updated_at" = (NOW() AT TIME ZONE 'UTC')
FROM locked
WHERE t."customer_team_id" = locked."customer_team_id"
"""

CUSTOMER_MEMBER_SPEND_UPDATE_SQL: Final[LiteralString] = """
WITH locked AS MATERIALIZED (
    SELECT t."customer_member_id", v.cost
    FROM "LiteLLM_CustomerMemberTable" AS t
    JOIN jsonb_to_recordset($1::jsonb) AS v(id text, cost float8)
      ON t."customer_member_id" = v.id
    ORDER BY t."customer_member_id" COLLATE "C"
    FOR NO KEY UPDATE OF t
)
UPDATE "LiteLLM_CustomerMemberTable" AS t
SET "spend" = t."spend" + locked.cost,
    "updated_at" = (NOW() AT TIME ZONE 'UTC')
FROM locked
WHERE t."customer_member_id" = locked."customer_member_id"
"""


def _composite_pair_key(row: tuple[tuple[str, str], float]) -> tuple[str, str]:
    return row[0]


def _sum_group_cost(group: Iterable[tuple[tuple[str, str], float]]) -> float:
    return sum(cost for _, cost in group)


def _split_composite_id(entity_id: str) -> tuple[str, str]:
    first_id, _, second_id = entity_id.partition(":")
    return (first_id, second_id)


def _merge_composite_pairs(rows: Sequence[tuple[tuple[str, str], float]]) -> tuple[tuple[str, str, float], ...]:
    """Sort and sum any colliding composite keys so ``UPDATE ... FROM`` sees each target row once."""
    ordered: Final = sorted(rows, key=_composite_pair_key)
    return tuple(
        (first_id, second_id, _sum_group_cost(group))
        for (first_id, second_id), group in groupby(ordered, key=_composite_pair_key)
    )


def serialize_single_key_spend_rows(transactions: Mapping[str, float]) -> str:
    rows: Final = tuple(_SingleKeySpendRow(id=entity_id, cost=cost) for entity_id, cost in sorted(transactions.items()))
    return json.dumps(rows)


def serialize_end_user_spend_rows(transactions: Mapping[str, float]) -> str:
    rows: Final = tuple(_EndUserSpendRow(user_id=user_id, cost=cost) for user_id, cost in sorted(transactions.items()))
    return json.dumps(rows)


def serialize_org_member_spend_rows(rows: Sequence[tuple[tuple[str, str], float]]) -> str:
    merged: Final = _merge_composite_pairs(rows)
    payload: Final = tuple(
        _OrgMemberSpendRow(organization_id=org_id, user_id=user_id, cost=cost) for org_id, user_id, cost in merged
    )
    return json.dumps(payload)


def serialize_app_group_customer_org_spend_rows(transactions: Mapping[str, float]) -> str:
    decoded: Final = tuple((_split_composite_id(entity_id), cost) for entity_id, cost in transactions.items())
    merged: Final = _merge_composite_pairs(decoded)
    payload: Final = tuple(
        _AppGroupCustomerOrgSpendRow(app_group_id=app_group_id, customer_org_id=customer_org_id, cost=cost)
        for app_group_id, customer_org_id, cost in merged
    )
    return json.dumps(payload)


def serialize_app_customer_org_spend_rows(transactions: Mapping[str, float]) -> str:
    decoded: Final = tuple((_split_composite_id(entity_id), cost) for entity_id, cost in transactions.items())
    merged: Final = _merge_composite_pairs(decoded)
    payload: Final = tuple(
        _AppCustomerOrgSpendRow(app_id=app_id, customer_org_id=customer_org_id, cost=cost)
        for app_id, customer_org_id, cost in merged
    )
    return json.dumps(payload)


def serialize_app_customer_member_spend_rows(transactions: Mapping[str, float]) -> str:
    decoded: Final = tuple((_split_composite_id(entity_id), cost) for entity_id, cost in transactions.items())
    merged: Final = _merge_composite_pairs(decoded)
    payload: Final = tuple(
        _AppCustomerMemberSpendRow(app_id=app_id, customer_member_id=customer_member_id, cost=cost)
        for app_id, customer_member_id, cost in merged
    )
    return json.dumps(payload)
