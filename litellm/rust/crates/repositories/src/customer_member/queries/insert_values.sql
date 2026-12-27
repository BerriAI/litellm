INSERT INTO "LiteLLM_CustomerMemberTable" AS r ("customer_member_id", "alias", "parent_org_id", "parent_team_ids", "budget_id", "budget_override_id", "budget_override_expires_at", "created_by", "updated_by", "updated_at")
SELECT CASE WHEN $1::jsonb ? 'customer_member_id' THEN v."customer_member_id" ELSE gen_random_uuid()::text END,
        v."alias",
        v."parent_org_id",
        CASE WHEN $1::jsonb ? 'parent_team_ids' THEN v."parent_team_ids" ELSE '{}' END,
        v."budget_id",
        v."budget_override_id",
        v."budget_override_expires_at",
        v."created_by",
        v."updated_by",
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
FROM jsonb_populate_record(NULL::"LiteLLM_CustomerMemberTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'parent_team_ids', COALESCE(to_jsonb(r."parent_team_ids"), '[]'::jsonb),
    'budget_override_expires_at', to_char(r."budget_override_expires_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
