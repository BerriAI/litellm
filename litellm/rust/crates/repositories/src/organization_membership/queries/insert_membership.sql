INSERT INTO "LiteLLM_OrganizationMembership" AS r ("organization_id", "user_id", "user_role", "budget_id", "updated_at")
SELECT v."organization_id",
        v."user_id",
        v."user_role",
        v."budget_id",
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
FROM jsonb_populate_record(NULL::"LiteLLM_OrganizationMembership", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
