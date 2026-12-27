UPDATE "LiteLLM_CustomerTeamTable" AS r
SET ("alias", "budget_id", "budget_override_id", "budget_override_expires_at", "updated_by", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'alias' THEN v."alias" ELSE r."alias" END,
        CASE WHEN $2::jsonb ? 'budget_id' THEN v."budget_id" ELSE r."budget_id" END,
        CASE WHEN $2::jsonb ? 'budget_override_id' THEN v."budget_override_id" ELSE r."budget_override_id" END,
        CASE WHEN $2::jsonb ? 'budget_override_expires_at' THEN v."budget_override_expires_at" ELSE r."budget_override_expires_at" END,
        CASE WHEN $2::jsonb ? 'updated_by' THEN v."updated_by" ELSE r."updated_by" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
    FROM jsonb_populate_record(NULL::"LiteLLM_CustomerTeamTable", $2::jsonb) AS v
)
WHERE r."customer_team_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'budget_override_expires_at', to_char(r."budget_override_expires_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
