UPDATE "LiteLLM_CustomerOrganizationTable" AS r
SET ("budget_template_ids", "budget_id", "alias", "default_budget_template_id", "updated_by", "updated_at") = (
    SELECT CASE WHEN $2::jsonb ? 'budget_template_ids' THEN v."budget_template_ids" ELSE r."budget_template_ids" END,
        CASE WHEN $2::jsonb ? 'budget_id' THEN v."budget_id" ELSE r."budget_id" END,
        CASE WHEN $2::jsonb ? 'alias' THEN v."alias" ELSE r."alias" END,
        CASE WHEN $2::jsonb ? 'default_budget_template_id' THEN v."default_budget_template_id" ELSE r."default_budget_template_id" END,
        CASE WHEN $2::jsonb ? 'updated_by' THEN v."updated_by" ELSE r."updated_by" END,
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
    FROM jsonb_populate_record(NULL::"LiteLLM_CustomerOrganizationTable", $2::jsonb) AS v
)
WHERE r."customer_org_id" = $1
RETURNING to_jsonb(r) || jsonb_build_object(
    'budget_template_ids', COALESCE(to_jsonb(r."budget_template_ids"), '[]'::jsonb),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
