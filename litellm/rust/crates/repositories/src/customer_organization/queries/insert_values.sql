INSERT INTO "LiteLLM_CustomerOrganizationTable" AS r ("budget_template_ids", "budget_id", "customer_org_id", "alias", "default_budget_template_id", "created_by", "updated_by", "updated_at")
SELECT CASE WHEN $1::jsonb ? 'budget_template_ids' THEN v."budget_template_ids" ELSE '{}' END,
        v."budget_id",
        CASE WHEN $1::jsonb ? 'customer_org_id' THEN v."customer_org_id" ELSE gen_random_uuid()::text END,
        v."alias",
        v."default_budget_template_id",
        v."created_by",
        v."updated_by",
        (date_trunc('milliseconds', statement_timestamp()) AT TIME ZONE 'UTC')
FROM jsonb_populate_record(NULL::"LiteLLM_CustomerOrganizationTable", $1::jsonb) AS v
RETURNING to_jsonb(r) || jsonb_build_object(
    'budget_template_ids', COALESCE(to_jsonb(r."budget_template_ids"), '[]'::jsonb),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
