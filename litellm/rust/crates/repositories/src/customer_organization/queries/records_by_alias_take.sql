SELECT to_jsonb(r) || jsonb_build_object(
    'budget_template_ids', COALESCE(to_jsonb(r."budget_template_ids"), '[]'::jsonb),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_CustomerOrganizationTable" AS r
WHERE r."alias" IS NOT DISTINCT FROM $1
ORDER BY r.customer_org_id
LIMIT $2
