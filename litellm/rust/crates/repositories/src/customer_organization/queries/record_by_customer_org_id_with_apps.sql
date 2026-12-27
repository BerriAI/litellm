SELECT to_jsonb(r) || jsonb_build_object(
    'budget_template_ids', COALESCE(to_jsonb(r."budget_template_ids"), '[]'::jsonb),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'apps', (
        SELECT COALESCE(jsonb_agg(to_jsonb(j0) || jsonb_build_object(
            'budget_override_expires_at', to_char(j0."budget_override_expires_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
        )), '[]'::jsonb)
        FROM "LiteLLM_AppCustomerOrgTable" AS j0
        WHERE j0."customer_org_id" = r."customer_org_id"
    )
) AS "row!: crate::RawJson"
FROM "LiteLLM_CustomerOrganizationTable" AS r
WHERE r."customer_org_id" = $1
