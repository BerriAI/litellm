SELECT to_jsonb(r) || jsonb_build_object(
    'parent_team_ids', COALESCE(to_jsonb(r."parent_team_ids"), '[]'::jsonb),
    'budget_override_expires_at', to_char(r."budget_override_expires_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'apps', (
        SELECT COALESCE(jsonb_agg(to_jsonb(j0) || jsonb_build_object(
            'budget_override_expires_at', to_char(j0."budget_override_expires_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
        )), '[]'::jsonb)
        FROM "LiteLLM_AppCustomerMemberTable" AS j0
        WHERE j0."customer_member_id" = r."customer_member_id"
    )
) AS "row!: crate::RawJson"
FROM "LiteLLM_CustomerMemberTable" AS r
WHERE ($1::text IS NOT NULL AND parent_org_id = $1) OR parent_team_ids && $2::text[]
ORDER BY r.customer_member_id
LIMIT $3
