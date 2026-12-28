SELECT to_jsonb(r) || jsonb_build_object(
    'budget_override_expires_at', to_char(r."budget_override_expires_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_CustomerTeamTable" AS r
WHERE r."parent_org_id" = $1
ORDER BY r.customer_team_id
LIMIT $2
