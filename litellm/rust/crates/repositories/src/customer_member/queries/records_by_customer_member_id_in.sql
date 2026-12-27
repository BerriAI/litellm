SELECT to_jsonb(r) || jsonb_build_object(
    'parent_team_ids', COALESCE(to_jsonb(r."parent_team_ids"), '[]'::jsonb),
    'budget_override_expires_at', to_char(r."budget_override_expires_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_CustomerMemberTable" AS r
WHERE r."customer_member_id" = ANY($1::text[])
