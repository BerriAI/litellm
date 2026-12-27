SELECT to_jsonb(r) || jsonb_build_object(
    'expires_at', to_char(r."expires_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'submitted_at', to_char(r."submitted_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'reviewed_at', to_char(r."reviewed_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_CustomerBudgetIncreaseRequest" AS r
WHERE ($1::text IS NULL OR status = $1) AND ($2::text IS NULL OR customer_member_id = $2)
ORDER BY submitted_at DESC OFFSET $3 LIMIT $4
