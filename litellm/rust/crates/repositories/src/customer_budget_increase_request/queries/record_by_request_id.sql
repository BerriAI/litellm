SELECT to_jsonb(r) || jsonb_build_object(
    'expires_at', to_char(r."expires_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'submitted_at', to_char(r."submitted_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'reviewed_at', to_char(r."reviewed_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
FROM "LiteLLM_CustomerBudgetIncreaseRequest" AS r
WHERE r."request_id" = $1
