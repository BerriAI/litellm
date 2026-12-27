SELECT to_jsonb(result) || jsonb_build_object('last_breach_check_at', to_char(result."last_breach_check_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'budget_reset_at', to_char(result."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'created_at', to_char(result."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"'), 'updated_at', to_char(result."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson"
FROM (
SELECT u.*, json_agg(v.key_alias) AS key_aliases
FROM "LiteLLM_UserTable" AS u
LEFT JOIN "LiteLLM_VerificationToken" AS v ON u.user_id = v.user_id
GROUP BY u.user_id
ORDER BY u.spend DESC
LIMIT $1 OFFSET $2
) AS result
