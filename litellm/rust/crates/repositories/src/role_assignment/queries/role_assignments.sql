SELECT to_jsonb(result) || jsonb_build_object('created_at', to_char(result."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson"
FROM (
SELECT user_id, role_id, assigned_by, created_at FROM "LiteLLM_RoleAssignment" WHERE user_id = $1 ORDER BY role_id
) AS result
