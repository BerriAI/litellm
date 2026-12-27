SELECT to_jsonb(result) || jsonb_build_object('created_at', to_char(result."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson"
FROM (
SELECT created_at, blocked, members_with_roles, access_group_ids, object_permission_id FROM "LiteLLM_TeamTable" WHERE team_id = $1 FOR UPDATE
) AS result
