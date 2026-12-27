SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT agents, agent_access_groups FROM "LiteLLM_ObjectPermissionTable" WHERE object_permission_id = $1 FOR UPDATE
) AS result
