SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT assignment.user_id, assignment.role_id, to_jsonb(role.permissions) AS permissions
FROM "LiteLLM_RoleAssignment" assignment
LEFT JOIN "LiteLLM_Role" role ON role.role_id = assignment.role_id
WHERE assignment.user_id = ANY($1::text[])
) AS result
