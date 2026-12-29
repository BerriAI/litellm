SELECT team_id,
       members_with_roles AS "members_with_roles: RawJson"
FROM "LiteLLM_TeamTable"
WHERE organization_id = $1
