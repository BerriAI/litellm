SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT members_with_roles FROM "LiteLLM_TeamTable" WHERE team_id = $1
) AS result
