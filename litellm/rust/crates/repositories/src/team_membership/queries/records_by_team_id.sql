SELECT to_jsonb(r) AS "row!: crate::RawJson"
FROM "LiteLLM_TeamMembership" AS r
WHERE r."team_id" = $1
