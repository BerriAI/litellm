SELECT to_jsonb(r) AS "row!: crate::RawJson"
FROM "LiteLLM_TeamMembership" AS r
WHERE r."user_id" = $1
  AND r."team_id" = $2
