SELECT count(*) AS "count!"
FROM "LiteLLM_TeamTable" AS r
WHERE ($1::text IS NULL OR r."team_alias" = $1)
