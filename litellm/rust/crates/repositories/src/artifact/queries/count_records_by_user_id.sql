SELECT count(*) AS "count!"
FROM "LiteLLM_ArtifactTable" AS r
WHERE r."user_id" = $1
