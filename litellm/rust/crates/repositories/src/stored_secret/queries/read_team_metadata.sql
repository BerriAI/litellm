SELECT jsonb_build_object('team_id', "team_id", 'metadata', "metadata") AS "row!: crate::RawJson"
FROM "LiteLLM_TeamTable"
WHERE "metadata" IS NOT NULL
  AND "metadata"::text LIKE '%' || $1 || '%'
