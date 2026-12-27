SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT team_id, (team_id = ANY($2::text[]) OR access_group_ids @> ARRAY[$1]::text[]) IS TRUE AS attached FROM "LiteLLM_TeamTable" WHERE team_id = ANY($3::text[]) OR access_group_ids @> ARRAY[$1]::text[]
) AS result
