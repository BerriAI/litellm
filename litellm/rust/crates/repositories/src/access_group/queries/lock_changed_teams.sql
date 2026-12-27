WITH result AS (
WITH attached AS (
    SELECT unnest(assigned_team_ids) AS team_id FROM "LiteLLM_AccessGroupTable" WHERE access_group_id = $2
    UNION
    SELECT team_id FROM "LiteLLM_TeamTable" WHERE access_group_ids @> ARRAY[$2]::text[]
)
SELECT t.team_id FROM "LiteLLM_TeamTable" t
WHERE EXISTS (SELECT 1 FROM "LiteLLM_AccessGroupTable" WHERE access_group_id = $2)
  AND (t.team_id = ANY($1::text[])) <> (t.team_id IN (SELECT team_id FROM attached WHERE team_id IS NOT NULL))
ORDER BY t.team_id COLLATE "C" FOR UPDATE OF t
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
