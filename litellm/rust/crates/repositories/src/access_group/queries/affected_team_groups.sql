SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT access_group_id, ($1 = ANY(COALESCE(assigned_team_ids, ARRAY[]::TEXT[]))) IS TRUE AS attached
FROM "LiteLLM_AccessGroupTable"
WHERE access_group_id = ANY($2::TEXT[])
   OR $1 = ANY(COALESCE(assigned_team_ids, ARRAY[]::TEXT[]))
) AS result
