SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT access_group_ids FROM "LiteLLM_TeamTable" WHERE team_id = $1 FOR UPDATE
) AS result
