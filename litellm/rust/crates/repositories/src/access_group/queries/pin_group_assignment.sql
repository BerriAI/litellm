SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT array_remove(assigned_team_ids, NULL) AS assigned_team_ids, array_remove(assigned_key_ids, NULL) AS assigned_key_ids FROM "LiteLLM_AccessGroupTable" WHERE access_group_id = $1 FOR UPDATE
) AS result
