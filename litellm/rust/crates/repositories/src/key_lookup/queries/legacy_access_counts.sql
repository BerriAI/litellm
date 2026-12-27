SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    WITH caller_keys AS (
        SELECT team_id, models, access_group_ids
        FROM "LiteLLM_VerificationToken"
        WHERE allowed_routes <> ARRAY[$1::text] AND allowed_routes <> ARRAY[$2::text]
    ), keys AS (
        SELECT COUNT(*) FILTER (WHERE team_id IS NULL AND models = '{}' AND access_group_ids = '{}') AS teamless_keys_with_empty_models,
            COUNT(*) FILTER (WHERE team_id IS NULL AND $3::text = ANY(models) AND access_group_ids = '{}') AS teamless_keys_with_all_team_models,
            COUNT(*) FILTER (WHERE team_id IS NOT NULL AND team_id <> $4 AND models = '{}' AND access_group_ids = '{}') AS team_keys_with_empty_models,
            COUNT(*) FILTER (WHERE team_id IS DISTINCT FROM $4 AND models = '{}' AND access_group_ids <> '{}') AS keys_with_access_groups_and_empty_models
        FROM caller_keys
    ), teams AS (
        SELECT COUNT(*) FILTER (WHERE access_group_ids = '{}') AS teams_with_empty_models,
            COUNT(*) FILTER (WHERE access_group_ids <> '{}') AS teams_with_access_groups_and_empty_models
        FROM "LiteLLM_TeamTable" WHERE models = '{}'
    )
    SELECT keys.*, teams.* FROM keys CROSS JOIN teams
) AS result
