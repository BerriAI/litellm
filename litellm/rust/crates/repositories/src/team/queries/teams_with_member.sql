SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT team_id FROM "LiteLLM_TeamTable"
    WHERE members_with_roles @> $1::text::jsonb
    ORDER BY ctid
) AS result
