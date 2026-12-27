WITH result AS (
    UPDATE "LiteLLM_TeamTable" SET metadata = metadata - 'team_member_budget_id'
    WHERE metadata->>'team_member_budget_id' = $1 RETURNING team_id, team_alias
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
