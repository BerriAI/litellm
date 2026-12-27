SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT (SELECT COUNT(*) FROM (SELECT parent_org_id FROM "LiteLLM_CustomerTeamTable" GROUP BY parent_org_id HAVING COUNT(*) >= $1) AS full_orgs) AS full_organizations, (SELECT COUNT(*) FROM (SELECT team_id FROM "LiteLLM_CustomerMemberTable", unnest(parent_team_ids) AS team_id GROUP BY team_id HAVING COUNT(*) >= $2) AS full_members) AS full_teams
) AS result
