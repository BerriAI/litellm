SELECT count(*) AS "count!"
FROM "LiteLLM_CustomerMemberTable" AS r
WHERE r."parent_team_ids" @> ARRAY[$1]::text[]
