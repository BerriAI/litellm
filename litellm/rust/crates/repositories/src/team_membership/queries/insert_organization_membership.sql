INSERT INTO "LiteLLM_OrganizationMembership" (user_id, organization_id, user_role, created_at, updated_at)
SELECT $1::text, t.organization_id, $3::text, NOW() AT TIME ZONE 'UTC', NOW() AT TIME ZONE 'UTC'
FROM "LiteLLM_TeamTable" AS t
WHERE t.team_id = $2 AND t.organization_id IS NOT NULL
ON CONFLICT (user_id, organization_id) DO NOTHING
