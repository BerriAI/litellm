INSERT INTO "LiteLLM_OrganizationMembership" (user_id, organization_id, user_role, created_at, updated_at)
SELECT $1::text, t.organization_id, $3::text, NOW() AT TIME ZONE 'UTC', NOW() AT TIME ZONE 'UTC'
FROM "LiteLLM_TeamTable" AS t
WHERE t.team_id = $2 AND t.organization_id IS NOT NULL
  AND NOT EXISTS (
    SELECT 1 FROM "LiteLLM_OrganizationMembership" AS m
    WHERE m.user_id = $1 AND m.organization_id = t.organization_id
  )
ON CONFLICT (user_id, organization_id) DO NOTHING
