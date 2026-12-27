WITH result AS (
WITH caller AS (
    SELECT $1::text AS user_id, $2::text AS agent_id, $3::text AS team_id
    WHERE $2::text IS NULL OR $5::boolean OR EXISTS (
        SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id=$2 AND enabled
    )
), teams AS (
    SELECT t.team_id, t.team_alias, t.organization_id,
           t.members_with_roles @> jsonb_build_array(jsonb_build_object('user_id',u.user_id,'role','admin')) AS admin
    FROM caller c JOIN "LiteLLM_UserTable" u USING(user_id)
    JOIN "LiteLLM_TeamTable" t ON t.team_id=ANY(u.teams)
    WHERE (c.agent_id IS NULL OR t.team_id=c.team_id) AND NOT t.blocked
      AND t.members_with_roles @> jsonb_build_array(jsonb_build_object('user_id',u.user_id))
), spaces(scope, scope_id, name, admin) AS (
    SELECT 'personal', user_id, 'Personal', true FROM caller JOIN "LiteLLM_UserTable" USING(user_id)
    WHERE agent_id IS NULL
    UNION ALL
    SELECT 'agent', agent_id, 'Agent', true FROM caller
    WHERE agent_id IS NOT NULL AND (team_id IS NULL OR EXISTS (SELECT 1 FROM teams))
    UNION ALL
    SELECT 'agent', g.key, coalesce(g.value, a.agent_name), true
    FROM caller c CROSS JOIN jsonb_each_text($4::text::jsonb) g
    LEFT JOIN "LiteLLM_AgentsTable" a ON a.agent_id=g.key AND a.enabled AND NOT a.identity_managed
    WHERE c.agent_id IS NULL AND (g.value IS NOT NULL OR a.agent_id IS NOT NULL)
      AND (c.team_id IS NULL OR EXISTS (SELECT 1 FROM teams WHERE team_id=c.team_id))
    UNION ALL
    SELECT 'team', team_id, coalesce(team_alias,team_id), admin FROM teams
    UNION ALL
    SELECT 'org', m.organization_id, o.organization_alias, coalesce(m.user_role='org_admin',false)
    FROM caller c JOIN "LiteLLM_OrganizationMembership" m USING(user_id)
    JOIN "LiteLLM_OrganizationTable" o USING(organization_id)
    WHERE c.agent_id IS NULL OR m.organization_id IN (SELECT organization_id FROM teams)
)

INSERT INTO "LiteLLM_MemoryTable" (memory_id, key, value, scope, scope_id, created_by, updated_by, updated_at, embedding_model, embedding, vector_key)
SELECT $6, 'fact/' || $6, $7, scope, scope_id, coalesce($1,$2), coalesce($1,$2), NOW() AT TIME ZONE 'UTC', $10, $11::text::float8[], $12
FROM spaces WHERE scope=$8 AND scope_id=$9
  AND CASE scope
    WHEN 'personal' THEN EXISTS (SELECT 1 FROM "LiteLLM_UserTable" WHERE user_id=$9 FOR KEY SHARE)
    WHEN 'team' THEN EXISTS (SELECT 1 FROM "LiteLLM_TeamTable" WHERE team_id=$9 FOR KEY SHARE)
    WHEN 'org' THEN EXISTS (SELECT 1 FROM "LiteLLM_OrganizationTable" WHERE organization_id=$9 FOR KEY SHARE)
    ELSE true
  END
RETURNING NULL::text AS old_vector
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
