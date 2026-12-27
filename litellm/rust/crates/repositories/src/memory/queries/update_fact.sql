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

, visible AS NOT MATERIALIZED (
    SELECT m.*, s.admin OR coalesce(m.created_by=$1,false) AS can_edit
    FROM "LiteLLM_MemoryTable" m JOIN spaces s USING(scope,scope_id) WHERE m.scope IS NOT NULL
)

UPDATE "LiteLLM_MemoryTable" m SET value=$7, updated_by=coalesce($1,$2), updated_at=NOW() AT TIME ZONE 'UTC',
    embedding_model=$10, embedding=$11::text::float8[], vector_key=$12
FROM visible v WHERE m.memory_id=v.memory_id AND v.memory_id=$6 AND v.scope=$8 AND v.scope_id=$9 AND v.can_edit
  AND m.vector_key IS NOT DISTINCT FROM v.vector_key
RETURNING v.vector_key AS old_vector
)
SELECT to_jsonb(result) AS "row!: crate::RawJson" FROM result
