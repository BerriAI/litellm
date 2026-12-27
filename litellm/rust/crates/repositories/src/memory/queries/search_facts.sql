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

, candidates AS NOT MATERIALIZED (
    SELECT * FROM visible WHERE ($6::text IS NULL OR scope=$6) AND ($7::text IS NULL OR scope_id=$7)
), query AS MATERIALIZED (
    SELECT $9::text::float8[] AS vector
), words AS (
    SELECT memory_id, ts_rank_cd(to_tsvector('english',value),q) AS score
    FROM candidates, plainto_tsquery('english',$8) q
    WHERE $8<>'' AND to_tsvector('english',value) @@ q
    ORDER BY score DESC, memory_id LIMIT 20
), nearest AS (
    SELECT memory_id, (SELECT sum(x*y) FROM unnest(embedding,query.vector) AS pair(x,y)) AS score
    FROM candidates, query WHERE embedding_model=$10 AND cardinality(embedding)=cardinality(query.vector)
    UNION ALL
    SELECT c.memory_id, -hit.value::float8 FROM jsonb_each_text($11::text::jsonb) hit JOIN candidates c ON c.vector_key=hit.key
    ORDER BY score DESC, memory_id LIMIT 20
), ranks AS (
    SELECT memory_id, rank() OVER (ORDER BY score DESC) AS position FROM words
    UNION ALL SELECT memory_id, rank() OVER (ORDER BY score DESC) FROM nearest
    UNION ALL SELECT memory_id, 1 FROM candidates WHERE $8=''
), scores AS (
    SELECT memory_id, sum(1.0/(60+position)) AS score FROM ranks GROUP BY memory_id
), page AS (
    SELECT memory_id, key, value, scope, scope_id, updated_at, can_edit, score FROM candidates JOIN scores USING(memory_id)
    ORDER BY score DESC, updated_at DESC, memory_id LIMIT $12 OFFSET $13
)
SELECT page.*, totals.total, totals.spaces FROM (
    SELECT count(*) AS total,
           (SELECT jsonb_agg(jsonb_build_object('scope', scope, 'scope_id', scope_id, 'name', name)
                             ORDER BY scope,name) FROM spaces) AS spaces
    FROM scores
) totals
LEFT JOIN page ON true ORDER BY score DESC, updated_at DESC, memory_id
)
SELECT to_jsonb(result) || jsonb_build_object('updated_at', to_char(result."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.US"+00:00"')) AS "row!: crate::RawJson" FROM result
