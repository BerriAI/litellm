SELECT a.agent_id IS NOT NULL AND a.enabled AND NOT a.identity_managed AS "agent_usable!",
       COALESCE(p.models, '{}') AS "agent_models!",
       t.team_id IS NOT NULL AND NOT t.blocked AS "team_usable!",
       u.user_id IS NOT NULL
           AND u.metadata ->> 'scim_active' IS DISTINCT FROM 'false'
           AND u.user_role IS DISTINCT FROM 'proxy_admin'
           AND u.user_role IS DISTINCT FROM 'proxy_admin_viewer' AS "person_usable!",
       COALESCE(
           jsonb_typeof(t.members_with_roles) = 'array'
               AND t.members_with_roles @> jsonb_build_array(jsonb_build_object('user_id', $3::text)),
           FALSE
       ) AS "person_in_team!",
       EXISTS (
           SELECT 1
           FROM "LiteLLM_AgentSession" AS s
           WHERE s.id = $4
             AND s.ended_at IS NULL
             AND s.expires_at > NOW() AT TIME ZONE 'UTC'
       ) AS "session_live!"
FROM (SELECT 1) AS one
LEFT JOIN "LiteLLM_AgentsTable" AS a ON a.agent_id = $1
LEFT JOIN "LiteLLM_ObjectPermissionTable" AS p ON p.object_permission_id = a.object_permission_id
LEFT JOIN "LiteLLM_TeamTable" AS t ON t.team_id = $2
LEFT JOIN "LiteLLM_UserTable" AS u ON u.user_id = $3
