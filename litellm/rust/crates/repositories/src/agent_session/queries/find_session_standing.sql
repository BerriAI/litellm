WITH parties AS (
    SELECT a.agent_id IS NOT NULL AND a.enabled AND NOT a.identity_managed AS agent_usable,
           COALESCE(ap.models, '{}') AS agent_models,
           t.team_id IS NOT NULL AND NOT t.blocked AS team_usable,
           u.user_id IS NOT NULL
               AND u.metadata ->> 'scim_active' IS DISTINCT FROM 'false'
               AND u.user_role IS DISTINCT FROM 'proxy_admin'
               AND u.user_role IS DISTINCT FROM 'proxy_admin_viewer' AS person_usable,
           COALESCE(
               jsonb_typeof(t.members_with_roles) = 'array'
                   AND t.members_with_roles @> jsonb_build_array(jsonb_build_object('user_id', $3::text)),
               FALSE
           ) AS person_in_team,
           COALESCE(ap.services, '{}') || ARRAY(
               SELECT unnest(g.access_service_names)
               FROM "LiteLLM_AccessGroupTable" AS g
               WHERE g.access_group_id = ANY(a.access_group_ids)
           ) AS agent_services,
           COALESCE(tp.services, '{}') || ARRAY(
               SELECT unnest(g.access_service_names)
               FROM "LiteLLM_AccessGroupTable" AS g
               WHERE g.access_group_id = ANY(t.access_group_ids)
           ) AS team_services,
           COALESCE(up.services, '{}') AS person_services
    FROM (SELECT 1) AS one
    LEFT JOIN "LiteLLM_AgentsTable" AS a ON a.agent_id = $1
    LEFT JOIN "LiteLLM_ObjectPermissionTable" AS ap ON ap.object_permission_id = a.object_permission_id
    LEFT JOIN "LiteLLM_TeamTable" AS t ON t.team_id = $2
    LEFT JOIN "LiteLLM_ObjectPermissionTable" AS tp ON tp.object_permission_id = t.object_permission_id
    LEFT JOIN "LiteLLM_UserTable" AS u ON u.user_id = $3
    LEFT JOIN "LiteLLM_ObjectPermissionTable" AS up ON up.object_permission_id = u.object_permission_id
)
SELECT agent_usable AS "agent_usable!",
       agent_models AS "agent_models!",
       team_usable AS "team_usable!",
       person_usable AS "person_usable!",
       person_in_team AS "person_in_team!",
       EXISTS (
           SELECT 1
           FROM "LiteLLM_AgentSession" AS s
           WHERE s.id = $4
             AND s.ended_at IS NULL
             AND s.expires_at > NOW() AT TIME ZONE 'UTC'
       ) AS "session_live!",
       agent_services AS "agent_services!",
       team_services AS "team_services!",
       person_services AS "person_services!",
       COALESCE(
           (
               SELECT jsonb_agg(
                   jsonb_build_object(
                       'service_id', v.service_id,
                       'name', v.name,
                       'type', v.type,
                       'settings', v.settings,
                       'source', v.source,
                       'auth', v.auth,
                       'how_to_use', v.how_to_use,
                       'enabled', v.enabled
                   )
               )
               FROM "LiteLLM_ServiceTable" AS v
               WHERE v.name = ANY(agent_services)
                 AND v.name = ANY(team_services)
                 AND ($5::text[] IS NULL OR v.name = ANY($5))
           ),
           '[]'
       ) AS "stored_services!: RawJson"
FROM parties
