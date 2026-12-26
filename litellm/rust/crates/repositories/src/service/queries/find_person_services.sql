WITH person AS (
    SELECT COALESCE(
               (
                   SELECT u.metadata ->> 'scim_active' IS DISTINCT FROM 'false'
                       AND u.user_role IS DISTINCT FROM 'proxy_admin'
                       AND u.user_role IS DISTINCT FROM 'proxy_admin_viewer'
                   FROM "LiteLLM_UserTable" AS u
                   WHERE u.user_id = $1
               ),
               FALSE
           ) AS usable,
           COALESCE(
               (
                   SELECT p.services
                   FROM "LiteLLM_UserTable" AS u
                   JOIN "LiteLLM_ObjectPermissionTable" AS p ON p.object_permission_id = u.object_permission_id
                   WHERE u.user_id = $1
               ),
               '{}'
           ) AS person_services,
           ARRAY(
               SELECT DISTINCT unnest(
                   COALESCE(p.services, '{}') || ARRAY(
                       SELECT unnest(g.access_service_names)
                       FROM "LiteLLM_AccessGroupTable" AS g
                       WHERE g.access_group_id = ANY(t.access_group_ids)
                   )
               )
               FROM "LiteLLM_TeamTable" AS t
               LEFT JOIN "LiteLLM_ObjectPermissionTable" AS p ON p.object_permission_id = t.object_permission_id
               WHERE NOT t.blocked
                 AND jsonb_typeof(t.members_with_roles) = 'array'
                 AND t.members_with_roles @> jsonb_build_array(jsonb_build_object('user_id', $1::text))
           ) AS team_services
)
SELECT usable AS "usable!",
       person_services AS "person_services!",
       team_services AS "team_services!",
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
               WHERE v.name = ANY(team_services)
           ),
           '[]'
       ) AS "stored_services!: RawJson"
FROM person
