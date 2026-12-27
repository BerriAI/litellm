SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT r.resource_id
     FROM "LiteLLM_AgentRevision" r
     JOIN "LiteLLM_TeamTable" t ON t.team_id = r.team_id AND t.created_at AT TIME ZONE 'UTC' = r.team_created_at
     LEFT JOIN "LiteLLM_ObjectPermissionTable" p ON p.object_permission_id = t.object_permission_id
    WHERE r.resource_type = 'agent' AND r.resource_id = ANY($1::text[]) AND r.version = 1
      AND r.kind = 'proposal_create' AND r.team_id = ANY($2::text[]) AND NOT t.blocked
      AND t.members_with_roles @> jsonb_build_array(jsonb_build_object('user_id', $3::text))
      AND COALESCE(cardinality(t.access_group_ids), 0) = 0
      AND COALESCE(cardinality(p.agents), 0) = 0 AND COALESCE(cardinality(p.agent_access_groups), 0) = 0
) AS result
