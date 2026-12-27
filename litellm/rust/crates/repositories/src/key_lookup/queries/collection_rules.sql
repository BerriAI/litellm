SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT r.scope, r.id,
CASE r.scope WHEN 'key' THEN COALESCE(k.key_alias, k.key_name) WHEN 'team' THEN t.team_alias
     WHEN 'user' THEN COALESCE(u.user_email, u.user_alias) ELSE o.organization_alias END AS name,
CASE r.scope WHEN 'key' THEN k.token IS NOT NULL WHEN 'team' THEN t.team_id IS NOT NULL
     WHEN 'user' THEN u.user_id IS NOT NULL ELSE o.organization_id IS NOT NULL END AS found,
CASE r.scope WHEN 'key' THEN k.user_id WHEN 'user' THEN r.id END AS user_id,
CASE r.scope WHEN 'organization' THEN r.id ELSE COALESCE(k.organization_id, t.organization_id) END AS organization_id,
CASE WHEN jsonb_typeof(k.metadata->'lens_enabled') = 'boolean' THEN (k.metadata->>'lens_enabled')::boolean END
     AS key_rule,
CASE WHEN jsonb_typeof(t.metadata->'lens_enabled') = 'boolean' THEN (t.metadata->>'lens_enabled')::boolean END
     AS team_rule,
COALESCE(u.lens_admin_excluded, false) AS excluded, COALESCE(u.lens_self_opted_out, false) AS opted_out
FROM (SELECT s.scope, s.id FROM jsonb_to_recordset($1::jsonb) AS s(scope text, id text)
UNION ALL SELECT 'team', team_id FROM "LiteLLM_TeamTable" WHERE jsonb_typeof(metadata->'lens_enabled') = 'boolean'
UNION ALL SELECT 'key', token FROM "LiteLLM_VerificationToken"
WHERE jsonb_typeof(metadata->'lens_enabled') = 'boolean') r
LEFT JOIN "LiteLLM_VerificationToken" k ON r.scope = 'key' AND k.token = r.id
LEFT JOIN "LiteLLM_TeamTable" t ON t.team_id = CASE r.scope WHEN 'team' THEN r.id WHEN 'key' THEN k.team_id END
LEFT JOIN "LiteLLM_UserTable" u ON u.user_id = CASE r.scope WHEN 'user' THEN r.id WHEN 'key' THEN k.user_id END
LEFT JOIN "LiteLLM_OrganizationTable" o ON r.scope = 'organization' AND o.organization_id = r.id
WHERE $4::text IS NULL OR r.scope = $4
ORDER BY array_position(ARRAY['organization','team','user','key'], r.scope), name NULLS LAST, r.id LIMIT $2 OFFSET $3
) AS result
