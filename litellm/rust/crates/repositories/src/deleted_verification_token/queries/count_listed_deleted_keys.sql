SELECT COUNT(*) AS "count!"
FROM "LiteLLM_DeletedVerificationToken" AS r
CROSS JOIN jsonb_to_record($1::jsonb) AS f(
    session_team text, user_id text, organization_id text, exclude_team_id text,
    admin_team_ids text[], member_team_ids text[], include_created_by_keys boolean, user_substring boolean,
    team_id text, project_id text, access_group_id text, agent_id text, key_hash text, key_alias text,
    alias_substring boolean, search text, expires_filter text, status text, checked_at timestamptz
)
WHERE r.team_id IS DISTINCT FROM f.session_team
  AND (
      (
          (f.user_id IS NOT NULL OR f.organization_id IS NOT NULL OR f.exclude_team_id IS NOT NULL
           OR (cardinality(f.admin_team_ids) = 0 AND COALESCE(cardinality(f.member_team_ids), 0) = 0))
          AND (f.user_id IS NULL OR CASE WHEN f.user_substring THEN r.user_id ILIKE '%' || f.user_id || '%'
                                        ELSE r.user_id = f.user_id END)
          AND (f.organization_id IS NULL OR r.organization_id = f.organization_id)
          AND (f.exclude_team_id IS NULL OR r.team_id <> f.exclude_team_id)
      )
      OR (f.include_created_by_keys AND r.created_by = f.user_id
          AND (f.member_team_ids IS NULL OR r.team_id IS NULL OR r.team_id = ANY(f.member_team_ids)))
      OR r.team_id = ANY(f.admin_team_ids)
      OR (r.user_id IS NULL AND r.team_id = ANY(f.member_team_ids))
  )
  AND (f.team_id IS NULL OR r.team_id = f.team_id)
  AND (f.project_id IS NULL OR r.project_id = f.project_id)
  AND (f.agent_id IS NULL OR r.agent_id = f.agent_id)
  AND (f.access_group_id IS NULL OR f.access_group_id = ANY(r.access_group_ids))
  AND (f.key_hash IS NULL OR r.token = f.key_hash)
  AND (f.key_alias IS NULL OR CASE WHEN f.alias_substring THEN r.key_alias ILIKE '%' || f.key_alias || '%'
                                  ELSE r.key_alias = f.key_alias END)
  AND (f.search IS NULL OR r.token = f.search OR r.key_alias ILIKE '%' || f.search || '%')
  AND CASE f.status WHEN 'revoked' THEN r.blocked IS TRUE
                    WHEN 'expired' THEN r.blocked IS NOT TRUE AND r.expires < (f.checked_at AT TIME ZONE 'UTC')
                    WHEN 'active' THEN r.blocked IS NOT TRUE AND (r.expires IS NULL OR r.expires >= (f.checked_at AT TIME ZONE 'UTC'))
                    ELSE TRUE END
  AND CASE f.expires_filter WHEN 'expired' THEN r.expires < (f.checked_at AT TIME ZONE 'UTC')
                            WHEN 'active' THEN r.expires IS NULL OR r.expires >= (f.checked_at AT TIME ZONE 'UTC')
                            ELSE TRUE END
