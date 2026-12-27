SELECT COUNT(*) AS "count!"
FROM "LiteLLM_DeletedVerificationToken" AS r
CROSS JOIN (
    SELECT $1::text AS session_team,
           $2::text AS user_id,
           $3::text AS organization_id,
           $4::text AS exclude_team_id,
           $5::text[] AS admin_team_ids,
           $6::text[] AS member_team_ids,
           $7::boolean AS include_created_by_keys,
           $8::boolean AS user_substring,
           $9::text AS team_id,
           $10::text AS project_id,
           $11::text AS access_group_id,
           $12::text AS agent_id,
           $13::text AS key_hash,
           $14::text AS key_alias,
           $15::boolean AS alias_substring,
           $16::text AS search,
           $17::text AS expires_filter,
           $18::text AS status,
           $19::timestamptz AS checked_at
) AS f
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
