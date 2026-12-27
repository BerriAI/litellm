SELECT to_jsonb(r) || jsonb_build_object(
    'expires', to_char(r."expires", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'models', COALESCE(to_jsonb(r."models"), '[]'::jsonb),
    'aliases', r."aliases"::text,
    'config', r."config"::text,
    'permissions', r."permissions"::text,
    'metadata', r."metadata"::text,
    'budget_reset_at', to_char(r."budget_reset_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'allowed_cache_controls', COALESCE(to_jsonb(r."allowed_cache_controls"), '[]'::jsonb),
    'allowed_routes', COALESCE(to_jsonb(r."allowed_routes"), '[]'::jsonb),
    'allowed_ips', COALESCE(to_jsonb(r."allowed_ips"), '[]'::jsonb),
    'policies', COALESCE(to_jsonb(r."policies"), '[]'::jsonb),
    'access_group_ids', COALESCE(to_jsonb(r."access_group_ids"), '[]'::jsonb),
    'model_spend', r."model_spend"::text,
    'model_max_budget', r."model_max_budget"::text,
    'budget_fallbacks', r."budget_fallbacks"::text,
    'router_settings', r."router_settings"::text,
    'created_at', to_char(r."created_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'updated_at', to_char(r."updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'settings_updated_at', to_char(r."settings_updated_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'last_active', to_char(r."last_active", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'last_rotation_at', to_char(r."last_rotation_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'key_rotation_at', to_char(r."key_rotation_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"'),
    'deleted_at', to_char(r."deleted_at", 'YYYY-MM-DD"T"HH24:MI:SS.MS"+00:00"')
) AS "row!: crate::RawJson"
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
ORDER BY
    CASE $20::text WHEN 'token' THEN r.token WHEN 'key_alias' THEN r.key_alias END ASC,
    CASE $20::text WHEN '-token' THEN r.token WHEN '-key_alias' THEN r.key_alias END DESC,
    CASE $20::text WHEN 'user_id' THEN NULLIF(r.user_id, '') END ASC,
    CASE $20::text WHEN '-user_id' THEN NULLIF(r.user_id, '') END DESC NULLS LAST,
    CASE $20::text WHEN 'spend' THEN r.spend WHEN 'max_budget' THEN r.max_budget WHEN 'total_spend' THEN r.total_spend END ASC,
    CASE $20::text WHEN '-spend' THEN r.spend WHEN '-max_budget' THEN r.max_budget WHEN '-total_spend' THEN r.total_spend END DESC,
    CASE $20::text WHEN 'created_at' THEN r.created_at WHEN 'updated_at' THEN r.updated_at END ASC,
    CASE $20::text WHEN '-created_at' THEN r.created_at WHEN '-updated_at' THEN r.updated_at END DESC,
    CASE $20::text WHEN 'expires' THEN r.expires WHEN 'last_active' THEN r.last_active WHEN 'budget_reset_at' THEN r.budget_reset_at END ASC,
    CASE $20::text WHEN '-expires' THEN r.expires WHEN '-last_active' THEN r.last_active WHEN '-budget_reset_at' THEN r.budget_reset_at END DESC NULLS LAST,
    CASE $20::text WHEN 'tpm_limit' THEN r.tpm_limit WHEN 'rpm_limit' THEN r.rpm_limit END ASC,
    CASE $20::text WHEN '-tpm_limit' THEN r.tpm_limit WHEN '-rpm_limit' THEN r.rpm_limit END DESC NULLS LAST,
    CASE WHEN $20 = 'default' THEN r.created_at END DESC,
    CASE WHEN $20 = 'default' THEN r.token END DESC,
    r.token ASC,
    r.id ASC
LIMIT $21 OFFSET $22
