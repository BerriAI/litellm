SELECT key_alias AS "alias!"
FROM "LiteLLM_VerificationToken"
WHERE key_alias IS NOT NULL AND key_alias <> ''
  AND team_id IS DISTINCT FROM $1
  AND ($2::boolean OR user_id = $3 OR team_id = ANY($4::text[]))
  AND ($5::text IS NULL OR key_alias ILIKE '%' || $5 || '%')
  AND ($6::text IS NULL OR team_id = $6)
ORDER BY key_alias ASC LIMIT $7 OFFSET $8
