SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT p.user_id AS placeholder_user_id,
       array_agg(r.user_id ORDER BY r.user_id) AS resolved_user_ids,
       p.teams AS team_ids
FROM "LiteLLM_UserTable" p
JOIN "LiteLLM_UserTable" r
  ON r.user_id <> p.user_id
 AND (r.sso_user_id = p.user_id OR LOWER(r.user_email) = LOWER(p.user_id))
WHERE p.sso_user_id IS NULL
  AND NOT EXISTS (SELECT 1 FROM "LiteLLM_VerificationToken" k WHERE k.user_id = p.user_id)
GROUP BY p.user_id, p.teams
ORDER BY p.user_id
) AS result
