SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT invited.user_id, invited.user_email
FROM "LiteLLM_UserTable" AS invited
WHERE (invited.user_id = $1 OR lower(invited.user_email) = lower($1))
  AND invited.user_id <> $3
  AND (
    $2::text IS NULL
    OR EXISTS (
      SELECT 1
      FROM "LiteLLM_OrganizationMembership" AS theirs
      JOIN "LiteLLM_OrganizationMembership" AS mine ON mine.organization_id = theirs.organization_id
      WHERE theirs.user_id = invited.user_id AND mine.user_id = $2
    )
  )
ORDER BY invited.user_id
LIMIT $4::int
) AS result
