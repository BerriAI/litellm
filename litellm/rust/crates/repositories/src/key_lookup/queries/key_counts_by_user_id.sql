SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT user_id, jsonb_build_object('user_id', COUNT(*)) AS "_count"
    FROM "LiteLLM_VerificationToken"
    WHERE user_id = ANY($1::text[])
      AND team_id IS DISTINCT FROM $2
    GROUP BY user_id
) AS result
