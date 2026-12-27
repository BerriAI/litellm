SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT team_id, jsonb_build_object('team_id', COUNT(*)) AS "_count"
    FROM "LiteLLM_VerificationToken"
    WHERE team_id = ANY($1::text[])
    GROUP BY team_id
) AS result
