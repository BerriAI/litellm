SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
    SELECT (SELECT json_agg(t.*) FROM "LiteLLM_TeamTable" t) AS teams,
           (SELECT json_agg(k.*) FROM "LiteLLM_VerificationToken" k
            WHERE k.team_id IS DISTINCT FROM 'litellm-dashboard') AS keys
) AS result
