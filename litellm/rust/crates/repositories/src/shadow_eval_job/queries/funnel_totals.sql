SELECT to_jsonb(result) AS "row!: crate::RawJson"
FROM (
SELECT COUNT(*)::int AS legs_with_rows,
    COALESCE(SUM(not_sampled), 0)::int AS not_sampled,
    COALESCE(SUM(same_model), 0)::int AS same_model,
    COALESCE(SUM(unjudgeable), 0)::int AS unjudgeable,
    COALESCE(SUM(shed), 0)::int AS shed,
    COALESCE(SUM(withheld), 0)::int AS withheld
FROM "LiteLLM_ShadowEvalFunnel"
WHERE job_id = ANY($1::text[])
) AS result
